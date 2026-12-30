"""Upload the 250-FLAC private bundle, push the GPU kernel, poll logs, and download results via Kaggle REST API."""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import shutil
import time
import zipfile
from pathlib import Path
from typing import Dict

import requests


API = "https://api.kaggle.com/v1"
OWNER = "mushfiqurrahmannomi"
DATASET_SLUG = "ncl-librispeech-bundle-v1"
KERNEL_SLUG = "ncl-eval-gpu-v1"


def auth_headers() -> Dict[str, str]:
    tok = os.environ.get("KAGGLE_API_TOKEN", "")
    if not tok:
        raise RuntimeError("KAGGLE_API_TOKEN not set in environment.")
    return {"Authorization": f"Bearer {tok}"}


def build_bundle_zip(manifests_dir: Path, bundle_zip: Path) -> Path:
    bundle_zip.parent.mkdir(parents=True, exist_ok=True)
    added = set()
    with zipfile.ZipFile(bundle_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        for mf in ("dev_clean_50.csv", "test_clean_200.csv"):
            mf_path = manifests_dir / mf
            zf.write(mf_path, arcname=mf)
            with mf_path.open(encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    uid = r["utt_id"]
                    if uid not in added:
                        zf.write(r["path"], arcname=f"audio/{uid}.flac")
                        added.add(uid)
    mb = bundle_zip.stat().st_size / (1024 * 1024)
    print(f"Built bundle zip: {bundle_zip} ({len(added)} FLACs, {mb:.1f} MB)")
    return bundle_zip


def upload_private_dataset(bundle_zip: Path) -> str:
    h = auth_headers()
    ref = f"{OWNER}/{DATASET_SLUG}"
    # Check if already exists
    r = requests.get(f"{API}/datasets/view/{OWNER}/{DATASET_SLUG}", headers=h, timeout=15)
    if r.status_code == 200:
        print(f"Dataset {ref} already exists on Kaggle.")
        return ref

    print(f"Uploading {bundle_zip.name} to create private dataset {ref}...")
    size_bytes = bundle_zip.stat().st_size
    init_resp = requests.post(
        f"{API}/blobs/upload",
        headers={**h, "Content-Type": "application/json"},
        json={
            "name": bundle_zip.name,
            "contentLength": size_bytes,
            "lastWriteEpochSeconds": int(time.time()),
            "type": "DATASET",
        },
        timeout=30,
    )
    if init_resp.status_code != 200:
        raise RuntimeError(f"upload init failed {init_resp.status_code}: {init_resp.text[:300]}")
    info = init_resp.json()
    create_url = info["createUrl"]
    blob_token = info["token"]

    with bundle_zip.open("rb") as f:
        put_resp = requests.put(create_url, data=f, headers={"Content-Type": "application/octet-stream"}, timeout=300)
    if put_resp.status_code not in (200, 201):
        raise RuntimeError(f"blob PUT failed {put_resp.status_code}: {put_resp.text[:300]}")

    create_resp = requests.post(
        f"{API}/datasets/create/new",
        headers={**h, "Content-Type": "application/json"},
        json={
            "ownerSlug": OWNER,
            "slug": DATASET_SLUG,
            "title": "NCL LibriSpeech Bundle v1",
            "isPrivate": True,
            "licenseName": "CC-BY-4.0",
            "files": [{"token": blob_token}],
            "convertToCsv": False,
        },
        timeout=60,
    )
    if create_resp.status_code not in (200, 201):
        raise RuntimeError(f"dataset create failed {create_resp.status_code}: {create_resp.text[:400]}")
    print(f"Created private dataset {ref}: {create_resp.text[:200]}")

    # Wait briefly for dataset processing
    for _ in range(18):
        st = requests.get(f"{API}/datasets/status/{OWNER}/{DATASET_SLUG}", headers=h, timeout=15)
        if st.status_code == 200 and "ready" in st.text.lower():
            print(f"Dataset {ref} is ready!")
            break
        time.sleep(5)
    return ref


def push_kernel(script_path: Path, dataset_ref: str, machine_shape: str | None = None) -> str:
    h = auth_headers()
    code = script_path.read_text(encoding="utf-8")
    payload = {
        "newTitle": KERNEL_SLUG,
        "slug": f"{OWNER}/{KERNEL_SLUG}",
        "text": code,
        "language": "python",
        "kernelType": "script",
        "isPrivate": True,
        "enableGpu": True,
        "enableInternet": True,
        "sessionTimeoutSeconds": 3600,
        "datasetDataSources": [dataset_ref],
        "competitionDataSources": [],
        "kernelDataSources": [],
        "modelDataSources": [],
    }
    if machine_shape:
        payload["machineShape"] = machine_shape
    r = requests.post(f"{API}/kernels/push", headers={**h, "Content-Type": "application/json"}, json=payload, timeout=60)
    if r.status_code not in (200, 201):
        raise RuntimeError(f"kernel push failed {r.status_code}: {r.text[:500]}")
    print(f"Pushed GPU kernel {OWNER}/{KERNEL_SLUG} (shape={machine_shape}): {r.text[:250]}")
    return f"{OWNER}/{KERNEL_SLUG}"


def poll_kernel(timeout_min: int = 45) -> Dict:
    h = auth_headers()
    t0 = time.time()
    last_status = ""
    while (time.time() - t0) < timeout_min * 60:
        r = requests.get(
            f"{API}/kernels/status?userName={OWNER}&kernelSlug={KERNEL_SLUG}",
            headers=h,
            timeout=15,
        )
        if r.status_code != 200:
            print(f"Status poll HTTP {r.status_code}: {r.text[:200]}", flush=True)
            time.sleep(15)
            continue
        data = r.json()
        st = data.get("status", "UNKNOWN")
        if st != last_status:
            print(f"[{int(time.time()-t0):4d}s] Kernel status: {st} | {data.get('failureMessage', '')}", flush=True)
            last_status = st
        if st in ("complete", "error", "cancelAcknowledged", "KernelWorkerStatus.COMPLETE", "KernelWorkerStatus.ERROR"):
            return data
        time.sleep(20)
    raise TimeoutError(f"Kernel did not finish within {timeout_min} minutes")


def download_outputs(out_dir: Path) -> None:
    h = auth_headers()
    out_dir.mkdir(parents=True, exist_ok=True)
    r = requests.get(
        f"{API}/kernels/output?userName={OWNER}&kernelSlug={KERNEL_SLUG}",
        headers=h,
        timeout=60,
    )
    if r.status_code != 200:
        raise RuntimeError(f"output list failed {r.status_code}: {r.text[:300]}")
    data = r.json()
    files = data.get("files", [])
    print(f"Found {len(files)} output files.")
    for fobj in files:
        name = fobj.get("fileName")
        url = fobj.get("url")
        if not name or not url:
            continue
        dest = out_dir / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        fr = requests.get(url, timeout=120)
        fr.raise_for_status()
        dest.write_bytes(fr.content)
        print(f"  saved {name} ({len(fr.content)} bytes)")

    # Save log if present
    log_text = data.get("log", "")
    if log_text:
        (out_dir / "kaggle_run.log").write_text(log_text, encoding="utf-8")
        print(f"  saved kaggle_run.log ({len(log_text)} chars)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--action", choices=["launch", "poll", "download", "all"], default="all")
    parser.add_argument("--manifests-dir", default="results/manifests")
    parser.add_argument("--bundle-zip", default="kaggle_bundle/ncl_bundle.zip")
    parser.add_argument("--script", default="src/kaggle_job.py")
    parser.add_argument("--out-dir", default="kaggle_out")
    args = parser.parse_args()

    if args.action in ("launch", "all"):
        bz = build_bundle_zip(Path(args.manifests_dir), Path(args.bundle_zip))
        ds_ref = upload_private_dataset(bz)
        push_kernel(Path(args.script), ds_ref)
    if args.action in ("poll", "all"):
        res = poll_kernel(timeout_min=55)
        print("Final status:", res)
    if args.action in ("download", "all"):
        download_outputs(Path(args.out_dir))


if __name__ == "__main__":
    main()

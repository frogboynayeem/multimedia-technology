"""Upload the 1,000-FLAC v2 private bundle and launch ONE clean Kaggle T4 GPU kernel."""

from __future__ import annotations

import argparse
import csv
import os
import time
import zipfile
from pathlib import Path
from typing import Dict

import requests

API = "https://api.kaggle.com/v1"
OWNER = "mushfiqurrahmannomi"
DATASET_SLUG = "ncl-librispeech-v2-500"
KERNEL_SLUG = "ncl-eval-v2-gpu"


def headers() -> Dict[str, str]:
    tok = os.environ.get("KAGGLE_API_TOKEN", "")
    if not tok:
        raise RuntimeError("KAGGLE_API_TOKEN not set.")
    return {"Authorization": f"Bearer {tok}"}


def build_bundle(manifests_dir: Path, out_zip: Path) -> Path:
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    added = set()
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        for mf in ("dev_clean_500.csv", "test_clean_500.csv", "ablation_test_100.csv", "smoke_dev_5.csv"):
            mp = manifests_dir / mf
            zf.write(mp, arcname=mf)
            with mp.open(encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    uid = r["utt_id"]
                    if uid not in added:
                        zf.write(r["path"], arcname=f"audio/{uid}.flac")
                        added.add(uid)
    print(f"Built {out_zip}: {len(added)} FLACs, {out_zip.stat().st_size/(1024**2):.1f} MB", flush=True)
    return out_zip


def upload_dataset(bundle_zip: Path) -> str:
    h = headers()
    ref = f"{OWNER}/{DATASET_SLUG}"
    if requests.get(f"{API}/datasets/view/{OWNER}/{DATASET_SLUG}", headers=h, timeout=15).status_code == 200:
        print(f"Dataset {ref} already exists.")
        return ref
    sz = bundle_zip.stat().st_size
    init = requests.post(
        f"{API}/blobs/upload",
        headers={**h, "Content-Type": "application/json"},
        json={"name": bundle_zip.name, "contentLength": sz, "lastWriteEpochSeconds": int(time.time()), "type": "DATASET"},
        timeout=30,
    )
    init.raise_for_status()
    info = init.json()
    with bundle_zip.open("rb") as f:
        put = requests.put(info["createUrl"], data=f, headers={"Content-Type": "application/octet-stream"}, timeout=600)
    put.raise_for_status()
    cr = requests.post(
        f"{API}/datasets/create/new",
        headers={**h, "Content-Type": "application/json"},
        json={"ownerSlug": OWNER, "slug": DATASET_SLUG, "title": "NCL v2 LibriSpeech 500+500", "isPrivate": True, "licenseName": "CC-BY-4.0", "files": [{"token": info["token"]}], "convertToCsv": False},
        timeout=60,
    )
    cr.raise_for_status()
    print(f"Created dataset {ref}; waiting for ready...", flush=True)
    for _ in range(24):
        st = requests.get(f"{API}/datasets/status/{OWNER}/{DATASET_SLUG}", headers=h, timeout=15)
        if st.status_code == 200 and "ready" in st.text.lower():
            print(f"Dataset {ref} ready!", flush=True)
            break
        time.sleep(5)
    return ref


def push_kernel(script_path: Path, dataset_ref: str) -> None:
    h = headers()
    payload = {
        "newTitle": KERNEL_SLUG,
        "slug": f"{OWNER}/{KERNEL_SLUG}",
        "text": script_path.read_text(encoding="utf-8"),
        "language": "python",
        "kernelType": "script",
        "isPrivate": True,
        "enableGpu": True,
        "enableInternet": True,
        "machineShape": "NvidiaTeslaT4",
        "sessionTimeoutSeconds": 10800,
        "datasetDataSources": [dataset_ref],
        "competitionDataSources": [],
        "kernelDataSources": [],
        "modelDataSources": [],
    }
    r = requests.post(f"{API}/kernels/push", headers={**h, "Content-Type": "application/json"}, json=payload, timeout=60)
    if r.status_code not in (200, 201):
        raise RuntimeError(f"push failed {r.status_code}: {r.text[:400]}")
    print(f"Pushed {OWNER}/{KERNEL_SLUG}: {r.text[:250]}", flush=True)


def download_outputs(out_dir: Path) -> None:
    h = headers()
    out_dir.mkdir(parents=True, exist_ok=True)
    r = requests.get(f"{API}/kernels/output?userName={OWNER}&kernelSlug={KERNEL_SLUG}", headers=h, timeout=60)
    r.raise_for_status()
    data = r.json()
    for fobj in data.get("files", []):
        dest = out_dir / fobj["fileName"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        fr = requests.get(fobj["url"], timeout=180)
        fr.raise_for_status()
        dest.write_bytes(fr.content)
        print(f"  saved {fobj['fileName']} ({len(fr.content)} bytes)")
    if data.get("log"):
        (out_dir / "kaggle_v2.log").write_text(data["log"], encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--action", choices=["launch", "download"], default="launch")
    args = p.parse_args()
    if args.action == "launch":
        bz = build_bundle(Path("results/manifests_v2"), Path("kaggle_bundle/ncl_v2_bundle.zip"))
        ds = upload_dataset(bz)
        push_kernel(Path("src/kaggle_v2_job.py"), ds)
    else:
        download_outputs(Path("results/v2_raw"))


if __name__ == "__main__":
    main()

"""NCL v2 Part 3b: Fast multi-watermark evaluation (Perth + WavMark) on dev-clean & test-clean (n=100 pairs each).

Runs Perth FIRST (~4 min), then WavMark with large GPU batching & aligned stride (~8-12 min).
Saves scores_v2_part3b_wm.csv checkpointed after every condition.
"""

from __future__ import annotations

import os
os.environ["TORCH_COMPILE_DISABLE"] = "1"

import csv
import gc
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np

OUT_DIR = Path("/kaggle/working")
SR = 16000
SEED_PAYLOAD = 20261230


def run_cmd(cmd: List[str], check: bool = True) -> None:
    print(f"$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=check, text=True)


def install_deps() -> None:
    if shutil.which("ffmpeg") is None:
        run_cmd(["apt-get", "update", "-qq"], check=False)
        run_cmd(["apt-get", "install", "-y", "-qq", "ffmpeg", "libsndfile1"], check=False)
    run_cmd([sys.executable, "-m", "pip", "install", "-q", "encodec", "soundfile", "scipy", "transformers", "huggingface_hub", "einops", "omegaconf", "pyyaml"], check=True)
    for pkg in ("snac", "wavmark", "resemble-perth", "resampy"):
        run_cmd([sys.executable, "-m", "pip", "install", "-q", "--no-deps", pkg], check=True)
    wt_dir = Path("/tmp/WavTokenizer")
    if not wt_dir.exists():
        run_cmd(["git", "clone", "--depth", "1", "https://github.com/jishengpeng/WavTokenizer.git", str(wt_dir)], check=True)
    sys.path.insert(0, str(wt_dir))


def find_bundle_dir() -> Path:
    for p in Path("/kaggle/input").rglob("test_clean_500.csv"):
        return p.parent
    raise FileNotFoundError("test_clean_500.csv not found")


def align_signals(ref: np.ndarray, deg: np.ndarray, max_lag: int = 1600) -> Tuple[np.ndarray, np.ndarray, int]:
    from scipy.signal import correlate, correlation_lags
    ref = np.asarray(ref, dtype=np.float32).squeeze()
    deg = np.asarray(deg, dtype=np.float32).squeeze()
    n_c = min(len(ref), len(deg), SR * 3)
    rs, ds = ref[:n_c] - np.mean(ref[:n_c]), deg[:n_c] - np.mean(deg[:n_c])
    if np.std(rs) < 1e-7 or np.std(ds) < 1e-7:
        lag = 0
    else:
        cc = correlate(ds, rs, mode="full", method="fft")
        lags = correlation_lags(len(ds), len(rs), mode="full")
        m = np.abs(lags) <= max_lag
        lag = int(lags[m][int(np.argmax(cc[m]))])
    if lag > 0:
        deg_s, ref_s = deg[lag:], ref
    elif lag < 0:
        ref_s, deg_s = ref[-lag:], deg
    else:
        ref_s, deg_s = ref, deg
    L = min(len(ref_s), len(deg_s))
    return ref_s[:L].astype(np.float32), deg_s[:L].astype(np.float32), lag


def apply_ff(wav: np.ndarray, codec: str, params: Dict[str, Any]) -> Tuple[np.ndarray, Dict[str, Any]]:
    import soundfile as sf
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        in_w, dec_w = tdp / "in.wav", tdp / "dec.wav"
        sf.write(str(in_w), np.clip(wav, -1.0, 1.0), SR, subtype="PCM_16")
        if codec == "opus":
            enc = tdp / "enc.ogg"
            cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(in_w), "-c:a", "libopus", "-b:a", params["bitrate"], "-vbr", "on", "-application", "voip", "-ac", "1", str(enc)]
        else:
            enc = tdp / "enc.mp3"
            cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(in_w), "-ar", str(params["sample_rate"]), "-ac", "1", "-c:a", "libmp3lame", "-b:a", params["bitrate"], str(enc)]
        subprocess.run(cmd, check=True)
        out = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=bit_rate,duration,size:stream=sample_rate,bit_rate", "-of", "json", str(enc)], text=True)
        d = json.loads(out); fmt = d.get("format", {}); st = (d.get("streams") or [{}])[0]
        br = st.get("bit_rate") or fmt.get("bit_rate")
        dur = float(fmt.get("duration") or 0.0); sz = int(fmt.get("size") or enc.stat().st_size)
        kbps = float(br) / 1000.0 if br is not None else ((sz * 8.0) / (dur * 1000.0) if dur > 0 else 0.0)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(enc), "-ar", str(SR), "-ac", "1", "-c:a", "pcm_s16le", str(dec_w)], check=True)
        ow, _ = sf.read(str(dec_w), dtype="float32")
        return (ow.mean(axis=1) if ow.ndim > 1 else ow).astype(np.float32), {"actual_kbps": round(kbps, 3), "enc_sample_rate": int(st.get("sample_rate") or SR)}


def main() -> None:
    t0 = time.time()
    install_deps()
    import soundfile as sf
    import torch
    import torchaudio
    if not hasattr(torch.jit, "script"):
        torch.jit.script = lambda fn: fn

    from encodec import EncodecModel
    from huggingface_hub import hf_hub_download
    from snac import SNAC
    from transformers import MimiModel
    sys.path.insert(0, "/tmp/WavTokenizer")
    from decoder.pretrained import WavTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def resample_np(w: np.ndarray, osr: int, tsr: int) -> np.ndarray:
        if osr == tsr:
            return w.astype(np.float32)
        return torchaudio.functional.resample(torch.from_numpy(w).float().unsqueeze(0).to(device), osr, tsr).squeeze(0).cpu().numpy().astype(np.float32)

    bundle = find_bundle_dir()

    def load_m(name: str, cap: int):
        rows = []
        with (bundle / name).open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                r["audio_path"] = bundle / "audio" / f"{r['utt_id']}.flac"
                rows.append(r)
        return rows[:cap]

    dev_r = load_m("dev_clean_500.csv", 100)
    test_r = load_m("test_clean_500.csv", 100)
    payload_16 = np.random.RandomState(SEED_PAYLOAD).randint(0, 2, size=(16,), dtype=np.int64)

    # Order: Perth FIRST (fast), WavMark SECOND (batched)
    watermarks: List[Tuple[str, Dict[str, Any]]] = []
    try:
        import perth
        pm = perth.PerthImplicitWatermarker()
        watermarks.append(("perth", {
            "wm": lambda w: np.asarray(pm.apply_watermark(w.copy(), sample_rate=SR), dtype=np.float32),
            "det": lambda w: (float(pm.get_watermark(w.copy(), sample_rate=SR)), float("nan")),
            "has_ber": False,
        }))
        print("Loaded Perth OK", flush=True)
    except Exception as e:
        print(f"Perth failed: {e}", flush=True)

    try:
        import wavmark
        from wavmark.utils import wm_add_util, wm_decode_util
        wm_m = wavmark.load_model().to(device).eval()
        start_bit = wm_add_util.fix_pattern[0:16]

        def wm_enc(w):
            out, _ = wavmark.encode_watermark(wm_m, w.copy(), payload_16, pattern_bit_length=16, show_progress=False)
            return np.asarray(out, dtype=np.float32)

        def wm_dec(w):
            if len(w) <= SR:
                return 0.0, 0.5
            # Aligned fast batch decode (shift_step = 4000 samples = 250ms, batch_size=64)
            mean_res, _ = wm_decode_util.extract_watermark_v3_batch(
                w.copy(), start_bit, 0.25, SR, wm_m, device, batch_size=64, shift_range_p=1.0, show_progress=False
            )
            if mean_res is None:
                return 0.0, 0.5
            db = np.asarray(mean_res[16:], dtype=np.int64).squeeze()[:16]
            acc = float(np.mean(db == payload_16[:len(db)]))
            return acc, float(1.0 - acc)

        watermarks.append(("wavmark", {"wm": wm_enc, "det": wm_dec, "has_ber": True}))
        print("Loaded WavMark OK", flush=True)
    except Exception as e:
        print(f"WavMark failed: {e}", flush=True)

    # Codecs
    enc_m = EncodecModel.encodec_model_24khz().to(device).eval()

    def make_enc(bw: float):
        def _fn(w):
            enc_m.set_target_bandwidth(bw)
            t = torch.from_numpy(resample_np(w, SR, 24000)).float().unsqueeze(0).unsqueeze(0).to(device)
            with torch.no_grad():
                dec = enc_m.decode(enc_m.encode(t)).squeeze().cpu().numpy().astype(np.float32)
            return resample_np(dec, 24000, SR), {"actual_kbps": bw, "enc_sample_rate": 24000}
        return _fn

    cfg_f = hf_hub_download("novateur/WavTokenizer-medium-speech-75token", "wavtokenizer_mediumdata_frame75_3s_nq1_code4096_dim512_kmeans200_attn.yaml")
    ckpt_f = hf_hub_download("novateur/WavTokenizer-medium-speech-75token", "wavtokenizer_medium_speech_320_24k.ckpt")
    wt_m = WavTokenizer.from_pretrained0802(cfg_f, ckpt_f).to(device).eval()

    def apply_wt(w):
        t = torch.from_numpy(resample_np(w, SR, 24000)).float().unsqueeze(0).to(device)
        bw_id = torch.tensor([0], device=device)
        with torch.no_grad():
            feats, _ = wt_m.encode_infer(t, bandwidth_id=bw_id)
            dec = wt_m.decode(feats, bandwidth_id=bw_id).squeeze().cpu().numpy().astype(np.float32)
        return resample_np(dec, 24000, SR), {"actual_kbps": 0.9, "enc_sample_rate": 24000}

    snac_m = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").to(device).eval()

    def apply_snac(w):
        t = torch.from_numpy(resample_np(w, SR, 24000)).float().unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad():
            dec = snac_m.decode(snac_m.encode(t)).squeeze().cpu().numpy().astype(np.float32)
        return resample_np(dec, 24000, SR), {"actual_kbps": 0.98, "enc_sample_rate": 24000}

    mimi_m = MimiModel.from_pretrained("kyutai/mimi").to(device).eval()

    def apply_mimi(w):
        t = torch.from_numpy(resample_np(w, SR, 24000)).float().unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad():
            enc = mimi_m.encode(t, num_quantizers=8)
            dec = mimi_m.decode(enc.audio_codes).audio_values.squeeze().cpu().numpy().astype(np.float32)
        return resample_np(dec, 24000, SR), {"actual_kbps": 1.1, "enc_sample_rate": 24000}

    conds: List[Tuple[str, Callable]] = [
        ("ref_wav", lambda w: (w.copy(), {"actual_kbps": 256.0, "enc_sample_rate": SR})),
        ("opus_6k", lambda w: apply_ff(w, "opus", {"bitrate": "6k"})),
        ("opus_12k", lambda w: apply_ff(w, "opus", {"bitrate": "12k"})),
        ("opus_24k", lambda w: apply_ff(w, "opus", {"bitrate": "24k"})),
        ("mp3_12k", lambda w: apply_ff(w, "mp3", {"bitrate": "12k", "sample_rate": 8000})),
        ("encodec_1.5k", make_enc(1.5)),
        ("encodec_6.0k", make_enc(6.0)),
        ("wavtok_0.9k", apply_wt),
        ("snac_0.98k", apply_snac),
        ("mimi_1.1k", apply_mimi),
    ]

    fieldnames = [
        "split", "watermark", "condition", "utt_id", "speaker_id", "is_watermarked",
        "det_score", "ber", "pesq", "stoi", "spk_sim", "lag_samples",
        "actual_kbps", "enc_sample_rate", "ref_norm", "hyp_norm",
    ]
    out_csv = OUT_DIR / "scores_v2_part3b_wm.csv"
    rows_out: List[Dict[str, Any]] = []

    for wname, wcfg in watermarks:
        for sp_name, rows in (("dev-clean", dev_r), ("test-clean", test_r)):
            items = []
            for r in rows:
                w, fsr = sf.read(str(r["audio_path"]), dtype="float32")
                if w.ndim > 1:
                    w = w.mean(axis=1)
                if fsr != SR:
                    w = resample_np(w, fsr, SR)
                items.append((r["utt_id"], r["speaker_id"], r["text_norm"], w, wcfg["wm"](w)))
            for cid, cfn in conds:
                tc = time.time()
                pos_l, neg_l = [], []
                for uid, spk, ref_n, ctrl, wm_w in items:
                    for is_wm in (1, 0):
                        proc, meta = cfn(wm_w if is_wm else ctrl)
                        _, da, lag = align_signals(ctrl, proc)
                        det_s, ber_s = wcfg["det"](da)
                        if is_wm:
                            pos_l.append(det_s)
                        else:
                            ber_s = float("nan")
                            neg_l.append(det_s)
                        rows_out.append({
                            "split": sp_name, "watermark": wname, "condition": cid,
                            "utt_id": uid, "speaker_id": spk, "is_watermarked": is_wm,
                            "det_score": round(det_s, 6), "ber": round(ber_s, 6) if not np.isnan(ber_s) else "",
                            "pesq": "", "stoi": "", "spk_sim": "",
                            "lag_samples": lag, "actual_kbps": meta["actual_kbps"], "enc_sample_rate": meta["enc_sample_rate"],
                            "ref_norm": ref_n, "hyp_norm": "",
                        })
                with out_csv.open("w", newline="", encoding="utf-8") as f:
                    w_csv = csv.DictWriter(f, fieldnames=fieldnames)
                    w_csv.writeheader()
                    w_csv.writerows(rows_out)
                print(f"[{wname}|{sp_name}] {cid:14s} | {time.time()-tc:5.1f}s | pos={np.mean(pos_l):.3f} neg={np.mean(neg_l):.3f}", flush=True)
                gc.collect()
    print(f"=== PART 3b COMPLETE in {time.time()-t0:.1f}s ({len(rows_out)} rows) ===", flush=True)


if __name__ == "__main__":
    main()

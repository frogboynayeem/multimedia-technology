"""NCL v2 Part 2: Complete the remaining 9 AudioSeal test-clean (n=500 pairs) conditions on T4 GPU.

Covers: aac_16k, aac_32k, encodec_1.5k, encodec_3.0k, encodec_6.0k, encodec_12.0k,
        wavtok_0.9k, snac_0.98k, mimi_1.1k.
Computes: AudioSeal det_score, 16-bit BER, WB-PESQ, STOI, WavLM-base-plus-sv speaker sim,
          and faster-whisper large-v3-turbo FP16 WER on every watermarked clip, plus
          matched unwatermarked clean negative controls for EVERY clip.
Also saves curated A/B demo WAVs for slides.
"""

from __future__ import annotations

import os
os.environ["TORCH_COMPILE_DISABLE"] = "1"

import csv
import ctypes
import gc
import glob
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np

OUT_DIR = Path("/kaggle/working")
DEMOS_DIR = OUT_DIR / "demos_v2"
DEMOS_DIR.mkdir(parents=True, exist_ok=True)
SR = 16000
SEED_PAYLOAD = 20261230


def run_cmd(cmd: List[str], check: bool = True) -> None:
    print(f"$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=check, text=True)


def install_deps() -> None:
    if shutil.which("ffmpeg") is None:
        run_cmd(["apt-get", "update", "-qq"], check=False)
        run_cmd(["apt-get", "install", "-y", "-qq", "ffmpeg", "libsndfile1"], check=False)
    core = [
        "audioseal", "encodec", "faster-whisper", "nvidia-cublas-cu12", "nvidia-cudnn-cu12",
        "pesq", "pystoi", "jiwer", "soundfile", "scipy", "transformers", "huggingface_hub",
        "einops", "omegaconf", "pyyaml",
    ]
    run_cmd([sys.executable, "-m", "pip", "install", "-q", *core], check=True)
    for pat in (
        "/usr/local/lib/python*/dist-packages/nvidia/cublas/lib/libcublas*.so*",
        "/usr/local/lib/python*/dist-packages/nvidia/cudnn/lib/libcudnn*.so*",
    ):
        for so in sorted(glob.glob(pat)):
            try:
                ctypes.CDLL(so, mode=ctypes.RTLD_GLOBAL)
            except OSError:
                pass
    run_cmd([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "snac"], check=True)
    wt_dir = Path("/tmp/WavTokenizer")
    if not wt_dir.exists():
        run_cmd(["git", "clone", "--depth", "1", "https://github.com/jishengpeng/WavTokenizer.git", str(wt_dir)], check=True)
    sys.path.insert(0, str(wt_dir))


def find_bundle_dir() -> Path:
    for p in Path("/kaggle/input").rglob("test_clean_500.csv"):
        return p.parent
    raise FileNotFoundError("test_clean_500.csv not found")


_PUNCT_RE = re.compile(r"[^a-z0-9\s']")
_MULTI_SPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    if not text:
        return ""
    s = text.lower().replace("-", " ").replace("—", " ").replace("–", " ")
    s = _PUNCT_RE.sub(" ", s)
    return _MULTI_SPACE_RE.sub(" ", " ".join(t.strip("'") for t in s.split() if t.strip("'"))).strip()


def make_fixed_payload(seed: int, n_bits: int = 16) -> np.ndarray:
    return np.random.RandomState(seed).randint(0, 2, size=(n_bits,), dtype=np.int64)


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
    if lag > 0: deg_s, ref_s = deg[lag:], ref
    elif lag < 0: ref_s, deg_s = ref[-lag:], deg
    else: ref_s, deg_s = ref, deg
    L = min(len(ref_s), len(deg_s))
    return ref_s[:L].astype(np.float32), deg_s[:L].astype(np.float32), lag


def ffprobe_info(path: Path) -> Dict[str, Any]:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=bit_rate,duration,size:stream=sample_rate,bit_rate", "-of", "json", str(path)],
        text=True,
    )
    d = json.loads(out)
    fmt = d.get("format", {})
    st = (d.get("streams") or [{}])[0]
    br = st.get("bit_rate") or fmt.get("bit_rate")
    dur = float(fmt.get("duration") or 0.0)
    sz = int(fmt.get("size") or path.stat().st_size)
    kbps = float(br) / 1000.0 if br is not None else ((sz * 8.0) / (dur * 1000.0) if dur > 0 else 0.0)
    return {"actual_kbps": round(kbps, 3), "enc_sample_rate": int(st.get("sample_rate") or SR)}


def apply_aac(wav: np.ndarray, bitrate: str) -> Tuple[np.ndarray, Dict[str, Any]]:
    import soundfile as sf
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        in_w, enc, dec_w = tdp / "in.wav", tdp / "enc.m4a", tdp / "dec.wav"
        sf.write(str(in_w), np.clip(wav, -1.0, 1.0), SR, subtype="PCM_16")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(in_w), "-ar", str(SR), "-ac", "1", "-c:a", "aac", "-b:a", bitrate, str(enc)], check=True)
        meta = ffprobe_info(enc)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(enc), "-ar", str(SR), "-ac", "1", "-c:a", "pcm_s16le", str(dec_w)], check=True)
        out_w, _ = sf.read(str(dec_w), dtype="float32")
        return (out_w.mean(axis=1) if out_w.ndim > 1 else out_w).astype(np.float32), meta


def main() -> None:
    t0 = time.time()
    install_deps()
    import soundfile as sf
    import torch
    import torchaudio
    if not hasattr(torch.jit, "script"):
        torch.jit.script = lambda fn: fn

    from audioseal import AudioSeal
    from encodec import EncodecModel
    from faster_whisper import WhisperModel
    from huggingface_hub import hf_hub_download
    from pesq import pesq as pesq_fn
    from pystoi import stoi as stoi_fn
    from snac import SNAC
    from transformers import AutoFeatureExtractor, MimiModel, WavLMForXVector
    sys.path.insert(0, "/tmp/WavTokenizer")
    from decoder.pretrained import WavTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== NCL v2 Part 2 on {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) ===", flush=True)

    def resample_np(w: np.ndarray, osr: int, tsr: int) -> np.ndarray:
        if osr == tsr: return w.astype(np.float32)
        return torchaudio.functional.resample(torch.from_numpy(w).float().unsqueeze(0).to(device), osr, tsr).squeeze(0).cpu().numpy().astype(np.float32)

    bundle = find_bundle_dir()
    test_rows = []
    with (bundle / "test_clean_500.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r["audio_path"] = bundle / "audio" / f"{r['utt_id']}.flac"
            test_rows.append(r)

    as_gen = AudioSeal.load_generator("audioseal_wm_16bits").to(device).eval()
    as_det = AudioSeal.load_detector("audioseal_detector_16bits").to(device).eval()
    payload_16 = make_fixed_payload(SEED_PAYLOAD, 16)
    payload_t = torch.from_numpy(payload_16).long().unsqueeze(0).to(device)

    def as_wm(w: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(w).float().unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad(): return (t + as_gen.get_watermark(t, SR, message=payload_t)).squeeze().cpu().numpy().astype(np.float32)

    def as_det_fn(w: np.ndarray) -> Tuple[float, float]:
        t = torch.from_numpy(w).float().unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad(): prob, mp = as_det.detect_watermark(t, SR, message_threshold=0.5)
        m = mp.squeeze().detach().cpu().numpy() if torch.is_tensor(mp) else np.asarray(mp).squeeze()
        return float(prob), float(np.mean((m >= 0.5).astype(np.int64) != payload_16))

    # Load all neural codecs
    enc_m = EncodecModel.encodec_model_24khz().to(device).eval()
    def make_enc(bw: float):
        def _fn(w):
            enc_m.set_target_bandwidth(bw)
            t = torch.from_numpy(resample_np(w, SR, 24000)).float().unsqueeze(0).unsqueeze(0).to(device)
            with torch.no_grad(): dec = enc_m.decode(enc_m.encode(t)).squeeze().cpu().numpy().astype(np.float32)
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
        with torch.no_grad(): dec = snac_m.decode(snac_m.encode(t)).squeeze().cpu().numpy().astype(np.float32)
        return resample_np(dec, 24000, SR), {"actual_kbps": 0.98, "enc_sample_rate": 24000}

    mimi_m = MimiModel.from_pretrained("kyutai/mimi").to(device).eval()
    def apply_mimi(w):
        t = torch.from_numpy(resample_np(w, SR, 24000)).float().unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad():
            enc = mimi_m.encode(t, num_quantizers=8)
            dec = mimi_m.decode(enc.audio_codes).audio_values.squeeze().cpu().numpy().astype(np.float32)
        return resample_np(dec, 24000, SR), {"actual_kbps": 1.1, "enc_sample_rate": 24000}

    # Metrics
    spk_fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
    spk_m = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").to(device).eval()
    def spk_sim(ref, deg):
        inp = spk_fe([ref, deg], sampling_rate=SR, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            emb = torch.nn.functional.normalize(spk_m(**inp).embeddings, dim=-1)
        return float(torch.sum(emb[0] * emb[1]).item())

    asr_m = WhisperModel("deepdml/faster-whisper-large-v3-turbo-ct2", device="cuda", compute_type="float16")
    def transcribe(w):
        segs, _ = asr_m.transcribe(w.astype(np.float32), language="en", beam_size=3, temperature=0.0, vad_filter=False, condition_on_previous_text=False, compression_ratio_threshold=2.2)
        return normalize_text(" ".join(s.text.strip() for s in segs))

    # Prepare 500 test-clean pairs once
    items = []
    for r in test_rows:
        w, fsr = sf.read(str(r["audio_path"]), dtype="float32")
        if w.ndim > 1: w = w.mean(axis=1)
        if fsr != SR: w = resample_np(w, fsr, SR)
        items.append((r["utt_id"], r["speaker_id"], r["text_norm"], w, as_wm(w)))

    conds: List[Tuple[str, Callable]] = [
        ("wavtok_0.9k", apply_wt),
        ("snac_0.98k", apply_snac),
        ("mimi_1.1k", apply_mimi),
        ("encodec_1.5k", make_enc(1.5)),
        ("encodec_3.0k", make_enc(3.0)),
        ("encodec_6.0k", make_enc(6.0)),
        ("encodec_12.0k", make_enc(12.0)),
        ("aac_16k", lambda w: apply_aac(w, "16k")),
        ("aac_32k", lambda w: apply_aac(w, "32k")),
    ]

    fieldnames = [
        "split", "watermark", "condition", "utt_id", "speaker_id", "is_watermarked",
        "det_score", "ber", "pesq", "stoi", "spk_sim", "lag_samples",
        "actual_kbps", "enc_sample_rate", "ref_norm", "hyp_norm",
    ]
    out_csv = OUT_DIR / "scores_v2_part2.csv"
    rows_out: List[Dict[str, Any]] = []
    demo_uid = items[0][0]

    for cid, cfn in conds:
        tc = time.time()
        pos_l, neg_l = [], []
        for uid, spk, ref_n, ctrl, wm_w in items:
            for is_wm in (1, 0):
                proc, meta = cfn(wm_w if is_wm else ctrl)
                ra, da, lag = align_signals(ctrl, proc)
                det_s, ber_s = as_det_fn(da)
                p_v = s_v = spk_v = float("nan")
                hyp = ""
                if is_wm:
                    try: p_v = float(pesq_fn(SR, ra, da, "wb"))
                    except Exception: pass
                    try: s_v = float(stoi_fn(ra, da, SR, extended=False))
                    except Exception: pass
                    try: spk_v = spk_sim(ra, da)
                    except Exception: pass
                    try: hyp = transcribe(da)
                    except Exception: pass
                    if uid == demo_uid and cid in ("wavtok_0.9k", "snac_0.98k", "mimi_1.1k", "encodec_1.5k"):
                        sf.write(str(DEMOS_DIR / f"{uid}_{cid}.wav"), np.clip(da, -1.0, 1.0), SR, subtype="PCM_16")
                    pos_l.append(det_s)
                else:
                    ber_s = float("nan")
                    neg_l.append(det_s)
                rows_out.append({
                    "split": "test-clean", "watermark": "audioseal", "condition": cid,
                    "utt_id": uid, "speaker_id": spk, "is_watermarked": is_wm,
                    "det_score": round(det_s, 6), "ber": round(ber_s, 6) if not np.isnan(ber_s) else "",
                    "pesq": round(p_v, 4) if not np.isnan(p_v) else "",
                    "stoi": round(s_v, 4) if not np.isnan(s_v) else "",
                    "spk_sim": round(spk_v, 4) if not np.isnan(spk_v) else "",
                    "lag_samples": lag, "actual_kbps": meta["actual_kbps"], "enc_sample_rate": meta["enc_sample_rate"],
                    "ref_norm": ref_n, "hyp_norm": hyp,
                })
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader(); w.writerows(rows_out)
        print(f"[part2|test-clean] {cid:15s} | {time.time()-tc:5.1f}s | pos={np.mean(pos_l):.3f} neg={np.mean(neg_l):.3f}", flush=True)
        gc.collect()
    print(f"=== PART 2 COMPLETE in {time.time()-t0:.1f}s ({len(rows_out)} rows) ===", flush=True)


if __name__ == "__main__":
    main()

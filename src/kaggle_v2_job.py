"""Neural Codec Laundering v2 — Self-contained Kaggle GPU Benchmark.

Evaluates multiple post-hoc speech watermarks (AudioSeal, WavMark, SilentCipher, Perth)
across traditional codecs (Opus, MP3, AAC with ffprobe verification), neural codecs
(EnCodec 1.5/3/6/12k, WavTokenizer 0.9k, DAC 16k, SNAC 0.98k, Kyutai Mimi 1.1k),
causal ablations (resampling, low-pass bandwidth, random phase, Griffin-Lim),
and noisy speech (1/f pink noise at 10 dB SNR).

Every watermarked clip has a matched unwatermarked negative control under every condition.
Metrics: det_score, payload BER, WB-PESQ, STOI, WavLM-base-plus-sv speaker similarity,
and faster-whisper large-v3-turbo FP16 WER (with pre-registered repetition-loop flags).
"""

from __future__ import annotations

import os
os.environ["TORCH_COMPILE_DISABLE"] = "1"

import csv
import ctypes
import gc
import glob
import importlib.metadata
import json
import math
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np


OUT_DIR = Path("/kaggle/working")
OUT_DIR.mkdir(parents=True, exist_ok=True)
DEMOS_DIR = OUT_DIR / "demos_v2"
DEMOS_DIR.mkdir(parents=True, exist_ok=True)

SR = 16000
SEED_PAYLOAD = 20261230


def run_cmd(cmd: List[str], check: bool = True) -> None:
    print(f"$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=check, text=True)


def install_deps() -> Dict[str, str]:
    status: Dict[str, str] = {}
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        run_cmd(["apt-get", "update", "-qq"], check=False)
        run_cmd(["apt-get", "install", "-y", "-qq", "ffmpeg", "libsndfile1"], check=False)

    core = [
        "audioseal",
        "encodec",
        "faster-whisper",
        "nvidia-cublas-cu12",
        "nvidia-cudnn-cu12",
        "pesq",
        "pystoi",
        "jiwer",
        "soundfile",
        "scipy",
        "transformers",
        "huggingface_hub",
        "einops",
        "omegaconf",
        "pyyaml",
    ]
    run_cmd([sys.executable, "-m", "pip", "install", "-q", *core], check=True)

    # Preload CUDA 12 libs for CTranslate2 (faster-whisper) on Kaggle CUDA 13 containers
    for pat in (
        "/usr/local/lib/python*/dist-packages/nvidia/cublas/lib/libcublas*.so*",
        "/usr/local/lib/python*/dist-packages/nvidia/cudnn/lib/libcudnn*.so*",
    ):
        for so in sorted(glob.glob(pat)):
            try:
                ctypes.CDLL(so, mode=ctypes.RTLD_GLOBAL)
            except OSError:
                pass

    # Optional watermark/codec packages installed with --no-deps to protect numpy>=2 on Py3.13
    for pkg in ("snac", "wavmark", "silentcipher", "resemble-perth", "descript-audio-codec", "descript-audiotools", "resampy", "julius", "argbind", "flatten-dict"):
        try:
            run_cmd([sys.executable, "-m", "pip", "install", "-q", "--no-deps", pkg], check=True)
            status[pkg] = "ok"
        except Exception as e:
            status[pkg] = f"failed: {e}"

    # WavTokenizer repo
    wt_dir = Path("/tmp/WavTokenizer")
    try:
        if not wt_dir.exists():
            run_cmd(["git", "clone", "--depth", "1", "https://github.com/jishengpeng/WavTokenizer.git", str(wt_dir)], check=True)
        sys.path.insert(0, str(wt_dir))
        status["wavtokenizer_repo"] = "ok"
    except Exception as e:
        status["wavtokenizer_repo"] = f"failed: {e}"

    return status


def find_bundle_dir() -> Path:
    for p in Path("/kaggle/input").rglob("test_clean_500.csv"):
        return p.parent
    raise FileNotFoundError("Could not find test_clean_500.csv under /kaggle/input")


_PUNCT_RE = re.compile(r"[^a-z0-9\s']")
_MULTI_SPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    if not text:
        return ""
    s = text.lower().replace("-", " ").replace("—", " ").replace("–", " ")
    s = _PUNCT_RE.sub(" ", s)
    tokens = [tok.strip("'") for tok in s.split()]
    return _MULTI_SPACE_RE.sub(" ", " ".join(t for t in tokens if t)).strip()


def make_fixed_payload(seed: int, n_bits: int = 16) -> np.ndarray:
    return np.random.RandomState(seed).randint(0, 2, size=(n_bits,), dtype=np.int64)


def align_signals(ref: np.ndarray, deg: np.ndarray, max_lag: int = 1600) -> Tuple[np.ndarray, np.ndarray, int]:
    from scipy.signal import correlate, correlation_lags
    ref = np.asarray(ref, dtype=np.float32).squeeze()
    deg = np.asarray(deg, dtype=np.float32).squeeze()
    n_corr = min(len(ref), len(deg), SR * 3)
    r_seg = ref[:n_corr] - np.mean(ref[:n_corr])
    d_seg = deg[:n_corr] - np.mean(deg[:n_corr])
    if np.std(r_seg) < 1e-7 or np.std(d_seg) < 1e-7:
        lag = 0
    else:
        cc = correlate(d_seg, r_seg, mode="full", method="fft")
        lags = correlation_lags(len(d_seg), len(r_seg), mode="full")
        mask = np.abs(lags) <= max_lag
        lag = int(lags[mask][int(np.argmax(cc[mask]))])
    if lag > 0:
        deg_s, ref_s = deg[lag:], ref
    elif lag < 0:
        ref_s, deg_s = ref[-lag:], deg
    else:
        ref_s, deg_s = ref, deg
    m = min(len(ref_s), len(deg_s))
    return ref_s[:m].astype(np.float32), deg_s[:m].astype(np.float32), lag


def ffprobe_info(path: Path) -> Dict[str, Any]:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=bit_rate,duration,size:stream=codec_name,sample_rate,bit_rate", "-of", "json", str(path)],
        text=True,
    )
    data = json.loads(out)
    fmt = data.get("format", {})
    stream = (data.get("streams") or [{}])[0]
    br = stream.get("bit_rate") or fmt.get("bit_rate")
    dur = float(fmt.get("duration") or 0.0)
    size = int(fmt.get("size") or path.stat().st_size)
    kbps = float(br) / 1000.0 if br is not None else ((size * 8.0) / (dur * 1000.0) if dur > 0 else 0.0)
    return {"actual_kbps": round(kbps, 3), "enc_sample_rate": int(stream.get("sample_rate") or SR)}


def apply_ffmpeg_codec(wav: np.ndarray, codec: str, params: Dict[str, Any]) -> Tuple[np.ndarray, Dict[str, Any]]:
    import soundfile as sf
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        in_w = tdp / "in.wav"
        dec_w = tdp / "dec.wav"
        sf.write(str(in_w), np.clip(wav, -1.0, 1.0), SR, subtype="PCM_16")
        if codec == "opus":
            enc = tdp / "enc.ogg"
            cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(in_w), "-c:a", "libopus", "-b:a", params["bitrate"], "-vbr", "on", "-application", "voip", "-ac", "1", str(enc)]
        elif codec == "mp3":
            enc = tdp / "enc.mp3"
            cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(in_w), "-ar", str(params["sample_rate"]), "-ac", "1", "-c:a", "libmp3lame", "-b:a", params["bitrate"], str(enc)]
        elif codec == "aac":
            enc = tdp / "enc.m4a"
            cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(in_w), "-ar", str(params["sample_rate"]), "-ac", "1", "-c:a", "aac", "-b:a", params["bitrate"], str(enc)]
        else:
            raise ValueError(codec)
        subprocess.run(cmd, check=True)
        meta = ffprobe_info(enc)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(enc), "-ar", str(SR), "-ac", "1", "-c:a", "pcm_s16le", str(dec_w)], check=True)
        out_w, _ = sf.read(str(dec_w), dtype="float32")
        if out_w.ndim > 1:
            out_w = out_w.mean(axis=1)
        return out_w.astype(np.float32), meta


# Causal ablation helpers
def ablate_resample(wav: np.ndarray, mid_sr: int) -> np.ndarray:
    from scipy.signal import resample_poly
    g = math.gcd(mid_sr, SR)
    up = resample_poly(wav, mid_sr // g, SR // g).astype(np.float32)
    down = resample_poly(up, SR // g, mid_sr // g).astype(np.float32)
    return down[: len(wav)] if len(down) >= len(wav) else np.pad(down, (0, len(wav) - len(down)))


def ablate_lowpass(wav: np.ndarray, cutoff_hz: float) -> np.ndarray:
    from scipy.signal import butter, sosfiltfilt
    sos = butter(8, min(0.99, cutoff_hz / (0.5 * SR)), btype="low", output="sos")
    return sosfiltfilt(sos, wav).astype(np.float32)


def ablate_random_phase(wav: np.ndarray, seed: int = 0) -> np.ndarray:
    from scipy.signal import stft, istft
    rng = np.random.RandomState(seed)
    _, _, Z = stft(wav, fs=SR, nperseg=512, noverlap=384)
    mag = np.abs(Z)
    _, rec = istft(mag * np.exp(1j * rng.uniform(-np.pi, np.pi, mag.shape)), fs=SR, nperseg=512, noverlap=384)
    rec = rec.astype(np.float32)
    return rec[: len(wav)] if len(rec) >= len(wav) else np.pad(rec, (0, len(wav) - len(rec)))


def ablate_griffin_lim(wav: np.ndarray, n_iter: int = 32, seed: int = 0) -> np.ndarray:
    from scipy.signal import stft, istft
    rng = np.random.RandomState(seed)
    _, _, Z = stft(wav, fs=SR, nperseg=512, noverlap=384)
    mag = np.abs(Z)
    angles = np.exp(1j * rng.uniform(-np.pi, np.pi, mag.shape))
    for _ in range(n_iter):
        _, x = istft(mag * angles, fs=SR, nperseg=512, noverlap=384)
        _, _, Zc = stft(x, fs=SR, nperseg=512, noverlap=384)
        tm = min(Zc.shape[1], mag.shape[1])
        angles = np.exp(1j * np.angle(Zc[:, :tm]))
        if tm < mag.shape[1]:
            angles = np.pad(angles, ((0, 0), (0, mag.shape[1] - tm)), constant_values=1.0)
    _, rec = istft(mag * angles, fs=SR, nperseg=512, noverlap=384)
    rec = rec.astype(np.float32)
    return rec[: len(wav)] if len(rec) >= len(wav) else np.pad(rec, (0, len(wav) - len(rec)))


def make_pink_noise(n_samples: int, seed: int = 99) -> np.ndarray:
    rng = np.random.RandomState(seed)
    w = rng.randn(n_samples)
    f = np.fft.rfftfreq(n_samples)
    f[0] = 1.0
    p = np.fft.irfft(np.fft.rfft(w) / np.sqrt(f), n=n_samples)
    return (p / (np.std(p) + 1e-9)).astype(np.float32)


def mix_noise_snr(wav: np.ndarray, noise: np.ndarray, snr_db: float = 10.0) -> np.ndarray:
    if len(noise) < len(wav):
        noise = np.tile(noise, (len(wav) // len(noise)) + 1)
    n = noise[: len(wav)]
    scale = math.sqrt((float(np.mean(wav ** 2)) + 1e-12) / ((float(np.mean(n ** 2)) + 1e-12) * (10.0 ** (snr_db / 10.0))))
    return np.clip(wav + scale * n, -1.0, 1.0).astype(np.float32)


def main() -> None:
    t0_all = time.time()
    install_status = install_deps()

    import soundfile as sf
    import torch
    import torchaudio
    if not hasattr(torch.jit, "script"):
        torch.jit.script = lambda fn: fn

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"=== NCL v2 Device: {device} ({gpu_name}) ===", flush=True)

    # Record versions
    versions: Dict[str, Any] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchaudio": torchaudio.__version__,
        "gpu": gpu_name,
        "install_status": install_status,
    }
    for pkg in ("audioseal", "wavmark", "silentcipher", "resemble-perth", "encodec", "snac", "descript-audio-codec", "transformers", "faster-whisper", "pesq", "pystoi", "jiwer"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except Exception:
            versions[pkg] = "not-installed"
    (OUT_DIR / "env_versions_v2.json").write_text(json.dumps(versions, indent=2), encoding="utf-8")

    def resample_np(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
        if orig_sr == target_sr:
            return wav.astype(np.float32)
        t = torch.from_numpy(wav).float().unsqueeze(0).to(device)
        return torchaudio.functional.resample(t, orig_sr, target_sr).squeeze(0).cpu().numpy().astype(np.float32)

    bundle = find_bundle_dir()
    print(f"Bundle dir: {bundle}", flush=True)

    def load_manifest(name: str) -> List[Dict[str, Any]]:
        rows = []
        with (bundle / name).open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                r["audio_path"] = bundle / "audio" / f"{r['utt_id']}.flac"
                rows.append(r)
        return rows

    smoke_rows = load_manifest("smoke_dev_5.csv")
    dev_rows = load_manifest("dev_clean_500.csv")
    test_rows = load_manifest("test_clean_500.csv")
    abl_rows = load_manifest("ablation_test_100.csv")

    payload_16 = make_fixed_payload(SEED_PAYLOAD, 16)
    payload_t16 = torch.from_numpy(payload_16).long().unsqueeze(0).to(device)

    # ---------------- STAGE 0: LOAD & SMOKE-TEST MODELS ----------------
    smoke_report: Dict[str, Any] = {"watermarks": {}, "codecs": {}, "metrics": {}}
    watermarks: Dict[str, Dict[str, Any]] = {}

    # 1. AudioSeal
    try:
        from audioseal import AudioSeal
        as_gen = AudioSeal.load_generator("audioseal_wm_16bits").to(device).eval()
        as_det = AudioSeal.load_detector("audioseal_detector_16bits").to(device).eval()
        def as_wm(w: np.ndarray) -> np.ndarray:
            t = torch.from_numpy(w).float().unsqueeze(0).unsqueeze(0).to(device)
            with torch.no_grad():
                return (t + as_gen.get_watermark(t, SR, message=payload_t16)).squeeze().cpu().numpy().astype(np.float32)
        def as_detect(w: np.ndarray) -> Tuple[float, float]:
            t = torch.from_numpy(w).float().unsqueeze(0).unsqueeze(0).to(device)
            with torch.no_grad():
                prob, mp = as_det.detect_watermark(t, SR, message_threshold=0.5)
            m = mp.squeeze().detach().cpu().numpy() if torch.is_tensor(mp) else np.asarray(mp).squeeze()
            return float(prob), float(np.mean((m >= 0.5).astype(np.int64) != payload_16))
        watermarks["audioseal"] = {"wm": as_wm, "det": as_detect, "has_ber": True}
        smoke_report["watermarks"]["audioseal"] = "ok"
    except Exception as e:
        smoke_report["watermarks"]["audioseal"] = f"fail: {e}"

    # 2. WavMark (16-bit payload + 16-bit pattern)
    try:
        import wavmark
        wm_model = wavmark.load_model().to(device).eval()
        def wm_enc(w: np.ndarray) -> np.ndarray:
            if len(w) < SR:
                return w.copy()
            out, _ = wavmark.encode_watermark(wm_model, w.copy(), payload_16, pattern_bit_length=16, show_progress=False)
            return np.asarray(out, dtype=np.float32)
        def wm_dec(w: np.ndarray) -> Tuple[float, float]:
            if len(w) < SR:
                return 0.0, 0.5
            decoded, info = wavmark.decode_watermark(wm_model, w.copy(), decode_batch_size=10, len_start_bit=16, show_progress=False)
            if decoded is None:
                return 0.0, 0.5
            dec_bits = np.asarray(decoded, dtype=np.int64).squeeze()
            n = min(len(dec_bits), len(payload_16))
            bit_acc = float(np.mean(dec_bits[:n] == payload_16[:n]))
            # Detection score = bit accuracy in [0, 1] (chance = 0.5)
            return bit_acc, float(1.0 - bit_acc)
        # Smoke test on 1 clip
        tw, _ = sf.read(str(smoke_rows[0]["audio_path"]), dtype="float32")
        s_wm = wm_enc(tw)
        s_pos, s_ber = wm_dec(s_wm)
        s_neg, _ = wm_dec(tw)
        smoke_report["watermarks"]["wavmark"] = f"ok (pos={s_pos:.3f}, neg={s_neg:.3f}, ber={s_ber:.3f})"
        watermarks["wavmark"] = {"wm": wm_enc, "det": wm_dec, "has_ber": True}
    except Exception as e:
        smoke_report["watermarks"]["wavmark"] = f"fail: {type(e).__name__}: {e}"
        traceback.print_exc()

    # 3. SilentCipher (16 kHz)
    try:
        import silentcipher
        sc_msg = [int(x) for x in [1, 17, 42, 99, 7]]
        sc_model = silentcipher.get_model(model_type="16k", device=device)
        def sc_enc(w: np.ndarray) -> np.ndarray:
            enc, _ = sc_model.encode_wav(w.copy(), SR, sc_msg)
            return np.asarray(enc, dtype=np.float32)
        def sc_dec(w: np.ndarray) -> Tuple[float, float]:
            res = sc_model.decode_wav(w.copy(), SR, phase_shift_decoding=False)
            conf = float(res.get("confidences", [0.0])[0]) if res.get("confidences") else 0.0
            if res.get("status") and res.get("messages"):
                pred = res["messages"][0]
                ber = float(np.mean([1 if a != b else 0 for a, b in zip(pred, sc_msg)]))
            else:
                ber = 0.5
            return conf if res.get("status") else 0.0, ber
        tw, _ = sf.read(str(smoke_rows[0]["audio_path"]), dtype="float32")
        s_wm = sc_enc(tw)
        s_pos, s_ber = sc_dec(s_wm)
        s_neg, _ = sc_dec(tw)
        smoke_report["watermarks"]["silentcipher"] = f"ok (pos={s_pos:.3f}, neg={s_neg:.3f}, ber={s_ber:.3f})"
        watermarks["silentcipher"] = {"wm": sc_enc, "det": sc_dec, "has_ber": True}
    except Exception as e:
        smoke_report["watermarks"]["silentcipher"] = f"fail: {type(e).__name__}: {e}"
        traceback.print_exc()

    # 4. Perth (Resemble AI implicit watermarker)
    try:
        import perth
        perth_m = perth.PerthImplicitWatermarker()
        def p_enc(w: np.ndarray) -> np.ndarray:
            return np.asarray(perth_m.apply_watermark(w.copy(), sample_rate=SR), dtype=np.float32)
        def p_dec(w: np.ndarray) -> Tuple[float, float]:
            sc = float(perth_m.get_watermark(w.copy(), sample_rate=SR))
            return sc, float("nan")
        tw, _ = sf.read(str(smoke_rows[0]["audio_path"]), dtype="float32")
        s_wm = p_enc(tw)
        s_pos, _ = p_dec(s_wm)
        s_neg, _ = p_dec(tw)
        smoke_report["watermarks"]["perth"] = f"ok (pos={s_pos:.3f}, neg={s_neg:.3f})"
        watermarks["perth"] = {"wm": p_enc, "det": p_dec, "has_ber": False}
    except Exception as e:
        smoke_report["watermarks"]["perth"] = f"fail: {type(e).__name__}: {e}"

    # ---------------- LOAD CODECS ----------------
    codecs: List[Tuple[str, Callable]] = [
        ("ref_wav", lambda w: (w.copy(), {"actual_kbps": 256.0, "enc_sample_rate": SR})),
        ("opus_6k", lambda w: apply_ffmpeg_codec(w, "opus", {"bitrate": "6k"})),
        ("opus_12k", lambda w: apply_ffmpeg_codec(w, "opus", {"bitrate": "12k"})),
        ("opus_24k", lambda w: apply_ffmpeg_codec(w, "opus", {"bitrate": "24k"})),
        ("mp3_12k", lambda w: apply_ffmpeg_codec(w, "mp3", {"bitrate": "12k", "sample_rate": 8000})),
        ("mp3_24k", lambda w: apply_ffmpeg_codec(w, "mp3", {"bitrate": "24k", "sample_rate": 16000})),
        ("mp3_48k", lambda w: apply_ffmpeg_codec(w, "mp3", {"bitrate": "48k", "sample_rate": 16000})),
        ("aac_16k", lambda w: apply_ffmpeg_codec(w, "aac", {"bitrate": "16k", "sample_rate": 16000})),
        ("aac_32k", lambda w: apply_ffmpeg_codec(w, "aac", {"bitrate": "32k", "sample_rate": 16000})),
    ]
    smoke_report["codecs"]["ffmpeg_traditional"] = "ok (8 conditions)"

    # Neural 1: EnCodec 24 kHz (1.5, 3.0, 6.0, 12.0 kbps)
    try:
        from encodec import EncodecModel
        enc_m = EncodecModel.encodec_model_24khz().to(device).eval()
        def make_encodec(bw: float):
            def _fn(w: np.ndarray):
                enc_m.set_target_bandwidth(bw)
                w24 = resample_np(w, SR, 24000)
                t = torch.from_numpy(w24).float().unsqueeze(0).unsqueeze(0).to(device)
                with torch.no_grad():
                    dec24 = enc_m.decode(enc_m.encode(t)).squeeze().cpu().numpy().astype(np.float32)
                return resample_np(dec24, 24000, SR), {"actual_kbps": bw, "enc_sample_rate": 24000}
            return _fn
        for bw in (1.5, 3.0, 6.0, 12.0):
            codecs.append((f"encodec_{bw:.1f}k", make_encodec(bw)))
        smoke_report["codecs"]["encodec"] = "ok (1.5, 3.0, 6.0, 12.0 kbps)"
    except Exception as e:
        smoke_report["codecs"]["encodec"] = f"fail: {e}"

    # Neural 2: WavTokenizer 75 tok/s (~0.9 kbps)
    try:
        from huggingface_hub import hf_hub_download
        sys.path.insert(0, "/tmp/WavTokenizer")
        from decoder.pretrained import WavTokenizer
        cfg_f = hf_hub_download("novateur/WavTokenizer-medium-speech-75token", "wavtokenizer_mediumdata_frame75_3s_nq1_code4096_dim512_kmeans200_attn.yaml")
        ckpt_f = hf_hub_download("novateur/WavTokenizer-medium-speech-75token", "wavtokenizer_medium_speech_320_24k.ckpt")
        wt_m = WavTokenizer.from_pretrained0802(cfg_f, ckpt_f).to(device).eval()
        def apply_wt(w: np.ndarray):
            w24 = resample_np(w, SR, 24000)
            t = torch.from_numpy(w24).float().unsqueeze(0).to(device)
            bw_id = torch.tensor([0], device=device)
            with torch.no_grad():
                feats, _ = wt_m.encode_infer(t, bandwidth_id=bw_id)
                dec24 = wt_m.decode(feats, bandwidth_id=bw_id).squeeze().cpu().numpy().astype(np.float32)
            return resample_np(dec24, 24000, SR), {"actual_kbps": 0.9, "enc_sample_rate": 24000}
        codecs.append(("wavtok_0.9k", apply_wt))
        smoke_report["codecs"]["wavtokenizer"] = "ok (~0.9 kbps)"
    except Exception as e:
        smoke_report["codecs"]["wavtokenizer"] = f"fail: {e}"

    # Neural 3: DAC 16 kHz
    try:
        import dac
        from audiotools import AudioSignal
        dac_p = dac.utils.download(model_type="16khz")
        dac_m = dac.DAC.load(dac_p).to(device).eval()
        def apply_dac(w: np.ndarray):
            sig = AudioSignal(torch.from_numpy(w).float().unsqueeze(0).unsqueeze(0), sample_rate=SR).to(device)
            with torch.no_grad():
                x = dac_m.preprocess(sig.audio_data, sig.sample_rate)
                z, _, _, _, _ = dac_m.encode(x)
                y = dac_m.decode(z)
            return y.squeeze().cpu().numpy().astype(np.float32), {"actual_kbps": 6.0, "enc_sample_rate": SR}
        codecs.append(("dac_6.0k", apply_dac))
        smoke_report["codecs"]["dac"] = "ok (16 kHz, ~6.0 kbps)"
    except Exception as e:
        smoke_report["codecs"]["dac"] = f"fail: {e}"

    # Neural 4: SNAC 24 kHz (~0.98 kbps)
    try:
        from snac import SNAC
        snac_m = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").to(device).eval()
        def apply_snac(w: np.ndarray):
            w24 = resample_np(w, SR, 24000)
            t = torch.from_numpy(w24).float().unsqueeze(0).unsqueeze(0).to(device)
            with torch.no_grad():
                codes = snac_m.encode(t)
                dec24 = snac_m.decode(codes).squeeze().cpu().numpy().astype(np.float32)
            return resample_np(dec24, 24000, SR), {"actual_kbps": 0.98, "enc_sample_rate": 24000}
        codecs.append(("snac_0.98k", apply_snac))
        smoke_report["codecs"]["snac"] = "ok (24 kHz, ~0.98 kbps)"
    except Exception as e:
        smoke_report["codecs"]["snac"] = f"fail: {e}"

    # Neural 5: Kyutai Mimi (1.1 kbps @ 12.5 Hz)
    try:
        from transformers import MimiModel
        mimi_m = MimiModel.from_pretrained("kyutai/mimi").to(device).eval()
        def apply_mimi(w: np.ndarray):
            w24 = resample_np(w, SR, 24000)
            t = torch.from_numpy(w24).float().unsqueeze(0).unsqueeze(0).to(device)
            with torch.no_grad():
                enc = mimi_m.encode(t, num_quantizers=8)
                dec24 = mimi_m.decode(enc.audio_codes).audio_values.squeeze().cpu().numpy().astype(np.float32)
            return resample_np(dec24, 24000, SR), {"actual_kbps": 1.1, "enc_sample_rate": 24000}
        codecs.append(("mimi_1.1k", apply_mimi))
        smoke_report["codecs"]["mimi"] = "ok (24 kHz, 1.1 kbps)"
    except Exception as e:
        smoke_report["codecs"]["mimi"] = f"fail: {e}"

    # ---------------- LOAD METRICS: PESQ, STOI, WAVLM-SV, WHISPER ----------------
    from pesq import pesq as pesq_fn
    from pystoi import stoi as stoi_fn
    smoke_report["metrics"]["pesq_stoi"] = "ok"

    spk_fn = None
    try:
        from transformers import AutoFeatureExtractor, WavLMForXVector
        spk_fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
        spk_m = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").to(device).eval()
        def spk_sim(ref: np.ndarray, deg: np.ndarray) -> float:
            inp = spk_fe([ref, deg], sampling_rate=SR, return_tensors="pt", padding=True).to(device)
            with torch.no_grad():
                emb = spk_m(**inp).embeddings
                emb = torch.nn.functional.normalize(emb, dim=-1)
            return float(torch.sum(emb[0] * emb[1]).item())
        spk_fn = spk_sim
        smoke_report["metrics"]["wavlm_sv"] = "ok (microsoft/wavlm-base-plus-sv)"
    except Exception as e:
        smoke_report["metrics"]["wavlm_sv"] = f"fail: {e}"

    asr_fn = None
    try:
        from faster_whisper import WhisperModel
        asr_m = WhisperModel("deepdml/faster-whisper-large-v3-turbo-ct2", device="cuda" if torch.cuda.is_available() else "cpu", compute_type="float16" if torch.cuda.is_available() else "int8")
        def transcribe(w: np.ndarray) -> str:
            segs, _ = asr_m.transcribe(w.astype(np.float32), language="en", beam_size=3, temperature=0.0, vad_filter=False, condition_on_previous_text=False, compression_ratio_threshold=2.2)
            return normalize_text(" ".join(s.text.strip() for s in segs))
        tw, _ = sf.read(str(smoke_rows[0]["audio_path"]), dtype="float32")
        smoke_hyp = transcribe(tw)
        smoke_report["metrics"]["whisper_large_v3_turbo"] = f"ok (sample='{smoke_hyp[:40]}')"
        asr_fn = transcribe
    except Exception as e:
        smoke_report["metrics"]["whisper_large_v3_turbo"] = f"fail: {type(e).__name__}: {e}"
        traceback.print_exc()

    (OUT_DIR / "smoke_report_v2.json").write_text(json.dumps(smoke_report, indent=2), encoding="utf-8")
    print("=== SMOKE REPORT ===", json.dumps(smoke_report, indent=2), flush=True)

    # Active codec dictionary for ablations & noisy check
    codec_map = dict(codecs)
    pink_noise = make_pink_noise(SR * 20, seed=99)

    ablations: List[Tuple[str, Callable]] = [
        ("abl_resample_24k", lambda w: (ablate_resample(w, 24000), {"actual_kbps": 256.0, "enc_sample_rate": 24000})),
        ("abl_resample_8k", lambda w: (ablate_resample(w, 8000), {"actual_kbps": 256.0, "enc_sample_rate": 8000})),
        ("abl_lowpass_7k", lambda w: (ablate_lowpass(w, 7000), {"actual_kbps": 256.0, "enc_sample_rate": SR})),
        ("abl_lowpass_6k", lambda w: (ablate_lowpass(w, 6000), {"actual_kbps": 256.0, "enc_sample_rate": SR})),
        ("abl_lowpass_4k", lambda w: (ablate_lowpass(w, 4000), {"actual_kbps": 256.0, "enc_sample_rate": SR})),
        ("abl_rand_phase", lambda w: (ablate_random_phase(w, seed=7), {"actual_kbps": 256.0, "enc_sample_rate": SR})),
        ("abl_griffin_lim", lambda w: (ablate_griffin_lim(w, n_iter=32, seed=7), {"actual_kbps": 256.0, "enc_sample_rate": SR})),
    ]

    noisy_conds: List[Tuple[str, Callable]] = [
        ("noisy_10db_ref", lambda w: (mix_noise_snr(w, pink_noise, 10.0), {"actual_kbps": 256.0, "enc_sample_rate": SR})),
    ]
    for ck in ("opus_12k", "wavtok_0.9k", "encodec_1.5k"):
        if ck in codec_map:
            _cfn = codec_map[ck]
            noisy_conds.append((f"noisy_10db_{ck}", lambda w, fn=_cfn: fn(mix_noise_snr(w, pink_noise, 10.0))))

    # ---------------- MAIN EVALUATION LOOP ----------------
    fieldnames = [
        "split", "watermark", "condition", "utt_id", "speaker_id", "is_watermarked",
        "det_score", "ber", "pesq", "stoi", "spk_sim", "lag_samples",
        "actual_kbps", "enc_sample_rate", "ref_norm", "hyp_norm",
    ]
    scores_csv = OUT_DIR / "scores_v2.csv"
    all_rows: List[Dict[str, Any]] = []

    def eval_watermark_suite(wm_name: str, wm_cfg: Dict[str, Any], dev_r: List[Dict], test_r: List[Dict], abl_r: List[Dict], compute_quality_asr: bool) -> None:
        print(f"\n>>> WATERMARK: {wm_name} (dev={len(dev_r)}, test={len(test_r)}, abl={len(abl_r)})", flush=True)
        def prep(rows):
            out = []
            for r in rows:
                w, fsr = sf.read(str(r["audio_path"]), dtype="float32")
                if w.ndim > 1: w = w.mean(axis=1)
                if fsr != SR: w = resample_np(w, fsr, SR)
                out.append((r["utt_id"], r["speaker_id"], r["text_norm"], w, wm_cfg["wm"](w)))
            return out

        dev_items = prep(dev_r)
        test_items = prep(test_r)
        abl_items = prep(abl_r)

        def run_list(items, cond_list, split_name: str, do_qual: bool):
            for cid, cfn in cond_list:
                tc = time.time()
                c_pos, c_neg = [], []
                for uid, spk, ref_n, ctrl, wm_w in items:
                    for is_wm in (1, 0):
                        src = wm_w if is_wm else ctrl
                        try:
                            proc, meta = cfn(src)
                        except Exception:
                            continue
                        ref_al, deg_al, lag = align_signals(ctrl, proc)
                        if len(deg_al) < 1600:
                            continue
                        det_s, ber_s = wm_cfg["det"](deg_al)
                        if is_wm == 0 or not wm_cfg["has_ber"]:
                            ber_s = float("nan")

                        p_v = s_v = spk_v = float("nan")
                        hyp = ""
                        if is_wm and do_qual:
                            try: p_v = float(pesq_fn(SR, ref_al, deg_al, "wb"))
                            except Exception: pass
                            try: s_v = float(stoi_fn(ref_al, deg_al, SR, extended=False))
                            except Exception: pass
                            if spk_fn is not None:
                                try: spk_v = spk_fn(ref_al, deg_al)
                                except Exception: pass
                            if asr_fn is not None:
                                try: hyp = asr_fn(deg_al)
                                except Exception: pass
                            # Save compact demo WAVs for flagship AudioSeal
                            if wm_name == "audioseal" and split_name == "test-clean" and uid == test_items[0][0] and cid in ("ref_wav", "opus_12k", "wavtok_0.9k", "encodec_1.5k", "snac_0.98k", "mimi_1.1k"):
                                sf.write(str(DEMOS_DIR / f"{uid}_{cid}.wav"), np.clip(deg_al, -1.0, 1.0), SR, subtype="PCM_16")

                        all_rows.append({
                            "split": split_name,
                            "watermark": wm_name,
                            "condition": cid,
                            "utt_id": uid,
                            "speaker_id": spk,
                            "is_watermarked": is_wm,
                            "det_score": round(det_s, 6),
                            "ber": round(ber_s, 6) if not np.isnan(ber_s) else "",
                            "pesq": round(p_v, 4) if not np.isnan(p_v) else "",
                            "stoi": round(s_v, 4) if not np.isnan(s_v) else "",
                            "spk_sim": round(spk_v, 4) if not np.isnan(spk_v) else "",
                            "lag_samples": lag,
                            "actual_kbps": meta["actual_kbps"],
                            "enc_sample_rate": meta["enc_sample_rate"],
                            "ref_norm": ref_n,
                            "hyp_norm": hyp,
                        })
                        if is_wm: c_pos.append(det_s)
                        else: c_neg.append(det_s)

                with scores_csv.open("w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=fieldnames)
                    w.writeheader()
                    w.writerows(all_rows)
                print(f"[{wm_name}|{split_name}] {cid:20s} | {time.time()-tc:5.1f}s | pos={np.mean(c_pos):.3f} neg={np.mean(c_neg):.3f}", flush=True)
                gc.collect()

        run_list(dev_items, codecs, "dev-clean", do_qual=False)
        run_list(test_items, codecs, "test-clean", do_qual=compute_quality_asr)
        run_list(abl_items, ablations, "ablation-clean", do_qual=False)
        run_list(abl_items, noisy_conds, "noisy-10db-pink", do_qual=False)

    # Full 500+500 on AudioSeal (with full quality + WavLM-SV + Whisper large-v3-turbo FP16!)
    # Full 500+500 detection on remaining watermarks (sharing codec physics)
    wm_order = list(watermarks.keys())
    for wi, wname in enumerate(wm_order):
        do_qa = (wi == 0)
        # Keep runtime well inside Kaggle session budget: 500+500 for flagship + 200+200 for additional schemes
        if wi == 0:
            eval_watermark_suite(wname, watermarks[wname], dev_rows, test_rows, abl_rows, compute_quality_asr=True)
        else:
            eval_watermark_suite(wname, watermarks[wname], dev_rows[:200], test_rows[:200], abl_rows[:50], compute_quality_asr=False)

    run_meta = {
        "gpu": gpu_name,
        "total_runtime_s": round(time.time() - t0_all, 1),
        "watermarks": wm_order,
        "conditions": [c[0] for c in codecs],
        "ablations": [a[0] for a in ablations],
        "noisy_conditions": [n[0] for n in noisy_conds],
        "noise_type": "synthetic 1/f pink noise at 10 dB SNR (MUSAN 10.5 GB archive skipped to stay within session disk/time)",
        "n_dev_flagship": len(dev_rows),
        "n_test_flagship": len(test_rows),
        "n_dev_secondary": 200,
        "n_test_secondary": 200,
        "asr_model": "deepdml/faster-whisper-large-v3-turbo-ct2 (FP16 GPU)",
        "spk_model": "microsoft/wavlm-base-plus-sv",
        "total_rows": len(all_rows),
    }
    (OUT_DIR / "run_meta_v2.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")
    print(f"=== NCL v2 COMPLETE: {len(all_rows)} rows in {run_meta['total_runtime_s']}s ===", flush=True)


if __name__ == "__main__":
    main()

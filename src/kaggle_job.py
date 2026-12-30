"""Self-contained GPU evaluation script for Neural Codec Laundering on Kaggle.

Runs on BOTH LibriSpeech dev-clean (50 pairs) and test-clean (200 pairs) across all 14 conditions:
- Reference WAV (16 kHz)
- Traditional codecs (ffmpeg + ffprobe verification): Opus 6/12/24k, MP3 12/24/48k, AAC 16/32k
- Neural codecs: EnCodec 24kHz (1.5/3.0/6.0 kbps), WavTokenizer (75 tok/s ~0.9 kbps; DAC fallback)
- AI denoiser: ClearerVoice-Studio FRCRN_SE_16K (native 16 kHz)

Saves ONLY CSV/JSON metrics + ~10 curated A/B demo WAVs (zero bulk temporary audio).
"""

from __future__ import annotations

import csv
import gc
import json
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


OUT_DIR = Path("/kaggle/working")
OUT_DIR.mkdir(parents=True, exist_ok=True)
DEMOS_DIR = OUT_DIR / "demos"
DEMOS_DIR.mkdir(parents=True, exist_ok=True)

SEED_PAYLOAD = 20261230
SR = 16000


def run_cmd(cmd: List[str], check: bool = True) -> subprocess.CompletedProcess:
    print(f"$ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, check=check, text=True, capture_output=False)


def ensure_deps() -> Dict[str, Any]:
    """Install required packages on Kaggle GPU container and return status."""
    status: Dict[str, Any] = {}
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        run_cmd(["apt-get", "update", "-qq"], check=False)
        run_cmd(["apt-get", "install", "-y", "-qq", "ffmpeg", "libsndfile1"], check=False)

    base_pkgs = [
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
        "huggingface_hub",
    ]
    run_cmd([sys.executable, "-m", "pip", "install", "-q", *base_pkgs], check=True)

    # Preload CUDA 12 cublas/cudnn shared libs for CTranslate2 (faster-whisper)
    try:
        import ctypes, glob
        for pat in (
            "/usr/local/lib/python*/dist-packages/nvidia/cublas/lib/libcublas*.so*",
            "/usr/local/lib/python*/dist-packages/nvidia/cudnn/lib/libcudnn*.so*",
        ):
            for so in sorted(glob.glob(pat)):
                try:
                    ctypes.CDLL(so, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass
    except Exception as e:
        print(f"Warning: CUDA12 preload skipped: {e}", flush=True)

    # ClearerVoice-Studio (--no-deps avoids pinning numpy<2 which breaks scipy on Python 3.13)
    try:
        run_cmd([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "clearvoice", "pydub", "gdown", "yamlargparse", "torchinfo"], check=True)
        run_cmd([sys.executable, "-m", "pip", "install", "-q", "rotary-embedding-torch", "librosa", "pyyaml", "einops"], check=False)
        status["clearvoice_install"] = "ok (--no-deps)"
    except Exception as e:
        status["clearvoice_install"] = f"failed: {e}"

    # WavTokenizer (official GitHub repo)
    wt_dir = Path("/tmp/WavTokenizer")
    try:
        if not wt_dir.exists():
            run_cmd(["git", "clone", "--depth", "1", "https://github.com/jishengpeng/WavTokenizer.git", str(wt_dir)], check=True)
        run_cmd([sys.executable, "-m", "pip", "install", "-q", "einops", "pyyaml", "omegaconf"], check=True)
        sys.path.insert(0, str(wt_dir))
        status["wavtokenizer_install"] = "ok"
    except Exception as e:
        status["wavtokenizer_install"] = f"failed: {e}"

    return status


def find_bundle_dir() -> Path:
    """Locate the attached private Kaggle dataset directory."""
    input_root = Path("/kaggle/input")
    for p in input_root.rglob("test_clean_200.csv"):
        return p.parent
    raise FileNotFoundError(f"Could not find test_clean_200.csv under {input_root}")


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


def align_signals(ref: np.ndarray, deg: np.ndarray, max_lag_samples: int = 1600) -> Tuple[np.ndarray, np.ndarray, int]:
    from scipy.signal import correlate, correlation_lags
    ref = np.asarray(ref, dtype=np.float32).squeeze()
    deg = np.asarray(deg, dtype=np.float32).squeeze()
    n_corr = min(len(ref), len(deg), 16000 * 3)
    r_seg = ref[:n_corr] - np.mean(ref[:n_corr])
    d_seg = deg[:n_corr] - np.mean(deg[:n_corr])
    if np.std(r_seg) < 1e-7 or np.std(d_seg) < 1e-7:
        lag = 0
    else:
        cc = correlate(d_seg, r_seg, mode="full", method="fft")
        lags = correlation_lags(len(d_seg), len(r_seg), mode="full")
        mask = np.abs(lags) <= max_lag_samples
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
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=bit_rate,duration,size:stream=codec_name,sample_rate,channels,bit_rate",
            "-of", "json", str(path),
        ],
        text=True,
    )
    data = json.loads(out)
    fmt = data.get("format", {})
    stream = (data.get("streams") or [{}])[0]
    br = stream.get("bit_rate") or fmt.get("bit_rate")
    dur = float(fmt.get("duration") or 0.0)
    size = int(fmt.get("size") or path.stat().st_size)
    kbps = float(br) / 1000.0 if br is not None else ((size * 8.0) / (dur * 1000.0) if dur > 0 else 0.0)
    return {
        "actual_kbps": round(kbps, 3),
        "enc_sample_rate": int(stream.get("sample_rate") or SR),
        "codec_name": stream.get("codec_name", ""),
    }


def apply_ffmpeg_codec(wav: np.ndarray, codec: str, params: Dict[str, Any]) -> Tuple[np.ndarray, Dict[str, Any]]:
    import soundfile as sf
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        in_w = tdp / "in.wav"
        dec_w = tdp / "dec.wav"
        sf.write(str(in_w), np.clip(wav, -1.0, 1.0), SR, subtype="PCM_16")
        if codec == "opus":
            enc = tdp / "enc.ogg"
            cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(in_w), "-c:a", "libopus",
                   "-b:a", params["bitrate"], "-vbr", "on", "-application", "voip", "-ac", "1", str(enc)]
        elif codec == "mp3":
            enc = tdp / "enc.mp3"
            cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(in_w), "-ar", str(params["sample_rate"]),
                   "-ac", "1", "-c:a", "libmp3lame", "-b:a", params["bitrate"], str(enc)]
        elif codec == "aac":
            enc = tdp / "enc.m4a"
            cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(in_w), "-ar", str(params["sample_rate"]),
                   "-ac", "1", "-c:a", "aac", "-b:a", params["bitrate"], str(enc)]
        else:
            raise ValueError(f"Unknown ffmpeg codec: {codec}")
        subprocess.run(cmd, check=True)
        meta = ffprobe_info(enc)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(enc), "-ar", str(SR),
                        "-ac", "1", "-c:a", "pcm_s16le", str(dec_w)], check=True)
        out_w, _ = sf.read(str(dec_w), dtype="float32")
        if out_w.ndim > 1:
            out_w = out_w.mean(axis=1)
        return out_w.astype(np.float32), meta


def resample_np(wav: np.ndarray, orig_sr: int, target_sr: int, device) -> np.ndarray:
    import torch
    import torchaudio
    if orig_sr == target_sr:
        return wav.astype(np.float32)
    t = torch.from_numpy(wav).float().unsqueeze(0).to(device)
    out = torchaudio.functional.resample(t, orig_sr, target_sr)
    return out.squeeze(0).cpu().numpy().astype(np.float32)


def main() -> None:
    t0_all = time.time()
    install_status = ensure_deps()

    import importlib.metadata
    import soundfile as sf
    import torch
    import torchaudio
    from audioseal import AudioSeal
    from encodec import EncodecModel
    from faster_whisper import WhisperModel
    from pesq import pesq as pesq_fn
    from pystoi import stoi as stoi_fn

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"=== Device: {device} ({gpu_name}) ===", flush=True)

    # Record versions
    versions: Dict[str, Any] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchaudio": torchaudio.__version__,
        "gpu": gpu_name,
        "install_status": install_status,
    }
    for pkg in ("audioseal", "encodec", "faster-whisper", "pesq", "pystoi", "jiwer", "clearvoice", "transformers", "huggingface_hub"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except Exception:
            versions[pkg] = "not-installed"
    (OUT_DIR / "env_versions.json").write_text(json.dumps(versions, indent=2), encoding="utf-8")

    bundle = find_bundle_dir()
    print(f"Bundle dir: {bundle}", flush=True)

    def load_manifest(name: str) -> List[Dict[str, Any]]:
        rows = []
        with (bundle / name).open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                r["audio_path"] = bundle / "audio" / f"{r['utt_id']}.flac"
                rows.append(r)
        return rows

    dev_rows = load_manifest("dev_clean_50.csv")
    test_rows = load_manifest("test_clean_200.csv")
    print(f"Loaded dev={len(dev_rows)}, test={len(test_rows)}", flush=True)

    # Load AudioSeal generator & detector
    print("Loading AudioSeal 16kHz generator & detector...", flush=True)
    as_gen = AudioSeal.load_generator("audioseal_wm_16bits").to(device).eval()
    as_det = AudioSeal.load_detector("audioseal_detector_16bits").to(device).eval()

    payload_np = make_fixed_payload(SEED_PAYLOAD, 16)
    payload_t = torch.from_numpy(payload_np).long().unsqueeze(0).to(device)
    print(f"Fixed 16-bit payload: {payload_np.tolist()}", flush=True)

    def watermark_clip(wav: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(wav).float().unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad():
            wm = as_gen.get_watermark(t, SR, message=payload_t)
            out = t + wm
        return out.squeeze().cpu().numpy().astype(np.float32)

    def detect_clip(wav: np.ndarray) -> Tuple[float, float, np.ndarray]:
        t = torch.from_numpy(wav).float().unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad():
            prob, msg_probs = as_det.detect_watermark(t, SR, message_threshold=0.5)
            # Also get frame-level probabilities
            result, msg_logits = as_det(t, SR)
            # result shape: (B, 2, T), channel 1 is watermarked prob
            frame_p = result[0, 1].detach().cpu().numpy().astype(np.float32)
        prob_val = float(prob)
        # msg_probs shape: (B, 16) in {0, 1} or float
        if torch.is_tensor(msg_probs):
            mp = msg_probs.squeeze().detach().cpu().numpy()
        else:
            mp = np.asarray(msg_probs).squeeze()
        bits_pred = (mp >= 0.5).astype(np.int64)
        ber = float(np.mean(bits_pred != payload_np))
        return prob_val, ber, frame_p

    # Preload waveforms and watermark BOTH splits once
    def prepare_split(rows: List[Dict[str, Any]], label: str) -> List[Dict[str, Any]]:
        print(f"Watermarking {label} ({len(rows)} utterances)...", flush=True)
        out = []
        for r in rows:
            w, file_sr = sf.read(str(r["audio_path"]), dtype="float32")
            if w.ndim > 1:
                w = w.mean(axis=1)
            if file_sr != SR:
                w = resample_np(w, file_sr, SR, device)
            wm = watermark_clip(w)
            out.append({
                "utt_id": r["utt_id"],
                "speaker_id": r["speaker_id"],
                "ref_norm": r["text_norm"],
                "ctrl_wav": w.astype(np.float32),
                "wm_wav": wm.astype(np.float32),
            })
        return out

    dev_items = prepare_split(dev_rows, "dev-clean")
    test_items = prepare_split(test_rows, "test-clean")

    # Quick sanity check on AudioSeal clean detection
    ref_probs = [detect_clip(x["wm_wav"])[0] for x in dev_items[:10]]
    ctrl_probs = [detect_clip(x["ctrl_wav"])[0] for x in dev_items[:10]]
    print(f"AudioSeal sanity (10 dev): wm_mean={np.mean(ref_probs):.4f}, ctrl_mean={np.mean(ctrl_probs):.4f}", flush=True)

    # Load EnCodec 24kHz
    print("Loading EnCodec 24kHz...", flush=True)
    encodec_model = EncodecModel.encodec_model_24khz().to(device).eval()

    def apply_encodec(wav: np.ndarray, bw: float) -> Tuple[np.ndarray, Dict[str, Any]]:
        encodec_model.set_target_bandwidth(bw)
        w24 = resample_np(wav, SR, 24000, device)
        t = torch.from_numpy(w24).float().unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad():
            frames = encodec_model.encode(t)
            dec = encodec_model.decode(frames)
        dec24 = dec.squeeze().cpu().numpy().astype(np.float32)
        dec16 = resample_np(dec24, 24000, SR, device)
        return dec16, {"actual_kbps": bw, "enc_sample_rate": 24000, "codec_name": "encodec_24khz"}

    # Load WavTokenizer (with documented fallback if needed)
    wavtok_model = None
    wavtok_name = "wavtok_0.9k"
    wavtok_kbps = 0.9
    wavtok_status = "not_loaded"
    try:
        from huggingface_hub import hf_hub_download
        wt_dir = Path("/tmp/WavTokenizer")
        sys.path.insert(0, str(wt_dir))
        from decoder.pretrained import WavTokenizer
        print("Downloading WavTokenizer-medium-speech-75token...", flush=True)
        cfg_file = hf_hub_download(
            repo_id="novateur/WavTokenizer-medium-speech-75token",
            filename="wavtokenizer_mediumdata_frame75_3s_nq1_code4096_dim512_kmeans200_attn.yaml",
        )
        ckpt_file = hf_hub_download(
            repo_id="novateur/WavTokenizer-medium-speech-75token",
            filename="wavtokenizer_medium_speech_320_24k.ckpt",
        )
        wavtok_model = WavTokenizer.from_pretrained0802(cfg_file, ckpt_file).to(device).eval()
        wavtok_status = "ok: novateur/WavTokenizer-medium-speech-75token (75 tok/s, 12 bits/tok = 0.9 kbps)"
        print(f"Loaded {wavtok_status}", flush=True)
    except Exception as e:
        wavtok_status = f"failed: {type(e).__name__}: {e}"
        print(f"WavTokenizer failed: {wavtok_status}", flush=True)
        traceback.print_exc()

    def apply_wavtok(wav: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        w24 = resample_np(wav, SR, 24000, device)
        t = torch.from_numpy(w24).float().unsqueeze(0).to(device)
        bw_id = torch.tensor([0], device=device)
        with torch.no_grad():
            feats, discrete_code = wavtok_model.encode_infer(t, bandwidth_id=bw_id)
            dec = wavtok_model.decode(feats, bandwidth_id=bw_id)
        dec24 = dec.squeeze().cpu().numpy().astype(np.float32)
        dec16 = resample_np(dec24, 24000, SR, device)
        return dec16, {"actual_kbps": wavtok_kbps, "enc_sample_rate": 24000, "codec_name": "wavtokenizer_75tok"}

    # Fallback: Descript Audio Codec (DAC 16kHz) if WavTokenizer failed
    dac_model = None
    if wavtok_model is None:
        try:
            run_cmd([sys.executable, "-m", "pip", "install", "-q", "descript-audio-codec"], check=True)
            import dac
            model_path = dac.utils.download(model_type="16khz")
            dac_model = dac.DAC.load(model_path).to(device).eval()
            wavtok_status += " | FALLBACK_USED: descript-audio-codec-16khz"
            print("Loaded fallback: DAC 16kHz", flush=True)
        except Exception as e:
            wavtok_status += f" | DAC_FALLBACK_FAILED: {e}"
            print(f"DAC fallback failed: {e}", flush=True)

    def apply_dac(wav: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        from audiotools import AudioSignal
        sig = AudioSignal(torch.from_numpy(wav).float().unsqueeze(0).unsqueeze(0), sample_rate=SR).to(device)
        with torch.no_grad():
            x = dac_model.preprocess(sig.audio_data, sig.sample_rate)
            z, codes, latents, _, _ = dac_model.encode(x)
            y = dac_model.decode(z)
        return y.squeeze().cpu().numpy().astype(np.float32), {"actual_kbps": 6.0, "enc_sample_rate": 16000, "codec_name": "dac_16khz"}

    # Load ClearerVoice-Studio FRCRN_SE_16K
    cv_model = None
    cv_status = "not_loaded"
    try:
        from clearvoice import ClearVoice
        print("Loading ClearerVoice FRCRN_SE_16K...", flush=True)
        cv_model = ClearVoice(task="speech_enhancement", model_names=["FRCRN_SE_16K"])
        cv_status = "ok: clearvoice FRCRN_SE_16K"
        print(f"Loaded {cv_status}", flush=True)
    except Exception as e:
        cv_status = f"failed: {type(e).__name__}: {e}"
        print(f"ClearerVoice failed: {cv_status}", flush=True)
        traceback.print_exc()

    def apply_clearvoice(wav: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        with tempfile.TemporaryDirectory() as td:
            in_p = Path(td) / "in.wav"
            out_p = Path(td) / "out.wav"
            sf.write(str(in_p), np.clip(wav, -1.0, 1.0), SR, subtype="PCM_16")
            out_audio = cv_model(input_path=str(in_p), online_write=False)
            cv_model.write(out_audio, output_path=str(out_p))
            out_w, _ = sf.read(str(out_p), dtype="float32")
            if out_w.ndim > 1:
                out_w = out_w.mean(axis=1)
        return out_w.astype(np.float32), {"actual_kbps": 256.0, "enc_sample_rate": SR, "codec_name": "FRCRN_SE_16K"}

    # Load Whisper large-v3-turbo (CTranslate2 on GPU)
    print("Loading faster-whisper large-v3-turbo...", flush=True)
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(0)
        compute_type = "float16" if major >= 7 else "int8_float16"
        dev_str = "cuda"
    else:
        compute_type = "int8"
        dev_str = "cpu"
    print(f"faster-whisper device={dev_str}, compute_type={compute_type}", flush=True)
    asr_model = WhisperModel("deepdml/faster-whisper-large-v3-turbo-ct2", device=dev_str, compute_type=compute_type)

    def transcribe(wav: np.ndarray) -> str:
        segs, _ = asr_model.transcribe(
            wav.astype(np.float32),
            language="en",
            beam_size=1,
            temperature=0.0,
            vad_filter=False,
        )
        return " ".join(s.text.strip() for s in segs).strip()

    # Build condition registry
    conditions: List[Tuple[str, Any]] = [
        ("ref_wav", lambda w: (w.copy(), {"actual_kbps": 256.0, "enc_sample_rate": SR, "codec_name": "pcm_s16le"})),
        ("opus_6k", lambda w: apply_ffmpeg_codec(w, "opus", {"bitrate": "6k"})),
        ("opus_12k", lambda w: apply_ffmpeg_codec(w, "opus", {"bitrate": "12k"})),
        ("opus_24k", lambda w: apply_ffmpeg_codec(w, "opus", {"bitrate": "24k"})),
        ("mp3_12k", lambda w: apply_ffmpeg_codec(w, "mp3", {"bitrate": "12k", "sample_rate": 8000})),
        ("mp3_24k", lambda w: apply_ffmpeg_codec(w, "mp3", {"bitrate": "24k", "sample_rate": 16000})),
        ("mp3_48k", lambda w: apply_ffmpeg_codec(w, "mp3", {"bitrate": "48k", "sample_rate": 16000})),
        ("aac_16k", lambda w: apply_ffmpeg_codec(w, "aac", {"bitrate": "16k", "sample_rate": 16000})),
        ("aac_32k", lambda w: apply_ffmpeg_codec(w, "aac", {"bitrate": "32k", "sample_rate": 16000})),
        ("encodec_1.5k", lambda w: apply_encodec(w, 1.5)),
        ("encodec_3.0k", lambda w: apply_encodec(w, 3.0)),
        ("encodec_6.0k", lambda w: apply_encodec(w, 6.0)),
    ]
    if wavtok_model is not None:
        conditions.append(("wavtok_0.9k", apply_wavtok))
    elif dac_model is not None:
        conditions.append(("dac_6.0k", apply_dac))

    if cv_model is not None:
        conditions.append(("clearvoice_frcrn", apply_clearvoice))

    print(f"Total active conditions: {len(conditions)} -> {[c[0] for c in conditions]}", flush=True)

    # Curated demo utterances (first 2 test-clean clips)
    demo_utt_ids = [test_items[0]["utt_id"], test_items[1]["utt_id"]]
    demo_conds = {"ref_wav", "opus_12k", "wavtok_0.9k", "encodec_1.5k", "clearvoice_frcrn", "dac_6.0k"}
    timeline_data: Dict[str, Any] = {"utt_id": demo_utt_ids[0], "sample_rate": SR, "conditions": {}}

    def eval_split(items: List[Dict[str, Any]], split_name: str, out_csv: Path, save_demos: bool) -> None:
        fieldnames = [
            "split", "condition", "utt_id", "speaker_id", "is_watermarked",
            "det_prob", "ber", "pesq", "stoi", "lag_samples",
            "actual_kbps", "enc_sample_rate", "ref_norm", "hyp_norm",
        ]
        all_rows: List[Dict[str, Any]] = []
        for cid, fn in conditions:
            tc = time.time()
            c_wm_probs, c_ctrl_probs, c_pesq, c_stoi = [], [], [], []
            for item in items:
                utt_id = item["utt_id"]
                spk = item["speaker_id"]
                ref_norm = item["ref_norm"]
                clean_ref = item["ctrl_wav"]

                for is_wm in (1, 0):
                    src_wav = item["wm_wav"] if is_wm else item["ctrl_wav"]
                    proc_wav, meta = fn(src_wav)
                    ref_al, deg_al, lag = align_signals(clean_ref, proc_wav, max_lag_samples=1600)

                    det_prob, ber, frame_p = detect_clip(deg_al)
                    if is_wm == 0:
                        ber = float("nan")

                    # Quality metrics vs clean original (aligned, evaluated on watermarked clips)
                    if is_wm and len(ref_al) > 1600:
                        try:
                            p_val = float(pesq_fn(SR, ref_al, deg_al, "wb"))
                        except Exception:
                            p_val = float("nan")
                        try:
                            s_val = float(stoi_fn(ref_al, deg_al, SR, extended=False))
                        except Exception:
                            s_val = float("nan")
                    else:
                        p_val, s_val = float("nan"), float("nan")

                    hyp = transcribe(deg_al)
                    hyp_norm = normalize_text(hyp)

                    all_rows.append({
                        "split": split_name,
                        "condition": cid,
                        "utt_id": utt_id,
                        "speaker_id": spk,
                        "is_watermarked": is_wm,
                        "det_prob": round(det_prob, 6),
                        "ber": round(ber, 6) if not np.isnan(ber) else "",
                        "pesq": round(p_val, 4) if not np.isnan(p_val) else "",
                        "stoi": round(s_val, 4) if not np.isnan(s_val) else "",
                        "lag_samples": lag,
                        "actual_kbps": meta["actual_kbps"],
                        "enc_sample_rate": meta["enc_sample_rate"],
                        "ref_norm": ref_norm,
                        "hyp_norm": hyp_norm,
                    })

                    if is_wm:
                        c_wm_probs.append(det_prob)
                        if not np.isnan(p_val):
                            c_pesq.append(p_val)
                        if not np.isnan(s_val):
                            c_stoi.append(s_val)
                        if save_demos and utt_id in demo_utt_ids and cid in demo_conds:
                            sf.write(str(DEMOS_DIR / f"{utt_id}_{cid}.wav"), np.clip(deg_al, -1.0, 1.0), SR, subtype="PCM_16")
                        if save_demos and utt_id == demo_utt_ids[0] and cid in demo_conds:
                            # Downsample frame probabilities to ~500 points for compact JSON
                            step = max(1, len(frame_p) // 500)
                            timeline_data["conditions"][cid] = {
                                "mean_prob": round(float(np.mean(frame_p)), 4),
                                "frame_probs": [round(float(v), 4) for v in frame_p[::step]],
                            }
                    else:
                        c_ctrl_probs.append(det_prob)

            # Incremental CSV flush after every condition
            with out_csv.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                w.writeheader()
                w.writerows(all_rows)

            dt = time.time() - tc
            print(
                f"[{split_name}] {cid:16s} | {dt:5.1f}s | wm_p={np.mean(c_wm_probs):.3f} "
                f"ctrl_p={np.mean(c_ctrl_probs):.3f} | pesq={np.mean(c_pesq):.2f} stoi={np.mean(c_stoi):.3f}",
                flush=True,
            )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    eval_split(dev_items, "dev-clean", OUT_DIR / "scores_dev.csv", save_demos=False)
    eval_split(test_items, "test-clean", OUT_DIR / "scores_test.csv", save_demos=True)

    (OUT_DIR / "timeline_demo.json").write_text(json.dumps(timeline_data), encoding="utf-8")
    run_meta = {
        "gpu": gpu_name,
        "total_runtime_s": round(time.time() - t0_all, 1),
        "n_dev": len(dev_items),
        "n_test": len(test_items),
        "conditions": [c[0] for c in conditions],
        "payload_bits": payload_np.tolist(),
        "wavtokenizer_status": wavtok_status,
        "clearvoice_status": cv_status,
        "demo_utt_ids": demo_utt_ids,
    }
    (OUT_DIR / "run_meta.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")
    print(f"=== COMPLETE in {run_meta['total_runtime_s']}s ===", flush=True)


if __name__ == "__main__":
    main()

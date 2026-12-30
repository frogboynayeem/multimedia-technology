"""Shared utilities: seeding, text normalization, cross-correlation delay alignment, and ffprobe."""

from __future__ import annotations

import json
import random
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
from scipy.signal import correlate, correlation_lags


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def make_fixed_payload(seed: int, n_bits: int = 16) -> np.ndarray:
    """Return a deterministic binary payload array of shape (n_bits,) in {0, 1}."""
    rng = np.random.RandomState(seed)
    return rng.randint(0, 2, size=(n_bits,), dtype=np.int64)


_PUNCT_RE = re.compile(r"[^a-z0-9\s']")
_MULTI_SPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Documented single text normalization applied identically to reference and hypothesis WER.

    Steps:
    1. Lowercase
    2. Replace hyphens/dashes with spaces
    3. Remove punctuation except apostrophes (for English contractions)
    4. Strip leading/trailing apostrophes around standalone tokens
    5. Collapse repeated whitespace
    """
    if not text:
        return ""
    s = text.lower()
    s = s.replace("-", " ").replace("—", " ").replace("–", " ")
    s = _PUNCT_RE.sub(" ", s)
    tokens = [tok.strip("'") for tok in s.split()]
    tokens = [t for t in tokens if t]
    return _MULTI_SPACE_RE.sub(" ", " ".join(tokens)).strip()


def align_signals(
    ref: np.ndarray,
    deg: np.ndarray,
    max_lag_samples: int = 1600,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Align degraded signal to reference by cross-correlation to remove codec priming delay.

    Returns (ref_aligned, deg_aligned, lag_samples) where lag_samples > 0 means `deg`
    starts `lag_samples` samples later than `ref` (so `deg[lag:]` aligns to `ref`).
    Both returned arrays have equal length and float32 dtype.
    """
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
        cc_m = cc[mask]
        lags_m = lags[mask]
        lag = int(lags_m[int(np.argmax(cc_m))])

    if lag > 0:
        deg_shift = deg[lag:]
        ref_shift = ref
    elif lag < 0:
        ref_shift = ref[-lag:]
        deg_shift = deg
    else:
        ref_shift = ref
        deg_shift = deg

    m = min(len(ref_shift), len(deg_shift))
    return ref_shift[:m].astype(np.float32), deg_shift[:m].astype(np.float32), lag


def ffprobe_info(path: str | Path) -> Dict[str, Any]:
    """Inspect encoded audio file with ffprobe and return actual bitrate, sample rate, duration, codec."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=bit_rate,duration,size,format_name:stream=codec_name,sample_rate,channels,bit_rate",
        "-of",
        "json",
        str(path),
    ]
    out = subprocess.check_output(cmd, text=True)
    data = json.loads(out)
    fmt = data.get("format", {})
    stream = (data.get("streams") or [{}])[0]
    bit_rate_bps = stream.get("bit_rate") or fmt.get("bit_rate")
    duration_s = float(fmt.get("duration") or 0.0)
    size_bytes = int(fmt.get("size") or Path(path).stat().st_size)
    if bit_rate_bps is not None:
        kbps = float(bit_rate_bps) / 1000.0
    elif duration_s > 0:
        kbps = (size_bytes * 8.0) / (duration_s * 1000.0)
    else:
        kbps = 0.0
    return {
        "codec_name": stream.get("codec_name", ""),
        "sample_rate": int(stream.get("sample_rate") or 0),
        "channels": int(stream.get("channels") or 0),
        "duration_s": round(duration_s, 4),
        "size_bytes": size_bytes,
        "actual_kbps": round(kbps, 3),
        "format_name": fmt.get("format_name", ""),
    }

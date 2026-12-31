"""Deterministic causal ablation transforms for Neural Codec Laundering v2.

Isolates individual signal transformations without neural codecs:
1. Resampling only: 16k -> 24k -> 16k, 16k -> 8k -> 16k
2. Bandwidth truncation only: zero-phase Butterworth low-pass at 4, 6, 7 kHz
3. Phase loss only: preserve STFT magnitude + random phase, or Griffin-Lim (32 iters)
4. Additive noise: deterministic noise mixing at target SNR (dB)
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt, stft, istft


def ablate_resample(wav: np.ndarray, sr: int, mid_sr: int) -> np.ndarray:
    """Round-trip sample-rate conversion sr -> mid_sr -> sr using polyphase FIR."""
    wav = np.asarray(wav, dtype=np.float32).squeeze()
    if mid_sr == sr:
        return wav.copy()
    from math import gcd
    g1 = gcd(mid_sr, sr)
    up = resample_poly(wav, mid_sr // g1, sr // g1).astype(np.float32)
    down = resample_poly(up, sr // g1, mid_sr // g1).astype(np.float32)
    return down[: len(wav)] if len(down) >= len(wav) else np.pad(down, (0, len(wav) - len(down)))


def ablate_lowpass(wav: np.ndarray, sr: int, cutoff_hz: float, order: int = 8) -> np.ndarray:
    """Zero-phase Butterworth low-pass filter to isolate bandwidth truncation."""
    wav = np.asarray(wav, dtype=np.float32).squeeze()
    nyq = 0.5 * sr
    wn = min(0.99, max(0.01, cutoff_hz / nyq))
    sos = butter(order, wn, btype="low", output="sos")
    return sosfiltfilt(sos, wav).astype(np.float32)


def ablate_random_phase(wav: np.ndarray, sr: int, seed: int = 0, n_fft: int = 512, hop: int = 128) -> np.ndarray:
    """Preserve STFT magnitude exactly while replacing phase with uniform random angles."""
    wav = np.asarray(wav, dtype=np.float32).squeeze()
    rng = np.random.RandomState(seed)
    _, _, Z = stft(wav, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
    mag = np.abs(Z)
    rand_phi = rng.uniform(-np.pi, np.pi, size=mag.shape)
    Z_new = mag * np.exp(1j * rand_phi)
    _, rec = istft(Z_new, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
    rec = rec.astype(np.float32)
    return rec[: len(wav)] if len(rec) >= len(wav) else np.pad(rec, (0, len(wav) - len(rec)))


def ablate_griffin_lim(wav: np.ndarray, sr: int, n_iter: int = 32, n_fft: int = 512, hop: int = 128, seed: int = 0) -> np.ndarray:
    """Reconstruct waveform from STFT magnitude alone via Griffin-Lim phase estimation."""
    wav = np.asarray(wav, dtype=np.float32).squeeze()
    rng = np.random.RandomState(seed)
    _, _, Z = stft(wav, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
    mag = np.abs(Z)
    angles = np.exp(1j * rng.uniform(-np.pi, np.pi, size=mag.shape))
    for _ in range(n_iter):
        _, x = istft(mag * angles, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
        _, _, Z_cur = stft(x, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
        # Match shapes defensively
        t_min = min(Z_cur.shape[1], mag.shape[1])
        angles = np.exp(1j * np.angle(Z_cur[:, :t_min]))
        if t_min < mag.shape[1]:
            angles = np.pad(angles, ((0, 0), (0, mag.shape[1] - t_min)), constant_values=1.0)
    _, rec = istft(mag * angles, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
    rec = rec.astype(np.float32)
    return rec[: len(wav)] if len(rec) >= len(wav) else np.pad(rec, (0, len(wav) - len(rec)))


def mix_noise_snr(wav: np.ndarray, noise: np.ndarray, snr_db: float = 10.0) -> np.ndarray:
    """Mix noise into speech at exact target SNR (dB), clipping defensively to [-1, 1]."""
    wav = np.asarray(wav, dtype=np.float32).squeeze()
    noise = np.asarray(noise, dtype=np.float32).squeeze()
    if len(noise) < len(wav):
        reps = (len(wav) // len(noise)) + 1
        noise = np.tile(noise, reps)
    n_seg = noise[: len(wav)]
    p_sig = float(np.mean(wav ** 2)) + 1e-12
    p_noi = float(np.mean(n_seg ** 2)) + 1e-12
    scale = np.sqrt(p_sig / (p_noi * (10.0 ** (snr_db / 10.0))))
    return np.clip(wav + scale * n_seg, -1.0, 1.0).astype(np.float32)


def make_pink_noise(n_samples: int, seed: int = 0) -> np.ndarray:
    """Deterministic 1/f pink noise (used only if MUSAN real noise archive unavailable)."""
    rng = np.random.RandomState(seed)
    white = rng.randn(n_samples)
    fft = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n_samples)
    freqs[0] = 1.0
    pink = np.fft.irfft(fft / np.sqrt(freqs), n=n_samples)
    pink = pink / (np.std(pink) + 1e-9)
    return pink.astype(np.float32)


def flag_asr_loop(ref_norm: str, hyp_norm: str) -> Tuple[bool, str]:
    """Fixed pre-registered ASR repetition-loop detector.

    Flags a clip if:
    - len(hyp_words) > 2.0 * len(ref_words) + 5, OR
    - any 4-gram repeats >= 3 times in hyp_words.
    """
    r_words = str(ref_norm or "").split()
    h_words = str(hyp_norm or "").split()
    if len(h_words) > 2.0 * len(r_words) + 5:
        return True, "length_ratio"
    if len(h_words) >= 4:
        counts = {}
        for i in range(len(h_words) - 3):
            ng = tuple(h_words[i : i + 4])
            counts[ng] = counts.get(ng, 0) + 1
            if counts[ng] >= 3:
                return True, "ngram_repeat"
    return False, ""


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Return Benjamini-Hochberg FDR-adjusted q-values matching input order."""
    p = np.asarray(p_values, dtype=np.float64)
    n = len(p)
    if n == 0:
        return p.copy()
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1)
    # Enforce monotonicity from largest to smallest rank
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    out[order] = q
    return out

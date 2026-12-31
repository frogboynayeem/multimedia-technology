"""Checkpointed local causal ablation suite (n=50 speaker-disjoint test-clean pairs) for AudioSeal."""

from __future__ import annotations

import os
os.environ["TORCH_COMPILE_DISABLE"] = "1"

import csv
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from audioseal import AudioSeal
from pesq import pesq as pesq_fn
from pystoi import stoi as stoi_fn

from src.ablations import (
    ablate_griffin_lim,
    ablate_lowpass,
    ablate_random_phase,
    ablate_resample,
    make_pink_noise,
    mix_noise_snr,
)
from src.utils import align_signals, make_fixed_payload

SR = 16000


def main() -> None:
    torch.set_num_threads(4)
    out_csv = Path("results/v2/local_ablations.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["condition", "utt_id", "speaker_id", "is_watermarked", "det_score", "ber", "pesq", "stoi"]

    existing, done = [], set()
    if out_csv.exists():
        with out_csv.open(encoding="utf-8") as f:
            existing = list(csv.DictReader(f))
            done = {r["condition"] for r in existing}

    as_gen = AudioSeal.load_generator("audioseal_wm_16bits").eval()
    as_det = AudioSeal.load_detector("audioseal_detector_16bits").eval()
    payload_np = make_fixed_payload(20261230, 16)
    payload_t = torch.from_numpy(payload_np).long().unsqueeze(0)

    def wm_fn(w: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(w).float().unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            return (t + as_gen.get_watermark(t, SR, message=payload_t)).squeeze().numpy().astype(np.float32)

    def det_fn(w: np.ndarray):
        t = torch.from_numpy(w).float().unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            p, mp = as_det.detect_watermark(t, SR, message_threshold=0.5)
        m = mp.squeeze().numpy() if torch.is_tensor(mp) else np.asarray(mp).squeeze()
        return float(p), float(np.mean((m >= 0.5).astype(np.int64) != payload_np))

    with Path("results/manifests_v2/ablation_test_100.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))[:50]

    items = []
    for r in rows:
        w, _ = sf.read(r["path"], dtype="float32")
        if w.ndim > 1:
            w = w.mean(axis=1)
        items.append((r["utt_id"], r["speaker_id"], w, wm_fn(w)))

    pink = make_pink_noise(SR * 20, seed=99)
    abls = [
        ("abl_ref", lambda w: w.copy()),
        ("abl_resample_24k", lambda w: ablate_resample(w, SR, 24000)),
        ("abl_resample_8k", lambda w: ablate_resample(w, SR, 8000)),
        ("abl_lowpass_7k", lambda w: ablate_lowpass(w, SR, 7000)),
        ("abl_lowpass_6k", lambda w: ablate_lowpass(w, SR, 6000)),
        ("abl_lowpass_4k", lambda w: ablate_lowpass(w, SR, 4000)),
        ("abl_rand_phase", lambda w: ablate_random_phase(w, SR, seed=7)),
        ("abl_griffin_lim", lambda w: ablate_griffin_lim(w, SR, n_iter=32, seed=7)),
        ("noisy_pink_10db", lambda w: mix_noise_snr(w, pink, 10.0)),
        ("noisy_pink_0db", lambda w: mix_noise_snr(w, pink, 0.0)),
    ]

    for cid, fn in abls:
        if cid in done:
            print(f"  {cid:18s} | CACHED (skip)", flush=True)
            continue
        tc = time.time()
        new_rows = []
        wp, cp, bers, ps, ss = [], [], [], [], []
        for uid, spk, ctrl, wm in items:
            for is_wm in (1, 0):
                deg = fn(wm if is_wm else ctrl)
                ra, da, _ = align_signals(ctrl, deg)
                p_v, b_v = det_fn(da)
                pv = sv = float("nan")
                if is_wm:
                    try:
                        pv = float(pesq_fn(SR, ra, da, "wb"))
                    except Exception:
                        pass
                    try:
                        sv = float(stoi_fn(ra, da, SR, extended=False))
                    except Exception:
                        pass
                    wp.append(p_v)
                    bers.append(b_v)
                    if not np.isnan(pv):
                        ps.append(pv)
                    if not np.isnan(sv):
                        ss.append(sv)
                else:
                    b_v = float("nan")
                    cp.append(p_v)
                new_rows.append({
                    "condition": cid,
                    "utt_id": uid,
                    "speaker_id": spk,
                    "is_watermarked": is_wm,
                    "det_score": round(p_v, 6),
                    "ber": round(b_v, 6) if not np.isnan(b_v) else "",
                    "pesq": round(pv, 4) if not np.isnan(pv) else "",
                    "stoi": round(sv, 4) if not np.isnan(sv) else "",
                })
        existing.extend(new_rows)
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(existing)
        print(f"  {cid:18s} | {time.time()-tc:4.1f}s | pos={np.mean(wp):.3f} neg={np.mean(cp):.3f} ber={np.mean(bers):.3f} | pesq={np.mean(ps):.2f} stoi={np.mean(ss):.3f}", flush=True)


if __name__ == "__main__":
    main()

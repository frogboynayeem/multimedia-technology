"""Run ClearerVoice-Studio FRCRN_SE_16K on a speaker-balanced subset of test-clean (default n=6 pairs) and append to scores_test.csv."""

from __future__ import annotations

import os
os.environ["TORCH_COMPILE_DISABLE"] = "1"

import argparse
import csv
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from audioseal import AudioSeal
from clearvoice import ClearVoice
from pesq import pesq as pesq_fn
from pystoi import stoi as stoi_fn

from src.utils import align_signals, make_fixed_payload

SR = 16000
SEED_PAYLOAD = 20261230


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="results/manifests/test_clean_50.csv")
    parser.add_argument("--scores-csv", default="results/scores_test.csv")
    parser.add_argument("--demos-dir", default="demos")
    parser.add_argument("--n-pairs", type=int, default=6)
    args = parser.parse_args()

    scores_path = Path(args.scores_csv)
    with scores_path.open(encoding="utf-8") as f:
        existing = list(csv.DictReader(f))
        fieldnames = list(existing[0].keys())
    if any(r["condition"] == "clearvoice_frcrn" for r in existing):
        print("clearvoice_frcrn already cached in scores_test.csv")
        return

    with Path(args.manifest).open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))[: args.n_pairs]

    as_gen = AudioSeal.load_generator("audioseal_wm_16bits").eval()
    as_det = AudioSeal.load_detector("audioseal_detector_16bits").eval()
    cv_model = ClearVoice(task="speech_enhancement", model_names=["FRCRN_SE_16K"])

    payload_np = make_fixed_payload(SEED_PAYLOAD, 16)
    payload_t = torch.from_numpy(payload_np).long().unsqueeze(0)

    def watermark(w: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(w).float().unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            return (t + as_gen.get_watermark(t, SR, message=payload_t)).squeeze().numpy().astype(np.float32)

    def detect(w: np.ndarray):
        t = torch.from_numpy(w).float().unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            prob, msg_probs = as_det.detect_watermark(t, SR, message_threshold=0.5)
        mp = msg_probs.squeeze().numpy() if torch.is_tensor(msg_probs) else np.asarray(msg_probs).squeeze()
        ber = float(np.mean((mp >= 0.5).astype(np.int64) != payload_np))
        return float(prob), ber

    def enhance(w: np.ndarray) -> np.ndarray:
        with tempfile.TemporaryDirectory() as td:
            in_p = Path(td) / "in.wav"
            out_p = Path(td) / "out.wav"
            sf.write(str(in_p), np.clip(w, -1.0, 1.0), SR, subtype="PCM_16")
            out_audio = cv_model(input_path=str(in_p), online_write=False)
            cv_model.write(out_audio, output_path=str(out_p))
            out_w, _ = sf.read(str(out_p), dtype="float32")
            if out_w.ndim > 1:
                out_w = out_w.mean(axis=1)
        return out_w.astype(np.float32)

    demos_dir = Path(args.demos_dir)
    demos_dir.mkdir(parents=True, exist_ok=True)
    new_rows = []
    wp, cp, bers, ps, ss = [], [], [], [], []
    t0 = time.time()
    for i, r in enumerate(rows):
        w, _ = sf.read(r["path"], dtype="float32")
        if w.ndim > 1:
            w = w.mean(axis=1)
        wm = watermark(w)
        for is_wm in (1, 0):
            src = wm if is_wm else w
            deg = enhance(src)
            ref_al, deg_al, lag = align_signals(w, deg, max_lag_samples=1600)
            prob, ber = detect(deg_al)
            if is_wm:
                try:
                    p_val = float(pesq_fn(SR, ref_al, deg_al, "wb"))
                except Exception:
                    p_val = float("nan")
                try:
                    s_val = float(stoi_fn(ref_al, deg_al, SR, extended=False))
                except Exception:
                    s_val = float("nan")
                wp.append(prob); bers.append(ber)
                if not np.isnan(p_val): ps.append(p_val)
                if not np.isnan(s_val): ss.append(s_val)
                if i < 2:
                    sf.write(str(demos_dir / f"{r['utt_id']}_clearvoice_frcrn.wav"), np.clip(deg_al, -1.0, 1.0), SR, subtype="PCM_16")
            else:
                ber, p_val, s_val = float("nan"), float("nan"), float("nan")
                cp.append(prob)

            new_rows.append({
                "split": "test-clean",
                "condition": "clearvoice_frcrn",
                "utt_id": r["utt_id"],
                "speaker_id": r["speaker_id"],
                "is_watermarked": is_wm,
                "det_prob": round(prob, 6),
                "ber": round(ber, 6) if not np.isnan(ber) else "",
                "pesq": round(p_val, 4) if not np.isnan(p_val) else "",
                "stoi": round(s_val, 4) if not np.isnan(s_val) else "",
                "lag_samples": lag,
                "actual_kbps": 256.0,
                "enc_sample_rate": SR,
                "ref_norm": r["text_norm"],
                "hyp_norm": "",
            })
        print(f"  [{i+1}/{len(rows)}] {r['utt_id']} done ({time.time()-t0:.1f}s)", flush=True)

    existing.extend(new_rows)
    with scores_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(existing)
    print(f"clearvoice_frcrn (n={len(rows)} pairs): wm_p={np.mean(wp):.3f} ctrl_p={np.mean(cp):.3f} ber={np.mean(bers):.3f} pesq={np.mean(ps):.2f} stoi={np.mean(ss):.3f}")


if __name__ == "__main__":
    main()

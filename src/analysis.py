"""Dev-clean 1% FPR threshold calibration, test-clean metrics, and speaker-level bootstrap CIs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import yaml
from jiwer import wer as compute_corpus_wer
from sklearn.metrics import roc_auc_score


def calibrate_threshold(dev_df: pd.DataFrame, target_fpr: float = 0.01) -> Dict:
    """Freeze AudioSeal detection threshold strictly on dev-clean unwatermarked controls."""
    neg_all = dev_df[dev_df["is_watermarked"] == 0]["det_prob"].dropna().to_numpy(dtype=np.float64)
    neg_ref = dev_df[(dev_df["is_watermarked"] == 0) & (dev_df["condition"] == "ref_wav")]["det_prob"].dropna().to_numpy(dtype=np.float64)
    if len(neg_all) == 0:
        raise ValueError("No unwatermarked dev-clean samples found for calibration.")

    # Empirical upper quantile with finite-sample (1 - alpha) adjustment
    q = min(1.0, max(0.0, 1.0 - target_fpr))
    thr_pooled = float(np.quantile(neg_all, q, method="higher"))
    thr_ref = float(np.quantile(neg_ref, q, method="higher")) if len(neg_ref) > 0 else thr_pooled
    return {
        "target_fpr": target_fpr,
        "frozen_threshold": thr_pooled,
        "calibration_method": f"dev-clean pooled unwatermarked {int((1-target_fpr)*100)}th percentile (method='higher')",
        "n_dev_neg_pooled": int(len(neg_all)),
        "n_dev_neg_ref": int(len(neg_ref)),
        "dev_neg_pooled_max": float(np.max(neg_all)),
        "dev_neg_pooled_mean": float(np.mean(neg_all)),
        "dev_ref_only_threshold": thr_ref,
        "empirical_dev_fpr_pooled": float(np.mean(neg_all >= thr_pooled)),
    }


def speaker_bootstrap_ci(
    df: pd.DataFrame,
    value_col: str,
    n_boot: int,
    seed: int,
) -> Tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) via speaker-level cluster bootstrap."""
    sub = df[["speaker_id", value_col]].dropna()
    if len(sub) == 0:
        return float("nan"), float("nan"), float("nan")
    mean_val = float(sub[value_col].mean())
    groups = [g[value_col].to_numpy(dtype=np.float64) for _, g in sub.groupby("speaker_id")]
    n_spk = len(groups)
    if n_spk < 2:
        return mean_val, mean_val, mean_val
    rng = np.random.RandomState(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.randint(0, n_spk, size=n_spk)
        sample = np.concatenate([groups[j] for j in idx])
        boot_means[i] = np.mean(sample)
    return (
        mean_val,
        float(np.percentile(boot_means, 2.5)),
        float(np.percentile(boot_means, 97.5)),
    )


def speaker_bootstrap_wer(
    df: pd.DataFrame,
    n_boot: int,
    seed: int,
) -> Tuple[float, float, float]:
    """Corpus WER with 95% speaker-level cluster bootstrap CI."""
    sub = df[["speaker_id", "ref_norm", "hyp_norm"]].dropna()
    sub = sub[sub["ref_norm"].astype(str).str.len() > 0]
    if len(sub) == 0:
        return float("nan"), float("nan"), float("nan")
    refs = sub["ref_norm"].astype(str).tolist()
    hyps = sub["hyp_norm"].astype(str).tolist()
    point = float(compute_corpus_wer(refs, hyps))

    groups = [(g["ref_norm"].astype(str).tolist(), g["hyp_norm"].astype(str).tolist()) for _, g in sub.groupby("speaker_id")]
    n_spk = len(groups)
    if n_spk < 2:
        return point, point, point
    rng = np.random.RandomState(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.randint(0, n_spk, size=n_spk)
        br, bh = [], []
        for j in idx:
            br.extend(groups[j][0])
            bh.extend(groups[j][1])
        boots[i] = float(compute_corpus_wer(br, bh))
    return point, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def paired_diff_bootstrap(
    df_wm: pd.DataFrame,
    cond_a: str,
    cond_b: str,
    metric: str,
    n_boot: int,
    seed: int,
) -> Dict:
    """Compute paired (cond_a - cond_b) mean and 95% speaker-level bootstrap CI on matched utterances."""
    a = df_wm[df_wm["condition"] == cond_a][["utt_id", "speaker_id", metric]].rename(columns={metric: "a"})
    b = df_wm[df_wm["condition"] == cond_b][["utt_id", "speaker_id", metric]].rename(columns={metric: "b"})
    m = a.merge(b, on=["utt_id", "speaker_id"]).dropna()
    if len(m) == 0:
        return {"cond_a": cond_a, "cond_b": cond_b, "metric": metric, "diff": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}
    m["d"] = m["a"] - m["b"]
    mean_d, lo, hi = speaker_bootstrap_ci(m, "d", n_boot=n_boot, seed=seed)
    return {
        "cond_a": cond_a,
        "cond_b": cond_b,
        "metric": metric,
        "diff": round(mean_d, 5),
        "ci_low": round(lo, 5),
        "ci_high": round(hi, 5),
        "n": int(len(m)),
    }


def analyze(
    dev_csv: Path,
    test_csv: Path,
    cfg: Dict,
    out_dir: Path,
    mode: str = "full",
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_df = pd.read_csv(dev_csv)
    test_df = pd.read_csv(test_csv) if mode == "full" else dev_df.copy()

    n_boot = int(cfg["seeds"]["bootstrap_iters"])
    seed = int(cfg["seeds"]["bootstrap"])
    target_fpr = float(cfg["watermark"]["calibration_fpr"])

    calib = calibrate_threshold(dev_df, target_fpr=target_fpr)
    thr = calib["frozen_threshold"]
    (out_dir / "threshold_calibration.json").write_text(json.dumps(calib, indent=2), encoding="utf-8")

    # Add binary detection column using frozen dev-clean threshold
    test_df = test_df.copy()
    test_df["detected"] = (test_df["det_prob"] >= thr).astype(float)

    cond_meta = {c["id"]: c for c in cfg["conditions"]}
    cond_order = [c["id"] for c in cfg["conditions"] if c["id"] in set(test_df["condition"].unique())]

    summary_rows: List[Dict] = []
    cond_dict: Dict[str, Dict] = {}

    for ci, cid in enumerate(cond_order):
        sub = test_df[test_df["condition"] == cid]
        wm = sub[sub["is_watermarked"] == 1]
        ctrl = sub[sub["is_watermarked"] == 0]
        meta = cond_meta.get(cid, {"label": cid, "family": "unknown", "nominal_kbps": float("nan")})

        # AUROC
        y_true = np.concatenate([np.ones(len(wm)), np.zeros(len(ctrl))])
        y_score = np.concatenate([wm["det_prob"].to_numpy(), ctrl["det_prob"].to_numpy()])
        valid = ~np.isnan(y_score)
        auroc = float(roc_auc_score(y_true[valid], y_score[valid])) if len(np.unique(y_true[valid])) == 2 else float("nan")

        tpr, tpr_lo, tpr_hi = speaker_bootstrap_ci(wm, "detected", n_boot, seed + ci * 11)
        fpr, fpr_lo, fpr_hi = speaker_bootstrap_ci(ctrl, "detected", n_boot, seed + ci * 11 + 1)
        ber, ber_lo, ber_hi = speaker_bootstrap_ci(wm, "ber", n_boot, seed + ci * 11 + 2)
        pesq_m, pesq_lo, pesq_hi = speaker_bootstrap_ci(wm, "pesq", n_boot, seed + ci * 11 + 3)
        stoi_m, stoi_lo, stoi_hi = speaker_bootstrap_ci(wm, "stoi", n_boot, seed + ci * 11 + 4)
        wer_w, wer_w_lo, wer_w_hi = speaker_bootstrap_wer(wm, n_boot, seed + ci * 11 + 5)
        wer_c, wer_c_lo, wer_c_hi = speaker_bootstrap_wer(ctrl, n_boot, seed + ci * 11 + 6)

        actual_kbps = float(wm["actual_kbps"].dropna().mean()) if "actual_kbps" in wm and len(wm["actual_kbps"].dropna()) > 0 else float(meta["nominal_kbps"])
        enc_sr = float(wm["enc_sample_rate"].dropna().mode().iloc[0]) if "enc_sample_rate" in wm and len(wm["enc_sample_rate"].dropna()) > 0 else 16000.0
        mean_lag = float(wm["lag_samples"].dropna().mean()) if "lag_samples" in wm and len(wm["lag_samples"].dropna()) > 0 else 0.0

        row = {
            "condition": cid,
            "label": meta["label"],
            "family": meta["family"],
            "nominal_kbps": float(meta["nominal_kbps"]),
            "actual_kbps": round(actual_kbps, 2),
            "enc_sample_rate": int(enc_sr),
            "mean_lag_samples": round(mean_lag, 1),
            "n_wm": int(len(wm)),
            "n_ctrl": int(len(ctrl)),
            "auroc": round(auroc, 4),
            "tpr_at_1fpr": round(tpr, 4),
            "tpr_ci_low": round(tpr_lo, 4),
            "tpr_ci_high": round(tpr_hi, 4),
            "ctrl_fpr_at_dev_thr": round(fpr, 4),
            "wm_mean_prob": round(float(wm["det_prob"].mean()), 4),
            "ctrl_mean_prob": round(float(ctrl["det_prob"].mean()), 4),
            "ber_mean": round(ber, 4),
            "ber_ci_low": round(ber_lo, 4),
            "ber_ci_high": round(ber_hi, 4),
            "pesq_mean": round(pesq_m, 3),
            "pesq_ci_low": round(pesq_lo, 3),
            "pesq_ci_high": round(pesq_hi, 3),
            "stoi_mean": round(stoi_m, 4),
            "stoi_ci_low": round(stoi_lo, 4),
            "stoi_ci_high": round(stoi_hi, 4),
            "wer_wm": round(wer_w, 4),
            "wer_wm_ci_low": round(wer_w_lo, 4),
            "wer_wm_ci_high": round(wer_w_hi, 4),
            "wer_ctrl": round(wer_c, 4),
        }
        summary_rows.append(row)
        cond_dict[cid] = row

    summary_df = pd.DataFrame(summary_rows)
    suffix = "" if mode == "full" else "_pilot"
    summary_df.to_csv(out_dir / f"summary_table{suffix}.csv", index=False)

    # Paired differences: Neural codecs & ClearerVoice vs Opus 12 kbps (and vs Opus 6 kbps)
    wm_all = test_df[test_df["is_watermarked"] == 1].copy()
    paired_rows: List[Dict] = []
    targets = [c for c in cond_order if cond_meta.get(c, {}).get("family") in ("neural", "enhancer")]
    baselines = [b for b in ("opus_12k", "opus_6k") if b in cond_order]
    for tgt in targets:
        for base in baselines:
            for metric in ("detected", "ber", "pesq", "stoi"):
                paired_rows.append(paired_diff_bootstrap(wm_all, tgt, base, metric, n_boot=n_boot, seed=seed + 999))
    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(out_dir / f"paired_diffs{suffix}.csv", index=False)

    payload = {
        "mode": mode,
        "calibration": calib,
        "n_speakers_eval": int(test_df["speaker_id"].nunique()),
        "n_utts_eval": int(test_df["utt_id"].nunique()),
        "conditions": cond_dict,
    }
    (out_dir / f"summary{suffix}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"[{mode}] Frozen dev-clean 1% FPR threshold: {thr:.6f}")
    print(summary_df[["label", "family", "actual_kbps", "auroc", "tpr_at_1fpr", "ctrl_fpr_at_dev_thr", "ber_mean", "pesq_mean", "stoi_mean", "wer_wm"]].to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--mode", choices=["pilot", "full"], default="full")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    rdir = Path(args.results_dir)
    analyze(rdir / "scores_dev.csv", rdir / "scores_test.csv", cfg, rdir, mode=args.mode)


if __name__ == "__main__":
    main()

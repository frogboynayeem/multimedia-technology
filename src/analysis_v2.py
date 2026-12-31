"""Statistical analysis engine for Neural Codec Laundering v2.

Computes per (watermark, split, condition):
- Calibration strictly on dev-clean ONLY under 3 threshold policies (target FPR = 1%):
  1. pooled: 99th percentile across ALL dev-clean unwatermarked controls
  2. clean_only: 99th percentile across uncompressed ref_wav dev-clean controls
  3. per_condition: 99th percentile across same-condition dev-clean controls (oracle channel-aware)
- Reports measured test FPR right beside every test TPR for ALL 3 threshold policies
- AUROC, mean pos/neg scores, payload BER, WB-PESQ, STOI, WavLM-SV speaker similarity
- Both raw WER and loop-excluded WER (using fixed pre-registered flag_asr_loop rule) + loop counts
- 95% speaker-level cluster bootstrap CIs (2,000 resamples)
- Paired speaker-level differences (neural codecs vs opus_12k) with Benjamini-Hochberg FDR q-values
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from jiwer import wer as compute_corpus_wer
from sklearn.metrics import roc_auc_score

from src.ablations import benjamini_hochberg, flag_asr_loop


def speaker_bootstrap_ci(sub: pd.DataFrame, col: str, n_boot: int, seed: int) -> Tuple[float, float, float]:
    d = sub[["speaker_id", col]].dropna()
    if len(d) == 0:
        return float("nan"), float("nan"), float("nan")
    mean_v = float(d[col].mean())
    groups = [g[col].to_numpy(dtype=np.float64) for _, g in d.groupby("speaker_id")]
    n_spk = len(groups)
    if n_spk < 2:
        return mean_v, mean_v, mean_v
    rng = np.random.RandomState(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.randint(0, n_spk, size=n_spk)
        boots[i] = np.mean(np.concatenate([groups[j] for j in idx]))
    return mean_v, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def paired_speaker_pvalue(df_wm: pd.DataFrame, cond_a: str, cond_b: str, metric: str, n_boot: int, seed: int) -> Dict:
    a = df_wm[df_wm["condition"] == cond_a][["utt_id", "speaker_id", metric]].rename(columns={metric: "a"})
    b = df_wm[df_wm["condition"] == cond_b][["utt_id", "speaker_id", metric]].rename(columns={metric: "b"})
    m = a.merge(b, on=["utt_id", "speaker_id"]).dropna()
    if len(m) == 0:
        return {"cond_a": cond_a, "cond_b": cond_b, "metric": metric, "diff": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "p_value": 1.0, "n": 0}
    m["d"] = m["a"] - m["b"]
    groups = [g["d"].to_numpy(dtype=np.float64) for _, g in m.groupby("speaker_id")]
    n_spk = len(groups)
    mean_d = float(m["d"].mean())
    if n_spk < 2:
        return {"cond_a": cond_a, "cond_b": cond_b, "metric": metric, "diff": round(mean_d, 5), "ci_low": round(mean_d, 5), "ci_high": round(mean_d, 5), "p_value": 1.0, "n": int(len(m))}
    rng = np.random.RandomState(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.randint(0, n_spk, size=n_spk)
        boots[i] = np.mean(np.concatenate([groups[j] for j in idx]))
    # Two-sided bootstrap p-value with +1 continuity correction
    p_pos = (np.sum(boots >= 0.0) + 1.0) / (n_boot + 1.0)
    p_neg = (np.sum(boots <= 0.0) + 1.0) / (n_boot + 1.0)
    p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    return {
        "cond_a": cond_a,
        "cond_b": cond_b,
        "metric": metric,
        "diff": round(mean_d, 5),
        "ci_low": round(float(np.percentile(boots, 2.5)), 5),
        "ci_high": round(float(np.percentile(boots, 97.5)), 5),
        "p_value": round(p_two, 6),
        "n": int(len(m)),
    }


def calibrate_detector(dev_df: pd.DataFrame, target_fpr: float = 0.01) -> Dict:
    q = 1.0 - target_fpr
    neg = dev_df[dev_df["is_watermarked"] == 0]
    pooled_scores = neg["det_score"].dropna().to_numpy(dtype=np.float64)
    clean_scores = neg[neg["condition"] == "ref_wav"]["det_score"].dropna().to_numpy(dtype=np.float64)
    thr_pooled = float(np.quantile(pooled_scores, q, method="higher")) if len(pooled_scores) else 0.5
    thr_clean = float(np.quantile(clean_scores, q, method="higher")) if len(clean_scores) else thr_pooled
    per_cond = {}
    for cid, g in neg.groupby("condition"):
        arr = g["det_score"].dropna().to_numpy(dtype=np.float64)
        if len(arr):
            per_cond[str(cid)] = round(float(np.quantile(arr, q, method="higher")), 6)
    return {
        "target_fpr": target_fpr,
        "thr_pooled": round(thr_pooled, 6),
        "thr_clean_only": round(thr_clean, 6),
        "thr_per_condition": per_cond,
        "n_dev_neg_pooled": int(len(pooled_scores)),
        "n_dev_neg_clean": int(len(clean_scores)),
    }


def compute_wer_pair(wm: pd.DataFrame) -> Tuple[float, float, int, int]:
    sub = wm[(wm["ref_norm"].astype(str).str.len() > 0) & (wm["hyp_norm"].notna()) & (wm["hyp_norm"].astype(str).str.len() > 0)]
    if len(sub) == 0:
        return float("nan"), float("nan"), 0, 0
    refs = sub["ref_norm"].astype(str).tolist()
    hyps = sub["hyp_norm"].astype(str).tolist()
    raw_wer = float(compute_corpus_wer(refs, hyps))
    keep_r, keep_h = [], []
    n_flagged = 0
    for r, h in zip(refs, hyps):
        flagged, _ = flag_asr_loop(r, h)
        if flagged:
            n_flagged += 1
        else:
            keep_r.append(r)
            keep_h.append(h)
    clean_wer = float(compute_corpus_wer(keep_r, keep_h)) if keep_r else float("nan")
    return raw_wer, clean_wer, n_flagged, len(sub)


def analyze_v2(scores_csv: Path, out_dir: Path, n_boot: int = 2000, seed: int = 1337) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(scores_csv)
    if "det_prob" in df.columns and "det_score" not in df.columns:
        df = df.rename(columns={"det_prob": "det_score"})
    if "watermark" not in df.columns:
        df["watermark"] = "audioseal"
    if "spk_sim" not in df.columns:
        df["spk_sim"] = np.nan

    calibs: Dict[str, Dict] = {}
    summary_rows: List[Dict] = []
    paired_rows: List[Dict] = []

    for wm_name in sorted(df["watermark"].unique()):
        wdf = df[df["watermark"] == wm_name]
        dev_w = wdf[wdf["split"] == "dev-clean"]
        if len(dev_w) == 0:
            continue
        cal = calibrate_detector(dev_w, target_fpr=0.01)
        calibs[wm_name] = cal
        thr_p = cal["thr_pooled"]
        thr_c = cal["thr_clean_only"]

        for split_name in [s for s in ("test-clean", "ablation-clean", "noisy-10db-pink") if s in set(wdf["split"].unique())]:
            sdf = wdf[wdf["split"] == split_name].copy()
            for ci, cid in enumerate(sorted(sdf["condition"].unique())):
                sub = sdf[sdf["condition"] == cid].copy()
                wm = sub[sub["is_watermarked"] == 1].copy()
                ctrl = sub[sub["is_watermarked"] == 0].copy()
                if len(wm) == 0 or len(ctrl) == 0:
                    continue

                thr_k = cal["thr_per_condition"].get(cid, thr_p)
                for policy, thr_val in (("pooled", thr_p), ("clean", thr_c), ("percond", thr_k)):
                    if thr_val > 0.0:
                        wm[f"det_{policy}"] = (wm["det_score"] >= thr_val).astype(float)
                        ctrl[f"det_{policy}"] = (ctrl["det_score"] >= thr_val).astype(float)
                    else:
                        wm[f"det_{policy}"] = (wm["det_score"] > 0.0).astype(float)
                        ctrl[f"det_{policy}"] = (ctrl["det_score"] > 0.0).astype(float)

                y_true = np.concatenate([np.ones(len(wm)), np.zeros(len(ctrl))])
                y_sc = np.concatenate([wm["det_score"].to_numpy(), ctrl["det_score"].to_numpy()])
                valid = ~np.isnan(y_sc)
                auroc = float(roc_auc_score(y_true[valid], y_sc[valid])) if len(np.unique(y_true[valid])) == 2 else float("nan")

                tpr_p, tpr_lo, tpr_hi = speaker_bootstrap_ci(wm, "det_pooled", n_boot, seed + ci * 7)
                fpr_p = float(ctrl["det_pooled"].mean())
                tpr_c = float(wm["det_clean"].mean())
                fpr_c = float(ctrl["det_clean"].mean())
                tpr_k = float(wm["det_percond"].mean())
                fpr_k = float(ctrl["det_percond"].mean())

                ber_m, ber_lo, ber_hi = speaker_bootstrap_ci(wm, "ber", n_boot, seed + ci * 7 + 1)
                pesq_m, pesq_lo, pesq_hi = speaker_bootstrap_ci(wm, "pesq", n_boot, seed + ci * 7 + 2)
                stoi_m, stoi_lo, stoi_hi = speaker_bootstrap_ci(wm, "stoi", n_boot, seed + ci * 7 + 3)
                spk_m, spk_lo, spk_hi = speaker_bootstrap_ci(wm, "spk_sim", n_boot, seed + ci * 7 + 4)
                wer_raw, wer_noloop, n_loops, n_asr = compute_wer_pair(wm)

                summary_rows.append({
                    "watermark": wm_name,
                    "split": split_name,
                    "condition": cid,
                    "actual_kbps": round(float(wm["actual_kbps"].dropna().mean()), 2) if "actual_kbps" in wm and len(wm["actual_kbps"].dropna()) else np.nan,
                    "n_wm": int(len(wm)),
                    "n_ctrl": int(len(ctrl)),
                    "n_speakers": int(wm["speaker_id"].nunique()),
                    "auroc": round(auroc, 4),
                    "wm_mean_score": round(float(wm["det_score"].mean()), 4),
                    "ctrl_mean_score": round(float(ctrl["det_score"].mean()), 4),
                    "tpr_pooled": round(tpr_p, 4),
                    "tpr_pooled_ci_low": round(tpr_lo, 4),
                    "tpr_pooled_ci_high": round(tpr_hi, 4),
                    "fpr_pooled": round(fpr_p, 4),
                    "tpr_clean": round(tpr_c, 4),
                    "fpr_clean": round(fpr_c, 4),
                    "tpr_percond": round(tpr_k, 4),
                    "fpr_percond": round(fpr_k, 4),
                    "ber_mean": round(ber_m, 4) if not np.isnan(ber_m) else "",
                    "pesq_mean": round(pesq_m, 3) if not np.isnan(pesq_m) else "",
                    "stoi_mean": round(stoi_m, 4) if not np.isnan(stoi_m) else "",
                    "spk_sim_mean": round(spk_m, 4) if not np.isnan(spk_m) else "",
                    "wer_raw": round(wer_raw, 4) if not np.isnan(wer_raw) else "",
                    "wer_noloop": round(wer_noloop, 4) if not np.isnan(wer_noloop) else "",
                    "n_asr_loops": int(n_loops),
                    "n_asr_total": int(n_asr),
                })

            # Paired tests vs opus_12k on test-clean
            if split_name == "test-clean" and "opus_12k" in set(sdf["condition"].unique()):
                wm_all = sdf[sdf["is_watermarked"] == 1].copy()
                wm_all["det_pooled"] = (wm_all["det_score"] >= thr_p).astype(float)
                for cid in sorted(wm_all["condition"].unique()):
                    if cid in ("opus_12k", "ref_wav"):
                        continue
                    row = paired_speaker_pvalue(wm_all, cid, "opus_12k", "det_pooled", n_boot=n_boot, seed=seed + 500)
                    row["watermark"] = wm_name
                    paired_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "summary_v2.csv", index=False)

    paired_df = pd.DataFrame(paired_rows)
    if len(paired_df) > 0:
        paired_df["q_fdr"] = np.round(benjamini_hochberg(paired_df["p_value"].to_numpy()), 6)
        paired_df["sig_fdr_05"] = paired_df["q_fdr"] < 0.05
    paired_df.to_csv(out_dir / "paired_diffs_v2.csv", index=False)

    (out_dir / "calibration_v2.json").write_text(json.dumps(calibs, indent=2), encoding="utf-8")
    print(f"Saved summary_v2.csv ({len(summary_df)} rows), paired_diffs_v2.csv ({len(paired_df)} rows), calibration_v2.json")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scores-csv", required=True)
    p.add_argument("--out-dir", default="results/v2")
    p.add_argument("--n-boot", type=int, default=2000)
    args = p.parse_args()
    analyze_v2(Path(args.scores_csv), Path(args.out_dir), n_boot=args.n_boot)


if __name__ == "__main__":
    main()

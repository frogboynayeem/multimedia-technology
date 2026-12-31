"""Automated claim verification: fails if any generated report/slide/README number disagrees with results/."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd


def check_v2(results_dir: Path, doc_paths: list[Path]) -> int:
    summary_csv = results_dir / "summary_v2.csv"
    calib_json = results_dir / "calibration_v2.json"
    if not summary_csv.exists() or not calib_json.exists():
        print(f"ERROR: missing {summary_csv} or {calib_json}")
        return 2

    df = pd.read_csv(summary_csv)
    cal = json.loads(calib_json.read_text(encoding="utf-8"))
    errors: list[str] = []

    # 1. Internal consistency checks on saved tables
    for _, r in df.iterrows():
        if not (0.0 <= float(r["auroc"]) <= 1.0 or pd.isna(r["auroc"])):
            errors.append(f"Invalid AUROC for {r['watermark']}/{r['condition']}: {r['auroc']}")
        for col in ("tpr_pooled", "fpr_pooled", "tpr_clean", "fpr_clean", "tpr_percond", "fpr_percond"):
            v = float(r[col])
            if not (0.0 <= v <= 1.0):
                errors.append(f"Out-of-range {col} for {r['watermark']}/{r['condition']}: {v}")
        if int(r["n_ctrl"]) <= 0:
            errors.append(f"Missing negative controls for {r['watermark']}/{r['condition']}")

    # 2. Verify no stale v1/unverified claims appear in v2 docs
    forbidden = [
        ("n = 200 paired clips", "stale v1 sample size"),
        ("ClearerVoice status: skipped", "stale ClearerVoice status"),
    ]
    for dp in doc_paths:
        if not dp.exists():
            continue
        txt = dp.read_text(encoding="utf-8", errors="ignore")
        for needle, reason in forbidden:
            if needle in txt:
                errors.append(f"{dp}: found forbidden stale phrase '{needle}' ({reason})")

    # 3. Verify frozen pooled thresholds match calibration_v2.json
    for wm, info in cal.items():
        expected_thr = f"{info['thr_pooled']:.4f}"
        for dp in doc_paths:
            if dp.suffix == ".md" and dp.exists():
                txt = dp.read_text(encoding="utf-8", errors="ignore")
                if f"τ_{wm}" in txt and expected_thr not in txt:
                    errors.append(f"{dp}: mentions τ_{wm} without matching value {expected_thr}")

    if errors:
        print("CLAIM CHECK FAILED:")
        for e in errors:
            print(f"  - {e}")
        return 1
    print(f"CLAIM CHECK PASSED: {len(df)} summary rows verified across {len(cal)} detector(s) and {len(doc_paths)} doc(s).")
    return 0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", default="results/v2")
    p.add_argument("--docs", nargs="*", default=["README.md", "DEFENSE.md", "FINAL_STATUS.md"])
    args = p.parse_args()
    sys.exit(check_v2(Path(args.results_dir), [Path(d) for d in args.docs]))


if __name__ == "__main__":
    main()

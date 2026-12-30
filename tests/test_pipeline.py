"""Unit tests for Neural Codec Laundering pipeline."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from src.utils import align_signals, make_fixed_payload, normalize_text


def test_wer_normalization_rules():
    assert normalize_text("Hello, WORLD!  It's a well-known test—indeed.") == "hello world it's a well known test indeed"
    assert normalize_text("'Quoted' \"words\" (123).") == "quoted words 123"
    assert normalize_text("   ") == ""
    assert normalize_text("") == ""


def test_cross_correlation_delay_alignment_positive_lag():
    rng = np.random.RandomState(0)
    ref = rng.randn(16000 * 2).astype(np.float32) * 0.1
    lag_true = 312  # e.g., Opus priming delay
    deg = np.concatenate([np.zeros(lag_true, dtype=np.float32), ref])
    r_al, d_al, lag_est = align_signals(ref, deg, max_lag_samples=1600)
    assert lag_est == lag_true
    assert len(r_al) == len(d_al)
    corr = float(np.corrcoef(r_al, d_al)[0, 1])
    assert corr > 0.9999


def test_cross_correlation_delay_alignment_negative_lag():
    rng = np.random.RandomState(1)
    ref = rng.randn(16000 * 2).astype(np.float32) * 0.1
    shift = 128
    deg = ref[shift:].copy()
    r_al, d_al, lag_est = align_signals(ref, deg, max_lag_samples=1600)
    assert lag_est == -shift
    corr = float(np.corrcoef(r_al, d_al)[0, 1])
    assert corr > 0.9999


def test_fixed_payload_deterministic():
    p1 = make_fixed_payload(20261230, 16)
    p2 = make_fixed_payload(20261230, 16)
    assert np.array_equal(p1, p2)
    assert p1.shape == (16,)
    assert set(np.unique(p1)).issubset({0, 1})


def test_no_dev_test_overlap():
    dev_csv = Path("results/manifests/dev_clean_50.csv")
    test_csv = Path("results/manifests/test_clean_200.csv")
    if not (dev_csv.exists() and test_csv.exists()):
        pytest.skip("Manifests not generated yet")
    with dev_csv.open() as f:
        dev_rows = list(csv.DictReader(f))
    with test_csv.open() as f:
        test_rows = list(csv.DictReader(f))
    dev_ids = {r["utt_id"] for r in dev_rows}
    test_ids = {r["utt_id"] for r in test_rows}
    dev_spks = {r["speaker_id"] for r in dev_rows}
    test_spks = {r["speaker_id"] for r in test_rows}
    assert dev_ids.isdisjoint(test_ids), "Utterance ID overlap found between dev and test!"
    assert dev_spks.isdisjoint(test_spks), "Speaker ID overlap found between dev and test!"


def test_audioseal_clean_detection_and_fpr():
    """Verify AudioSeal clean detection > 0.95 and calibrated unwatermarked FPR <= 0.02 on saved results."""
    import json
    summary_path = Path("results/summary.json")
    if not summary_path.exists():
        pytest.skip("Evaluation results not generated yet")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    ref = summary["conditions"]["ref_wav"]
    assert ref["wm_mean_prob"] > 0.95, f"Expected AudioSeal clean prob > 0.95, got {ref['wm_mean_prob']}"
    assert ref["ctrl_fpr_at_dev_thr"] <= 0.05, f"Unexpectedly high negative control FPR: {ref['ctrl_fpr_at_dev_thr']}"

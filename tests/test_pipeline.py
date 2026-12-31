"""Unit tests for Neural Codec Laundering (v1 & v2) pipeline."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from src.ablations import (
    ablate_griffin_lim,
    ablate_lowpass,
    ablate_random_phase,
    ablate_resample,
    benjamini_hochberg,
    flag_asr_loop,
    mix_noise_snr,
    make_pink_noise,
)
from src.utils import align_signals, make_fixed_payload, normalize_text


def test_wer_normalization_rules():
    assert normalize_text("Hello, WORLD!  It's a well-known test—indeed.") == "hello world it's a well known test indeed"
    assert normalize_text("'Quoted' \"words\" (123).") == "quoted words 123"
    assert normalize_text("   ") == ""
    assert normalize_text("") == ""


def test_cross_correlation_delay_alignment_positive_lag():
    rng = np.random.RandomState(0)
    ref = rng.randn(16000 * 2).astype(np.float32) * 0.1
    lag_true = 312
    deg = np.concatenate([np.zeros(lag_true, dtype=np.float32), ref])
    r_al, d_al, lag_est = align_signals(ref, deg, max_lag_samples=1600)
    assert lag_est == lag_true
    assert len(r_al) == len(d_al)
    assert float(np.corrcoef(r_al, d_al)[0, 1]) > 0.9999


def test_cross_correlation_delay_alignment_negative_lag():
    rng = np.random.RandomState(1)
    ref = rng.randn(16000 * 2).astype(np.float32) * 0.1
    shift = 128
    deg = ref[shift:].copy()
    r_al, d_al, lag_est = align_signals(ref, deg, max_lag_samples=1600)
    assert lag_est == -shift
    assert float(np.corrcoef(r_al, d_al)[0, 1]) > 0.9999


def test_fixed_payload_deterministic():
    p1 = make_fixed_payload(20261230, 16)
    p2 = make_fixed_payload(20261230, 16)
    assert np.array_equal(p1, p2)
    assert p1.shape == (16,)
    assert set(np.unique(p1)).issubset({0, 1})


def test_no_dev_test_overlap_v1_and_v2():
    for dpath, tpath in (
        (Path("results/manifests/dev_clean_50.csv"), Path("results/manifests/test_clean_200.csv")),
        (Path("results/manifests_v2/dev_clean_500.csv"), Path("results/manifests_v2/test_clean_500.csv")),
    ):
        if not (dpath.exists() and tpath.exists()):
            continue
        with dpath.open() as f:
            dev_rows = list(csv.DictReader(f))
        with tpath.open() as f:
            test_rows = list(csv.DictReader(f))
        assert {r["utt_id"] for r in dev_rows}.isdisjoint({r["utt_id"] for r in test_rows})
        assert {r["speaker_id"] for r in dev_rows}.isdisjoint({r["speaker_id"] for r in test_rows})


def test_asr_loop_detector():
    flagged, reason = flag_asr_loop("hello world test", "hello world test")
    assert not flagged and reason == ""
    flagged, reason = flag_asr_loop("a b c", " ".join(["x"] * 20))
    assert flagged and reason == "length_ratio"
    flagged, reason = flag_asr_loop(" ".join(["w"] * 20), " ".join(["one two three four"] * 3))
    assert flagged and reason == "ngram_repeat"


def test_benjamini_hochberg_fdr():
    p = np.array([0.001, 0.01, 0.03, 0.20, 0.80])
    q = benjamini_hochberg(p)
    assert q.shape == p.shape
    assert np.all((q >= 0.0) & (q <= 1.0))
    assert np.all(q >= p - 1e-12)
    assert q[0] <= q[1] <= q[2] <= q[3] <= q[4]
    assert abs(q[0] - 0.005) < 1e-9


def test_causal_ablation_transforms_preserve_length():
    rng = np.random.RandomState(42)
    wav = (rng.randn(16000) * 0.1).astype(np.float32)
    noise = make_pink_noise(16000, seed=7)
    for fn in (
        lambda w: ablate_resample(w, 16000, 24000),
        lambda w: ablate_resample(w, 16000, 8000),
        lambda w: ablate_lowpass(w, 16000, 6000),
        lambda w: ablate_random_phase(w, 16000, seed=1),
        lambda w: ablate_griffin_lim(w, 16000, n_iter=4, seed=1),
        lambda w: mix_noise_snr(w, noise, 10.0),
    ):
        out = fn(wav)
        assert out.shape == wav.shape
        assert np.isfinite(out).all()


def test_audioseal_clean_detection_and_fpr():
    summary_path = Path("results/summary.json")
    if not summary_path.exists():
        pytest.skip("v1 results missing")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    ref = summary["conditions"]["ref_wav"]
    assert ref["wm_mean_prob"] > 0.95
    assert ref["ctrl_fpr_at_dev_thr"] <= 0.05

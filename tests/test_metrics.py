"""test_metrics.py — unit tests for the public metrics API.

Covers the metrics referenced by every report row: AUROC, pAUC@FPR,
Wilson CI, threshold calibration, classification metrics, threshold
sweep, reliability bins. Synthetic inputs (no real corpus) so every
test runs in microseconds.
"""

from __future__ import annotations

import numpy as np
import pytest

from models.metrics import (
    bootstrap_ci,
    calibrate_threshold,
    classification_metrics,
    combined_max,
    combined_or,
    combined_weighted_avg,
    confusion_matrix,
    metrics_at_threshold,
    pauc_at_fpr,
    pauc_at_fpr_with_ci,
    reliability_bins,
    roc_auc_score,
    threshold_sweep,
    wilson_ci,
)


# Deterministic fixtures ─────────────────────────────────────────────────────


@pytest.fixture
def perfect_classifier():
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_scores = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
    return y_true, y_scores


@pytest.fixture
def random_classifier():
    rng = np.random.default_rng(42)
    y_true = rng.integers(0, 2, size=2000)
    y_scores = rng.random(size=2000)
    return y_true, y_scores


@pytest.fixture
def calibrated_classifier():
    """Mid-strength signal: ~0.85 AUROC."""
    rng = np.random.default_rng(0)
    n = 500
    y_true = np.array([0] * n + [1] * n)
    pos_scores = rng.normal(0.7, 0.2, n)
    neg_scores = rng.normal(0.3, 0.2, n)
    y_scores = np.clip(np.concatenate([neg_scores, pos_scores]), 0, 1)
    return y_true, y_scores


# AUROC ───────────────────────────────────────────────────────────────────────


def test_roc_auc_perfect(perfect_classifier):
    y_true, y_scores = perfect_classifier
    assert roc_auc_score(y_true, y_scores) == pytest.approx(1.0)


def test_roc_auc_random_near_half(random_classifier):
    y_true, y_scores = random_classifier
    auc = roc_auc_score(y_true, y_scores)
    assert 0.45 < auc < 0.55


def test_roc_auc_inverted_signal():
    y_true = np.array([0, 0, 1, 1])
    y_scores = np.array([0.9, 0.8, 0.2, 0.1])
    assert roc_auc_score(y_true, y_scores) == pytest.approx(0.0)


# pAUC@FPR ────────────────────────────────────────────────────────────────────


def test_pauc_at_fpr_normalized():
    """McClish-normalized pAUC: 1.0 perfect, 0.5 random, regardless of max_fpr."""
    # Perfect separation across the whole [0, max_fpr] region.
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_scores = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
    assert pauc_at_fpr(y_true, y_scores, max_fpr=0.2) == pytest.approx(1.0)

    # Calibrated mid-strength classifier scores between 0.5 and 1.0.
    rng = np.random.default_rng(0)
    n = 500
    yt = np.array([0] * n + [1] * n)
    pos = rng.normal(0.7, 0.2, n)
    neg = rng.normal(0.3, 0.2, n)
    ys = np.clip(np.concatenate([neg, pos]), 0, 1)
    p = pauc_at_fpr(yt, ys, max_fpr=0.2)
    assert 0.5 < p <= 1.0


def test_pauc_with_ci_returns_three_values(calibrated_classifier):
    y_true, y_scores = calibrated_classifier
    point, lo, hi = pauc_at_fpr_with_ci(
        y_true, y_scores, max_fpr=0.2, n_iter=50,
    )
    # Either the CI is valid and brackets the point, or the helper
    # returned NaN (too few resamples) — both acceptable behaviour.
    if not np.isnan(lo):
        assert lo <= point <= hi


# Wilson CI ───────────────────────────────────────────────────────────────────


def test_wilson_ci_extreme_proportions():
    lo0, hi0 = wilson_ci(0, 100)
    assert lo0 == pytest.approx(0.0, abs=1e-10)
    assert hi0 > 0
    lo1, hi1 = wilson_ci(100, 100)
    assert lo1 < 1.0
    assert hi1 == pytest.approx(1.0, abs=1e-10)


def test_wilson_ci_known_value():
    lo, hi = wilson_ci(50, 100)
    # Wilson 95% CI for p̂=0.5 with n=100 is roughly [0.404, 0.596].
    assert 0.39 < lo < 0.42
    assert 0.58 < hi < 0.61


def test_wilson_ci_zero_n_is_safe():
    lo, hi = wilson_ci(0, 0)
    assert (lo, hi) == (0.0, 1.0)


# Confusion matrix + classification metrics ─────────────────────────────────


def test_confusion_matrix_canonical():
    y_true = np.array([0, 0, 1, 1, 1])
    y_pred = np.array([0, 1, 1, 1, 0])
    cm = confusion_matrix(y_true, y_pred)
    assert (cm.tn, cm.fp, cm.fn, cm.tp) == (1, 1, 1, 2)


def test_classification_metrics_perfect(perfect_classifier):
    y_true, y_scores = perfect_classifier
    y_pred = (y_scores >= 0.5).astype(int)
    m = classification_metrics(y_true, y_pred, y_scores)
    assert m["accuracy"] == 1.0
    assert m["precision"] == 1.0
    assert m["recall"] == 1.0
    assert m["f1"] == 1.0
    assert m["fpr"] == 0.0


def test_metrics_at_threshold_changes_with_threshold():
    y_true = np.array([0, 0, 1, 1, 1])
    y_scores = np.array([0.1, 0.4, 0.6, 0.8, 0.9])
    high_t = metrics_at_threshold(y_true, y_scores, threshold=0.7)
    low_t = metrics_at_threshold(y_true, y_scores, threshold=0.3)
    # Higher threshold ⇒ recall ≤ low_t recall (fewer positives caught).
    assert high_t["recall"] <= low_t["recall"]
    assert low_t["fp"] >= high_t["fp"]


# Threshold calibration ──────────────────────────────────────────────────────


def test_calibrate_threshold_returns_tuple(calibrated_classifier):
    """``calibrate_threshold`` returns ``(threshold, metrics_dict)``."""
    y_true, y_scores = calibrated_classifier
    threshold, m = calibrate_threshold(y_true, y_scores, target_fpr=0.05)
    assert 0.0 <= threshold <= 1.0
    assert "fpr" in m and "recall" in m


def test_calibrate_threshold_handles_inputs_above_cap():
    """Sample-cap path doesn't crash above CALIBRATION_SAMPLE_CAP=1000."""
    rng = np.random.default_rng(0)
    n = 5_000
    y_true = rng.integers(0, 2, size=n)
    y_scores = rng.random(size=n)
    threshold, _m = calibrate_threshold(y_true, y_scores, target_fpr=0.01)
    assert 0.0 <= threshold <= 1.0


# Threshold sweep ────────────────────────────────────────────────────────────


def test_threshold_sweep_recall_non_increasing(calibrated_classifier):
    """Sweep is sorted by threshold ascending; recall non-increasing."""
    y_true, y_scores = calibrated_classifier
    sweep = threshold_sweep(y_true, y_scores)
    recalls = [recall for _t, recall, _fpr in sweep]
    for prev, cur in zip(recalls[:-1], recalls[1:]):
        assert cur <= prev + 1e-9


def test_threshold_sweep_fpr_non_increasing(calibrated_classifier):
    y_true, y_scores = calibrated_classifier
    sweep = threshold_sweep(y_true, y_scores)
    fprs = [fpr for _t, _r, fpr in sweep]
    for prev, cur in zip(fprs[:-1], fprs[1:]):
        assert cur <= prev + 1e-9


# Combiners ──────────────────────────────────────────────────────────────────


def test_combined_or_pointwise():
    a = np.array([1, 0, 1, 0])
    b = np.array([0, 0, 1, 1])
    assert (combined_or(a, b) == np.array([1, 0, 1, 1])).all()


def test_combined_max_pointwise():
    p1 = np.array([0.1, 0.5, 0.9])
    p2 = np.array([0.4, 0.5, 0.2])
    assert (combined_max([p1, p2]) == np.array([0.4, 0.5, 0.9])).all()


def test_combined_weighted_avg():
    p1 = np.array([0.0, 1.0])
    p2 = np.array([1.0, 0.0])
    out = combined_weighted_avg([p1, p2], weights=[0.5, 0.5])
    assert out == pytest.approx(np.array([0.5, 0.5]))


# Reliability bins (calibration plot data) ──────────────────────────────────


def test_reliability_bins_returns_four_arrays(calibrated_classifier):
    y_true, y_scores = calibrated_classifier
    centers, pred, emp, ece = reliability_bins(y_true, y_scores, n_bins=10)
    assert len(centers) == 10
    assert len(pred) == 10
    assert len(emp) == 10
    assert 0.0 <= ece <= 1.0
    # Bin centers tile [0, 1] uniformly.
    assert centers[0] == pytest.approx(0.05)
    assert centers[-1] == pytest.approx(0.95)


# Bootstrap CI ───────────────────────────────────────────────────────────────


def test_bootstrap_ci_brackets_point_estimate(calibrated_classifier):
    y_true, y_scores = calibrated_classifier
    point = roc_auc_score(y_true, y_scores)
    # 50 iterations is enough to verify the bracketing property — we're
    # not asserting on CI tightness, just that lo ≤ point ≤ hi.
    lo, hi = bootstrap_ci(
        y_true, y_scores, metric_fn=roc_auc_score, n_iter=50, seed=42,
    )
    assert lo <= point <= hi
    assert hi - lo < 0.25  # reasonable width for ~1000 samples

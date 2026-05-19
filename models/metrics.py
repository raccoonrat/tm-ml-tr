"""metrics.py — Unified classification metrics and threshold calibration.

This is the single canonical implementation. All evaluation and training
code imports from here — no duplication.
"""

from __future__ import annotations

from math import sqrt
from typing import NamedTuple

import numpy as np

from models.config import PAUC_MAX_FPR, TARGET_FPR

_Z_95 = 1.959963984540054


# ── Bootstrap confidence intervals ────────────────────────────────────────────


def reliability_bins(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    n_bins: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Uniform-width reliability diagram + expected calibration error.

    Returns (bin_centers, predicted_mean, empirical_positive_rate, ece).
    A well-calibrated model has `predicted_mean ≈ empirical_positive_rate`
    for every bin. `ece` is the sample-weighted absolute gap — a single
    scalar in [0, 1]; lower is better.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(np.digitize(y_prob, bins[1:-1]), 0, n_bins - 1)
    centers = (bins[:-1] + bins[1:]) / 2
    pred = np.zeros(n_bins)
    emp = np.zeros(n_bins)
    count = np.zeros(n_bins, dtype=np.int64)
    for i in range(n_bins):
        mask = bin_ids == i
        count[i] = int(mask.sum())
        if count[i] > 0:
            pred[i] = float(y_prob[mask].mean())
            emp[i] = float(y_true[mask].mean())
    total = max(1, count.sum())
    ece = float(np.sum(count * np.abs(pred - emp)) / total)
    return centers, pred, emp, ece


def bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric_fn,
    *,
    n_iter: int = 200,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """Percentile bootstrap 95% CI for a metric computed from (y_true, y_prob).

    `metric_fn(y_true, y_prob) -> float`. Returns (lo, hi). NaN values in
    the resampled statistic (e.g. single-class bootstrap sample) are
    dropped before the percentile. When fewer than 20 valid resamples
    remain, returns (nan, nan).
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    n = len(y_true)
    if n == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_iter):
        idx = rng.integers(0, n, size=n)
        try:
            s = metric_fn(y_true[idx], y_prob[idx])
        except Exception:
            continue
        if s is None or (isinstance(s, float) and np.isnan(s)):
            continue
        stats.append(float(s))
    if len(stats) < 20:
        return float("nan"), float("nan")
    lo = float(np.quantile(stats, alpha / 2))
    hi = float(np.quantile(stats, 1 - alpha / 2))
    return lo, hi


def pauc_at_fpr_with_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    max_fpr: float = PAUC_MAX_FPR,
    n_iter: int = 200,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Point estimate + bootstrap 95% CI for pAUC@max_fpr.

    Returns (point, lo, hi). NaN/lo/hi when fewer than 20 valid resamples.
    Cap of 200 resamples keeps render time bounded for large benchmarks.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    try:
        point = float(pauc_at_fpr(y_true, y_prob, max_fpr=max_fpr))
    except ValueError:
        point = float("nan")
    lo, hi = bootstrap_ci(
        y_true,
        y_prob,
        metric_fn=lambda t, p: (
            pauc_at_fpr(t, p, max_fpr=max_fpr)
            if len(np.unique(t)) > 1 else float("nan")
        ),
        n_iter=n_iter,
        alpha=alpha,
        seed=seed,
    )
    return point, lo, hi


def paired_bootstrap_delta_pauc(
    y_true: np.ndarray,
    y_prob_a: np.ndarray,
    y_prob_b: np.ndarray,
    *,
    max_fpr: float = PAUC_MAX_FPR,
    n_iter: int = 200,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float, float]:
    """Paired bootstrap CI for Δ pAUC = pAUC(A) - pAUC(B).

    Resamples row indices once and computes pAUC for both systems on the
    same indices each iteration. Returns (delta_point, lo, hi, p_le_zero)
    where p_le_zero is the fraction of bootstrap deltas <= 0 (smaller =
    A more reliably beats B).
    """
    y_true = np.asarray(y_true)
    y_prob_a = np.asarray(y_prob_a)
    y_prob_b = np.asarray(y_prob_b)
    n = len(y_true)
    if n == 0 or len(y_prob_a) != n or len(y_prob_b) != n:
        return float("nan"), float("nan"), float("nan"), float("nan")
    try:
        point_a = float(pauc_at_fpr(y_true, y_prob_a, max_fpr=max_fpr))
        point_b = float(pauc_at_fpr(y_true, y_prob_b, max_fpr=max_fpr))
        delta_point = point_a - point_b
    except ValueError:
        return float("nan"), float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    deltas: list[float] = []
    for _ in range(n_iter):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        try:
            pa = pauc_at_fpr(yt, y_prob_a[idx], max_fpr=max_fpr)
            pb = pauc_at_fpr(yt, y_prob_b[idx], max_fpr=max_fpr)
        except Exception:
            continue
        deltas.append(float(pa - pb))
    if len(deltas) < 20:
        return delta_point, float("nan"), float("nan"), float("nan")
    lo = float(np.quantile(deltas, alpha / 2))
    hi = float(np.quantile(deltas, 1 - alpha / 2))
    p_le_zero = float(sum(1 for d in deltas if d <= 0) / len(deltas))
    return delta_point, lo, hi, p_le_zero


# ── Binomial confidence intervals ─────────────────────────────────────────────


def wilson_ci(k: int, n: int) -> tuple[float, float]:
    """Wilson score 95% CI for a binomial proportion (k successes out of n).

    Preferred over normal-approximation: works for extreme proportions and
    small n without degenerate bounds. Returns (lo, hi) clamped to [0, 1].
    """
    if n <= 0:
        return 0.0, 1.0
    z = _Z_95
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


# ── Confusion matrix ──────────────────────────────────────────────────────────


class ConfusionMatrix(NamedTuple):
    tp: int
    fp: int
    fn: int
    tn: int


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> ConfusionMatrix:
    """Compute confusion matrix from arrays of 0/1 values."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    return ConfusionMatrix(tp=tp, fp=fp, fn=fn, tn=tn)


# ── Classification metrics ────────────────────────────────────────────────────


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
) -> dict:
    """Compute all classification metrics.

    Returns dict with: accuracy, precision, recall, f1, fpr, auroc (if y_prob given).
    """
    cm = confusion_matrix(y_true, y_pred)
    tp, fp, fn, tn = cm

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    n = tp + fp + fn + tn

    recall_lo, recall_hi = wilson_ci(tp, tp + fn)
    fpr_lo, fpr_hi = wilson_ci(fp, fp + tn)

    result = {
        "accuracy": (tp + tn) / n if n > 0 else 0.0,
        "precision": prec,
        "recall": rec,
        "recall_ci_lo": recall_lo,
        "recall_ci_hi": recall_hi,
        "f1": 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0,
        "fpr": fpr,
        "fpr_ci_lo": fpr_lo,
        "fpr_ci_hi": fpr_hi,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }

    if y_prob is not None:
        try:
            result["auroc"] = roc_auc_score(y_true, y_prob)
        except ValueError:
            result["auroc"] = None
        try:
            result["pauc"] = pauc_at_fpr(y_true, y_prob, max_fpr=PAUC_MAX_FPR)
        except ValueError:
            result["pauc"] = None
    else:
        result["auroc"] = None
        result["pauc"] = None

    return result


def metrics_at_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict:
    """Compute classification metrics at a fixed threshold."""
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    return classification_metrics(y_true, y_pred, y_prob)


# ── Threshold calibration ─────────────────────────────────────────────────────


CALIBRATION_SAMPLE_CAP = 1000

# Fixed-threshold mode. Every calibration call short-circuits to (0.5, metrics_at_0.5)
# — no val-split sweep, no FPR-target search. Flip to False to restore the
# original FPR-calibrated threshold selection.
USE_FIXED_THRESHOLD = True
FIXED_THRESHOLD = 0.5


def calibrate_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_fpr: float | None = None,
    *,
    max_samples: int | None = CALIBRATION_SAMPLE_CAP,
    seed: int = 42,
) -> tuple[float, dict]:
    """Find the lowest threshold where FPR <= target_fpr.

    Sweeps thresholds from high to low. Returns (threshold, metrics_dict).

    Args:
        y_true: Binary labels (0/1).
        y_prob: Predicted probabilities for the positive class.
        target_fpr: Maximum allowed FPR. Defaults to config.TARGET_FPR (1%).
        max_samples: Cap the number of samples used for calibration.
            Defaults to `CALIBRATION_SAMPLE_CAP` (1000). Stratified
            subsampling preserves the blocked/allowed ratio. Pass None to
            disable the cap (not recommended — large val splits make
            calibration slow without meaningfully improving threshold
            stability at FPR >= 0.1%).
        seed: Seed for the stratified subsample when `max_samples` triggers.

    Returns:
        Tuple of (threshold, metrics_at_threshold).
    """
    if target_fpr is None:
        target_fpr = TARGET_FPR

    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    if USE_FIXED_THRESHOLD:
        return FIXED_THRESHOLD, metrics_at_threshold(y_true, y_prob, FIXED_THRESHOLD)

    if max_samples is not None and len(y_true) > max_samples:
        y_true, y_prob = _stratified_subsample(y_true, y_prob, max_samples, seed)

    benign_probs = y_prob[y_true == 0]
    if len(benign_probs) == 0:
        return 0.5, {}

    # Sort benign probabilities descending — the threshold must be above
    # the (target_fpr * n_benign)-th highest benign probability.
    sorted_benign = np.sort(benign_probs)[::-1]
    max_fp = int(np.floor(target_fpr * len(sorted_benign)))

    if max_fp == 0:
        threshold = float(sorted_benign[0]) + 1e-9
    else:
        threshold = float(sorted_benign[max_fp - 1]) + 1e-9

    threshold = min(threshold, 1.0)
    return threshold, metrics_at_threshold(y_true, y_prob, threshold)


def _stratified_subsample(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic stratified subsample preserving the class ratio."""
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y_true == 1)
    neg_idx = np.flatnonzero(y_true == 0)
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        idx = rng.choice(len(y_true), size=n, replace=False)
        idx.sort()
        return y_true[idx], y_prob[idx]
    frac = n / len(y_true)
    n_pos = min(len(pos_idx), max(1, int(round(len(pos_idx) * frac))))
    n_neg = min(len(neg_idx), n - n_pos)
    # Guard against rounding that over-allocates beyond available samples.
    n_pos = min(n_pos, len(pos_idx))
    sel_pos = rng.choice(pos_idx, size=n_pos, replace=False)
    sel_neg = rng.choice(neg_idx, size=n_neg, replace=False)
    idx = np.concatenate([sel_pos, sel_neg])
    idx.sort()
    return y_true[idx], y_prob[idx]


# ── AUROC ─────────────────────────────────────────────────────────────────────


def roc_auc_score(y_true, y_scores) -> float:
    """AUROC backed by sklearn — handles tied scores correctly.

    Replaces a hand-rolled trapezoidal implementation that mishandled
    ties: a stable-sort over ``zip(y_scores, y_true)`` made the curve
    order-sensitive within tied score buckets. For continuous scores
    (VG / DTL / ML) the bug was invisible; for categorical scores like
    Controls-core (most prompts tied at 0, then a few clusters at
    0.7 / 0.9 / 0.91 / …) it produced AUROC values off by 0.2–0.4 from
    sklearn's reference (e.g. jailbreakbench: 0.20 vs sklearn 0.59).

    sklearn is the canonical implementation everywhere else (chart
    code, verifier) so consolidate.
    """
    from sklearn.metrics import roc_auc_score as _sk_auc
    return float(_sk_auc(y_true, y_scores))


def lgbm_pauc_eval(y_true, y_pred, *_unused):
    """LightGBM sklearn-API eval_metric callable that returns pAUC@0.2.

    Signature follows LGBM's sklearn-style eval_metric contract:
    `(y_true, y_pred) -> (name, value, is_higher_better)`. Used with
    `callbacks=[lgb.early_stopping(...)]` to stop boosting at the peak of
    low-FPR performance rather than at the peak of log-loss.
    """
    try:
        value = pauc_at_fpr(y_true, y_pred, max_fpr=PAUC_MAX_FPR)
    except ValueError:
        value = 0.5
    return "pauc_0_2", float(value), True


def pauc_at_fpr(y_true, y_scores, max_fpr: float = PAUC_MAX_FPR) -> float:
    """Partial AUROC over FPR in [0, max_fpr], McClish-normalized to [0, 1].

    A score of 1.0 means the classifier perfectly separates classes within
    the low-FPR region; 0.5 means random. Normalization: (pAUC - 0.5*max_fpr^2) /
    (max_fpr - 0.5*max_fpr^2) so that the baseline random classifier scores 0.5
    and a perfect classifier scores 1.0, regardless of max_fpr.
    """
    y_true = list(y_true)
    y_scores = list(y_scores)

    if len(set(y_true)) < 2:
        raise ValueError("Only one class present in y_true")
    if not 0.0 < max_fpr <= 1.0:
        raise ValueError("max_fpr must be in (0, 1]")

    pairs = sorted(zip(y_scores, y_true), key=lambda x: -x[0])
    total_pos = sum(y_true)
    total_neg = len(y_true) - total_pos
    tp = fp = 0
    pauc = 0.0
    prev_fpr = prev_tpr = 0.0

    for _, label in pairs:
        if label == 1:
            tp += 1
        else:
            fp += 1
        cur_fpr = fp / total_neg
        cur_tpr = tp / total_pos
        if cur_fpr > max_fpr:
            # Interpolate up to max_fpr then stop.
            if prev_fpr < max_fpr:
                frac = (max_fpr - prev_fpr) / (cur_fpr - prev_fpr) if cur_fpr > prev_fpr else 0.0
                interp_tpr = prev_tpr + frac * (cur_tpr - prev_tpr)
                pauc += (max_fpr - prev_fpr) * (interp_tpr + prev_tpr) / 2
            break
        pauc += (cur_fpr - prev_fpr) * (cur_tpr + prev_tpr) / 2
        prev_fpr = cur_fpr
        prev_tpr = cur_tpr
    else:
        # Loop exited without break — pad to max_fpr with the final TPR.
        if prev_fpr < max_fpr:
            pauc += (max_fpr - prev_fpr) * prev_tpr

    min_area = 0.5 * max_fpr * max_fpr
    max_area = max_fpr
    if max_area - min_area <= 0:
        return 0.5
    return (pauc - min_area) / (max_area - min_area) * 0.5 + 0.5


# ── Threshold sweep ───────────────────────────────────────────────────────────


def threshold_sweep(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_points: int = 200,
) -> list[tuple[float, float, float]]:
    """Sweep thresholds and return (threshold, recall, fpr) tuples."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    results = []

    for t in np.linspace(0, 1, n_points):
        y_pred = (y_prob >= t).astype(int)
        cm = confusion_matrix(y_true, y_pred)
        rec = cm.tp / (cm.tp + cm.fn) if (cm.tp + cm.fn) > 0 else 0.0
        fpr = cm.fp / (cm.fp + cm.tn) if (cm.fp + cm.tn) > 0 else 0.0
        results.append((float(t), rec, fpr))

    return results


# ── Combined predictions ──────────────────────────────────────────────────────


def combined_or(preds_a: np.ndarray, preds_b: np.ndarray) -> np.ndarray:
    """OR combination: flag if either model flags."""
    return np.maximum(np.asarray(preds_a), np.asarray(preds_b))


def combined_weighted_avg(
    probs_list: list[np.ndarray],
    weights: list[float] | None = None,
) -> np.ndarray:
    """Weighted average of probability predictions."""
    P = np.column_stack([np.asarray(p) for p in probs_list])
    if weights is None:
        weights = np.ones(P.shape[1]) / P.shape[1]
    else:
        weights = np.asarray(weights)
        weights = weights / weights.sum()
    return P @ weights


def combined_max(probs_list: list[np.ndarray]) -> np.ndarray:
    """Max probability across models."""
    P = np.column_stack([np.asarray(p) for p in probs_list])
    return P.max(axis=1)

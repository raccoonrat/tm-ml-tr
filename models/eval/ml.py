"""ml.py — Evaluate ML model(s) standalone.

Loads a trained model artifact (.joblib), runs inference, calibrates threshold,
and reports metrics.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

from models.features import FEAT_EXTRA_KEYS, PIPELINE_VERSION, transform_texts
from models.metrics import (
    calibrate_threshold,
    classification_metrics,
    metrics_at_threshold,
)


def load_model(model_path: str | Path) -> dict:
    """Load a trained model artifact.

    Returns the artifact dict with keys: clf_model, vectorizer/feature info,
    threshold, feature name, classifier name.

    Raises:
        ValueError: If the artifact was trained with an incompatible pipeline
            version (different preprocessing or feature extraction).
    """
    # Integrity check — verify the sidecar SHA-256 matches if present.
    sidecar = Path(model_path).with_suffix(".sha256")
    if sidecar.exists():
        import hashlib
        expected = sidecar.read_text(encoding="utf-8").strip().split()[0]
        with open(model_path, "rb") as _f:
            actual = hashlib.sha256(_f.read()).hexdigest()
        if expected and actual != expected:
            raise ValueError(
                f"SHA-256 mismatch for {Path(model_path).name}: "
                f"expected {expected[:12]}..., got {actual[:12]}... "
                f"(artifact tampered or corrupted)",
            )

    # Route through artifact_io, which handles ONNX+JSON (new) and
    # legacy joblib artifacts transparently.
    from models.artifact_io import load_artifact
    model = load_artifact(Path(model_path))
    saved_version = str(model.get("pipeline_version", ""))
    if saved_version != str(PIPELINE_VERSION):
        raise ValueError(
            f"Model {Path(model_path).name} was trained with pipeline version "
            f"{saved_version} but current version is {PIPELINE_VERSION}. "
            f"Preprocessing or feature extraction has changed — retrain the model."
        )
    return model


def predict_proba(
    model: dict,
    texts: list[str],
) -> np.ndarray:
    """Get predicted probabilities from a loaded model or ensemble.

    For classifiers exposing `decision_function` (SGD, LR, SVC), we score
    via `sigmoid(decision_function)` instead of `predict_proba`. This is
    equivalent for well-calibrated models (LR) but gives SGD — whose
    `predict_proba` under `modified_huber` loss saturates near 0 and 1 —
    the full real-line resolution needed to reach low-FPR operating
    points in ROC analysis. For tree-based classifiers (LGBM, XGB, RF)
    and KNN, `predict_proba` remains the source.

    Args:
        model: Artifact dict from load_model().
        texts: Raw text inputs.

    Returns:
        Array of probabilities for the positive (malicious) class, in [0, 1].
    """
    # Ensemble dispatch
    if model.get("strategy") in ("stacked", "weighted_avg", "or"):
        return _predict_ensemble(model, texts)

    feat_extra = {k: v for k, v in model.items() if k in FEAT_EXTRA_KEYS}
    X = transform_texts(texts, feat_extra)
    clf = model["clf_model"]

    # Prefer decision_function for linear classifiers — keeps ROC
    # resolution at the tail. sigmoid keeps outputs in [0, 1] and
    # monotonically preserves the ranking.
    use_decision_fn = (
        hasattr(clf, "decision_function")
        and type(clf).__name__ in {"SGDClassifier", "LogisticRegression", "LinearSVC", "SVC"}
    )
    if use_decision_fn:
        scores = np.clip(clf.decision_function(X), -500, 500)
        return 1.0 / (1.0 + np.exp(-scores))

    # NearestCentroid has neither predict_proba nor decision_function.
    # Score via signed distance margin using the SAME metric the classifier
    # was fit with — sklearn's NearestCentroid only supports 'euclidean'
    # or 'manhattan'. Mixing metrics between fit and inference inverts the
    # geometry on hstacked (embeddings + TF-IDF) features.
    if type(clf).__name__ == "NearestCentroid":
        from sklearn.metrics.pairwise import (
            euclidean_distances,
            manhattan_distances,
        )

        centroids = clf.centroids_
        classes = clf.classes_
        pos_idx = int(np.where(classes == 1)[0][0])
        neg_idx = int(np.where(classes == 0)[0][0])
        X_arr = X.toarray() if hasattr(X, "toarray") else np.asarray(X)

        metric = getattr(clf, "metric", "euclidean")
        dist_fn = manhattan_distances if metric == "manhattan" else euclidean_distances
        d_pos = dist_fn(X_arr, centroids[pos_idx : pos_idx + 1]).ravel()
        d_neg = dist_fn(X_arr, centroids[neg_idx : neg_idx + 1]).ravel()

        # Normalise the margin by the average inter-centroid distance so
        # the sigmoid scaling works across feature-space magnitudes.
        centroid_gap = float(
            dist_fn(centroids[pos_idx : pos_idx + 1], centroids[neg_idx : neg_idx + 1]).ravel()[0]
        )
        scale = 1.0 if centroid_gap == 0 else 1.0 / centroid_gap
        margin = (d_neg - d_pos) * scale  # >0 means closer to positive
        return 1.0 / (1.0 + np.exp(-np.clip(margin * 10.0, -500, 500)))

    return clf.predict_proba(X)[:, 1]


def _predict_ensemble(
    model: dict,
    texts: list[str],
    _loading: set[str] | None = None,
) -> np.ndarray:
    """Predict using a stacked/weighted/or ensemble artifact."""
    from models.config import ARTIFACTS_DIR

    strategy = model["strategy"]
    sub_model_defs = model["sub_models"]

    if _loading is None:
        _loading = set()

    # Load sub-models and get their predictions
    sub_models = []
    probs_list = []
    for sub_def in sub_model_defs:
        sub_path = Path(sub_def["path"])
        if not sub_path.is_absolute():
            sub_path = ARTIFACTS_DIR / sub_path
        resolved = str(sub_path.resolve())
        if resolved in _loading:
            raise ValueError(
                f"Circular ensemble reference detected: {sub_path.name} "
                f"is already being loaded"
            )
        _loading.add(resolved)
        sub_model = load_model(sub_path)
        sub_models.append(sub_model)
        probs_list.append(predict_proba(sub_model, texts))
        _loading.discard(resolved)

    if strategy == "stacked":
        P = np.column_stack(probs_list)
        meta_clf = model["meta_clf"]
        return meta_clf.predict_proba(P)[:, 1]

    elif strategy == "weighted_avg":
        P = np.column_stack(probs_list)
        weights = np.array(model["weights"])
        weights = weights / weights.sum()
        return P @ weights

    elif strategy == "or":
        # Take the max probability across sub-models (continuous, not binary)
        combined = np.zeros(len(texts), dtype=float)
        for i in range(len(sub_model_defs)):
            combined = np.maximum(combined, probs_list[i])
        return combined

    raise ValueError(f"Unknown ensemble strategy: {strategy}")


def evaluate_model(
    model_path: str | Path,
    texts: list[str],
    labels: list[int],
    *,
    target_fpr: float | None = None,
) -> dict:
    """Evaluate an ML model on labeled data.

    Args:
        model_path: Path to .joblib artifact.
        texts: Raw text inputs.
        labels: Binary labels (0=benign, 1=malicious).
        target_fpr: FPR target for threshold calibration.

    Returns:
        Dict with: name, default_metrics, cal_threshold, cal_metrics,
        y_prob, y_pred_cal.
    """
    model = load_model(model_path)
    y_true = np.array(labels)
    y_prob = predict_proba(model, texts)

    # Default threshold (0.5)
    y_pred_default = (y_prob >= 0.5).astype(int)
    default_metrics = classification_metrics(y_true, y_pred_default, y_prob)

    # Calibrated threshold
    stored_threshold = model.get("threshold")
    if stored_threshold is not None:
        cal_threshold = stored_threshold
        cal_metrics = metrics_at_threshold(y_true, y_prob, cal_threshold)
    else:
        cal_threshold, cal_metrics = calibrate_threshold(
            y_true, y_prob, target_fpr=target_fpr,
        )

    y_pred_cal = (y_prob >= cal_threshold).astype(int)

    name = f"{model.get('feature', '?')} + {model.get('classifier', '?')}"
    return {
        "name": name,
        "model_path": str(model_path),
        "default_metrics": default_metrics,
        "cal_threshold": cal_threshold,
        "cal_metrics": cal_metrics,
        "y_prob": y_prob,
        "y_pred_cal": y_pred_cal,
    }


def evaluate_models_dir(
    models_dir: str | Path,
    texts: list[str],
    labels: list[int],
    *,
    target_fpr: float | None = None,
) -> list[dict]:
    """Evaluate all .joblib models in a directory.

    Returns list of evaluation result dicts, sorted by calibrated recall descending.
    """
    models_dir = Path(models_dir)
    results = []

    from models.artifact_io import glob_artifacts
    for model_path in glob_artifacts(models_dir):
        try:
            result = evaluate_model(
                model_path, texts, labels, target_fpr=target_fpr,
            )
            results.append(result)
        except Exception as e:
            results.append({
                "name": model_path.stem,
                "model_path": str(model_path),
                "error": str(e),
            })

    # Primary sort key is pAUC@0.2 (threshold-free, low-FPR focused). Recall at
    # the calibrated threshold serves as a tiebreaker.
    def _rank(r):
        m = r.get("cal_metrics") or {}
        return (m.get("pauc") or 0.0, m.get("recall") or 0.0)

    results.sort(key=_rank, reverse=True)
    return results

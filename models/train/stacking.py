"""stacking.py — Train a meta-learner on base models' val probabilities.

The resulting artifact uses the `strategy="stacked"` schema already
understood by `models.eval.ml._predict_ensemble`, so compare/benchmark
paths need no changes: load → predict_proba on a stacked artifact
automatically re-runs each sub-model, stacks their probs, and feeds
them to the meta classifier.

Invoked from `experiment_cmd.py` after the base combo loop finishes.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from models.features import PIPELINE_VERSION
from models.cache.prediction import write_sidecar


def train_stacking(
    val_results: list[dict],
    y_val: np.ndarray,
    *,
    meta_learner: str = "LR",
    artifacts_dir: Path,
    stack_val_size: float = 0.3,
    seed: int = 42,
) -> dict | None:
    """Fit a meta-learner on base models' val probabilities.

    Args:
        val_results: Output from `train_all["val_results"]`. Each item
            must carry `y_prob` (1-D array of val probs) and `save_path`.
            Items without a path (e.g. a failed combo) are skipped.
        y_val: Ground-truth labels aligned with every `y_prob`.
        meta_learner: "LR" (default) or "LGBM".
        artifacts_dir: Where to save the stacking joblib.
        stack_val_size: Fraction of val split used to evaluate the
            stack (not used for training the meta-learner). Kept small
            so the meta-learner still sees most of the signal.
        seed: Stratified-split seed.

    Returns:
        Dict with save_path + val AUROC, or None when too few base
        models have usable val probs.
    """
    valid = [
        r for r in val_results
        if r.get("y_prob") is not None and r.get("save_path")
    ]
    if len(valid) < 2:
        return None

    probs_matrix = np.column_stack([np.asarray(r["y_prob"]) for r in valid])
    names = [r["name"] for r in valid]
    paths = [Path(r["save_path"]) for r in valid]

    # Split val into (stack-train, stack-val) so we can report an
    # honest AUROC for the meta-learner.
    X_tr, X_va, y_tr, y_va = train_test_split(
        probs_matrix, y_val,
        test_size=stack_val_size,
        stratify=y_val,
        random_state=seed,
    )

    if meta_learner == "LR":
        clf = LogisticRegression(
            max_iter=500,
            class_weight="balanced",
            solver="lbfgs",
            random_state=seed,
        )
    elif meta_learner == "LGBM":
        try:
            import lightgbm as lgb
        except ImportError:
            raise ImportError("LGBM meta_learner requires lightgbm")
        clf = lgb.LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            class_weight="balanced",
            random_state=seed,
            verbose=-1,
        )
    else:
        raise ValueError(f"Unknown meta_learner: {meta_learner!r}")

    clf.fit(X_tr, y_tr)

    # Honest AUROC on the stack-val slice.
    from sklearn.metrics import roc_auc_score
    if hasattr(clf, "predict_proba"):
        p_va = clf.predict_proba(X_va)[:, 1]
    else:
        p_va = clf.decision_function(X_va)
    stack_auroc = (
        float(roc_auc_score(y_va, p_va))
        if len(np.unique(y_va)) > 1 else None
    )

    # Schema matches `models.eval.ml._predict_ensemble` — strategy=stacked,
    # sub_models list + meta_clf. Paths stored as absolute strings; at
    # inference they resolve via ARTIFACTS_DIR fallback for portability.
    artifact = {
        "pipeline_version": PIPELINE_VERSION,
        "strategy": "stacked",
        "meta_learner": meta_learner,
        "sub_models": [{"path": str(p)} for p in paths],
        "sub_names": names,
        "meta_clf": clf,
        "threshold": 0.5,
        "stack_val_auroc": stack_auroc,
    }
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    save_path = artifacts_dir / f"stacking_{meta_learner.lower()}.joblib"
    joblib.dump(artifact, save_path, compress=3)

    # SHA-256 + pipeline_version sidecar (same format as base artifacts).
    with open(save_path, "rb") as _f:
        digest = hashlib.sha256(_f.read()).hexdigest()
    write_sidecar(save_path, digest, str(PIPELINE_VERSION))

    return {
        "save_path": str(save_path),
        "meta_learner": meta_learner,
        "stack_val_auroc": stack_auroc,
        "n_base_models": len(valid),
        "base_names": names,
    }

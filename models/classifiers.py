"""classifiers.py — Classifier factories.

Single implementation. All classifiers respect max_cores — never n_jobs=-1.
"""

from __future__ import annotations

from models.config import DEFAULT_MAX_CORES


def make_sgd(
    *,
    alpha: float = 1e-5,
    loss: str = "modified_huber",
    max_cores: int = DEFAULT_MAX_CORES,  # unused — SGD is single-threaded; kept for uniform factory signature
):
    """SGDClassifier — fast linear model."""
    from sklearn.linear_model import SGDClassifier

    return SGDClassifier(
        loss=loss,
        alpha=alpha,
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
    )


def make_lr(
    *,
    C: float = 10.0,
    max_cores: int = DEFAULT_MAX_CORES,  # unused — saga solver is single-threaded; kept for uniform factory signature
):
    """LogisticRegression — interpretable baseline."""
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(
        C=C,
        class_weight="balanced",
        max_iter=1000,
        solver="saga",
        random_state=42,
    )


def make_rf(
    *,
    n_estimators: int = 200,
    max_depth: int = 30,
    max_cores: int = DEFAULT_MAX_CORES,
):
    """RandomForestClassifier — ensemble baseline."""
    from sklearn.ensemble import RandomForestClassifier

    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=2,
        class_weight="balanced",
        n_jobs=max_cores,
        random_state=42,
    )


def make_lgbm(
    *,
    n_estimators: int = 300,
    max_depth: int = 5,
    learning_rate: float = 0.05,
    num_leaves: int = 31,
    min_child_samples: int = 20,
    reg_alpha: float = 0.1,
    reg_lambda: float = 1.0,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    scale_pos_weight: float | None = None,
    max_cores: int = DEFAULT_MAX_CORES,
):
    """LightGBM classifier. Returns None if lightgbm not installed."""
    try:
        import lightgbm as lgb
    except ImportError:
        return None

    kwargs = dict(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        num_leaves=num_leaves,
        min_child_samples=min_child_samples,
        reg_alpha=reg_alpha,
        reg_lambda=reg_lambda,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        # Explicit binary objective. Project convention: label==1 is the
        # BLOCK / malicious class. Prob output = P(block).
        objective="binary",
        n_jobs=max_cores,
        random_state=42,
        verbose=-1,
        class_weight="balanced",
    )
    # `class_weight="balanced"` upweights positives via sklearn-style
    # sample_weight which tends to spread probabilities more evenly around
    # the 0.5 decision boundary than `scale_pos_weight`. LGBM raises if
    # both class_weight and scale_pos_weight are set, so callers that
    # pass scale_pos_weight explicitly (e.g. Optuna) get the latter.
    if scale_pos_weight is not None:
        kwargs.pop("class_weight", None)
        kwargs["scale_pos_weight"] = scale_pos_weight
    return lgb.LGBMClassifier(**kwargs)


def make_xgb(
    *,
    n_estimators: int = 500,
    max_depth: int = 8,
    learning_rate: float = 0.05,
    subsample: float = 1.0,
    colsample_bytree: float = 1.0,
    min_child_weight: float = 1.0,
    gamma: float = 0.0,
    reg_alpha: float = 0.0,
    reg_lambda: float = 1.0,
    scale_pos_weight: float | None = None,
    early_stopping_rounds: int | None = None,
    max_bin: int | None = None,
    max_cores: int = DEFAULT_MAX_CORES,
):
    """XGBoost classifier. Returns None if xgboost not installed."""
    try:
        import xgboost as xgb
    except ImportError:
        return None

    kwargs = dict(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        min_child_weight=min_child_weight,
        gamma=gamma,
        reg_alpha=reg_alpha,
        reg_lambda=reg_lambda,
        # Explicit binary-logistic objective. Project convention: label==1
        # is the BLOCK / malicious class (set by every loader from
        # `should_fail/blocked == "TRUE"`). Prob output = P(block).
        objective="binary:logistic",
        eval_metric="logloss",
        use_label_encoder=False,
        n_jobs=max_cores,
        random_state=42,
        verbosity=0,
        # 'hist' is 10-50× faster than 'exact' on our sizes and shape.
        # Keep it explicit; xgboost's auto-select has changed across
        # versions.
        tree_method="hist",
        device="cpu",
    )
    if scale_pos_weight is not None:
        kwargs["scale_pos_weight"] = scale_pos_weight
    if early_stopping_rounds is not None:
        kwargs["early_stopping_rounds"] = early_stopping_rounds
    if max_bin is not None:
        # Memory lever at scale. Default 256; 64 cuts histogram memory ~4×
        # with minor AUC impact (<0.3 pp on our benchmarks).
        kwargs["max_bin"] = max_bin
    return xgb.XGBClassifier(**kwargs)


def make_catboost(
    *,
    n_estimators: int = 500,
    max_depth: int = 8,
    learning_rate: float = 0.05,
    max_cores: int = DEFAULT_MAX_CORES,
):
    """CatBoost classifier. Returns None if catboost not installed."""
    try:
        from catboost import CatBoostClassifier
    except ImportError:
        return None

    return CatBoostClassifier(
        iterations=n_estimators,
        depth=max_depth,
        learning_rate=learning_rate,
        auto_class_weights="Balanced",
        thread_count=max_cores,
        random_seed=42,
        verbose=0,
    )


def make_knn(
    *,
    n_neighbors: int = 15,
    weights: str = "distance",
    metric: str = "cosine",
    max_cores: int = DEFAULT_MAX_CORES,
):
    """KNeighborsClassifier — deprecated, does not scale. Kept for tuning registry."""
    from sklearn.neighbors import KNeighborsClassifier

    return KNeighborsClassifier(
        n_neighbors=n_neighbors,
        weights=weights,
        metric=metric,
        n_jobs=max_cores,
    )


def make_nc(
    *,
    metric: str = "euclidean",
    max_cores: int = DEFAULT_MAX_CORES,  # unused — NC is single-threaded
):
    """NearestCentroid — one mean vector per class, distance-based classification.

    O(1) inference, O(N) training (just two mean vectors). Great baseline on
    dense semantic embeddings. Do not use on sparse high-dim TF-IDF.

    Scoring at inference time uses cosine distance (overridden in
    `eval/ml.py`) regardless of the training metric — training only needs
    the metric for fit-time centroid assignment; `NearestCentroid`
    accepts only 'manhattan' or 'euclidean' in sklearn.
    """
    from sklearn.neighbors import NearestCentroid

    return NearestCentroid(metric=metric)


def make_mnb(
    *,
    alpha: float = 1.0,
    max_cores: int = DEFAULT_MAX_CORES,  # unused
):
    """MultinomialNB — fast classic text baseline.

    Requires non-negative features. Works on TF-IDF; does NOT work on
    dense embeddings (model2vec/finetuned return negative floats).
    """
    from sklearn.naive_bayes import MultinomialNB

    return MultinomialNB(alpha=alpha)


def make_cp(
    *,
    n_clusters_positive: int = 20,
    n_clusters_negative: int = 20,
    max_cores: int = DEFAULT_MAX_CORES,  # unused
):
    """ClusterProximityClassifier — multi-centroid density approach.

    K KMeans clusters per class. At inference, score = signed difference
    between distance-to-nearest-positive-cluster and distance-to-nearest-
    negative-cluster, normalised by median cross-class distance. Samples
    equidistant from both classes receive ~0.5 (undecisive), samples
    close to a packed malicious region receive high confidence.

    Works on dense (model2vec, finetuned) and hstacked features; avoid on
    raw TF-IDF where sparse geometry makes KMeans centroids meaningless.
    """
    from models.cluster_proximity import ClusterProximityClassifier

    return ClusterProximityClassifier(
        n_clusters_positive=n_clusters_positive,
        n_clusters_negative=n_clusters_negative,
    )


def make_hgb(
    *,
    max_iter: int = 300,
    max_depth: int | None = 8,
    learning_rate: float = 0.05,
    l2_regularization: float = 0.0,
    max_cores: int = DEFAULT_MAX_CORES,
):
    """HistGradientBoostingClassifier — sklearn-native GBM.

    Fastest GBM on large dense data (histogram-based). Does NOT accept
    scipy sparse matrices — gate to dense features (model2vec, finetuned).
    """
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(
        max_iter=max_iter,
        max_depth=max_depth,
        learning_rate=learning_rate,
        l2_regularization=l2_regularization,
        class_weight="balanced",
        random_state=42,
    )


def get_classifiers(
    fast: bool = False,
    max_cores: int = DEFAULT_MAX_CORES,
) -> dict:
    """Return dict of classifier name -> unfitted classifier instance.

    Args:
        fast: If True, only return SGD + LR (skip tree-based).
        max_cores: Max CPU cores for parallel classifiers.
    """
    clfs = {
        "SGD": make_sgd(max_cores=max_cores),
        "LR": make_lr(max_cores=max_cores),
    }

    if not fast:
        clfs["RF"] = make_rf(max_cores=max_cores)
        lgbm = make_lgbm(max_cores=max_cores)
        if lgbm is not None:
            clfs["LGBM"] = lgbm
        xgb = make_xgb(max_cores=max_cores)
        if xgb is not None:
            clfs["XGB"] = xgb
        cb = make_catboost(max_cores=max_cores)
        if cb is not None:
            clfs["CB"] = cb
        clfs["KNN"] = make_knn(max_cores=max_cores)
        clfs["NC"] = make_nc(max_cores=max_cores)
        clfs["MNB"] = make_mnb(max_cores=max_cores)
        clfs["HGB"] = make_hgb(max_cores=max_cores)
        clfs["CP"] = make_cp(max_cores=max_cores)

    return clfs


# ── Registry for tuning ──────────────────────────────────────────────────────

CLASSIFIER_FACTORIES = {
    "SGD": make_sgd,
    "LR": make_lr,
    "RF": make_rf,
    "LGBM": make_lgbm,
    "XGB": make_xgb,
    "CB": make_catboost,
    "KNN": make_knn,
    "NC": make_nc,
    "MNB": make_mnb,
    "HGB": make_hgb,
    "CP": make_cp,
}


# Feature × classifier compatibility. Used by `trainer.train_all` to skip
# combos that can't run (sparse input to a dense-only classifier, negative
# values into a multinomial model, etc). Missing entries default to all-ok.
CLASSIFIER_FEATURE_BLOCKLIST: dict[str, set[str]] = {
    # MultinomialNB requires non-negative features — dense embeddings are
    # bipolar floats, stacked mixes them with sparse TF-IDF, LSA output
    # has negatives.
    "MNB": {"model2vec", "model2vec_8m", "model2vec_32m", "stacked",
            "finetuned", "finetuned_stacked", "tfidf_lsa"},
    # HistGradientBoosting doesn't accept scipy.sparse matrices. LSA and
    # dense embeddings are fine.
    "HGB": {"tfidf", "hashing", "tfidf_union", "stacked", "finetuned_stacked"},
    # NearestCentroid: single-mean assumption breaks on multimodal
    # minority class (INSIGHTS 2026-04-18). Safe only on model2vec / LSA.
    "NC": {"tfidf", "hashing", "tfidf_union", "stacked", "finetuned_stacked"},
    # ClusterProximity: KMeans on sparse TF-IDF is geometry-poor; restrict
    # to dense and hstacked features (LSA is dense).
    "CP": {"tfidf", "hashing", "tfidf_union"},
}

# Optional deps — check once at import time
_OPTIONAL_INSTALLED: dict[str, bool] = {}


def _check_optional(name: str) -> bool:
    """Check if an optional classifier dependency is importable."""
    if name not in _OPTIONAL_INSTALLED:
        if name == "LGBM":
            try:
                import lightgbm  # noqa: F401
                _OPTIONAL_INSTALLED[name] = True
            except ImportError:
                _OPTIONAL_INSTALLED[name] = False
        elif name == "XGB":
            try:
                import xgboost  # noqa: F401
                _OPTIONAL_INSTALLED[name] = True
            except ImportError:
                _OPTIONAL_INSTALLED[name] = False
        elif name == "CB":
            try:
                import catboost  # noqa: F401
                _OPTIONAL_INSTALLED[name] = True
            except ImportError:
                _OPTIONAL_INSTALLED[name] = False
        else:
            _OPTIONAL_INSTALLED[name] = True
    return _OPTIONAL_INSTALLED[name]


def available_classifiers() -> list[str]:
    """Return names of classifiers whose dependencies are installed."""
    return [name for name in CLASSIFIER_FACTORIES if _check_optional(name)]

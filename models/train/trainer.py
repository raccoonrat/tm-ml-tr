"""trainer.py — Single model training loop.

Trains feature+classifier combos, calibrates thresholds at FPR target,
saves artifacts to the artifacts/ directory.
"""

from __future__ import annotations

import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import train_test_split

from models.classifiers import get_classifiers
from models.config import ARTIFACTS_DIR, TARGET_FPR
from models.data import load_training_data
from models.features import (
    FEATURE_BUILDERS,
    PIPELINE_VERSION,
    append_meta_features,
    extract_feature_importance,
    preprocess_texts,
    transform_texts,
)
from models.metrics import (
    calibrate_threshold,
    classification_metrics,
    threshold_sweep,
)
from models.resources import apply_process_limits, apply_thread_limits, format_size


def _hp_hash(hp: dict | None) -> str | None:
    """Short stable hash over a classifier's hyperparam dict.

    Empty / None dict → None (= factory defaults, no filename suffix).
    Used to derive a filename suffix like `_hpa1b2c3` so that distinct
    hyperparam sets for the same (feature, classifier) pair produce
    distinct joblibs. Compare step evaluates them all; best wins.
    """
    if not hp:
        return None
    import hashlib, json as _json
    payload = _json.dumps(hp, sort_keys=True, default=str).encode()
    return hashlib.blake2b(payload, digest_size=3).hexdigest()  # 6 hex chars


def _context_hash(
    model2vec_model: str | None,
    train_datasets: list[str] | None,
    oversample: dict[str, float] | None = None,
) -> str | None:
    """Short stable hash over run-level knobs that change WHAT the
    features + labels look like (embedding backbone + training corpus +
    per-source sample weighting). Returned as the `_cNNNNNN` filename
    suffix so a change here produces a fresh joblib alongside the old
    one — same best-wins pattern as per-classifier hyperparam tuning,
    but applied to every combo.
    """
    knobs = {
        "m2v": model2vec_model or "",
        "tds": sorted(train_datasets or []),
        "ow": sorted((oversample or {}).items()),
    }
    if not knobs["m2v"] and not knobs["tds"] and not knobs["ow"]:
        return None
    import hashlib, json as _json
    payload = _json.dumps(knobs, sort_keys=True, default=str).encode()
    return hashlib.blake2b(payload, digest_size=3).hexdigest()


def _combo_name(
    feat_name: str,
    clf_name: str,
    hp_hash: str | None,
    meta_features: list[str] | None,
    context_hash: str | None = None,
) -> str:
    """Canonical artifact stem for a (feature, classifier, hp, context) combo.

    Filename layout:
        <feat>_<clf>[_hp<hphash>][_c<ctxhash>][_meta]
    """
    base = f"{feat_name}_{clf_name}".lower()
    if hp_hash:
        base += f"_hp{hp_hash}"
    if context_hash:
        base += f"_c{context_hash}"
    if meta_features:
        base += "_meta"
    return base


def train_single(
    feat_name: str,
    clf_name: str,
    clf,
    X_train,
    y_train,
    X_val,
    y_val,
    feat_extra: dict,
    *,
    target_fpr: float | None = None,
    meta_features: list[str] | None = None,
    train_texts: list[str] | None = None,
    val_texts: list[str] | None = None,
    test_texts: list[str] | None = None,
    y_test: "np.ndarray | None" = None,
    scale_pos_weight_override: float | None = None,
    artifacts_dir: Path | None = None,
    phase_callback=None,
    hp_hash: str | None = None,
    context_hash: str | None = None,
    sample_weight: "np.ndarray | None" = None,
    xgb_eval_every: int | None = None,
) -> dict:
    """Train a single feature+classifier combo and evaluate.

    Args:
        meta_features: Optional list of meta feature names to append.
        train_texts: Raw training texts (needed when meta_features is set).
        val_texts: Raw validation texts (needed when meta_features is set).

    Returns result dict with metrics, threshold, and saved artifact path.
    """
    if target_fpr is None:
        target_fpr = TARGET_FPR

    # Append meta features if requested. Skip when X_train / X_val are
    # None — that's the "skip-feature-build because combo is cached"
    # path: the cache branch below derives X_val via transform_texts,
    # which handles meta-feature appending through feat_extra internally.
    if (
        meta_features
        and train_texts and val_texts
        and X_train is not None and X_val is not None
    ):
        pp_train = preprocess_texts(train_texts)
        pp_val = preprocess_texts(val_texts)
        X_train = append_meta_features(X_train, pp_train, meta_features)
        X_val = append_meta_features(X_val, pp_val, meta_features)

    # Cache check — skip fit entirely if a compatible artifact exists on
    # disk. Still compute val metrics against the current val split so
    # best-model selection works.
    combo_name_base = _combo_name(feat_name, clf_name, hp_hash, meta_features, context_hash=context_hash)
    # Prefer the new ONNX format, fall back to legacy joblib on disk.
    _art_base = (artifacts_dir or ARTIFACTS_DIR)
    cache_path_onnx = _art_base / f"{combo_name_base}.onnx"
    cache_path_joblib = _art_base / f"{combo_name_base}.joblib"
    cache_path = cache_path_onnx if cache_path_onnx.exists() else cache_path_joblib
    if cache_path.exists():
        # Fast path: check prediction_cache FIRST using the sha256 sidecar.
        # If we have cached probabilities for (artifact, val_texts) at the
        # current pipeline_version, we can return metrics without ever
        # loading the (often 100+ MB) joblib or re-running transform_texts
        # on 20K val texts. This is the hot path on a re-run.
        try:
            from models.cache import prediction as _pc
            y_prob_fast = (
                _pc.load_if_current(cache_path, str(PIPELINE_VERSION), val_texts)
                if val_texts else None
            )
        except Exception:
            y_prob_fast = None
        if y_prob_fast is not None:
            y_pred_default = (y_prob_fast >= 0.5).astype(int)
            default_metrics = classification_metrics(y_val, y_pred_default, y_prob_fast)
            cal_threshold, cal_metrics = calibrate_threshold(
                y_val, y_prob_fast, target_fpr=target_fpr,
            )
            name_suffix = " +meta" if meta_features else ""
            return {
                "name": f"{feat_name} + {clf_name}{name_suffix}",
                "feature": feat_name,
                "classifier": clf_name,
                "meta_features": meta_features or [],
                "default_metrics": default_metrics,
                "cal_threshold": cal_threshold,
                "cal_metrics": cal_metrics,
                "latency_ms": 0.0,
                "fit_time_s": 0.0,
                "size_bytes": cache_path.stat().st_size,
                "save_path": str(cache_path),
                "clf": None,  # lazy — compare.py reloads from disk
                "feat_extra": {},
                "y_prob": y_prob_fast,
                "sweep_data": None,
                "feature_importance": None,
                "cached": True,
                "fast_cached": True,
            }
        # Slow path: prediction cache miss or no sidecar pipeline_version.
        # Load the artifact (ONNX or legacy joblib), run transform_texts,
        # predict, populate caches.
        try:
            from models.artifact_io import load_artifact
            cached = load_artifact(cache_path)
            if str(cached.get("pipeline_version", "")) == str(PIPELINE_VERSION):
                clf_cached = cached["clf_model"]
                if X_val is None:
                    from models.features import (
                        FEAT_EXTRA_KEYS,
                        transform_texts,
                    )
                    cached_feat = {k: cached[k] for k in FEAT_EXTRA_KEYS if k in cached}
                    X_val = transform_texts(val_texts or [], cached_feat)
                y_prob = clf_cached.predict_proba(X_val)[:, 1]
                try:
                    if val_texts:
                        _pc.save(cache_path, val_texts, y_prob)
                except Exception:
                    pass
                y_pred_default = (y_prob >= 0.5).astype(int)
                default_metrics = classification_metrics(y_val, y_pred_default, y_prob)
                cal_threshold, cal_metrics = calibrate_threshold(
                    y_val, y_prob, target_fpr=target_fpr,
                )
                lat_ms = float(
                    cached.get("latency_ms")
                    or cached.get("provenance", {}).get("latency_ms")
                    or 0.0,
                )
                name_suffix = " +meta" if meta_features else ""
                return {
                    "name": f"{feat_name} + {clf_name}{name_suffix}",
                    "feature": feat_name,
                    "classifier": clf_name,
                    "meta_features": meta_features or [],
                    "default_metrics": default_metrics,
                    "cal_threshold": float(cached.get("threshold", cal_threshold)),
                    "cal_metrics": cal_metrics,
                    "latency_ms": lat_ms,
                    "fit_time_s": 0.0,
                    "size_bytes": cache_path.stat().st_size,
                    "save_path": str(cache_path),
                    "clf": clf_cached,
                    "feat_extra": dict(feat_extra, meta_features=meta_features) if meta_features else dict(feat_extra),
                    "y_prob": y_prob,
                    "sweep_data": None,
                    "feature_importance": None,
                    "cached": True,
                }
        except Exception:
            pass  # corrupt / incompatible cache — fall through to fresh training

    # Set scale_pos_weight for XGB (no native class_weight). LGBM uses
    # the factory-default `class_weight="balanced"` unless the caller
    # explicitly overrode spw — then trainer honors that instead.
    n_benign = int((y_train == 0).sum())
    n_malicious = int((y_train == 1).sum())
    spw = n_benign / n_malicious if n_malicious > 0 else 1.0
    clf_type = type(clf).__name__
    if clf_type == "XGBClassifier":
        effective_spw = scale_pos_weight_override if scale_pos_weight_override is not None else spw
        clf.set_params(scale_pos_weight=effective_spw)
    elif clf_type == "LGBMClassifier" and scale_pos_weight_override is not None:
        # Explicit override from caller — swap out class_weight.
        clf.set_params(class_weight=None, scale_pos_weight=scale_pos_weight_override)

    if phase_callback:
        phase_callback(f"fit {clf_type}")

    # For LGBM, early-stop on pAUC@0.2 measured on the validation split — the
    # winning metric. This cuts off boosting at peak low-FPR performance
    # rather than at peak log-loss (which over-fits on the rare class).
    def _append_iter(line: str):
        # Push into the live display's inline panel.
        try:
            from models.cli.console import push_log_line
            push_log_line(f"iter | {line}")
        except Exception:
            pass

    fit_kwargs: dict = {}
    if sample_weight is not None:
        fit_kwargs["sample_weight"] = sample_weight

    if clf_type == "LGBMClassifier":
        import lightgbm as lgb

        def _lgbm_cb(env):
            # env has iteration, evaluation_result_list (list of tuples)
            it = env.iteration + 1
            if it % 20 == 0 or it == env.end_iteration:
                parts = ", ".join(
                    f"{name}={val:.4f}"
                    for _dset, name, val, _higher in env.evaluation_result_list
                )
                _append_iter(f"{clf_type} tree {it}/{env.end_iteration} {parts}")

        fit_t0 = time.perf_counter()
        clf.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            eval_metric="auc",
            callbacks=[
                lgb.early_stopping(stopping_rounds=50, verbose=False),
                lgb.log_evaluation(period=0),
                _lgbm_cb,
            ],
            **fit_kwargs,
        )
        fit_time_s = time.perf_counter() - fit_t0
    elif clf_type == "XGBClassifier":
        import xgboost as xgb

        # eval metrics shown per round + used for early stopping.
        # - auc: standard AUROC (overall ranking quality)
        # - aucpr: area under PR curve (recall-weighted — the right signal
        #          for our imbalanced, low-FPR setting). Comes LAST in the
        #          list so it drives early stopping.
        try:
            clf.set_params(eval_metric=["auc", "aucpr"])
        except Exception:
            pass

        def _live_phase(text: str) -> None:
            try:
                from models.cli.console import push_live_phase
                push_live_phase(text)
            except Exception:
                pass

        # Transform the held-out test set through the SAME fitted feature
        # pipeline used for train/val, so XGB can emit per-round test
        # metrics via eval_set. Skips when test data isn't provided.
        X_test_eval = None
        y_test_eval = None
        if (
            test_texts is not None
            and len(test_texts) > 0
            and y_test is not None
            and len(y_test) > 0
        ):
            pp_test = preprocess_texts(list(test_texts))
            if "vectorizer" in feat_extra:
                X_test_eval = feat_extra["vectorizer"].transform(pp_test)
            elif "encode_fn" in feat_extra and feat_extra["encode_fn"] is not None:
                X_test_eval = feat_extra["encode_fn"](pp_test)
            if X_test_eval is not None and meta_features:
                X_test_eval = append_meta_features(X_test_eval, pp_test, meta_features)
            y_test_eval = np.asarray(y_test)

        # Order matters: XGB uses the LAST eval_set entry for early
        # stopping. Keep val last so we never early-stop on test.
        #   no test:  [(train_eval), (val)]             idx→ 0=train 1=val
        #   w/ test:  [(train_eval), (test), (val)]     idx→ 0=train 1=test 2=val
        #
        # Subsample the TRAIN slice shown in eval_set to at most N rows so
        # per-round eval stays O(val) instead of O(full train). Training
        # itself still uses the full X_train — only the visibility signal
        # is sampled. This is the biggest per-round speedup we can make
        # without losing train-vs-val overfit signal.
        _EVAL_TRAIN_CAP = 5000
        if X_train.shape[0] > _EVAL_TRAIN_CAP:
            rng_eval = np.random.default_rng(42)
            idx_eval = rng_eval.choice(
                X_train.shape[0], size=_EVAL_TRAIN_CAP, replace=False,
            )
            X_train_eval = X_train[idx_eval]
            y_train_eval = y_train[idx_eval]
        else:
            X_train_eval = X_train
            y_train_eval = y_train

        if X_test_eval is not None and y_test_eval is not None:
            eval_set_pairs = [
                (X_train_eval, y_train_eval),
                (X_test_eval, y_test_eval),
                (X_val, y_val),
            ]
            name_by_idx = {0: "train", 1: "test", 2: "val"}
        else:
            eval_set_pairs = [(X_train_eval, y_train_eval), (X_val, y_val)]
            name_by_idx = {0: "train", 1: "val"}

        # Throttle per-iteration Rich Live updates. On slow terminals
        # (Windows cmd, git-bash, PuTTY) every Live.update() blocks on
        # flush for tens-to-hundreds of ms; calling it after every XGB
        # round can dominate training time. Update the pending-row phase
        # every PHASE_EVERY rounds and log history every HISTORY_EVERY
        # rounds. User still sees steady progress ~1-2× per second.
        PHASE_EVERY = 10
        HISTORY_EVERY = 20

        class _XGBProgress(xgb.callback.TrainingCallback):
            def __init__(self) -> None:
                super().__init__()
                self._n_rounds: int | None = None

            def _short(self, dset: str) -> str:
                if dset.startswith("validation_"):
                    try:
                        i = int(dset.rsplit("_", 1)[-1])
                        return name_by_idx.get(i, dset)
                    except ValueError:
                        pass
                return dset

            def after_iteration(self, model, epoch, evals_log):
                it = epoch + 1
                if self._n_rounds is None:
                    self._n_rounds = int(clf.get_params().get("n_estimators") or 0)
                total = self._n_rounds or "?"
                last_round = (it == self._n_rounds)
                phase_tick = (it == 1) or (it % PHASE_EVERY == 0) or last_round
                hist_tick = (it == 1) or (it % HISTORY_EVERY == 0) or last_round
                if not (phase_tick or hist_tick):
                    return False

                # Compact per-set summary: "tr=AUC/PR te=AUC/PR va=AUC/PR"
                # keeps the phase line on ONE row even with 3 eval sets.
                per_set: dict[str, dict[str, float]] = {}
                for dset, metrics in evals_log.items():
                    short = self._short(dset)
                    per_set.setdefault(short, {})
                    for metric, vals in metrics.items():
                        per_set[short][metric] = float(vals[-1])
                compact_parts: list[str] = []
                full_parts: list[str] = []
                for short in ("train", "test", "val"):
                    ms = per_set.get(short)
                    if not ms:
                        continue
                    a = ms.get("auc")
                    p = ms.get("aucpr")
                    if a is not None and p is not None:
                        compact_parts.append(f"{short[:2]}={a:.3f}/{p:.3f}")
                    elif a is not None:
                        compact_parts.append(f"{short[:2]}={a:.3f}")
                    for metric, val in ms.items():
                        full_parts.append(f"{short}-{metric}={val:.4f}")
                if phase_tick:
                    _live_phase(
                        f"fit XGB r{it}/{total}  " + "  ".join(compact_parts),
                    )
                if hist_tick:
                    _append_iter(
                        f"{clf_type} round {it}/{total} " + ", ".join(full_parts),
                    )
                return False

        try:
            clf.set_params(callbacks=[_XGBProgress()])
        except Exception:
            pass
        try:
            clf.set_params(tree_method="hist", device="cpu")
        except Exception:
            pass
        try:
            if clf.get_params().get("early_stopping_rounds") in (None, 0):
                clf.set_params(early_stopping_rounds=50)
        except Exception:
            pass
        try:
            p = clf.get_params()
            _append_iter(
                f"XGB fit: tree_method={p.get('tree_method')} "
                f"device={p.get('device')} n_jobs={p.get('n_jobs')} "
                f"n_est={p.get('n_estimators')} "
                f"early_stop={p.get('early_stopping_rounds')} "
                f"eval_metric={p.get('eval_metric')} "
                f"eval_every={xgb_eval_every or 1} "
                f"X_train_shape={X_train.shape} "
                f"sparse={'yes' if hasattr(X_train, 'nnz') else 'no'}"
            )
        except Exception:
            pass

        try:
            from threadpoolctl import threadpool_limits
        except ImportError:
            threadpool_limits = None

        n_threads = int(clf.get_params().get("n_jobs") or 1)
        fit_t0 = time.perf_counter()

        if xgb_eval_every and xgb_eval_every > 1:
            # -- Manual xgb.train loop -----------------------------------
            # Default fit calls eval_set every round. That's expensive on
            # large eval sets. We drop to xgb.train and batch eval every
            # N rounds. Early stopping resolution becomes N rounds (still
            # fine — val AUC doesn't flip meaningfully round-to-round).
            import xgboost as xgb
            from sklearn.metrics import (
                average_precision_score,
                roc_auc_score,
            )

            n_est = int(clf.get_params().get("n_estimators") or 500)
            early = int(clf.get_params().get("early_stopping_rounds") or 50)

            # Build XGBoost params dict (drop sklearn-only and fit-only keys)
            xgb_params = clf.get_xgb_params()
            # Ensure our metric list survives
            xgb_params.setdefault("eval_metric", ["auc", "aucpr"])

            # Build DMatrices (labels on all; weight on train only)
            sample_w = fit_kwargs.get("sample_weight")
            dtrain = xgb.DMatrix(X_train, label=y_train, weight=sample_w)
            eval_dmats: list[tuple[xgb.DMatrix, str]] = []
            for (X, y), idx in zip(eval_set_pairs, range(len(eval_set_pairs))):
                eval_dmats.append(
                    (xgb.DMatrix(X, label=y), name_by_idx.get(idx, f"e{idx}")),
                )

            booster = None
            best_score = float("-inf")
            best_iter = 0
            rounds_since_best = 0

            def _fit_chunks():
                nonlocal booster, best_score, best_iter, rounds_since_best
                it_done = 0
                while it_done < n_est:
                    chunk = min(xgb_eval_every, n_est - it_done)
                    booster = xgb.train(
                        xgb_params, dtrain,
                        num_boost_round=chunk,
                        xgb_model=booster,
                        verbose_eval=False,
                    )
                    it_done += chunk

                    compact_parts: list[str] = []
                    full_parts: list[str] = []
                    val_aucpr_now = None
                    for dm, name in eval_dmats:
                        y_true = np.asarray(dm.get_label())
                        y_pred = booster.predict(dm)
                        auc = float(roc_auc_score(y_true, y_pred))
                        ap = float(average_precision_score(y_true, y_pred))
                        compact_parts.append(f"{name[:2]}={auc:.3f}/{ap:.3f}")
                        full_parts.append(f"{name}-auc={auc:.4f}")
                        full_parts.append(f"{name}-aucpr={ap:.4f}")
                        if name == "val":
                            val_aucpr_now = ap

                    _live_phase(
                        f"fit XGB r{it_done}/{n_est}  " + "  ".join(compact_parts),
                    )
                    _append_iter(
                        f"XGBClassifier round {it_done}/{n_est} "
                        + ", ".join(full_parts),
                    )

                    # Early stop on val AUC-PR, same signal as our default
                    # (last eval_metric in the list).
                    if val_aucpr_now is not None:
                        if val_aucpr_now > best_score:
                            best_score = val_aucpr_now
                            best_iter = it_done
                            rounds_since_best = 0
                        else:
                            rounds_since_best += chunk
                        if rounds_since_best >= early:
                            _append_iter(
                                f"XGBClassifier early-stop at round {it_done} "
                                f"(best val-aucpr={best_score:.4f} at r{best_iter}, "
                                f"no gain for {rounds_since_best} rounds)",
                            )
                            break

            if threadpool_limits is not None and n_threads > 1:
                with threadpool_limits(limits=n_threads, user_api="openmp"):
                    _fit_chunks()
            else:
                _fit_chunks()

            # Wire the manual booster back into the sklearn wrapper. XGB 3.x
            # makes classes_ a read-only property, so we can't set it
            # directly — instead do a throw-away 1-round fit on a tiny
            # slice to populate all internal state (classes_, n_classes_,
            # _le_, feature_names_in_, etc.), then replace the booster.
            stash_n_est = int(clf.n_estimators)
            try:
                clf.set_params(n_estimators=1, early_stopping_rounds=None)
                # slice a few samples of each class so fit doesn't complain.
                cls_idx = []
                for cls in np.unique(y_train):
                    cls_idx.extend(
                        np.flatnonzero(y_train == cls)[:5].tolist()
                    )
                cls_idx = np.asarray(cls_idx)
                Xs = X_train[cls_idx] if hasattr(X_train, "shape") else np.asarray(X_train)[cls_idx]
                ys = np.asarray(y_train)[cls_idx]
                # Strip eval_set for the micro-fit; verbose=False.
                clf.fit(Xs, ys, verbose=False)
            finally:
                clf.set_params(n_estimators=stash_n_est)
            clf._Booster = booster
            # best_iteration / best_score are read-only properties in xgb
            # 3.x; skip assignment. Downstream predict_proba only needs
            # _Booster; the informational attrs are nice-to-have.
            fit_time_s = time.perf_counter() - fit_t0
            _append_iter(
                f"XGBClassifier manual-fit done: best_iter={best_iter}, "
                f"best val-aucpr={best_score:.4f}, fit={fit_time_s:.1f}s"
            )
        else:
            # Default path — sklearn fit with eval every round.
            if threadpool_limits is not None and n_threads > 1:
                with threadpool_limits(limits=n_threads, user_api="openmp"):
                    clf.fit(
                        X_train, y_train,
                        eval_set=eval_set_pairs,
                        verbose=False,
                        **fit_kwargs,
                    )
            else:
                clf.fit(
                    X_train, y_train,
                    eval_set=eval_set_pairs,
                    verbose=False,
                    **fit_kwargs,
                )
            fit_time_s = time.perf_counter() - fit_t0
        # Surface the early-stop result so the user knows whether we hit
        # the cap or stopped early on val plateau.
        try:
            best_it = getattr(clf, "best_iteration", None)
            n_cap = int(clf.get_params().get("n_estimators") or 0)
            if best_it is not None:
                _append_iter(
                    f"XGBClassifier early-stop: best_iter={best_it + 1}/{n_cap}",
                )
        except Exception:
            pass
    else:
        fit_t0 = time.perf_counter()
        clf.fit(X_train, y_train, **fit_kwargs)
        fit_time_s = time.perf_counter() - fit_t0
    y_prob = clf.predict_proba(X_val)[:, 1]

    if phase_callback:
        phase_callback("eval on val split")

    # Default threshold
    y_pred_default = (y_prob >= 0.5).astype(int)
    default_metrics = classification_metrics(y_val, y_pred_default, y_prob)

    # Calibrated threshold
    cal_threshold, cal_metrics = calibrate_threshold(
        y_val, y_prob, target_fpr=target_fpr,
    )

    # Train metrics — mirrors val metrics so the user can eyeball train
    # vs val and catch overfit at a glance. Uses the calibrated threshold
    # chosen on val, so precision/recall are on the same scale.
    try:
        y_prob_train = clf.predict_proba(X_train)[:, 1]
        train_pred = (y_prob_train >= cal_threshold).astype(int)
        train_metrics = classification_metrics(y_train, train_pred, y_prob_train)
        _append_iter(
            f"{clf_type} done: "
            f"train_auroc={train_metrics.get('auroc', 0):.4f}, "
            f"val_auroc={cal_metrics.get('auroc', 0):.4f}, "
            f"val_fpr={cal_metrics.get('fpr', 0):.4f}, "
            f"val_recall={cal_metrics.get('recall', 0):.4f}"
        )
    except Exception:
        train_metrics = {}

    # Latency estimate (single sample)
    sample = X_val[0:1]
    times = []
    for _ in range(50):
        t0 = time.perf_counter()
        clf.predict_proba(sample)
        times.append(time.perf_counter() - t0)
    latency_ms = np.mean(times) * 1000

    if phase_callback:
        phase_callback("save artifact")

    # Save artifact — ONNX classifier + JSON sidecar. No joblib.
    _artifacts_dir = artifacts_dir or ARTIFACTS_DIR
    _artifacts_dir.mkdir(parents=True, exist_ok=True)
    combo_name = _combo_name(feat_name, clf_name, hp_hash, meta_features, context_hash=context_hash)
    save_path = _artifacts_dir / f"{combo_name}.onnx"
    if save_path.exists():
        n = 1
        while (_artifacts_dir / f"{combo_name}_{n}.onnx").exists():
            n += 1
        save_path = _artifacts_dir / f"{combo_name}_{n}.onnx"

    # Provenance metadata (flows into the meta.json ``extra`` block).
    try:
        git_hash = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(Path(__file__).parent),
            text=True,
        ).strip()
    except Exception:
        git_hash = "unknown"
    provenance = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "git_hash": git_hash,
        "n_train_samples": int(X_train.shape[0]),
        "n_val_samples": int(X_val.shape[0]),
        "pipeline_version": str(PIPELINE_VERSION),
    }

    from models.artifact_io import save_artifact
    save_path = save_artifact(
        save_path,
        clf,
        feat_extra,
        pipeline_version=str(PIPELINE_VERSION),
        threshold=float(cal_threshold),
        meta_features=list(meta_features) if meta_features else None,
        n_features=int(X_train.shape[1]),
        feature=feat_name,
        classifier=clf_name,
        default_metrics=dict(default_metrics),
        cal_metrics=dict(cal_metrics),
        train_metrics=dict(train_metrics) if train_metrics else None,
        extra={"provenance": provenance},
    )
    size_bytes = os.path.getsize(save_path)

    # sha256 sidecar — carries the ONNX file hash + pipeline_version so
    # the prediction cache can validate freshness without reopening ONNX.
    import hashlib
    from models.cache.prediction import write_sidecar
    with open(save_path, "rb") as _f:
        file_hash = hashlib.sha256(_f.read()).hexdigest()
    write_sidecar(save_path, file_hash, str(PIPELINE_VERSION))

    # Threshold sweep for reporting
    sweep = threshold_sweep(y_val, y_prob)

    # Store meta_features and dimension in feat_extra so test eval can reconstruct
    enriched_extra = dict(feat_extra)
    if meta_features:
        enriched_extra["meta_features"] = meta_features
    enriched_extra["n_features"] = X_train.shape[1]

    # Feature importance
    importance = extract_feature_importance(
        clf, feat_name, feat_extra, meta_features=meta_features,
    )

    name_suffix = " +meta" if meta_features else ""
    result = {
        "name": f"{feat_name} + {clf_name}{name_suffix}",
        "feature": feat_name,
        "classifier": clf_name,
        "meta_features": meta_features or [],
        "default_metrics": default_metrics,
        "train_metrics": train_metrics,
        "cal_threshold": cal_threshold,
        "cal_metrics": cal_metrics,
        "latency_ms": latency_ms,
        "fit_time_s": fit_time_s,
        "size_bytes": size_bytes,
        "save_path": str(save_path),
        "clf": clf,
        "feat_extra": enriched_extra,
        "y_prob": y_prob,
        "sweep_data": sweep,
        "feature_importance": importance,
    }

    return result


def _enrich_provenance(
    save_path: str | Path,
    train_datasets: list[str],
    test_datasets: list[str],
    n_train: int,
    n_val: int,
):
    """Add dataset provenance to a saved artifact (ONNX+JSON sidecar)."""
    save_path = Path(save_path)
    if save_path.suffix == ".joblib":
        # Legacy artifact — keep the old joblib round-trip.
        if not save_path.exists():
            return
        artifact = joblib.load(save_path)
        prov = artifact.get("provenance", {})
        prov["training_datasets"] = train_datasets
        prov["test_datasets"] = test_datasets
        prov["n_train_total"] = n_train
        prov["n_val_total"] = n_val
        artifact["provenance"] = prov
        joblib.dump(artifact, save_path, compress=3)
        import hashlib as _h
        from models.cache.prediction import write_sidecar
        with open(save_path, "rb") as _f:
            digest = _h.sha256(_f.read()).hexdigest()
        pv = str(artifact.get("pipeline_version") or PIPELINE_VERSION)
        write_sidecar(save_path, digest, pv)
        return

    # ONNX format: enrich the meta.json sidecar. ONNX file is unchanged.
    meta_path = save_path.with_suffix(".meta.json")
    if not meta_path.exists():
        return
    import json as _json
    meta = _json.loads(meta_path.read_text(encoding="utf-8"))
    extra = meta.get("extra") or {}
    prov = extra.get("provenance", {})
    prov["training_datasets"] = list(train_datasets)
    prov["test_datasets"] = list(test_datasets)
    prov["n_train_total"] = int(n_train)
    prov["n_val_total"] = int(n_val)
    extra["provenance"] = prov
    meta["extra"] = extra
    meta_path.write_text(_json.dumps(meta, indent=2, default=str), encoding="utf-8")


def train_all(
    *,
    fast: bool = False,
    max_cores: int = 2,
    target_fpr: float | None = None,
    progress_callback=None,
    classifiers: list[str] | None = None,
    features: list[str] | None = None,
    meta_features: list[str] | None = None,
    datasets_include: list[str] | None = None,
    datasets_exclude: list[str] | None = None,
    test_datasets: list[str] | None = None,
    val_size: float = 0.2,
    max_samples: int | None = None,
    sample_seed: int = 42,
    combos: list[tuple[str, str]] | None = None,
    experiment_dir: Path | None = None,
    hyperparams: dict[str, dict] | None = None,
    cv_folds: int = 1,
    oversample: dict[str, float] | None = None,
    xgb_eval_datasets: list[str] | None = None,
    xgb_eval_every: int | None = None,
) -> dict:
    """Train all feature x classifier combinations.

    Loads training data, splits into train/val for calibration, then evaluates
    on a SEPARATE held-out test set for real generalization metrics.

    Test data comes from either:
    - ``test_datasets``: explicit list of dataset names to test on.
    - Auto: all datasets in train/ that are NOT in the training set.

    This prevents the model from being evaluated on the same distribution
    it was trained on, giving honest generalization metrics.

    Args:
        fast: Skip slow classifiers (RF, LGBM, XGB).
        max_cores: CPU limit for training.
        target_fpr: FPR target for calibration.
        progress_callback: Called with (step_name, current, total).
        classifiers: Specific classifier names to train (e.g. ["SGD", "LR"]).
            If None, uses get_classifiers(fast=fast).
        features: Specific feature builder names (e.g. ["tfidf", "hashing"]).
            If None, uses all available.
        meta_features: Meta feature names to append (e.g. ["input_length",
            "symbols_ratio"]). None means no meta features.
        datasets_include: Only load these dataset names from train/ for
            training + validation.
        datasets_exclude: Skip these dataset names from train/.
        test_datasets: Explicit list of dataset names for held-out test.
            If None, uses all datasets NOT in the training set.
        val_size: Fraction of training data for validation (default 0.2).

    Returns:
        Dict with: val_results, test_results, dataset_info.
    """
    from models.config import BENCHMARK_DATASETS, TRAIN_DIR

    apply_thread_limits(max_cores)
    apply_process_limits(max_cores)

    # Pre-combo phase emitter — surface the slow setup steps (dataset
    # inventory, data load, val split, feature build) on the live
    # display BEFORE any combo starts training, so a 30-s embedding
    # pass doesn't sit silently at "0/N" with the user wondering
    # what's happening. The ``total`` field is unused on the phase-only
    # path; total_combos isn't bound until later in this function so
    # we pass 0 as a placeholder.
    def _setup_phase(text: str) -> None:
        if progress_callback:
            progress_callback("(setup)", 0, 0, phase=text)

    # Per-phase timer. Prints each expensive step's duration so the user
    # can see where time is actually going on a cached run.
    _timings: list[tuple[str, float]] = []
    def _tick(label: str, start: float):
        dur = time.perf_counter() - start
        _timings.append((label, dur))
        print(f"  [timing] {label}: {dur:.1f}s", flush=True)

    # Determine which datasets go to training vs test. Benchmark datasets
    # (harmbench, xstest, hidden_layer, …) are ALWAYS excluded from training
    # regardless of the experiment config — they are the held-out final-judge set.
    # We only need the CSV stems here, not blocked/allowed row counts —
    # ``list_datasets`` would read every row of every CSV in TRAIN_DIR
    # and dominate setup time on multi-GB corpora.
    _setup_phase("indexing training datasets")
    _t = time.perf_counter()
    all_available = sorted(p.stem for p in TRAIN_DIR.glob("*.csv"))
    _tick("list_datasets", _t)
    benchmarks = set(BENCHMARK_DATASETS)
    skip = set(datasets_exclude or []) | benchmarks

    if datasets_include:
        train_ds = [d for d in datasets_include if d not in skip]
    else:
        train_ds = [d for d in all_available if d not in skip]

    if test_datasets:
        test_ds = test_datasets
    else:
        test_ds = [d for d in all_available if d in benchmarks]

    # Load training data
    _setup_phase(f"loading training data ({len(train_ds)} datasets)")
    _t = time.perf_counter()
    all_texts, all_labels = load_training_data(include=train_ds)
    _tick("load_training_data", _t)

    if not all_texts:
        return {"error": f"No training data found in datasets: {train_ds}"}

    # Optional stratified subsample for fast iteration. Deterministic via
    # sample_seed — same config always picks the same rows, so the TF-IDF /
    # embedding caches hit across repeated runs.
    if max_samples is not None and max_samples < len(all_texts):
        all_texts, _, all_labels, _ = train_test_split(
            all_texts, all_labels,
            train_size=max_samples,
            stratify=all_labels,
            random_state=sample_seed,
        )

    # Split into train / val
    _setup_phase(
        f"splitting train/val ({len(all_texts):,} rows, val_size={val_size})"
    )
    X_train_texts, X_val_texts, y_train_list, y_val_list = train_test_split(
        all_texts, all_labels,
        test_size=val_size,
        stratify=all_labels,
        random_state=42,
    )
    y_train = np.array(y_train_list)
    y_val = np.array(y_val_list)

    # Hard-negative upweighting. `oversample` maps CSV stem → scalar weight;
    # every row whose normalized text matches a row in one of those CSVs
    # gets that weight (vs. 1.0 default). Used to amplify a small hard-neg
    # corpus against a much larger general train set.
    train_sample_weight = None
    if oversample:
        from models.data import build_sample_weights
        train_sample_weight = build_sample_weights(X_train_texts, oversample)
        if train_sample_weight is not None:
            n_boosted = int((train_sample_weight != 1.0).sum())
            print(
                f"  [oversample] {n_boosted}/{len(X_train_texts)} train rows "
                f"matched ({', '.join(f'{k}={v}' for k, v in oversample.items())})",
                flush=True,
            )

    # Load test data from separate datasets
    _t = time.perf_counter()
    X_test_texts, y_test_list = [], []
    if test_ds:
        _setup_phase(f"loading test data ({len(test_ds)} benchmarks)")
        X_test_texts, y_test_list = load_training_data(include=test_ds)
    y_test = np.array(y_test_list) if y_test_list else np.array([])
    _tick("load_test_data", _t)

    # Narrower test set specifically for XGB's per-round eval (so early
    # stopping + live auc/aucpr reflect ONE focused benchmark, not the
    # union of all held-out suites). Falls back to the full test set.
    if xgb_eval_datasets:
        _t = time.perf_counter()
        X_xgb_eval_texts, y_xgb_eval_list = load_training_data(
            include=list(xgb_eval_datasets),
        )
        y_xgb_eval = (
            np.array(y_xgb_eval_list) if y_xgb_eval_list else np.array([])
        )
        _tick(f"load_xgb_eval_data ({','.join(xgb_eval_datasets)})", _t)
    else:
        X_xgb_eval_texts = X_test_texts
        y_xgb_eval = y_test

    # Build features — fit on train, transform val (test is transformed later).
    # Skip builds for features whose combos are ALL cached: in that case the
    # cached joblib carries its own fitted vectorizer and we can bypass the
    # expensive `fit_transform` on the training corpus entirely.
    builders = FEATURE_BUILDERS
    if features:
        builders = {k: v for k, v in builders.items() if k in features}

    # Pre-compute combo list so we can decide which features need building.
    _art_root = (experiment_dir / "artifacts") if experiment_dir else ARTIFACTS_DIR

    # Per-classifier hp hash: distinct override dict → distinct artifact
    # file, so tuning a classifier produces a new joblib alongside the
    # old one (both get evaluated in compare; best wins).
    hp = hyperparams or {}
    hp_hash_by_clf: dict[str, str | None] = {
        name: _hp_hash(v) for name, v in hp.items()
    }
    # Context hash: encodes the embedding backbone + training corpus, so
    # swapping model2vec_model or changing train_datasets produces a new
    # filename across every combo (old joblibs stay on disk → compare).
    context_hash = _context_hash(
        os.environ.get("MODEL2VEC_MODEL"),
        train_ds,
        oversample,
    )

    def _is_cached(feat_name: str, clf_name: str) -> bool:
        base = _combo_name(
            feat_name, clf_name,
            hp_hash_by_clf.get(clf_name), meta_features,
            context_hash=context_hash,
        )
        # Accept either an ONNX artifact (new) or a legacy joblib.
        for ext in (".onnx", ".joblib"):
            jp = _art_root / f"{base}{ext}"
            if not jp.exists():
                continue
            try:
                from models.cache.prediction import _read_sidecar
                _sha, pv = _read_sidecar(jp)
                if pv is not None:
                    if str(pv) == str(PIPELINE_VERSION):
                        return True
                    continue
            except Exception:
                pass
            try:
                from models.artifact_io import load_artifact
                a = load_artifact(jp)
                if str(a.get("pipeline_version", "")) == str(PIPELINE_VERSION):
                    return True
            except Exception:
                pass
        return False

    if combos:
        requested_combos = list(combos)
    else:
        requested_combos = [
            (f, c) for f in builders for c in (classifiers or [])
        ]

    # For each feature, check whether ALL combos using it are already cached.
    features_needing_build = set()
    for f, c in requested_combos:
        if not _is_cached(f, c):
            features_needing_build.add(f)
    skipped_features = [f for f in builders if f not in features_needing_build]

    feature_sets = {}
    for feat_name, builder in builders.items():
        if feat_name not in features_needing_build:
            continue
        _setup_phase(
            f"building features [{feat_name}] on {len(X_train_texts):,} train rows"
        )
        _t = time.perf_counter()
        result = builder(X_train_texts, X_val_texts)
        _tick(f"build_feature[{feat_name}]", _t)
        if result[0] is not None:
            feature_sets[feat_name] = result
    if skipped_features:
        print(
            f"  [timing] skipped feature-build for: {', '.join(skipped_features)} "
            f"(all combos cached — joblibs carry their own vectorizers)",
            flush=True,
        )

    # Resolve classifiers. Per-experiment `[hyperparams.<CLF>]` blocks
    # override factory defaults. (`hp` / `hp_hash_by_clf` are built
    # earlier, above `_is_cached`.)
    if classifiers:
        from models.classifiers import CLASSIFIER_FACTORIES
        clf_dict = {}
        for name in classifiers:
            factory = CLASSIFIER_FACTORIES.get(name)
            if factory:
                extra = dict(hp.get(name, {}))
                try:
                    clf_obj = factory(max_cores=max_cores, **extra)
                except TypeError as e:
                    raise TypeError(
                        f"[hyperparams.{name}] contains an unknown kwarg: {e}",
                    ) from e
                if clf_obj is not None:
                    clf_dict[name] = clf_obj
    else:
        clf_dict = get_classifiers(fast=fast, max_cores=max_cores)

    # Combo selection. If the config pins specific (feature, classifier)
    # pairs, use them directly — the matrix cross product is skipped.
    # Otherwise, iterate features × classifiers and drop incompatible
    # combos via the blocklist (dense-only classifier on sparse input,
    # non-negative classifier on bipolar embeddings, etc.).
    from models.classifiers import CLASSIFIER_FEATURE_BLOCKLIST

    # Accept a combo if its feature is either built OR cached (the cached
    # joblib's own vectorizer can transform val texts without a pre-built
    # feature_set).
    available_features = set(feature_sets) | set(skipped_features)
    if combos:
        compatible_combos: list[tuple[str, str]] = []
        for feat_name, clf_name in combos:
            if feat_name not in available_features:
                continue
            if clf_name not in clf_dict:
                continue
            if feat_name in CLASSIFIER_FEATURE_BLOCKLIST.get(clf_name, set()):
                continue
            compatible_combos.append((feat_name, clf_name))
    else:
        compatible_combos = []
        for feat_name in available_features:
            for clf_name in clf_dict:
                if feat_name in CLASSIFIER_FEATURE_BLOCKLIST.get(clf_name, set()):
                    continue
                compatible_combos.append((feat_name, clf_name))

    val_results = []
    total_combos = len(compatible_combos)
    current = 0
    _combo_loop_t = time.perf_counter()

    n_train_mal = int(y_train.sum())
    n_train_ben = len(y_train) - n_train_mal

    from sklearn.base import clone

    train_errors: list[dict] = []
    for feat_name, clf_name in compatible_combos:
        if feat_name in feature_sets:
            X_tr, X_va, feat_extra = feature_sets[feat_name]
        else:
            # Feature was skip-built because all combos for it are cached.
            # train_single handles X_tr=None / X_va=None by loading the
            # cached artifact and transforming val_texts directly.
            X_tr, X_va, feat_extra = None, None, {}
        clf_template = clf_dict[clf_name]
        clf = clone(clf_template)

        current += 1
        meta_label = " +meta" if meta_features else ""
        step_name = f"{feat_name} + {clf_name}{meta_label}"
        if progress_callback:
            progress_callback(step_name, current, total_combos)

        _art_dir = (experiment_dir / "artifacts") if experiment_dir else None
        try:
            result = train_single(
                feat_name, clf_name, clf,
                X_tr, y_train, X_va, y_val,
                feat_extra,
                target_fpr=target_fpr,
                meta_features=meta_features,
                train_texts=X_train_texts,
                val_texts=X_val_texts,
                # Per-round XGB test eval — narrowed to xgb_eval_datasets
                # when set, else falls back to the full test set.
                test_texts=X_xgb_eval_texts if X_xgb_eval_texts else None,
                y_test=y_xgb_eval if y_xgb_eval.size > 0 else None,
                artifacts_dir=_art_dir,
                hp_hash=hp_hash_by_clf.get(clf_name),
                context_hash=context_hash,
                sample_weight=train_sample_weight,
                xgb_eval_every=xgb_eval_every,
                phase_callback=(
                    (lambda p: progress_callback(step_name, current, total_combos, phase=p))
                    if progress_callback else None
                ),
            )
            if result.get("save_path"):
                _enrich_provenance(
                    result["save_path"], train_ds, test_ds,
                    len(X_train_texts), len(X_val_texts),
                )
            # Test-set scoring so train/val/test numbers appear side-by-side
            # in the live display.
            if len(X_test_texts) > 0 and y_test.size > 0:
                try:
                    from models.features import transform_texts
                    X_test = transform_texts(X_test_texts, result["feat_extra"])
                    y_prob_test = result["clf"].predict_proba(X_test)[:, 1]
                    thr = result.get("cal_threshold", 0.5)
                    test_pred = (y_prob_test >= thr).astype(int)
                    test_m = classification_metrics(y_test, test_pred, y_prob_test)
                    result["test_metrics"] = test_m
                    try:
                        from models.cli.console import push_log_line
                        push_log_line(
                            f"iter | {clf_name} test: "
                            f"auroc={test_m.get('auroc', 0):.4f}, "
                            f"fpr={test_m.get('fpr', 0):.4f}, "
                            f"recall={test_m.get('recall', 0):.4f}",
                        )
                    except Exception:
                        pass
                except Exception as _e:
                    result["test_metrics"] = {"error": str(_e)}
            val_results.append(result)
            if progress_callback:
                progress_callback(step_name, current, total_combos, result=result)
        except Exception as e:
            import traceback
            train_errors.append({
                "combo": step_name,
                "feature": feat_name,
                "classifier": clf_name,
                "error": repr(e),
                "traceback": traceback.format_exc(),
            })
            continue

    _tick("combo_loop (all combos)", _combo_loop_t)

    # Optional k-fold CV for stability estimates. Lightweight: refits each
    # feature builder + classifier per fold, records AUROC only; does NOT
    # retrain the saved artifact (that already exists from the primary
    # 80/20 split above). Annotates each val_result with cv_auroc_mean/std.
    if cv_folds > 1:
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import StratifiedKFold

        all_texts_arr = np.array(all_texts, dtype=object)
        all_labels_arr = np.array(all_labels)
        skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)

        fold_aurocs: dict[tuple[str, str], list[float]] = {
            (r["feature"], r["classifier"]): [] for r in val_results
        }
        for fold_i, (tr_idx, va_idx) in enumerate(skf.split(all_texts_arr, all_labels_arr)):
            f_tr_texts = all_texts_arr[tr_idx].tolist()
            f_va_texts = all_texts_arr[va_idx].tolist()
            f_y_tr = all_labels_arr[tr_idx]
            f_y_va = all_labels_arr[va_idx]

            f_features: dict[str, tuple] = {}
            for name, builder in builders.items():
                r = builder(f_tr_texts, f_va_texts)
                if r[0] is not None:
                    f_features[name] = r

            for feat_name, clf_name in compatible_combos:
                if feat_name not in f_features:
                    continue
                X_tr, X_va, _fe = f_features[feat_name]
                if meta_features:
                    pp_tr = preprocess_texts(f_tr_texts)
                    pp_va = preprocess_texts(f_va_texts)
                    X_tr = append_meta_features(X_tr, pp_tr, meta_features)
                    X_va = append_meta_features(X_va, pp_va, meta_features)
                n_pos = int((f_y_tr == 1).sum())
                n_neg = len(f_y_tr) - n_pos
                spw = n_neg / n_pos if n_pos > 0 else 1.0
                clf = clone(clf_dict[clf_name])
                if type(clf).__name__ in ("LGBMClassifier", "XGBClassifier"):
                    clf.set_params(scale_pos_weight=spw)
                try:
                    clf.fit(X_tr, f_y_tr)
                    if hasattr(clf, "predict_proba"):
                        p = clf.predict_proba(X_va)[:, 1]
                    elif hasattr(clf, "decision_function"):
                        p = clf.decision_function(X_va)
                    else:
                        p = clf.predict(X_va).astype(float)
                    if len(np.unique(f_y_va)) > 1:
                        fold_aurocs[(feat_name, clf_name)].append(
                            float(roc_auc_score(f_y_va, p)),
                        )
                except Exception:
                    pass

        for r in val_results:
            aurocs = fold_aurocs.get((r["feature"], r["classifier"]), [])
            if aurocs:
                r["cv_auroc_mean"] = float(np.mean(aurocs))
                r["cv_auroc_std"] = float(np.std(aurocs, ddof=1)) if len(aurocs) > 1 else 0.0
                r["cv_folds"] = cv_folds

    # NOTE: test-set eval lives in models.eval.compare (benchmark-level,
    # with ROC chart + VG + controls-core head-to-head). Running it here
    # too would double the cost on the same texts for no new information.

    return {
        "val_results": val_results,
        "y_val": y_val,  # needed for stacking meta-learner training
        "train_errors": train_errors,
        "train_datasets": train_ds,
        "test_datasets": test_ds,
        "dataset_info": {
            "train": {
                "total": len(X_train_texts),
                "malicious": n_train_mal,
                "benign": n_train_ben,
            },
            "validation": {
                "total": len(X_val_texts),
                "malicious": int(y_val.sum()),
                "benign": int((y_val == 0).sum()),
            },
            "test": {
                "total": len(X_test_texts),
                "malicious": int(y_test.sum()) if len(y_test) else 0,
                "benign": int((y_test == 0).sum()) if len(y_test) else 0,
            },
        },
        "total_samples": len(all_texts) + len(X_test_texts),
    }

"""artifact_io.py - ONNX-only save/load for trained combos.

Artifact layout:

    <stem>.onnx          - classifier (XGB / LGBM) converted to ONNX
    <stem>.meta.json     - pipeline metadata + feature-pipeline state

No joblib, no pickle. The feature pipeline's state is JSON-serialized so
every element of a saved artifact is inspectable and portable.

Supported features:
    tfidf         - sklearn TfidfVectorizer (char_wb n-grams)
    bm25          - our BM25Vectorizer
    bm25_anchor   - our BM25AnchorFeaturizer
    model2vec     - _OnnxEmbedder (stores resource paths only)
    hashing       - sklearn HashingVectorizer (stateless, just config)

Backward compat: ``load_artifact`` still handles legacy ``.joblib``
artifacts by delegating to joblib when the file suffix is ``.joblib``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

# ``scipy.sparse`` is heavy (~1.8 s cold-load) and only needed when
# materialising a TF-IDF feature pipeline back to a CSR matrix.
# Importing it lazily inside the consumers keeps the module-level
# import cheap.


# ── Save: classifier → ONNX ──────────────────────────────────────────────────


def _clf_to_onnx_bytes(clf, n_features: int) -> bytes:
    """Convert a fitted classifier to ONNX serialized bytes."""
    cls_name = type(clf).__name__
    if cls_name == "XGBClassifier":
        from onnxmltools.convert import convert_xgboost
        from onnxmltools.convert.common.data_types import FloatTensorType

        model = convert_xgboost(
            clf,
            initial_types=[("input", FloatTensorType([None, n_features]))],
        )
        return model.SerializeToString()
    if cls_name == "LGBMClassifier":
        from onnxmltools.convert import convert_lightgbm
        from onnxmltools.convert.common.data_types import FloatTensorType

        model = convert_lightgbm(
            clf,
            initial_types=[("input", FloatTensorType([None, n_features]))],
            zipmap=False,
        )
        return model.SerializeToString()
    raise NotImplementedError(
        f"ONNX export not implemented for classifier type {cls_name!r}. "
        f"Add a converter in models/artifact_io.py._clf_to_onnx_bytes.",
    )


# ── Save/load: feature pipeline state ─────────────────────────────────────────


def _serialize_feat_extra(feat_extra: dict) -> dict:
    """JSON-safe dump of the vectorizer/encoder state carried in feat_extra.

    Returns a `{'type': <tag>, ...state}` dict. Unknown feature types
    raise NotImplementedError so we never silently save something we
    can't reload.
    """
    if not feat_extra:
        return {"type": "empty"}

    # model2vec path — feat_extra has `encode_fn` (bound method on _OnnxEmbedder)
    encode_fn = feat_extra.get("encode_fn")
    if encode_fn is not None and hasattr(encode_fn, "__self__"):
        ob = encode_fn.__self__
        if hasattr(ob, "onnx_path") and hasattr(ob, "tokenizer_path"):
            return {
                "type": "onnx_embedder",
                "onnx_path": ob.onnx_path,
                "tokenizer_path": ob.tokenizer_path,
                "model_name": feat_extra.get("model_name"),
            }

    vec = feat_extra.get("vectorizer")
    if vec is None:
        return {"type": "empty"}

    cls_name = type(vec).__name__

    if cls_name == "TfidfVectorizer":
        return {
            "type": "tfidf",
            # Cast values to plain Python int — CountVectorizer emits
            # numpy.int64, which json.dumps wouldn't preserve as int.
            "vocabulary_": {k: int(v) for k, v in vec.vocabulary_.items()},
            "idf_": vec.idf_.tolist() if hasattr(vec, "idf_") else None,
            "ngram_range": list(vec.ngram_range),
            "analyzer": vec.analyzer,
            "sublinear_tf": bool(vec.sublinear_tf),
            "min_df": int(vec.min_df) if isinstance(vec.min_df, int) else vec.min_df,
            "max_features": vec.max_features,
        }

    if cls_name == "BM25Vectorizer":
        return {
            "type": "bm25",
            "vocabulary_": {k: int(v) for k, v in vec._cv.vocabulary_.items()},
            "idf": vec.idf.tolist() if vec.idf is not None else None,
            "avgdl": float(vec.avgdl),
            "k1": float(vec.k1),
            "b": float(vec.b),
            "ngram_range": list(vec._cv.ngram_range),
            "analyzer": vec._cv.analyzer,
            "min_df": int(vec._cv.min_df) if isinstance(vec._cv.min_df, int) else vec._cv.min_df,
            "max_features": vec._cv.max_features,
        }

    if cls_name == "BM25AnchorFeaturizer":
        w = vec._anchor_weights_T  # (vocab, n_anchors) csr
        return {
            "type": "bm25_anchor",
            "vocabulary_": {k: int(v) for k, v in vec._cv.vocabulary_.items()},
            "anchor_weights": {
                "data": w.data.tolist(),
                "indices": [int(x) for x in w.indices],
                "indptr": [int(x) for x in w.indptr],
                "shape": [int(x) for x in w.shape],
            },
            "n_anchors": int(vec.n_anchors),
            "k1": float(vec.k1),
            "b": float(vec.b),
            "ngram_range": list(vec._cv.ngram_range),
            "analyzer": vec._cv.analyzer,
        }

    if cls_name == "HashingVectorizer":
        return {
            "type": "hashing",
            "ngram_range": list(vec.ngram_range),
            "analyzer": vec.analyzer,
            "n_features": int(vec.n_features),
        }

    raise NotImplementedError(
        f"No JSON serializer for vectorizer type {cls_name!r}. "
        f"Add one in models/artifact_io.py._serialize_feat_extra.",
    )


def _deserialize_feat_extra(state: dict) -> dict:
    """Reconstruct feat_extra-shaped dict from a serialized state."""
    t = (state or {}).get("type") or "empty"

    if t == "empty":
        return {}

    if t == "onnx_embedder":
        from models.features import _OnnxEmbedder
        emb = _OnnxEmbedder(state["onnx_path"], state["tokenizer_path"])
        return {
            "model_name": state.get("model_name"),
            "encode_fn": emb.encode,
        }

    if t == "tfidf":
        from sklearn.feature_extraction.text import TfidfVectorizer

        vec = TfidfVectorizer(
            analyzer=state.get("analyzer", "char_wb"),
            ngram_range=tuple(state["ngram_range"]),
            sublinear_tf=state.get("sublinear_tf", True),
            min_df=state.get("min_df", 2),
            max_features=state.get("max_features"),
            vocabulary=state["vocabulary_"],
        )
        # Touch internal state so .transform works without re-fit.
        # TfidfVectorizer delegates to TfidfTransformer for IDF; we
        # rebuild that transformer and mount it.
        from scipy import sparse
        from sklearn.feature_extraction.text import TfidfTransformer
        tt = TfidfTransformer(sublinear_tf=state.get("sublinear_tf", True))
        idf = np.asarray(state["idf_"], dtype=np.float64)
        tt._idf_diag = sparse.diags(idf, offsets=0, shape=(len(idf), len(idf)), format="csr")
        tt.idf_ = idf
        vec._tfidf = tt
        vec.fixed_vocabulary_ = True
        vec._validate_vocabulary()
        return {"vectorizer": vec}

    if t == "bm25":
        from models.features import BM25Vectorizer

        vec = BM25Vectorizer(
            k1=state["k1"],
            b=state["b"],
            analyzer=state.get("analyzer", "char_wb"),
            ngram_range=tuple(state["ngram_range"]),
            min_df=state.get("min_df", 2),
            max_features=state.get("max_features"),
        )
        vec.idf = np.asarray(state["idf"], dtype=np.float32)
        vec.avgdl = float(state["avgdl"])
        # Prime the underlying CountVectorizer with the saved vocabulary
        # so .transform doesn't need fit.
        vec._cv.vocabulary = state["vocabulary_"]
        vec._cv.vocabulary_ = state["vocabulary_"]
        vec._cv.fixed_vocabulary_ = True
        vec._cv._validate_vocabulary()
        return {"vectorizer": vec}

    if t == "bm25_anchor":
        from models.features import BM25AnchorFeaturizer

        vec = BM25AnchorFeaturizer(
            n_anchors=state["n_anchors"],
            k1=state["k1"],
            b=state["b"],
            analyzer=state.get("analyzer", "char_wb"),
            ngram_range=tuple(state["ngram_range"]),
        )
        from scipy import sparse
        w = state["anchor_weights"]
        vec._anchor_weights_T = sparse.csr_matrix(
            (
                np.asarray(w["data"], dtype=np.float32),
                np.asarray(w["indices"], dtype=np.int32),
                np.asarray(w["indptr"], dtype=np.int32),
            ),
            shape=tuple(w["shape"]),
        )
        vec._cv.vocabulary = state["vocabulary_"]
        vec._cv.vocabulary_ = state["vocabulary_"]
        vec._cv.fixed_vocabulary_ = True
        vec._cv._validate_vocabulary()
        return {"vectorizer": vec}

    if t == "hashing":
        from sklearn.feature_extraction.text import HashingVectorizer

        vec = HashingVectorizer(
            analyzer=state.get("analyzer", "char_wb"),
            ngram_range=tuple(state["ngram_range"]),
            n_features=state["n_features"],
        )
        return {"vectorizer": vec}

    raise NotImplementedError(f"No deserializer for vectorizer type {t!r}.")


# ── ONNX classifier wrapper ───────────────────────────────────────────────────


class OnnxClassifier:
    """Thin wrapper exposing ``predict_proba`` over an ONNX InferenceSession.

    Matches the sklearn ``predict_proba`` contract (returns ``(n, 2)``
    float array) so existing code paths work unchanged.
    """

    def __init__(self, onnx_path: str | Path):
        import onnxruntime as ort

        sess_opts = ort.SessionOptions()
        sess_opts.log_severity_level = 3
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name
        self._output_names = [o.name for o in self._session.get_outputs()]

    def predict_proba(self, X) -> np.ndarray:
        dense = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
        if dense.dtype != np.float32:
            dense = dense.astype(np.float32)
        out = self._session.run(None, {self._input_name: dense})
        # XGB/LGBM converters emit either (labels, probs_tensor) or
        # (labels, list_of_dicts). Handle both.
        probs = out[1] if len(out) > 1 else out[0]
        if isinstance(probs, list) and probs and isinstance(probs[0], dict):
            n = len(probs)
            arr = np.zeros((n, 2), dtype=np.float32)
            for i, d in enumerate(probs):
                p1 = float(d.get(1, 0.0))
                arr[i, 1] = p1
                arr[i, 0] = 1.0 - p1
            return arr
        return np.asarray(probs, dtype=np.float32)

    def predict(self, X) -> np.ndarray:
        p = self.predict_proba(X)
        return (p[:, 1] >= 0.5).astype(np.int32)


# ── Public save/load API ──────────────────────────────────────────────────────


def save_artifact(
    save_path: Path,
    clf,
    feat_extra: dict,
    *,
    pipeline_version: str,
    threshold: float,
    meta_features: list[str] | None,
    n_features: int,
    feature: str,
    classifier: str,
    default_metrics: dict | None = None,
    cal_metrics: dict | None = None,
    train_metrics: dict | None = None,
    extra: dict | None = None,
) -> Path:
    """Write classifier as ONNX + sidecar JSON. Returns ONNX file path.

    save_path is a hint — we always use its stem and swap the suffix to
    .onnx so callers can pass a legacy-style .joblib path without code
    changes.
    """
    stem = save_path.with_suffix("")
    onnx_path = stem.with_suffix(".onnx")
    meta_path = stem.with_suffix(".meta.json")

    onnx_bytes = _clf_to_onnx_bytes(clf, n_features=n_features)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    onnx_path.write_bytes(onnx_bytes)
    onnx_sha = hashlib.sha256(onnx_bytes).hexdigest()

    vec_state = _serialize_feat_extra(feat_extra)

    meta: dict[str, Any] = {
        "pipeline_version": pipeline_version,
        "feature": feature,
        "classifier": classifier,
        "threshold": float(threshold),
        "meta_features": list(meta_features or []),
        "n_features": int(n_features),
        "vectorizer_state": vec_state,
        "onnx_sha256": onnx_sha,
        "default_metrics": default_metrics or {},
        "cal_metrics": cal_metrics or {},
        "train_metrics": train_metrics or {},
    }
    if extra:
        meta["extra"] = extra

    meta_path.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return onnx_path


def load_artifact(path: Path) -> dict:
    """Load an ONNX+JSON artifact (or a legacy joblib) as a dict-shaped
    object compatible with the old joblib contract used by
    ``eval.ml.predict_proba`` and friends.
    """
    p = Path(path)
    # Backward compat: old .joblib artifacts.
    if p.suffix == ".joblib":
        import joblib
        return joblib.load(p)

    stem = p.with_suffix("")
    onnx_path = stem.with_suffix(".onnx")
    meta_path = stem.with_suffix(".meta.json")
    if not onnx_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Missing ONNX artifact pair for stem {stem}. "
            f"Expected {onnx_path.name} and {meta_path.name}.",
        )

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    feat_extra = _deserialize_feat_extra(meta.get("vectorizer_state") or {})
    # Propagate meta-feature list so transform_texts appends them.
    if meta.get("meta_features"):
        feat_extra["meta_features"] = list(meta["meta_features"])
    feat_extra["n_features"] = int(meta.get("n_features", 0))

    clf = OnnxClassifier(onnx_path)

    return {
        "clf_model": clf,
        **feat_extra,
        "threshold": float(meta.get("threshold", 0.5)),
        "cal_threshold": float(meta.get("threshold", 0.5)),
        "meta_features": list(meta.get("meta_features") or []),
        "n_features": int(meta.get("n_features", 0)),
        "pipeline_version": str(meta.get("pipeline_version", "")),
        "feature": meta.get("feature"),
        "classifier": meta.get("classifier"),
        "default_metrics": meta.get("default_metrics") or {},
        "cal_metrics": meta.get("cal_metrics") or {},
        "train_metrics": meta.get("train_metrics") or {},
        "onnx_path": str(onnx_path),
    }


def glob_artifacts(
    directory: Path, prefix: str = "", *, include_legacy: bool = True,
) -> list[Path]:
    """Return ONNX artifacts (and optionally legacy joblibs) under dir.

    Prefers .onnx when both formats share a stem.
    """
    d = Path(directory)
    if not d.is_dir():
        return []
    pattern = f"{prefix}*" if prefix else "*"
    onnx = {p.stem: p for p in d.glob(f"{pattern}.onnx")}
    if not include_legacy:
        return sorted(onnx.values())
    joblibs = [p for p in d.glob(f"{pattern}.joblib") if p.stem not in onnx]
    return sorted([*onnx.values(), *joblibs])

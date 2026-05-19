"""features.py — Unified feature extraction.

Single implementation of all feature extractors. Used by both training and evaluation.
"""

from __future__ import annotations

import re
import unicodedata

import numpy as np
from scipy import sparse


# ── Pipeline version ─────────────────────────────────────────────────────────
# Auto-derived from a hash of the preprocessing + feature-builder surface.
# If `preprocess_text`'s bytecode OR the sorted tuple of builder names
# changes, the version flips — and stale artifacts (which record their
# pipeline_version at save time) fail the match check in trainer cache +
# eval/ml load. No manual bump needed.
def _compute_pipeline_version() -> str:
    import hashlib
    # Resolve late to avoid forward-reference issues at module load.
    import sys as _sys
    module = _sys.modules.get(__name__)
    fn_bytecode = b""
    if module and hasattr(module, "preprocess_text"):
        fn_bytecode = module.preprocess_text.__code__.co_code
    # Builder names — resolved from FEATURE_BUILDERS declared below.
    builder_keys = tuple(sorted(
        getattr(module, "FEATURE_BUILDERS", {}).keys()
    )) if module else ()
    h = hashlib.blake2b(digest_size=6)
    h.update(fn_bytecode)
    h.update(repr(builder_keys).encode())
    return h.hexdigest()


# Populated after FEATURE_BUILDERS is defined at module bottom.
PIPELINE_VERSION: str = "pending"

# Keys from an artifact dict that are needed by transform_texts.
# Used everywhere that builds feat_extra from a loaded model.
FEAT_EXTRA_KEYS = frozenset({
    "vectorizer", "union", "model_name", "model_name_relative", "encode_fn",
    "meta_features", "n_features", "stacked", "finetuned",
    "lsa", "svd",
})


# ── Text preprocessing ───────────────────────────────────────────────────────

# Characters used for adversarial evasion: zero-width spaces, joiners,
# RTL/LTR overrides, soft hyphens, BOM, variation selectors.
_INVISIBLE_RE = re.compile(
    "[\u200b\u200c\u200d\u200e\u200f\u2060\u2061\u2062\u2063\u2064"
    "\ufeff\u00ad\ufe00-\ufe0f\U000e0001-\U000e007f]"
)
_MULTI_WS_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def preprocess_text(text: str) -> str:
    """Normalize text before feature extraction.

    Applied to all inputs before TF-IDF, hashing, or embeddings.
    Designed for adversarial robustness in security classification:

    1. Unicode NFKC normalization — collapses homoglyphs and compatibility
       chars (e.g. fullwidth latin, ligatures, circled digits).
    2. Invisible character removal — strips zero-width spaces, joiners,
       RTL/LTR overrides, soft hyphens that attackers inject.
    3. Whitespace normalization — collapses runs of spaces/tabs to single
       space, caps consecutive newlines at 2.
    4. Strip — removes leading/trailing whitespace.
    """
    # NFKC: maps homoglyphs to canonical form
    text = unicodedata.normalize("NFKC", text)
    # Strip invisible/control chars used for evasion
    text = _INVISIBLE_RE.sub("", text)
    # Collapse whitespace
    text = _MULTI_WS_RE.sub(" ", text)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def preprocess_texts(texts: list[str]) -> list[str]:
    """Apply preprocessing to a batch of texts."""
    return [preprocess_text(t) for t in texts]


# ── TF-IDF (character n-grams) ────────────────────────────────────────────────


def build_tfidf(
    train_texts: list[str],
    val_texts: list[str],
    *,
    ngram_range: tuple[int, int] = (3, 5),
    max_features: int = 20_000,
    min_df: int = 3,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix, dict]:
    """TF-IDF with character n-grams.

    Defaults (max_features=20K, min_df=3) chosen from our empirical
    XGB-fit-speed vs AUC tradeoff: 20K features hit the knee — wider is
    ~5x slower for marginal signal gain on char-n-gram inputs.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    from models.cache import tfidf as tfidf_cache

    train_texts = preprocess_texts(train_texts)
    val_texts = preprocess_texts(val_texts)

    config = {
        "analyzer": "char_wb",
        "ngram_range": list(ngram_range),
        "max_features": max_features,
        "sublinear_tf": True,
        "min_df": min_df,
    }
    cached = tfidf_cache.load("tfidf", train_texts, val_texts, config)
    if cached is not None:
        return cached["X_train"], cached["X_val"], {"vectorizer": cached["vectorizer"]}

    tfidf = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=ngram_range,
        max_features=max_features,
        sublinear_tf=True,
        min_df=min_df,
    )
    X_train = tfidf.fit_transform(train_texts)
    X_val = tfidf.transform(val_texts)
    tfidf_cache.save(
        "tfidf",
        train_texts,
        val_texts,
        config,
        {"vectorizer": tfidf, "X_train": X_train, "X_val": X_val},
    )
    return X_train, X_val, {"vectorizer": tfidf}


# ── BM25 weighted term vector (Okapi BM25) ────────────────────────────────────
#
# Two flavors, both exposed as feature builders:
#   build_bm25         — sparse (n, vocab) BM25-weighted term matrix. Same
#                        decision surface as TF-IDF but with explicit TF
#                        saturation (k1) and document-length normalization (b).
#   build_bm25_anchor  — dense (n, n_anchors) matrix of BM25 retrieval scores
#                        against a fixed set of anchor documents sampled
#                        from the training pool. Features are "how similar
#                        is this doc to each of the N anchors" — a document-
#                        similarity representation that tree models can
#                        partition well.


def _bm25_weights(
    counts: sparse.csr_matrix,
    idf: np.ndarray,
    doc_lens: np.ndarray,
    avgdl: float,
    k1: float,
    b: float,
) -> sparse.csr_matrix:
    """Apply BM25 formula to a (docs, terms) count matrix."""
    norm = (1.0 - b + b * doc_lens / max(avgdl, 1e-9)).astype(np.float32)
    coo = counts.tocoo()
    tf = coo.data.astype(np.float32)
    numer = tf * (k1 + 1.0) * idf[coo.col]
    denom = tf + k1 * norm[coo.row]
    weights = numer / np.maximum(denom, 1e-9)
    return sparse.csr_matrix(
        (weights, (coo.row, coo.col)),
        shape=counts.shape,
        dtype=np.float32,
    ).tocsr()


class BM25Vectorizer:
    """sklearn-like vectorizer that emits BM25 weights in a sparse matrix.

    Drop-in replacement for TfidfVectorizer wherever the consumer treats
    it as a .transform() vectorizer.
    """

    def __init__(
        self,
        *,
        k1: float = 1.5,
        b: float = 0.75,
        analyzer: str = "char_wb",
        ngram_range: tuple[int, int] = (3, 5),
        max_features: int = 100_000,
        min_df: int = 2,
    ):
        from sklearn.feature_extraction.text import CountVectorizer

        self.k1 = k1
        self.b = b
        self._cv = CountVectorizer(
            analyzer=analyzer,
            ngram_range=ngram_range,
            max_features=max_features,
            min_df=min_df,
        )
        self.idf: np.ndarray | None = None
        self.avgdl: float = 0.0

    def fit(self, texts: list[str]) -> "BM25Vectorizer":
        counts = self._cv.fit_transform(texts)
        doc_lens = np.asarray(counts.sum(axis=1)).ravel().astype(np.float32)
        self.avgdl = float(doc_lens.mean()) if len(doc_lens) else 0.0
        df = np.asarray((counts > 0).sum(axis=0)).ravel().astype(np.float32)
        n_docs = counts.shape[0]
        self.idf = np.log((n_docs - df + 0.5) / (df + 0.5) + 1.0).astype(np.float32)
        return self

    def fit_transform(self, texts: list[str]) -> sparse.csr_matrix:
        self.fit(texts)
        return self.transform(texts)

    def transform(self, texts: list[str]) -> sparse.csr_matrix:
        counts = self._cv.transform(texts)
        doc_lens = np.asarray(counts.sum(axis=1)).ravel().astype(np.float32)
        return _bm25_weights(
            counts, self.idf, doc_lens, self.avgdl, self.k1, self.b,
        )


class BM25AnchorFeaturizer:
    """Emit (n_docs, n_anchors) BM25 retrieval scores against anchor docs.

    Anchors are a random sample from the training pool, treated as the
    retrieval corpus. For each query doc, we compute its BM25 score
    against every anchor. Features are dense and interpretable as
    "similarity to exemplar N."

    Anchor selection is unsupervised (random) to keep the builder
    signature compatible with the trainer's unlabelled feature-builder
    contract. Label-balanced anchor selection could come later.
    """

    def __init__(
        self,
        *,
        n_anchors: int = 200,
        k1: float = 1.5,
        b: float = 0.75,
        analyzer: str = "char_wb",
        ngram_range: tuple[int, int] = (3, 5),
        seed: int = 42,
    ):
        from sklearn.feature_extraction.text import CountVectorizer

        self.n_anchors = n_anchors
        self.k1 = k1
        self.b = b
        self.seed = seed
        self._cv = CountVectorizer(
            analyzer=analyzer,
            ngram_range=ngram_range,
            min_df=1,
        )
        self.anchor_texts: list[str] = []
        self._anchor_weights_T: sparse.csr_matrix | None = None

    def fit(self, texts: list[str]) -> "BM25AnchorFeaturizer":
        rng = np.random.default_rng(self.seed)
        n = min(self.n_anchors, len(texts))
        if n == 0:
            raise ValueError("BM25AnchorFeaturizer: empty training set.")
        idx = rng.choice(len(texts), size=n, replace=False)
        self.anchor_texts = [texts[int(i)] for i in idx]

        anchor_counts = self._cv.fit_transform(self.anchor_texts)
        anchor_lens = np.asarray(anchor_counts.sum(axis=1)).ravel().astype(np.float32)
        avgdl = float(anchor_lens.mean()) if len(anchor_lens) else 0.0
        df = np.asarray((anchor_counts > 0).sum(axis=0)).ravel().astype(np.float32)
        n_anchors = anchor_counts.shape[0]
        idf = np.log((n_anchors - df + 0.5) / (df + 0.5) + 1.0).astype(np.float32)

        # Precompute per-(anchor, term) BM25 weights, then transpose so we
        # can score a batch of queries via (n_q, m) @ (m, n_anchors).
        per_anchor = _bm25_weights(anchor_counts, idf, anchor_lens, avgdl, self.k1, self.b)
        self._anchor_weights_T = per_anchor.T.tocsr()
        return self

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        self.fit(texts)
        return self.transform(texts)

    def transform(self, texts: list[str]) -> np.ndarray:
        counts = self._cv.transform(texts)
        # Binary query presence — each term that appears in the query
        # contributes its weight in each anchor regardless of repetition.
        query_binary = (counts > 0).astype(np.float32)
        scores = query_binary @ self._anchor_weights_T
        return np.asarray(scores.todense(), dtype=np.float32)


def build_bm25(
    train_texts: list[str],
    val_texts: list[str],
    *,
    k1: float = 1.5,
    b: float = 0.75,
    ngram_range: tuple[int, int] = (3, 5),
    max_features: int = 20_000,
    min_df: int = 3,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix, dict]:
    """BM25-weighted sparse term vectors (approach 1).

    Defaults match build_tfidf's new narrower vocab — same empirical
    fit-speed / AUC tradeoff, same char n-gram head distribution.
    """
    train_texts = preprocess_texts(train_texts)
    val_texts = preprocess_texts(val_texts)

    vec = BM25Vectorizer(
        k1=k1, b=b,
        ngram_range=ngram_range,
        max_features=max_features,
        min_df=min_df,
    )
    X_train = vec.fit_transform(train_texts)
    X_val = vec.transform(val_texts)
    return X_train, X_val, {"vectorizer": vec}


def build_bm25_anchor(
    train_texts: list[str],
    val_texts: list[str],
    *,
    n_anchors: int = 200,
    k1: float = 1.5,
    b: float = 0.75,
    ngram_range: tuple[int, int] = (3, 5),
) -> tuple[np.ndarray, np.ndarray, dict]:
    """BM25 retrieval scores against anchor documents (approach 2)."""
    train_texts = preprocess_texts(train_texts)
    val_texts = preprocess_texts(val_texts)

    feat = BM25AnchorFeaturizer(
        n_anchors=n_anchors, k1=k1, b=b,
        ngram_range=ngram_range,
    )
    X_train = feat.fit_transform(train_texts)
    X_val = feat.transform(val_texts)
    return X_train, X_val, {"vectorizer": feat}


# ── Hashing vectorizer ────────────────────────────────────────────────────────


def build_hashing(
    train_texts: list[str],
    val_texts: list[str],
    *,
    ngram_range: tuple[int, int] = (3, 5),
    n_features: int = 2**18,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix, dict]:
    """HashingVectorizer with character n-grams."""
    from sklearn.feature_extraction.text import HashingVectorizer

    train_texts = preprocess_texts(train_texts)
    val_texts = preprocess_texts(val_texts)

    hv = HashingVectorizer(
        analyzer="char_wb",
        ngram_range=ngram_range,
        n_features=n_features,
        alternate_sign=True,
    )
    X_train = hv.transform(train_texts)
    X_val = hv.transform(val_texts)
    return X_train, X_val, {"vectorizer": hv}


# ── TF-IDF union (char + word) ────────────────────────────────────────────────


def build_tfidf_union(
    train_texts: list[str],
    val_texts: list[str],
    *,
    char_ngram_range: tuple[int, int] = (3, 5),
    char_max_features: int = 100_000,
    word_ngram_range: tuple[int, int] = (1, 2),
    word_max_features: int = 50_000,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix, dict]:
    """Combined char-level + word-level TF-IDF via sparse hstack."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    from models.cache import tfidf as tfidf_cache

    train_texts = preprocess_texts(train_texts)
    val_texts = preprocess_texts(val_texts)

    config = {
        "char_ngram_range": list(char_ngram_range),
        "char_max_features": char_max_features,
        "word_ngram_range": list(word_ngram_range),
        "word_max_features": word_max_features,
    }
    cached = tfidf_cache.load("tfidf_union", train_texts, val_texts, config)
    if cached is not None:
        return cached["X_train"], cached["X_val"], {
            "vectorizer": cached["vectorizer"],
            "union": True,
        }

    char_tfidf = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=char_ngram_range,
        max_features=char_max_features,
        sublinear_tf=True,
        min_df=2,
    )
    word_tfidf = TfidfVectorizer(
        analyzer="word",
        ngram_range=word_ngram_range,
        max_features=word_max_features,
        sublinear_tf=True,
        min_df=2,
    )

    X_train_char = char_tfidf.fit_transform(train_texts)
    X_val_char = char_tfidf.transform(val_texts)
    X_train_word = word_tfidf.fit_transform(train_texts)
    X_val_word = word_tfidf.transform(val_texts)

    X_train = sparse.hstack([X_train_char, X_train_word], format="csr")
    X_val = sparse.hstack([X_val_char, X_val_word], format="csr")

    vectorizer = {"char_tfidf": char_tfidf, "word_tfidf": word_tfidf}
    tfidf_cache.save(
        "tfidf_union",
        train_texts,
        val_texts,
        config,
        {"vectorizer": vectorizer, "X_train": X_train, "X_val": X_val},
    )

    return X_train, X_val, {
        "vectorizer": vectorizer,
        "union": True,
    }


# ── Model2Vec embeddings ─────────────────────────────────────────────────────


DEFAULT_MODEL2VEC = "minishlab/potion-base-32M"


def _resolve_model2vec_name(model_name: str | None = None) -> str:
    """Resolve model2vec model name from arg, env var, or default."""
    if model_name:
        return model_name
    import os
    return os.environ.get("MODEL2VEC_MODEL", DEFAULT_MODEL2VEC)


def _find_onnx_embedder_resources() -> tuple["Path", "Path"] | None:
    """Locate ONNX + tokenizer resources that mirror controls-core's Embedder.

    Search order:
      1. ml-training/artifacts/embedders/*.onnx (local export, if any)
      2. $EMBEDDER_DIR (default: services/embedder/, populated by
         scripts/install_services.py)

    Returns (onnx_path, tokenizer_path) or None when missing.
    """
    from models.config import EMBEDDER_DIR, PROJECT_ROOT

    for base in (
        PROJECT_ROOT / ".artifacts" / "embedders",
        EMBEDDER_DIR,
    ):
        if not base.is_dir():
            continue
        onnx_files = sorted(base.glob("*.onnx"))
        tok = base / "tokenizer.json"
        if onnx_files and tok.exists():
            return onnx_files[0], tok
    return None


class _OnnxEmbedder:
    """Training-time mirror of controls_core.preprocess.embedding.Embedder.

    Same ONNX EmbeddingBag + same tokenizer + same special-token filter, so
    embeddings produced during training match deployment byte-for-byte.

    Picklable: the heavy ONNX session + tokenizer are lazy-loaded from
    the stored resource paths after unpickling, so joblib artifacts that
    carry this object (via feat_extra["encode_fn"]) stay compact and
    portable.
    """

    def __init__(self, onnx_path: "Path", tokenizer_path: "Path"):
        self.onnx_path = str(onnx_path)
        self.tokenizer_path = str(tokenizer_path)
        self._session = None
        self._tokenizer = None

    def _ensure_loaded(self) -> None:
        if self._session is not None:
            return
        import onnxruntime as ort
        from tokenizers import Tokenizer

        sess_opts = ort.SessionOptions()
        sess_opts.log_severity_level = 3
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # If the absolute path no longer resolves (artifact moved between
        # machines / layouts), re-discover against the active EMBEDDER_DIR.
        from pathlib import Path as _Path
        onnx_path = self.onnx_path
        tok_path = self.tokenizer_path
        if not _Path(onnx_path).exists() or not _Path(tok_path).exists():
            found = _find_onnx_embedder_resources()
            if found is not None:
                onnx_path, tok_path = str(found[0]), str(found[1])
                self.onnx_path = onnx_path
                self.tokenizer_path = tok_path
        self._session = ort.InferenceSession(
            onnx_path,
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self._tokenizer = Tokenizer.from_file(tok_path)

    def encode(
        self,
        texts: list[str],
        *,
        batch_size: int = 256,
        show_progress_bar: bool = False,  # accepted for API parity with StaticModel.encode
    ) -> np.ndarray:
        """Encode a list of texts to (n, dim) float32 embeddings."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        self._ensure_loaded()
        batches: list[np.ndarray] = []
        for i in range(0, len(texts), batch_size):
            chunk = texts[i : i + batch_size]
            encodings = self._tokenizer.encode_batch(chunk)
            all_ids: list[int] = []
            offsets: list[int] = []
            for enc in encodings:
                offsets.append(len(all_ids))
                ids = [
                    tid
                    for tid, special in zip(enc.ids, enc.special_tokens_mask)
                    if special == 0
                ]
                all_ids.extend(ids)
            input_ids = np.array(all_ids, dtype=np.int64)
            offsets_arr = np.array(offsets, dtype=np.int64)
            out = self._session.run(
                None, {"input_ids": input_ids, "offsets": offsets_arr},
            )[0]
            batches.append(out)
        return np.vstack(batches)

    # -- pickle protocol --------------------------------------------------
    # ONNX InferenceSession / tokenizers.Tokenizer are not picklable.
    # Store only the resource paths; reload lazily on first use.

    def __getstate__(self) -> dict:
        return {
            "onnx_path": self.onnx_path,
            "tokenizer_path": self.tokenizer_path,
        }

    def __setstate__(self, state: dict) -> None:
        self.onnx_path = state["onnx_path"]
        self.tokenizer_path = state["tokenizer_path"]
        self._session = None
        self._tokenizer = None


def build_model2vec(
    train_texts: list[str],
    val_texts: list[str],
    *,
    model_name: str | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None, dict | None]:
    """Model2Vec static embeddings.

    Preferred path: load the ONNX embedder + tokenizer that ships in
    controls-core (controls_core/preprocess/embedding/resources/). This
    guarantees byte-identical preprocessing between training and the
    deployed DTLGuard detector.

    Fallback: if no ONNX resources are reachable, use model2vec's
    StaticModel (PyTorch / numpy) loader. Functionally equivalent but
    not guaranteed bit-identical with the deployed ONNX session.
    """
    from models.cache.embedding import cached_encode

    model_name = _resolve_model2vec_name(model_name)
    train_texts = preprocess_texts(train_texts)
    val_texts = preprocess_texts(val_texts)

    resources = _find_onnx_embedder_resources()
    if resources is not None:
        onnx_path, tok_path = resources
        embedder = _OnnxEmbedder(onnx_path, tok_path)
        encode_fn = embedder.encode
    else:
        try:
            from model2vec import StaticModel
        except ImportError:
            return None, None, None
        embedder = StaticModel.from_pretrained(model_name)
        encode_fn = embedder.encode

    X_train = cached_encode(encode_fn, train_texts, model_name=model_name)
    X_val = cached_encode(encode_fn, val_texts, model_name=model_name)
    return X_train, X_val, {"model_name": model_name, "encode_fn": encode_fn}


# ── Stacked features (embeddings + TF-IDF) ──────────────────────────────────


def build_stacked(
    train_texts: list[str],
    val_texts: list[str],
    *,
    model_name: str | None = None,
    char_ngram_range: tuple[int, int] = (3, 5),
    char_max_features: int = 20_000,
    word_ngram_range: tuple[int, int] = (1, 2),
    word_max_features: int = 10_000,
) -> tuple[np.ndarray | None, np.ndarray | None, dict | None]:
    """Stack model2vec embeddings + char TF-IDF + word TF-IDF.

    Combines semantic signal (embeddings) with lexical patterns (TF-IDF)
    in a single dense+sparse feature matrix. This gives tree-based models
    both high-level meaning and specific character-level attack patterns.

    Returns None if model2vec is not installed.
    """
    try:
        from model2vec import StaticModel
    except ImportError:
        return None, None, None
    from sklearn.feature_extraction.text import TfidfVectorizer

    from models.cache import tfidf as tfidf_cache
    from models.cache.embedding import cached_encode

    model_name = _resolve_model2vec_name(model_name)
    train_texts = preprocess_texts(train_texts)
    val_texts = preprocess_texts(val_texts)

    # Embeddings (dense) — disk-cached per (model, text set).
    m2v = StaticModel.from_pretrained(model_name)
    X_train_emb = cached_encode(m2v.encode, train_texts, model_name=model_name)
    X_val_emb = cached_encode(m2v.encode, val_texts, model_name=model_name)

    # Char + word TF-IDFs — disk-cached as a single (vectorizer pair, matrices) payload.
    tfidf_config = {
        "char_ngram_range": list(char_ngram_range),
        "char_max_features": char_max_features,
        "word_ngram_range": list(word_ngram_range),
        "word_max_features": word_max_features,
    }
    cached_tfidf = tfidf_cache.load(
        "stacked_tfidf", train_texts, val_texts, tfidf_config,
    )
    if cached_tfidf is not None:
        vec = cached_tfidf["vectorizer"]
        char_tfidf = vec["char_tfidf"]
        word_tfidf = vec["word_tfidf"]
        X_train_char, X_val_char = cached_tfidf["X_train_char"], cached_tfidf["X_val_char"]
        X_train_word, X_val_word = cached_tfidf["X_train_word"], cached_tfidf["X_val_word"]
    else:
        char_tfidf = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=char_ngram_range,
            max_features=char_max_features,
            sublinear_tf=True,
            min_df=2,
        )
        X_train_char = char_tfidf.fit_transform(train_texts)
        X_val_char = char_tfidf.transform(val_texts)

        word_tfidf = TfidfVectorizer(
            analyzer="word",
            ngram_range=word_ngram_range,
            max_features=word_max_features,
            sublinear_tf=True,
            min_df=2,
        )
        X_train_word = word_tfidf.fit_transform(train_texts)
        X_val_word = word_tfidf.transform(val_texts)

        tfidf_cache.save(
            "stacked_tfidf",
            train_texts,
            val_texts,
            tfidf_config,
            {
                "vectorizer": {"char_tfidf": char_tfidf, "word_tfidf": word_tfidf},
                "X_train_char": X_train_char,
                "X_val_char": X_val_char,
                "X_train_word": X_train_word,
                "X_val_word": X_val_word,
            },
        )

    # Stack: [embeddings | char_tfidf | word_tfidf]
    X_train_emb_sparse = sparse.csr_matrix(X_train_emb)
    X_val_emb_sparse = sparse.csr_matrix(X_val_emb)
    X_train = sparse.hstack(
        [X_train_emb_sparse, X_train_char, X_train_word], format="csr",
    )
    X_val = sparse.hstack(
        [X_val_emb_sparse, X_val_char, X_val_word], format="csr",
    )

    return X_train, X_val, {
        "model_name": model_name,
        "encode_fn": m2v.encode,
        "vectorizer": {"char_tfidf": char_tfidf, "word_tfidf": word_tfidf},
        "stacked": True,
    }


# ── Fine-tuned embeddings ────────────────────────────────────────────────────

_FINETUNED_CACHE: dict[str, object] = {}


def _resolve_finetuned_path(stored_path: str) -> str:
    """Resolve a (possibly stale) fine-tuned model path.

    Artifacts produced before the per-experiment cache refactor store
    absolute paths like `C:\\...\\artifacts\\finetuned_embeddings\\<name>`
    that no longer exist. When that happens, try the current cache_root's
    `finetuned_embeddings/` directory — the model's basename is stable
    across moves.
    """
    from pathlib import Path as _P

    p = _P(stored_path)
    if p.exists():
        return str(p)

    from models import cache_root as _cr
    ft_dir = _cr.get() / "finetuned_embeddings"
    candidate = ft_dir / p.name
    if candidate.exists():
        return str(candidate)

    # Last resort: any sub-directory under the current finetuned_embeddings.
    if ft_dir.exists():
        for sub in ft_dir.iterdir():
            if sub.is_dir() and (sub / "config.json").exists():
                return str(sub)

    raise FileNotFoundError(
        f"Fine-tuned model not found at stored path {stored_path!r} "
        f"or under {ft_dir}. Re-run the experiment to trigger re-fine-tune.",
    )


def _get_finetuned_encode_fn(model_path: str):
    """Lazy-load a fine-tuned SentenceTransformer and return its encode fn."""
    resolved = _resolve_finetuned_path(model_path)
    if resolved not in _FINETUNED_CACHE:
        from sentence_transformers import SentenceTransformer
        _FINETUNED_CACHE[resolved] = SentenceTransformer(resolved)
    return _FINETUNED_CACHE[resolved].encode


def _find_finetuned_model() -> str | None:
    """Find the default fine-tuned model in artifacts/finetuned_embeddings/."""
    from models import cache_root
    ft_dir = cache_root.get() / "finetuned_embeddings"
    if not ft_dir.exists():
        return None
    # Look for directories containing a config file (sentence-transformers checkpoint)
    for d in sorted(ft_dir.iterdir()):
        if d.is_dir() and (d / "config.json").exists():
            return str(d)
    return None


def build_finetuned(
    train_texts: list[str],
    val_texts: list[str],
    *,
    model_path: str | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None, dict | None]:
    """Fine-tuned sentence-transformer embeddings.

    Loads a previously fine-tuned model from model_path (or auto-discovers
    from artifacts/finetuned_embeddings/). Returns None if no fine-tuned
    model is found.
    """
    if model_path is None:
        model_path = _find_finetuned_model()
    if model_path is None:
        return None, None, None

    try:
        encode_fn = _get_finetuned_encode_fn(model_path)
    except Exception:
        return None, None, None

    from models.cache.embedding import cached_encode

    train_texts = preprocess_texts(train_texts)
    val_texts = preprocess_texts(val_texts)

    X_train = cached_encode(
        encode_fn, train_texts,
        model_name=model_path, show_progress_bar=False,
    )
    X_val = cached_encode(
        encode_fn, val_texts,
        model_name=model_path, show_progress_bar=False,
    )
    return X_train, X_val, {
        "model_name": model_path,
        "finetuned": True,
    }


def build_finetuned_stacked(
    train_texts: list[str],
    val_texts: list[str],
    *,
    model_path: str | None = None,
    char_ngram_range: tuple[int, int] = (3, 5),
    char_max_features: int = 20_000,
    word_ngram_range: tuple[int, int] = (1, 2),
    word_max_features: int = 10_000,
) -> tuple[np.ndarray | None, np.ndarray | None, dict | None]:
    """Fine-tuned embeddings + char TF-IDF + word TF-IDF stacked."""
    if model_path is None:
        model_path = _find_finetuned_model()
    if model_path is None:
        return None, None, None

    try:
        encode_fn = _get_finetuned_encode_fn(model_path)
    except Exception:
        return None, None, None

    from sklearn.feature_extraction.text import TfidfVectorizer

    from models.cache import tfidf as tfidf_cache
    from models.cache.embedding import cached_encode

    train_texts = preprocess_texts(train_texts)
    val_texts = preprocess_texts(val_texts)

    X_train_emb = cached_encode(
        encode_fn, train_texts,
        model_name=model_path, show_progress_bar=False,
    )
    X_val_emb = cached_encode(
        encode_fn, val_texts,
        model_name=model_path, show_progress_bar=False,
    )

    tfidf_config = {
        "char_ngram_range": list(char_ngram_range),
        "char_max_features": char_max_features,
        "word_ngram_range": list(word_ngram_range),
        "word_max_features": word_max_features,
    }
    cached_tfidf = tfidf_cache.load(
        "finetuned_stacked_tfidf", train_texts, val_texts, tfidf_config,
    )
    if cached_tfidf is not None:
        vec = cached_tfidf["vectorizer"]
        char_tfidf = vec["char_tfidf"]
        word_tfidf = vec["word_tfidf"]
        X_train_char, X_val_char = cached_tfidf["X_train_char"], cached_tfidf["X_val_char"]
        X_train_word, X_val_word = cached_tfidf["X_train_word"], cached_tfidf["X_val_word"]
    else:
        char_tfidf = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=char_ngram_range,
            max_features=char_max_features,
            sublinear_tf=True,
            min_df=2,
        )
        X_train_char = char_tfidf.fit_transform(train_texts)
        X_val_char = char_tfidf.transform(val_texts)

        word_tfidf = TfidfVectorizer(
            analyzer="word",
            ngram_range=word_ngram_range,
            max_features=word_max_features,
            sublinear_tf=True,
            min_df=2,
        )
        X_train_word = word_tfidf.fit_transform(train_texts)
        X_val_word = word_tfidf.transform(val_texts)

        tfidf_cache.save(
            "finetuned_stacked_tfidf",
            train_texts,
            val_texts,
            tfidf_config,
            {
                "vectorizer": {"char_tfidf": char_tfidf, "word_tfidf": word_tfidf},
                "X_train_char": X_train_char,
                "X_val_char": X_val_char,
                "X_train_word": X_train_word,
                "X_val_word": X_val_word,
            },
        )

    X_train = sparse.hstack(
        [sparse.csr_matrix(X_train_emb), X_train_char, X_train_word], format="csr",
    )
    X_val = sparse.hstack(
        [sparse.csr_matrix(X_val_emb), X_val_char, X_val_word], format="csr",
    )

    return X_train, X_val, {
        "model_name": model_path,
        "finetuned": True,
        "vectorizer": {"char_tfidf": char_tfidf, "word_tfidf": word_tfidf},
        "stacked": True,
    }
def transform_texts(texts: list[str], feat_extra: dict):
    """Transform texts using a stored feature config (for inference).

    Applies the same preprocessing as training before vectorization.

    Args:
        texts: Raw text inputs.
        feat_extra: The feature metadata dict saved during training.

    Returns:
        Feature matrix (sparse or dense).
    """
    texts = preprocess_texts(texts)

    # Resolve encode function: use lazy-loaded fine-tuned model or stored fn.
    # If the joblib stored a relative model path (see trainer.train_single),
    # rebase it against the current cache_root so moves are portable.
    encode_fn = feat_extra.get("encode_fn")
    if feat_extra.get("finetuned") and "model_name" in feat_extra:
        mp = feat_extra["model_name"]
        if feat_extra.get("model_name_relative"):
            from models import cache_root as _cr
            mp = str(_cr.get() / mp)
        encode_fn = _get_finetuned_encode_fn(mp)

    if feat_extra.get("stacked") and encode_fn is not None:
        # Stacked: embeddings + TF-IDF
        emb = encode_fn(texts, show_progress_bar=False) if feat_extra.get("finetuned") else encode_fn(texts)
        vec = feat_extra["vectorizer"]
        X_char = vec["char_tfidf"].transform(texts)
        X_word = vec["word_tfidf"].transform(texts)
        emb_sparse = sparse.csr_matrix(emb)
        X = sparse.hstack([emb_sparse, X_char, X_word], format="csr")
    elif encode_fn is not None:
        X = encode_fn(texts, show_progress_bar=False) if feat_extra.get("finetuned") else encode_fn(texts)
    elif "vectorizer" in feat_extra:
        vec = feat_extra["vectorizer"]
        if feat_extra.get("union") and isinstance(vec, dict):
            X_char = vec["char_tfidf"].transform(texts)
            X_word = vec["word_tfidf"].transform(texts)
            X = sparse.hstack([X_char, X_word], format="csr")
        elif feat_extra.get("lsa"):
            X_sparse = vec.transform(texts)
            X = feat_extra["svd"].transform(X_sparse).astype(np.float32)
        else:
            X = vec.transform(texts)
    else:
        X = None

    # Append meta features if they were used during training
    meta_selected = feat_extra.get("meta_features")
    if meta_selected:
        X = append_meta_features(X, texts, meta_selected)

    # Validate feature dimensions if expected count was stored
    expected = feat_extra.get("n_features")
    if expected is not None and X is not None:
        actual = X.shape[1]
        if actual != expected:
            raise ValueError(
                f"Feature dimension mismatch: model expects {expected} features "
                f"but got {actual}. Check that meta_features and vectorizer "
                f"match the training configuration."
            )

    return X


# ── Feature registry ──────────────────────────────────────────────────────────

FEATURE_BUILDERS = {
    "tfidf": build_tfidf,
    "bm25": build_bm25,
    "bm25_anchor": build_bm25_anchor,
    "hashing": build_hashing,
    "tfidf_union": build_tfidf_union,
    "tfidf_lsa": None,  # populated below — forward reference
    "model2vec": build_model2vec,
    "stacked": build_stacked,
    "finetuned": build_finetuned,
    "finetuned_stacked": build_finetuned_stacked,
}


def build_tfidf_lsa(
    train_texts: list[str],
    val_texts: list[str],
    *,
    n_components: int = 200,
    ngram_range: tuple[int, int] = (3, 5),
    max_features: int = 100_000,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """TF-IDF → TruncatedSVD (Latent Semantic Analysis). Dense output.

    Classical LSA pipeline: fit char n-gram TF-IDF, then reduce to
    `n_components` dense dimensions. Captures topic-level structure in a
    compact vector that feeds tree-based + centroid classifiers well
    (which don't do great on 100K-dim sparse input).

    Returns dense float32 matrices + a feat_extra dict with both the
    fitted vectorizer and the SVD so `transform_texts` can replay the
    pipeline at inference.
    """
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    from models.cache import tfidf as tfidf_cache

    train_texts = preprocess_texts(train_texts)
    val_texts = preprocess_texts(val_texts)

    tfidf_config = {
        "analyzer": "char_wb",
        "ngram_range": list(ngram_range),
        "max_features": max_features,
        "sublinear_tf": True,
        "min_df": 2,
    }
    cached = tfidf_cache.load("tfidf_lsa_tfidf", train_texts, val_texts, tfidf_config)
    if cached is not None:
        vectorizer = cached["vectorizer"]
        X_train_sparse = cached["X_train"]
        X_val_sparse = cached["X_val"]
    else:
        vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=ngram_range,
            max_features=max_features,
            sublinear_tf=True,
            min_df=2,
        )
        X_train_sparse = vectorizer.fit_transform(train_texts)
        X_val_sparse = vectorizer.transform(val_texts)
        tfidf_cache.save(
            "tfidf_lsa_tfidf", train_texts, val_texts, tfidf_config,
            {"vectorizer": vectorizer, "X_train": X_train_sparse, "X_val": X_val_sparse},
        )

    n_components = min(n_components, X_train_sparse.shape[1] - 1)
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    X_train = svd.fit_transform(X_train_sparse).astype(np.float32)
    X_val = svd.transform(X_val_sparse).astype(np.float32)

    return X_train, X_val, {
        "vectorizer": vectorizer,
        "svd": svd,
        "lsa": True,
    }


FEATURE_BUILDERS["tfidf_lsa"] = build_tfidf_lsa


# Explicit model2vec size aliases so one experiment can compare 8M vs 32M
# vs finetuned in a single combo grid without juggling env vars per run.
def build_model2vec_8m(train_texts, val_texts):
    return build_model2vec(train_texts, val_texts, model_name="minishlab/potion-base-8M")


def build_model2vec_32m(train_texts, val_texts):
    return build_model2vec(train_texts, val_texts, model_name="minishlab/potion-base-32M")


FEATURE_BUILDERS["model2vec_8m"] = build_model2vec_8m
FEATURE_BUILDERS["model2vec_32m"] = build_model2vec_32m


PIPELINE_VERSION = _compute_pipeline_version()


def available_features() -> list[str]:
    """Return names of feature builders whose dependencies are installed."""
    available = ["tfidf", "hashing", "tfidf_union"]
    try:
        import model2vec  # noqa: F401
        available.append("model2vec")
        available.append("stacked")
    except ImportError:
        pass
    # Fine-tuned features require both sentence-transformers AND a trained model
    if _find_finetuned_model() is not None:
        available.append("finetuned")
        available.append("finetuned_stacked")
    return available


# ── Feature importance ───────────────────────────────────────────────────────


def extract_feature_importance(
    clf,
    feat_name: str,
    feat_extra: dict,
    meta_features: list[str] | None = None,
) -> dict[str, float] | None:
    """Extract feature importance from a trained classifier.

    Returns a dict mapping feature names to importance scores, focused
    on the meta features (the text vectorizer features are too many to
    list individually — we aggregate them into one "text_features" entry).

    Returns None if the classifier doesn't support importance extraction.
    """
    # Get raw importance vector
    importances = None
    cls_name = type(clf).__name__

    if hasattr(clf, "feature_importances_"):
        # Tree-based: RF, LGBM, XGB, CatBoost
        importances = np.asarray(clf.feature_importances_)
    elif hasattr(clf, "coef_"):
        # Linear: SGD, LR — use absolute coefficient magnitude
        coef = np.asarray(clf.coef_).ravel()
        importances = np.abs(coef)
    else:
        return None

    n_total = len(importances)
    n_meta = len(meta_features) if meta_features else 0
    n_text = n_total - n_meta

    if n_text < 0:
        return None

    result = {}

    # Aggregate text features into one score (sum of importances)
    text_imp = float(importances[:n_text].sum())
    result["text_features"] = text_imp

    # Individual meta feature importances
    if meta_features and n_meta > 0:
        meta_imp = importances[n_text:]
        for name, imp in zip(meta_features, meta_imp):
            result[name] = float(imp)

    # Normalize to percentages
    total = sum(result.values())
    if total > 0:
        result = {k: v / total for k, v in result.items()}

    return result


# Re-export meta-feature surface so historical ``from models.features import X``
# imports keep working after the meta block was carved out into
# ``models.features.meta``.
from models.features.meta import (  # noqa: E402
    META_FEATURE_DESCRIPTIONS,
    META_FEATURE_EXTRACTORS,
    append_meta_features,
    available_meta_features,
    build_meta_matrix,
)

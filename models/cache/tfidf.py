"""tfidf_cache.py — On-disk cache for fitted TF-IDF vectorizers + matrices.

Analogous to `embedding_cache.py` but for the sparse-feature side of the
pipeline. `build_tfidf`, `build_tfidf_union`, and the char/word TF-IDFs
inside `build_stacked` / `build_finetuned_stacked` all fit a
`TfidfVectorizer` on the train split and transform both splits — a
deterministic, cacheable operation dominated by ~15-30s of fit cost on
100K samples.

Cache key = `(kind, train_texts_hash, val_texts_hash, config_hash)`.
- `kind` distinguishes builders ("tfidf", "tfidf_union", "stacked_tfidf",
  "finetuned_stacked_tfidf") so payload shapes don't collide.
- `train_texts_hash` / `val_texts_hash` are blake2b over text content +
  length (reuses `embedding_cache.texts_hash`).
- `config_hash` is blake2b over the sorted JSON of the builder config
  (ngram ranges, max_features, analyzer choices). Any parameter change
  flips the key, so mismatched configs never serve stale results.

Storage: `artifacts/tfidf_cache/v<N>_<kind>_<train>_<val>_<cfg>.joblib`.
joblib handles the fitted sklearn vectorizer + scipy CSR matrices in one
round-trip.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib

from models import cache_root
from models.cache.embedding import texts_hash

_CACHE_VERSION = 1


def _cache_dir() -> Path:
    return cache_root.get() / "tfidf_cache"


def _config_hash(config: dict) -> str:
    payload = json.dumps(config, sort_keys=True, default=str).encode()
    return hashlib.blake2b(payload, digest_size=8).hexdigest()


def _cache_key(
    kind: str,
    train_texts: list[str],
    val_texts: list[str],
    config: dict,
) -> str:
    return (
        f"v{_CACHE_VERSION}_{kind}_"
        f"{texts_hash(train_texts)}_"
        f"{texts_hash(val_texts)}_"
        f"{_config_hash(config)}"
    )


def _cache_path(key: str) -> Path:
    return _cache_dir() / f"{key}.joblib"


def load(
    kind: str,
    train_texts: list[str],
    val_texts: list[str],
    config: dict,
) -> dict[str, Any] | None:
    """Return cached `{vectorizer, X_train, X_val}` payload, or None on miss."""
    p = _cache_path(_cache_key(kind, train_texts, val_texts, config))
    if not p.exists():
        return None
    try:
        return joblib.load(p)
    except Exception:
        return None


def save(
    kind: str,
    train_texts: list[str],
    val_texts: list[str],
    config: dict,
    payload: dict[str, Any],
) -> None:
    _cache_dir().mkdir(parents=True, exist_ok=True)
    joblib.dump(
        payload,
        _cache_path(_cache_key(kind, train_texts, val_texts, config)),
    )


def stats() -> dict:
    """Return cache directory stats: entry count, total bytes."""
    if not _cache_dir().exists():
        return {"entries": 0, "bytes": 0, "path": str(_cache_dir())}
    entries = list(_cache_dir().glob("v*.joblib"))
    total = sum(p.stat().st_size for p in entries)
    return {"entries": len(entries), "bytes": total, "path": str(_cache_dir())}


def clear() -> int:
    """Remove all cache entries. Returns count of deleted files."""
    if not _cache_dir().exists():
        return 0
    removed = 0
    for p in _cache_dir().glob("v*.joblib"):
        try:
            p.unlink()
            removed += 1
        except OSError:
            pass
    return removed

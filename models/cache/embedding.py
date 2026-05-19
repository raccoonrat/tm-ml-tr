"""embedding_cache.py — Per-text on-disk cache for dense embeddings.

V2 layout. Keyed by **individual text content hash**, not by list-as-a-whole.
That means subsets, reorderings, and partial overlaps all hit the cache at
the row level. Pre-warming the cache once on the full super-corpus makes
every subsample / reshuffle a full hit.

Storage per model (under `cache_root/embedding_cache/`):
    v2_<model>_index.json   — dict[text_hash16, row_idx]
    v2_<model>_emb.npy      — (N, dim) float32, append-only as new texts arrive

Hit/miss stats are printed to stderr on every `cached_encode` call so the
CLI shows whether a run is reusing prior work.

Public API (`cached_encode`, `texts_hash`, `load`, `save`, `stats`, `clear`)
matches the V1 module so callers in `features.py` and `prediction_cache.py`
keep working without changes. V1 list-keyed cache files are ignored —
`clear()` removes both V1 and V2 entries.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Callable

import numpy as np

from models import cache_root

_CACHE_VERSION = 2


def _cache_dir() -> Path:
    return cache_root.get() / "embedding_cache"


def _sanitize(model_name: str) -> str:
    return model_name.replace("/", "__").replace(":", "_").replace("\\", "__")


def _index_path(model_name: str) -> Path:
    return _cache_dir() / f"v{_CACHE_VERSION}_{_sanitize(model_name)}_index.json"


def _emb_path(model_name: str) -> Path:
    return _cache_dir() / f"v{_CACHE_VERSION}_{_sanitize(model_name)}_emb.npy"


def _text_hash(text: str) -> str:
    """16-char blake2b hash of one text. Stable, collision-resistant for
    our scale (millions of texts; 64-bit hash gives <1e-7 collision risk)."""
    return hashlib.blake2b(
        text.encode("utf-8", errors="replace"),
        digest_size=8,
    ).hexdigest()


def texts_hash(texts: list[str]) -> str:
    """Stable hash over an ORDERED list of texts. Kept on the public API
    for `tfidf_cache`, `prediction_cache`, and the VG eval cache —
    those caches are still list-keyed (smaller surfaces, list ordering
    matters for them)."""
    h = hashlib.blake2b(digest_size=16)
    h.update(str(len(texts)).encode())
    for t in texts:
        h.update(b"\x00")
        h.update(t.encode("utf-8", errors="replace"))
    return h.hexdigest()


def _load(model_name: str) -> tuple[dict[str, int], np.ndarray | None]:
    idx_p = _index_path(model_name)
    emb_p = _emb_path(model_name)
    if not idx_p.exists() or not emb_p.exists():
        return {}, None
    try:
        with open(idx_p, encoding="utf-8") as f:
            index = json.load(f)
        # mmap so a 5+ GB embeddings file doesn't get fully loaded into RAM
        # — we only read individual rows during the gather step.
        emb = np.load(emb_p, allow_pickle=False, mmap_mode="r")
        return index, emb
    except Exception:
        return {}, None


def _save(model_name: str, index: dict[str, int], emb: np.ndarray) -> None:
    _cache_dir().mkdir(parents=True, exist_ok=True)
    np.save(_emb_path(model_name), emb, allow_pickle=False)
    with open(_index_path(model_name), "w", encoding="utf-8") as f:
        json.dump(index, f)


def _log(msg: str) -> None:
    """Single CLI sink — stderr with a tag prefix so it's easy to grep."""
    print(f"[embedding-cache] {msg}", file=sys.stderr, flush=True)


def cached_encode(
    encode_fn: Callable,
    texts: list[str],
    *,
    model_name: str,
    **encode_kwargs,
) -> np.ndarray:
    """Return embeddings for `texts`, using a per-text disk cache.

    Computes hashes for every input text, looks each up in the cache,
    encodes only the unique misses (in one batch), appends them to the
    on-disk store, and assembles the output in input order.

    Reorderings, subsets, and partial overlaps all share the cache.
    """
    n_total = len(texts)
    if n_total == 0:
        return np.empty((0, 0), dtype=np.float32)

    hashes = [_text_hash(t) for t in texts]
    index, emb_array = _load(model_name)

    # Identify unique misses (deduplicated against both the on-disk cache
    # and earlier rows of the same input).
    missing: list[tuple[int, str, str]] = []
    seen_in_input: set[str] = set()
    for i, (h, t) in enumerate(zip(hashes, texts)):
        if h in index:
            continue
        if h in seen_in_input:
            continue
        seen_in_input.add(h)
        missing.append((i, h, t))

    n_hits = sum(1 for h in hashes if h in index)
    n_unique_misses = len(missing)
    n_dup_in_input = n_total - n_hits - n_unique_misses

    pct = (n_hits / n_total * 100.0) if n_total else 0.0
    _log(
        f"input={n_total:,}  hits={n_hits:,} ({pct:.1f}%)  "
        f"unique_misses={n_unique_misses:,}  dup_within_input={n_dup_in_input:,}"
    )

    if missing:
        _log(f"encoding {n_unique_misses:,} new texts...")
        new_texts = [t for _, _, t in missing]
        new_embs = (
            encode_fn(new_texts, **encode_kwargs)
            if encode_kwargs else encode_fn(new_texts)
        )
        new_embs = np.asarray(new_embs)

        if emb_array is None:
            base = 0
            emb_array = new_embs
        else:
            base = emb_array.shape[0]
            # mmap'd array; vstack copies into RAM. For 5GB+ caches this
            # is the dominant write cost — happens only on miss-batches.
            emb_array = np.vstack([np.asarray(emb_array), new_embs])

        for offset, (_, h, _) in enumerate(missing):
            index[h] = base + offset

        _save(model_name, index, emb_array)
        _log(f"saved (total cached entries for {model_name}: {emb_array.shape[0]:,})")

    if emb_array is None:
        # Should be unreachable when texts non-empty, but guard anyway.
        return np.empty((n_total, 0), dtype=np.float32)

    # Assemble output in input order.
    out = np.empty((n_total, emb_array.shape[1]), dtype=emb_array.dtype)
    for i, h in enumerate(hashes):
        out[i] = emb_array[index[h]]
    return out


def load(model_name: str, texts: list[str]) -> np.ndarray | None:
    """Legacy list-keyed read, served from the V2 per-text store.

    Returns the assembled (N, dim) array if every text in `texts` is
    cached, else None (forces the caller to re-encode the whole list).
    """
    index, emb_array = _load(model_name)
    if not index or emb_array is None:
        return None
    out = np.empty((len(texts), emb_array.shape[1]), dtype=emb_array.dtype)
    for i, t in enumerate(texts):
        h = _text_hash(t)
        idx = index.get(h)
        if idx is None:
            return None
        out[i] = emb_array[idx]
    return out


def save(model_name: str, texts: list[str], embeddings: np.ndarray) -> None:
    """Legacy list-keyed write, stored as per-text rows. Idempotent —
    texts already in the cache are not duplicated."""
    index, emb_array = _load(model_name)
    new_hashes: list[str] = []
    new_rows: list[np.ndarray] = []
    seen: set[str] = set()
    for i, t in enumerate(texts):
        h = _text_hash(t)
        if h in index or h in seen:
            continue
        seen.add(h)
        new_hashes.append(h)
        new_rows.append(embeddings[i])
    if not new_hashes:
        return
    new_arr = np.asarray(new_rows)
    if emb_array is None:
        base = 0
        emb_array = new_arr
    else:
        base = emb_array.shape[0]
        emb_array = np.vstack([np.asarray(emb_array), new_arr])
    for offset, h in enumerate(new_hashes):
        index[h] = base + offset
    _save(model_name, index, emb_array)


def stats() -> dict:
    """Return cache directory stats: entries, model count, total bytes."""
    if not _cache_dir().exists():
        return {"entries": 0, "models": 0, "bytes": 0, "path": str(_cache_dir())}
    total_bytes = 0
    n_models = 0
    n_texts = 0
    for p in _cache_dir().glob(f"v{_CACHE_VERSION}_*_emb.npy"):
        total_bytes += p.stat().st_size
        n_models += 1
        try:
            arr = np.load(p, mmap_mode="r")
            n_texts += int(arr.shape[0])
        except Exception:
            pass
    for p in _cache_dir().glob(f"v{_CACHE_VERSION}_*_index.json"):
        total_bytes += p.stat().st_size
    return {
        "entries": n_texts,
        "models": n_models,
        "bytes": total_bytes,
        "path": str(_cache_dir()),
    }


def clear() -> int:
    """Remove both V1 (legacy list-keyed) and V2 entries. Returns count."""
    if not _cache_dir().exists():
        return 0
    removed = 0
    for pattern in ("v1_*.npy", f"v{_CACHE_VERSION}_*_emb.npy",
                    f"v{_CACHE_VERSION}_*_index.json"):
        for p in _cache_dir().glob(pattern):
            try:
                p.unlink()
                removed += 1
            except OSError:
                pass
    return removed

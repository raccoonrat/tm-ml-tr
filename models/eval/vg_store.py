"""eval/vg_store.py — Content-addressed VirtueGuard prediction cache.

Replaces the old per-(dataset × signature) JSON file with one JSONL
keyed on the SHA-256 of the preprocessed prompt. Same prompt across
multiple benchmarks is now scored once and reused everywhere — adding
a new benchmark only costs VG predictions on prompts that aren't
already in the store.

File layout
-----------
``<global_cache>/virtueguard/predictions_<vg_sig>.jsonl``

  one record per line::

      {"id": "<sha256-hex>", "prob": 0.42, "latency_ms": 140.5}

The store is mtime-ordered append-only — new lines win on duplicate
``id`` reads. A separate ``overwrite`` path rewrites the whole file
when the caller wants to invalidate prior predictions for a given
text set (e.g. the model swapped silently within the same signature
hash, or you don't trust an older entry).
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from models.eval.cache import _global_cache_dir


_VG_SYSTEM = "virtueguard"


def _text_id(text: str) -> str:
    """Stable per-prompt id. Hashed on the raw text — caller is
    responsible for any normalization upstream."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _store_path(vg_sig: str) -> Path:
    return _global_cache_dir(_VG_SYSTEM) / f"predictions_{vg_sig}.jsonl"


class VGPredictionStore:
    """In-memory dict over a JSONL prediction store.

    The full file is loaded into memory on construction (build a
    ``{id: (prob, latency_ms)}`` dict). Lookups are O(1). Writes go
    through ``add()`` (append) or ``overwrite()`` (replace whole file).

    One store per ``vg_sig`` — the model signature is part of the
    file name, so swapping the VG model drop creates a fresh empty
    store automatically.
    """

    def __init__(self, vg_sig: str):
        self.vg_sig = vg_sig
        self._path = _store_path(vg_sig)
        self._index: dict[str, tuple[float, float]] = {}
        self._load()

    # ── Public API ──────────────────────────────────────────────────────

    @property
    def path(self) -> Path:
        return self._path

    def __len__(self) -> int:
        return len(self._index)

    def has(self, text: str) -> bool:
        return _text_id(text) in self._index

    def lookup(
        self,
        texts: list[str],
    ) -> tuple[list[float | None], list[float | None]]:
        """Per-text ``(prob, latency_ms)``; ``(None, None)`` for misses."""
        probs: list[float | None] = []
        lats: list[float | None] = []
        for t in texts:
            hit = self._index.get(_text_id(t))
            if hit is None:
                probs.append(None)
                lats.append(None)
            else:
                probs.append(hit[0])
                lats.append(hit[1])
        return probs, lats

    def missing(self, texts: list[str]) -> tuple[list[int], list[str]]:
        """Indices + texts that aren't yet in the store. Order-preserving."""
        miss_idx: list[int] = []
        miss_texts: list[str] = []
        for i, t in enumerate(texts):
            if _text_id(t) not in self._index:
                miss_idx.append(i)
                miss_texts.append(t)
        return miss_idx, miss_texts

    def add(
        self,
        texts: list[str],
        probs,
        latencies_ms,
        *,
        overwrite: bool = False,
    ) -> int:
        """Append predictions for *texts* to the store.

        Returns the number of records actually written. By default,
        already-cached ``id``s are silently skipped — call with
        ``overwrite=True`` to replace prior values for the given
        texts (rewrites the whole file once).
        """
        probs = list(probs)
        latencies_ms = list(latencies_ms)
        if not (len(texts) == len(probs) == len(latencies_ms)):
            raise ValueError(
                "vg_store.add: texts/probs/latencies length mismatch "
                f"({len(texts)} / {len(probs)} / {len(latencies_ms)})",
            )

        new_records: list[tuple[str, float, float]] = []
        replaced = 0
        for t, p, lat in zip(texts, probs, latencies_ms):
            tid = _text_id(t)
            if tid in self._index and not overwrite:
                continue
            if tid in self._index:
                replaced += 1
            self._index[tid] = (float(p), float(lat))
            new_records.append((tid, float(p), float(lat)))

        if not new_records:
            return 0

        if overwrite and replaced:
            # Rewrite the whole file so old lines for replaced ids are gone.
            self._dump_all()
        else:
            self._append(new_records)
        return len(new_records)

    def reset(self) -> None:
        """Wipe the store (in-memory + on-disk)."""
        self._index.clear()
        try:
            self._path.unlink()
        except FileNotFoundError:
            pass

    # ── Internals ───────────────────────────────────────────────────────

    def _load(self) -> None:
        if not self._path.exists():
            return
        with open(self._path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                rid = rec.get("id")
                if not rid:
                    continue
                # Last write wins on duplicates (newer line replaces
                # older within the same file, e.g. after an overwrite).
                self._index[rid] = (
                    float(rec.get("prob", 0.0)),
                    float(rec.get("latency_ms", 0.0)),
                )

    def _append(self, records: list[tuple[str, float, float]]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._path, "a", encoding="utf-8") as f:
            for rid, prob, lat in records:
                f.write(
                    json.dumps(
                        {"id": rid, "prob": prob, "latency_ms": lat},
                        separators=(",", ":"),
                    )
                    + "\n",
                )

    def _dump_all(self) -> None:
        """Atomic full rewrite — ``.tmp`` + os.replace so a crash mid-write
        leaves the previous file intact."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(
            prefix="predictions_", suffix=".jsonl.tmp", dir=str(self._path.parent),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                for rid, (prob, lat) in self._index.items():
                    f.write(
                        json.dumps(
                            {"id": rid, "prob": prob, "latency_ms": lat},
                            separators=(",", ":"),
                        )
                        + "\n",
                    )
            os.replace(tmp_path, self._path)
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise


def fill_lookups(
    probs: list[float | None],
    lats: list[float | None],
    indices: list[int],
    new_probs,
    new_lats,
) -> tuple[np.ndarray, np.ndarray]:
    """Slot fresh predictions into the right positions; return numpy arrays.

    Convenience for callers that did ``store.lookup()`` then
    ``virtueguard_raw_probs()`` on the misses — folds the new values
    back into the per-dataset arrays at the right indices.
    """
    out_probs = np.array(
        [p if p is not None else 0.0 for p in probs], dtype=np.float32,
    )
    out_lats = np.array(
        [l if l is not None else 0.0 for l in lats], dtype=np.float32,
    )
    new_probs = list(new_probs)
    new_lats = list(new_lats)
    if len(new_probs) != len(indices) or len(new_lats) != len(indices):
        raise ValueError(
            f"fill_lookups: length mismatch ({len(indices)} indices, "
            f"{len(new_probs)} probs, {len(new_lats)} latencies)",
        )
    for j, idx in enumerate(indices):
        out_probs[idx] = float(new_probs[j])
        out_lats[idx] = float(new_lats[j])
    return out_probs, out_lats

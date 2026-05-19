"""prediction_cache.py — On-disk cache for model-on-dataset probabilities.

Every `compare` / benchmark-eval call runs the full feature pipeline
(text preprocess → vectoriser + optional embedder → predict_proba) on
the dataset it's scoring. For `finetuned_stacked`, that pipeline
dominates wall-clock time: one pass of the sentence-transformer over
1–2K benchmark prompts is ~1–3 seconds, multiplied by 6 models × 7
benchmarks = 42 runs of the same expensive computation.

The cache key is `(artifact SHA-256, ordered texts_hash)` — either
changes → cache miss. Values are stored as numpy arrays so load is
memory-mapped fast.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from models import cache_root
from models.cache.embedding import texts_hash


def _cache_dir() -> Path:
    return cache_root.get() / "prediction_cache"


def _read_sidecar(artifact_path: Path) -> tuple[str | None, str | None]:
    """Read (sha256, pipeline_version) from the `.sha256` sidecar.

    Sidecar format (two lines):
        <sha256>
        <pipeline_version>

    Back-compat: one-line sidecars return (sha, None). Missing sidecar
    falls back to a fresh sha256 computation and a None pipeline_version.
    """
    sidecar = artifact_path.with_suffix(".sha256")
    if sidecar.exists():
        try:
            lines = sidecar.read_text(encoding="utf-8").splitlines()
            sha = lines[0].strip().split()[0] if lines else None
            pv = lines[1].strip() if len(lines) > 1 else None
            return sha, pv
        except Exception:
            pass
    try:
        with open(artifact_path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest(), None
    except Exception:
        return None, None


def _artifact_sha(artifact_path: Path) -> str | None:
    sha, _ = _read_sidecar(artifact_path)
    return sha


def write_sidecar(artifact_path: Path, sha: str, pipeline_version: str) -> None:
    artifact_path.with_suffix(".sha256").write_text(
        f"{sha}\n{pipeline_version}\n", encoding="utf-8",
    )


def _cache_path(artifact_path: Path, texts: list[str]) -> Path | None:
    art_sha = _artifact_sha(artifact_path)
    if art_sha is None:
        return None
    th = texts_hash(texts)
    return _cache_dir() / f"{art_sha[:16]}_{th}.npy"


def load(artifact_path: Path, texts: list[str]) -> np.ndarray | None:
    """Return cached probabilities for (artifact, texts) or None."""
    p = _cache_path(artifact_path, texts)
    if p is None or not p.exists():
        return None
    try:
        arr = np.load(p, allow_pickle=False)
    except Exception:
        return None
    if arr.shape[0] != len(texts):
        return None
    return arr


def load_if_current(
    artifact_path: Path, pipeline_version: str, texts: list[str],
) -> np.ndarray | None:
    """Return cached probabilities only if the artifact's stored
    pipeline_version matches ``pipeline_version``. Used as a pre-check to
    skip joblib.load + transform_texts entirely when predictions are
    already cached for the right version of the pipeline.
    """
    sha, pv = _read_sidecar(artifact_path)
    if sha is None:
        return None
    if pv is not None and str(pv) != str(pipeline_version):
        return None
    from models.cache.embedding import texts_hash as _th
    p = _cache_dir() / f"{sha[:16]}_{_th(texts)}.npy"
    if not p.exists():
        return None
    try:
        arr = np.load(p, allow_pickle=False)
    except Exception:
        return None
    if arr.shape[0] != len(texts):
        return None
    return arr


def save(artifact_path: Path, texts: list[str], probs: np.ndarray) -> None:
    p = _cache_path(artifact_path, texts)
    if p is None:
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, np.asarray(probs, dtype=np.float32), allow_pickle=False)


# ── Per-sample latency sidecar ─────────────────────────────────────────────
#
# Latency is stored separately from the .npy probs file so legacy probability
# caches stay valid (load() returns the same array regardless of whether the
# sidecar exists). The sidecar is an unaligned subsample of per-prompt wall
# times in milliseconds — its length need not match the corpus; it's
# aggregated to p50/p95/p99 at read time. Lives next to the .npy as
# ``<sha16>_<texts_hash>.lat.npy``. Old caches simply have no sidecar and
# return latency=None (treated as "not yet measured").


def _latency_path(artifact_path: Path, texts: list[str]) -> Path | None:
    art_sha = _artifact_sha(artifact_path)
    if art_sha is None:
        return None
    from models.cache.embedding import texts_hash as _th
    return _cache_dir() / f"{art_sha[:16]}_{_th(texts)}.lat.npy"


def load_latencies(
    artifact_path: Path, texts: list[str],
) -> np.ndarray | None:
    """Return cached per-sample latencies in ms, or None when absent."""
    p = _latency_path(artifact_path, texts)
    if p is None or not p.exists():
        return None
    try:
        return np.load(p, allow_pickle=False)
    except Exception:
        return None


def save_latencies(
    artifact_path: Path, texts: list[str], latencies_ms: np.ndarray,
) -> None:
    p = _latency_path(artifact_path, texts)
    if p is None:
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(
        p, np.asarray(latencies_ms, dtype=np.float32), allow_pickle=False,
    )

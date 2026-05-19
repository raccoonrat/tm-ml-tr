"""cache_root.py — Process-local cache directory, per-experiment.

Every cache (embedding_cache, tfidf_cache, eval_cache, virtueguard
calibration, finetuned_embeddings) reads its subdirectory from
``get()`` instead of hardcoding a path. ``experiment_cmd`` calls
``set(experiment_dir / "cache")`` at entry, so an experiment's caches
live under its own folder and never bleed into other runs.

When no experiment is active, the cache falls back to
``cache/local/`` at project root (see ``config.CACHE_DIR``) — keeps
ad-hoc commands working. Cross-experiment baseline caches (VG / CC /
DTL) instead use ``cache/global/<system>/`` and are addressed
directly via ``models.eval.cache._global_cache_dir`` — they don't
touch this module.
"""

from __future__ import annotations

from pathlib import Path

from models.config import CACHE_DIR as _DEFAULT_CACHE_DIR

_current: Path = _DEFAULT_CACHE_DIR


def get() -> Path:
    """Return the current cache root. Defaults to project-level CACHE_DIR."""
    return _current


def set(path: Path) -> None:  # noqa: A001 — small module, name is fine
    """Override the cache root. Call this once at experiment entry."""
    global _current
    _current = Path(path)
    _current.mkdir(parents=True, exist_ok=True)


def reset() -> None:
    """Reset to the project-level default. Useful in tests."""
    global _current
    _current = _DEFAULT_CACHE_DIR

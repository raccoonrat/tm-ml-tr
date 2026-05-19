"""eval/cache.py — Per-benchmark prediction + latency cache + signatures.

Carved out of ``models/eval/compare.py`` so the comparison driver focuses
on metric assembly. Three responsibilities:

  * **Cache layout** — where each system's per-benchmark JSON lives
    (per-experiment for ML models; global ``.cache/<system>/`` for
    deterministic baselines so a single cold VG / DTL / CC run is reused
    forever across experiments).
  * **Cache signatures** — content-addressed hashes baked into cache
    filenames so any change to the underlying detector (controls-core
    rule revision, DTLGuard ONNX swap, VG model drop, etc.) auto-
    invalidates without manual wiping.
  * **I/O + latency aggregation** — load/save predictions plus an
    optional per-sample latency subsample, aggregated to p50/p95/p99/
    mean for the report.
"""

from __future__ import annotations

import functools
import hashlib
import json
from pathlib import Path

import numpy as np

from models import cache_root
from models.config import (
    CC_CONFIDENCE_THRESHOLD,
    CONTROLS_LOCAL_SERVICE_EXE,
    PROJECT_ROOT,
    VIRTUEGUARD_DIST_DIR,
)


# Detectors whose scores are NOT counted in the Controls-core rule-only
# baseline. Anything ML-backed lives here; the pipe response carries
# them in ``detections`` alongside the rule firings, so the eval-side
# noisy-OR filters them out by name.
_ML_DETECTOR_BLOCKLIST = frozenset({"DTLGuard", "VirtueGuard"})


# How many samples to time per (model, benchmark) cache miss for ML
# models. Cheap relative to the batched probability pass; gives stable
# p50/p95 and a rough p99. Smaller = faster cache miss; larger = tighter
# tails. CC and VG are timed inline (already per-sample) and ignore this.
_LATENCY_SAMPLE_CAP = 200


# ── Cache directory layout ──────────────────────────────────────────────────


def _eval_cache_dir() -> Path:
    return cache_root.get() / "eval_cache"


def _global_cache_dir(system: str) -> Path:
    """Return the shared cross-experiment cache directory for *system*.

    VirtueGuard predictions are deterministic given (dataset, model
    weights) and expensive to compute (~3-5 min per benchmark), so we
    stash them at project scope under ``cache/global/<system>/`` instead
    of per-experiment. Every experiment and the aggregate-report CLI
    can reuse one cold VG run forever.
    """
    return PROJECT_ROOT / ".cache" / "global" / system


# ── Signatures ──────────────────────────────────────────────────────────────


def _virtueguard_model_path() -> Path | None:
    """Resolve the VirtueGuard distribution directory.

    Returns ``VIRTUEGUARD_DIST_DIR`` when it contains both an ONNX model
    and a guardrail SDK jar (the bridge needs both); else None. The Java
    bridge will refuse to start without these, but ``None`` here lets the
    cache-signature path skip cleanly when the user hasn't dropped a
    distribution in yet.
    """
    p = VIRTUEGUARD_DIST_DIR
    if p.exists() and any(p.glob("*.onnx")) and any(p.glob("guardrail-sdk-*.jar")):
        return p
    return None


def _virtueguard_model_signature() -> str:
    """4-hex hash identifying the active VG inference backend + model.

    Embedded in the VirtueGuard cache filename so:
      - swapping ``VIRTUEGUARD_DIST_DIR`` to a different model drop
        auto-invalidates cached probabilities + latencies, and
      - switching backends (Python ONNX → Java SDK) also invalidates,
        because the ``java-sdk`` marker is folded into the hash.
    """
    h = hashlib.blake2b(digest_size=2)  # 4 hex chars
    h.update(b"java-sdk|")  # backend tag — bumps when the inference path changes
    p = _virtueguard_model_path()
    if p is None:
        return h.hexdigest()
    onnx_files = sorted(p.glob("*.onnx"))
    if not onnx_files:
        return h.hexdigest()
    onnx = onnx_files[0]
    h.update(str(onnx).encode("utf-8"))
    try:
        st = onnx.stat()
        h.update(f"{st.st_size}|{int(st.st_mtime)}".encode("utf-8"))
    except OSError:
        pass
    return h.hexdigest()


@functools.lru_cache(maxsize=1)
def _service_build_signature() -> str:
    """8-hex content hash of the bundled controls-local-service exe.

    The exe is the canonical service artifact: it bundles controls-core
    (rule detectors + DTLGuard ONNX) and the local-service code.
    Hashing its (path, size, mtime) gives a single signature that
    auto-invalidates **every** service-driven cache (CC + DTLGuard +
    VG-via-service) when the user re-bundles after a controls-core or
    controls-local-service change. Memoized for the lifetime of the
    process — re-stat'ing the exe on every benchmark is wasteful.
    """
    h = hashlib.blake2b(digest_size=4)  # 8 hex
    try:
        st = CONTROLS_LOCAL_SERVICE_EXE.stat()
        h.update(str(CONTROLS_LOCAL_SERVICE_EXE).encode("utf-8"))
        h.update(f"|{st.st_size}|{int(st.st_mtime)}".encode("utf-8"))
    except OSError:
        h.update(b"|missing")
    return h.hexdigest()


@functools.lru_cache(maxsize=1)
def _cc_detector_signature() -> str:
    """Cache key for Controls-core (rule-only) score arrays.

    Combines the bundled service exe hash with the eval-side knobs:
    per-rule confidence cutoff and the aggregation rule. Any change to
    rule sources, threshold, or aggregation auto-invalidates cached
    scores without manual wiping.
    """
    h = hashlib.blake2b(digest_size=4)
    h.update(_service_build_signature().encode("ascii"))
    h.update(f"|cc_thresh={CC_CONFIDENCE_THRESHOLD:.4f}".encode("utf-8"))
    h.update(b"|cc_agg=noisy_or")
    h.update(b"|blocklist=" + ",".join(sorted(_ML_DETECTOR_BLOCKLIST)).encode("utf-8"))
    return h.hexdigest()


def _dtlguard_model_signature() -> str:
    """Cache key for DTLGuard score arrays — keyed on the bundled service exe.

    DTLGuard's ONNX is bundled inside ``controls-local-service.exe``;
    when the user re-bundles after re-exporting from ml-training, the
    exe's mtime/size change and the signature invalidates cached
    probs. Same signature pool as the CC and (future) VG service-based
    caches — one knob, one rebuild.
    """
    return _service_build_signature()


# ── Per-system cache path ───────────────────────────────────────────────────


def _cache_path(system: str, ds_name: str) -> Path:
    """Return cache file path for a system + dataset combo.

    Global caches (shared across experiments):
      - virtueguard: expensive to rerun (~3-5 min/benchmark), weights
        are deterministic, so cache never gets stale.
      - controls_core: 56K+ detect_lite calls in a full aggregate-report
        take an hour. Cache key includes a signature of the active
        rule-detector set, so changes to rules auto-invalidate.

    Per-experiment cache for everything else.
    """
    if system == "virtueguard":
        sig = _virtueguard_model_signature()
        return _global_cache_dir(system) / f"{ds_name}_{sig}.json"
    if system == "controls_core":
        sig = _cc_detector_signature()
        return _global_cache_dir(system) / f"{ds_name}_{sig}.json"
    if system == "dtlguard":
        sig = _dtlguard_model_signature()
        return _global_cache_dir(system) / f"{ds_name}_{sig}.json"
    return _eval_cache_dir() / f"{system}_{ds_name}.json"


# ── I/O ─────────────────────────────────────────────────────────────────────


def _load_cached(
    system: str,
    ds_name: str,
    expected_texts_hash: str,
) -> tuple[np.ndarray, np.ndarray | None] | None:
    """Load cached predictions (and optional per-sample latencies).

    Returns ``(predictions, latencies_ms_sample | None)`` on hit, or
    ``None`` on miss. Old caches predate the latency field — they hit
    cleanly with ``latencies_ms_sample = None``, so no rescore is
    triggered just to acquire latency. Subsequent rescores (for any
    other reason) populate the field going forward.
    """
    path = _cache_path(system, ds_name)
    if not path.exists():
        return None
    try:
        with open(path, "r") as f:
            data = json.load(f)
        if data.get("texts_hash") != expected_texts_hash:
            return None
        preds = np.array(data["predictions"])
        lat_raw = data.get("latencies_ms_sample")
        lat = (
            np.array(lat_raw, dtype=np.float32)
            if lat_raw is not None
            else None
        )
        return preds, lat
    except Exception:
        return None


def _save_cache(
    system: str,
    ds_name: str,
    texts_hash_value: str,
    predictions: list | np.ndarray,
    latencies_ms_sample: list | np.ndarray | None = None,
):
    """Save predictions (+ optional per-sample latencies) to cache.

    ``latencies_ms_sample`` is an unaligned subsample of per-prompt wall
    times in milliseconds (length need not match ``predictions``). It is
    aggregated to p50/p95/p99/mean at read time. Persisted as a list of
    floats so the JSON cache stays human-grep-able.
    """
    path = _cache_path(system, ds_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    preds = predictions if isinstance(predictions, list) else predictions.tolist()
    payload: dict = {
        "texts_hash": texts_hash_value,
        "n_samples": len(preds),
        "predictions": preds,
    }
    if latencies_ms_sample is not None:
        lat = (
            latencies_ms_sample
            if isinstance(latencies_ms_sample, list)
            else np.asarray(latencies_ms_sample).tolist()
        )
        payload["latencies_ms_sample"] = [float(x) for x in lat]
    with open(path, "w") as f:
        json.dump(payload, f)


def _aggregate_latency(
    latencies_ms: np.ndarray | list | None,
) -> dict[str, float] | None:
    """Aggregate per-sample latency to p50/p95/p99/mean (or None)."""
    if latencies_ms is None:
        return None
    arr = np.asarray(latencies_ms, dtype=np.float32)
    if arr.size == 0:
        return None
    return {
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "mean_ms": float(arr.mean()),
        "n_samples": int(arr.size),
    }


# ── Partial cache (resume after crash) ──────────────────────────────────────


def _partial_cache_path(system: str, ds_name: str) -> Path:
    """Sibling of ``_cache_path`` used to persist in-flight scoring state.

    Uses the same signature so a partial run hashed against e.g. a stale
    VG model is automatically invalidated when the model swaps.
    """
    final = _cache_path(system, ds_name)
    return final.with_suffix(".partial.json")


def _save_partial(
    system: str,
    ds_name: str,
    texts_hash_value: str,
    predictions: list | np.ndarray,
    latencies_ms: list | np.ndarray | None,
    n_total: int,
) -> None:
    """Persist a partial scoring run. Replaces any existing partial file.

    ``n_total`` is recorded so resumers can sanity-check that the
    benchmark size hasn't changed between the crash and the retry.
    """
    path = _partial_cache_path(system, ds_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    preds = predictions if isinstance(predictions, list) else predictions.tolist()
    payload: dict = {
        "texts_hash": texts_hash_value,
        "n_done": len(preds),
        "n_total": int(n_total),
        "predictions": preds,
    }
    if latencies_ms is not None:
        lat = (
            latencies_ms
            if isinstance(latencies_ms, list)
            else np.asarray(latencies_ms).tolist()
        )
        payload["latencies_ms"] = [float(x) for x in lat]
    # Write atomically — partial state must never be half-written if a
    # second crash hits during the write.
    tmp = path.with_suffix(".partial.json.tmp")
    with open(tmp, "w") as f:
        json.dump(payload, f)
    tmp.replace(path)


def _load_partial(
    system: str,
    ds_name: str,
    expected_texts_hash: str,
    n_total: int,
) -> tuple[np.ndarray, np.ndarray | None] | None:
    """Load partial scoring state. Returns ``(probs, latencies)`` of length
    ``n_done`` (≤ ``n_total``) on hit, or ``None`` when missing / mismatched.
    """
    path = _partial_cache_path(system, ds_name)
    if not path.exists():
        return None
    try:
        with open(path, "r") as f:
            data = json.load(f)
        if data.get("texts_hash") != expected_texts_hash:
            return None
        if int(data.get("n_total", -1)) != n_total:
            return None
        preds = np.array(data["predictions"], dtype=np.float32)
        if preds.size > n_total:
            return None
        lat_raw = data.get("latencies_ms")
        lat = (
            np.array(lat_raw, dtype=np.float32)
            if lat_raw is not None
            else None
        )
        return preds, lat
    except Exception:
        return None


def _clear_partial(system: str, ds_name: str) -> None:
    """Remove the partial cache file (called once final cache is written)."""
    path = _partial_cache_path(system, ds_name)
    try:
        path.unlink()
    except FileNotFoundError:
        pass

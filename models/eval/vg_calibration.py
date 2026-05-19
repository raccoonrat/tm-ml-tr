"""vg_calibration.py — Calibrate VirtueGuard to the same operating point as ML models.

VirtueGuard inference goes through the official Java SDK (via the JVM
subprocess bridge in ``models.virtueguard_java``) — never through Python
onnxruntime directly. The bridge calls ``moderate(text, threshold=0)`` so
the per-category 0.5 threshold inside the SDK is bypassed and we read raw
max-of-category probabilities, which is what calibration in low-FPR
regimes needs.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from models import cache_root
from models.config import TARGET_FPR
from models.metrics import (
    CALIBRATION_SAMPLE_CAP,
    FIXED_THRESHOLD,
    USE_FIXED_THRESHOLD,
    calibrate_threshold,
)
from models.service.virtueguard import VirtueGuardJavaClient


def _calibration_path() -> Path:
    return cache_root.get() / "eval_cache" / "virtueguard_calibration.json"


def virtueguard_raw_probs(
    vg: VirtueGuardJavaClient,
    texts,
    *,
    return_latencies: bool = False,
    progress=None,
    checkpoint=None,
    checkpoint_every: int = 100,
):
    """Score ``texts`` through the Java SDK bridge.

    Returns per-sample max-of-category probability. When
    ``return_latencies`` is True, also returns a per-sample wall-time
    array (milliseconds) measured INSIDE the JVM around the
    ``moderate()`` call — IPC round-trip excluded.

    ``progress(i, n)``: optional callable invoked periodically so the
    caller can refresh a "VG (55/2000)" progress line.

    ``checkpoint(i, probs, latencies)``: optional callable invoked every
    ``checkpoint_every`` prompts with the partial arrays. VG is the
    slowest baseline (~3–5 min/benchmark) so callers wire this to
    persist partial state — a crash mid-batch only loses the last
    ``checkpoint_every`` prompts.
    """
    probs, latencies_ms = vg.score_batch(
        texts,
        progress=progress,
        checkpoint=checkpoint,
        checkpoint_every=checkpoint_every,
    )
    if return_latencies:
        return probs, latencies_ms
    return probs


def _load_vg() -> VirtueGuardJavaClient:
    """Spawn the JVM bridge and return a started client.

    Caller is responsible for ``close()`` (or use as a context manager).
    """
    vg = VirtueGuardJavaClient()
    vg.start()
    return vg


def calibrate_vg(
    texts: list[str],
    labels: list[int],
    target_fpr: float | None = None,
    val_size: float = 0.2,
    seed: int = 42,
    max_samples: int | None = CALIBRATION_SAMPLE_CAP,
    progress_callback=None,
) -> dict:
    """Calibrate VG threshold on a val split derived from (texts, labels).

    The split is deterministic (seed=42, test_size=0.2, stratified) and matches
    what `trainer.py` and `tune.py` use, so the ML and VG thresholds are
    derived from the same validation set. The val split is then capped at
    `max_samples` (stratified) BEFORE running VG ONNX inference — the usual
    val split is 100K+ rows at ~50ms per inference, so capping at 1000
    turns a multi-hour run into a 50-second run with negligible impact on
    threshold stability at FPR >= 0.1%.
    """
    if target_fpr is None:
        target_fpr = TARGET_FPR

    # Fixed-threshold mode — skip VG ONNX inference entirely and write 0.5.
    if USE_FIXED_THRESHOLD:
        result = {
            "threshold": float(FIXED_THRESHOLD),
            "target_fpr": float(target_fpr),
            "val_size": float(val_size),
            "seed": int(seed),
            "max_samples": max_samples,
            "n_val": 0,
            "n_val_malicious": 0,
            "val_metrics": {},
            "fixed_threshold": True,
        }
        _calibration_path().parent.mkdir(parents=True, exist_ok=True)
        with open(_calibration_path(), "w") as f:
            json.dump(result, f, indent=2)
        return result

    _, val_texts, _, val_labels = train_test_split(
        texts,
        labels,
        test_size=val_size,
        stratify=labels,
        random_state=seed,
    )

    if max_samples is not None and len(val_texts) > max_samples:
        _, val_texts, _, val_labels = train_test_split(
            val_texts,
            val_labels,
            test_size=max_samples,
            stratify=val_labels,
            random_state=seed,
        )

    vg = _load_vg()
    try:
        if progress_callback:
            progress_callback(0, len(val_texts))

        probs = np.zeros(len(val_texts), dtype=np.float32)
        for i, text in enumerate(val_texts):
            probs[i : i + 1] = virtueguard_raw_probs(vg, [text])
            if progress_callback and (i + 1) % 100 == 0:
                progress_callback(i + 1, len(val_texts))
        if progress_callback:
            progress_callback(len(val_texts), len(val_texts))
    finally:
        vg.close()

    threshold, metrics = calibrate_threshold(
        np.asarray(val_labels),
        probs,
        target_fpr=target_fpr,
    )

    result = {
        "threshold": float(threshold),
        "target_fpr": float(target_fpr),
        "val_size": float(val_size),
        "seed": int(seed),
        "max_samples": max_samples,
        "n_val": len(val_texts),
        "n_val_malicious": int(sum(val_labels)),
        "val_metrics": metrics,
    }

    _calibration_path().parent.mkdir(parents=True, exist_ok=True)
    with open(_calibration_path(), "w") as f:
        json.dump(result, f, indent=2)

    return result


def load_vg_calibration() -> dict:
    """Load the cached VG calibration. Raises FileNotFoundError if missing."""
    if not _calibration_path().exists():
        raise FileNotFoundError(
            f"VG calibration missing at {_calibration_path()}. "
            "Run `models eval calibrate-vg` first.",
        )
    with open(_calibration_path()) as f:
        return json.load(f)


def vg_calibration_path() -> Path:
    return _calibration_path()

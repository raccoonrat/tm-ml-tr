"""dtlguard_eval.py — Evaluate DTLGuard via the named-pipe deployment.

DTLGuard is the production rule-aware ML detector shipping in
controls-core. For latency to reflect production cost (separate process,
IPC, worker-pool dispatch, real ONNX runtime config) we score every
benchmark prompt **through controls-local-service over its Windows Named
Pipe** instead of running the detector in-process.

Contract: every detector — DTLGuard included — returns raw confidence +
severity per match; the scoring layer alone produces the 0–10 score and
the BLOCK/ALLOW verdict. AUROC/pAUC/ROC use the raw probability
(DTLGuard's single ``ScanMatch.confidence``); preds at the production
operating point are derived from ``DecisionThreshold.LOW / severity``.
"""

from __future__ import annotations

import numpy as np

from models.service.client import ControlsLocalServiceClient


_DTLGUARD_NAME = "DTLGuard"


def _load_dtlguard() -> ControlsLocalServiceClient:
    """Start (or attach to) controls-local-service and return a pipe client.

    The client connects to an already-running service if one is listening
    on the configured pipe; otherwise it spawns
    ``CONTROLS_LOCAL_SERVICE_EXE --pipe`` and waits for ``CONTROLS_READY``.
    A probe scan verifies the running build emits a DTLGuard match
    unconditionally; failures (stale exe, missing controls-core patch)
    abort with a clear rebuild instruction.
    """
    client = ControlsLocalServiceClient()
    client.start()
    return client


def dtl_prob_from_response(response: dict) -> float:
    """Extract DTLGuard's raw probability from a service ``ScanResult`` dict."""
    det = (response.get("detections") or {}).get(_DTLGUARD_NAME) or {}
    matches = det.get("matches") or []
    return float(matches[0]["confidence"]) if matches else 0.0


def dtlguard_raw_probs(
    client: ControlsLocalServiceClient,
    texts,
    *,
    return_latencies: bool = False,
    progress=None,
):
    """Score *texts* via the pipe and return raw per-prompt probabilities.

    With ``return_latencies=True``, also returns end-to-end wall-clock
    latency per prompt (ms, includes IPC) — the production-deployment
    number, not in-process ONNX cost.

    ``progress(i, n)``: optional callable invoked periodically while
    scoring, so the caller can refresh a "DTL (55/2000)" progress line.
    """
    responses = client.scan_batch(texts, progress=progress)
    probs = np.array([dtl_prob_from_response(r) for r in responses], dtype=np.float32)
    if return_latencies:
        e2e_ms = np.array([r["_e2e_ms"] for r in responses], dtype=np.float32)
        return probs, e2e_ms
    return probs


# Mirrored from controls-core ``common/enums.py`` so this project doesn't
# depend on controls_core source. Update if those values shift upstream.
_DECISION_LOW = 4.0
_SEVERITY_DTLGUARD = 8.5


def dtlguard_threshold(_client: ControlsLocalServiceClient) -> float:
    """Equivalent raw-probability cutoff implied by the scoring layer.

    There is no per-detector threshold any more — the scoring layer's
    ``DecisionThreshold.LOW`` and the detector's ``Severity`` together
    define the operating point. With no heuristic boost, BLOCK fires at
    ``confidence >= LOW / severity``. Heuristic boost shifts this lower
    on long / symbol-heavy inputs.
    """
    return _DECISION_LOW / _SEVERITY_DTLGUARD

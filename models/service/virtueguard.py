"""virtueguard.py — Subprocess client for the VirtueGuard Java SDK.

Replaces the prior Python-onnxruntime path. We spawn a long-lived JVM
running ``bridge/VirtueGuardBridge.java`` (single-file source mode, no
compile step — co-located with this module) and stream texts in /
probabilities out over stdin/stdout.

JVM startup is ~5-15s per the SDK README, so the client is designed to be
held open for the entire eval run (one client across many benchmarks). Use
as a context manager when possible; otherwise call ``close()`` explicitly
in a ``finally`` block.

Wire format: see ``bridge/VirtueGuardBridge.java`` next to this file.
"""

from __future__ import annotations

import atexit
import base64
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Iterable

import numpy as np

from models.config import VIRTUEGUARD_DIST_DIR


_BRIDGE_SRC = Path(__file__).resolve().parent / "bridge" / "VirtueGuardBridge.java"


class VirtueGuardJavaError(RuntimeError):
    """Raised when the Java bridge cannot start, communicate, or shut down."""


def _resolve_sdk_jar() -> Path:
    jar = next(VIRTUEGUARD_DIST_DIR.glob("guardrail-sdk-*.jar"), None)
    if jar is None:
        raise VirtueGuardJavaError(
            f"No guardrail-sdk-*.jar found in {VIRTUEGUARD_DIST_DIR}. "
            "Drop the VirtueGuard Java SDK into that directory or set "
            "VIRTUEGUARD_DIST_DIR.",
        )
    return jar


def _resolve_model_paths() -> tuple[Path, Path]:
    """Resolve (model.onnx, tokenizer.json) inside ``VIRTUEGUARD_DIST_DIR``.

    Picks the first ``*.onnx`` file lexicographically — the Java SDK
    accepts an explicit path so the conventional name (``model_int4.onnx``
    vs ``model_gptq_final.onnx``) doesn't matter.
    """
    onnx_files = sorted(VIRTUEGUARD_DIST_DIR.glob("*.onnx"))
    if not onnx_files:
        raise VirtueGuardJavaError(
            f"No .onnx model in {VIRTUEGUARD_DIST_DIR}",
        )
    tokenizer = VIRTUEGUARD_DIST_DIR / "tokenizer.json"
    if not tokenizer.exists():
        raise VirtueGuardJavaError(
            f"tokenizer.json not found in {VIRTUEGUARD_DIST_DIR}",
        )
    return onnx_files[0], tokenizer


def _check_java() -> None:
    if shutil.which("java") is None:
        raise VirtueGuardJavaError(
            "java executable not found on PATH. Install JDK 11+ "
            "(Java 21 is what we tested against) and ensure 'java --version' "
            "works in this shell before running VG-backed evals.",
        )


class VirtueGuardJavaClient:
    """Long-lived JVM subprocess running ``VirtueGuardBridge``.

    Recommended usage::

        with VirtueGuardJavaClient() as vg:
            probs, latencies = vg.score_batch(texts)

    Or explicit lifecycle::

        vg = VirtueGuardJavaClient()
        vg.start()
        try:
            ...
        finally:
            vg.close()

    All inference happens in the JVM via the official VirtueGuard Java SDK.
    Per-text latency is measured inside Java around the ``moderate()`` call,
    so it excludes the IPC round-trip and reflects pure inference time.
    """

    def __init__(self) -> None:
        self._proc: subprocess.Popen | None = None
        self._stderr_thread: threading.Thread | None = None
        self._stderr_lines: list[str] = []

    # ── Lifecycle ──────────────────────────────────────────────────────

    def __enter__(self) -> "VirtueGuardJavaClient":
        self.start()
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def start(self) -> None:
        if self._proc is not None:
            return
        _check_java()
        if not _BRIDGE_SRC.exists():
            raise VirtueGuardJavaError(
                f"Bridge source missing: {_BRIDGE_SRC}",
            )
        sdk_jar = _resolve_sdk_jar()
        model, tokenizer = _resolve_model_paths()

        cmd = [
            "java",
            "--class-path", str(sdk_jar),
            f"-Dvirtueai.native.dir={VIRTUEGUARD_DIST_DIR}",
            str(_BRIDGE_SRC),
            str(model),
            str(tokenizer),
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=1,
            text=True,
            encoding="utf-8",
        )

        # Drain stderr on a background thread so SDK logs don't block the
        # pipe. Keep the last 200 lines so we can include them in error
        # messages if the bridge dies.
        self._stderr_lines = []

        def _drain() -> None:
            assert self._proc is not None and self._proc.stderr is not None
            for line in self._proc.stderr:
                self._stderr_lines.append(line.rstrip())
                if len(self._stderr_lines) > 200:
                    self._stderr_lines = self._stderr_lines[-200:]

        self._stderr_thread = threading.Thread(target=_drain, daemon=True)
        self._stderr_thread.start()

        # Wait for the READY handshake.
        assert self._proc.stdout is not None
        ready = self._proc.stdout.readline().strip()
        if ready != "READY":
            self._fatal(
                f"VirtueGuard bridge did not send READY (got {ready!r})",
            )

        # Safety net: ensure the JVM is reaped even on an uncaught
        # exception in the eval pipeline. ``close()`` is idempotent, so
        # the explicit close in run_comparison's happy path is unaffected.
        atexit.register(self.close)

    def close(self) -> None:
        if self._proc is None:
            return
        proc = self._proc
        try:
            if proc.stdin and not proc.stdin.closed:
                try:
                    proc.stdin.write("\n")
                    proc.stdin.flush()
                except (BrokenPipeError, OSError):
                    pass
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        finally:
            self._proc = None
            if self._stderr_thread is not None:
                self._stderr_thread.join(timeout=2)
                self._stderr_thread = None

    def _fatal(self, msg: str) -> None:
        tail = "\n".join(self._stderr_lines[-30:])
        self.close()
        raise VirtueGuardJavaError(
            f"{msg}\n--- bridge stderr (tail) ---\n{tail}",
        )

    # ── Scoring ────────────────────────────────────────────────────────

    def score_one(
        self, text: str, *, request_id: int = 0,
    ) -> tuple[float, float]:
        """Score a single text. Returns ``(max_prob, latency_ms)``.

        Latency is measured inside the JVM around the ``moderate()`` call.
        """
        if self._proc is None:
            raise VirtueGuardJavaError(
                "Client not started — call start() or use as context manager",
            )
        b64 = base64.b64encode(text.encode("utf-8")).decode("ascii")
        line = f"{request_id}|{b64}\n"
        try:
            assert self._proc.stdin is not None
            assert self._proc.stdout is not None
            self._proc.stdin.write(line)
            self._proc.stdin.flush()
            resp = self._proc.stdout.readline()
        except BrokenPipeError:
            self._fatal("Bridge stdin/stdout broken mid-request")
        if not resp:
            self._fatal("Bridge closed stdout before responding")
        parts = resp.strip().split("|")
        if len(parts) != 3:
            self._fatal(f"Malformed bridge response: {resp!r}")
        _rid, prob_s, lat_s = parts
        try:
            return float(prob_s), float(lat_s)
        except ValueError:
            self._fatal(f"Non-numeric bridge response: {resp!r}")
            raise  # unreachable

    def score_batch(
        self,
        texts: Iterable[str],
        *,
        progress=None,
        progress_every: int = 10,
        checkpoint=None,
        checkpoint_every: int = 100,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Score a batch sequentially. Returns ``(max_probs, latencies_ms)``.

        Both arrays have length ``len(texts)``. Sequential is fine: VG
        inference (~120-400ms) dominates the IPC overhead by 3+ orders of
        magnitude.

        ``progress(i, n)``: optional callable invoked every
        ``progress_every`` prompts (and once at the end) with the
        1-based count and the total — lets the CLI refresh the
        per-benchmark line with ``"VG (55/2000)"``.

        ``checkpoint(i, probs_so_far, latencies_so_far)``: optional
        callable invoked every ``checkpoint_every`` prompts with the
        partial arrays. Lets callers persist intermediate state so a
        crash mid-benchmark doesn't lose the predictions that already
        succeeded.
        """
        texts_list = list(texts)
        n = len(texts_list)
        probs = np.zeros(n, dtype=np.float32)
        latencies = np.zeros(n, dtype=np.float32)
        for i, t in enumerate(texts_list):
            p, lat = self.score_one(t, request_id=i)
            probs[i] = p
            latencies[i] = lat
            done = i + 1
            if progress is not None and (done % progress_every == 0 or done == n):
                progress(done, n)
            if checkpoint is not None and done % checkpoint_every == 0 and done < n:
                checkpoint(done, probs[:done].copy(), latencies[:done].copy())
        return probs, latencies

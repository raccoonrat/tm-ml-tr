"""resources.py — Resource measurement, constraint checking, and CPU throttling.

Consolidates evaluation/benchmark.py functions and ml/resource_limiter.py.
Used by all evaluation modes to automatically measure and report resources.
"""

from __future__ import annotations

import os
import sys
import time
import tracemalloc
from dataclasses import dataclass, field
from typing import Callable

import psutil

from models.config import (
    DEFAULT_BENCH_ITERATIONS,
    DEFAULT_BENCH_WARMUP,
    DEFAULT_MAX_CORES,
    MAX_CPU_PCT,
    MAX_LATENCY_P99_MS,
    MAX_RAM_MB,
)


# ── Resource report ───────────────────────────────────────────────────────────


@dataclass
class ConstraintResult:
    """Result of checking a single constraint."""
    name: str
    value: float
    limit: float
    unit: str
    passed: bool


@dataclass
class ResourceReport:
    """Resource measurements for a prediction function."""
    latency_p50_ms: float = 0.0
    latency_p95_ms: float = 0.0
    latency_p99_ms: float = 0.0
    latency_mean_ms: float = 0.0
    latency_min_ms: float = 0.0
    latency_max_ms: float = 0.0
    rss_peak_mb: float = 0.0
    rss_delta_mb: float = 0.0
    cpu_percent: float = 0.0
    throughput_cps: float = 0.0
    total_calls: int = 0
    by_length: dict = field(default_factory=dict)
    component_avg_ms: dict = field(default_factory=dict)

    def check_constraints(self) -> list[ConstraintResult]:
        """Check measurements against production constraints."""
        return [
            ConstraintResult(
                name="Latency p50",
                value=self.latency_p50_ms,
                limit=MAX_LATENCY_P99_MS,
                unit="ms",
                passed=self.latency_p50_ms <= MAX_LATENCY_P99_MS,
            ),
            ConstraintResult(
                name="Latency p99",
                value=self.latency_p99_ms,
                limit=MAX_LATENCY_P99_MS,
                unit="ms",
                passed=self.latency_p99_ms <= MAX_LATENCY_P99_MS,
            ),
            ConstraintResult(
                name="Peak RAM",
                value=self.rss_peak_mb,
                limit=MAX_RAM_MB,
                unit="MB",
                passed=self.rss_peak_mb <= MAX_RAM_MB,
            ),
            ConstraintResult(
                name="CPU utilization",
                value=self.cpu_percent,
                limit=MAX_CPU_PCT,
                unit="%",
                passed=self.cpu_percent <= MAX_CPU_PCT,
            ),
        ]


# ── Percentile helper ─────────────────────────────────────────────────────────


def _percentile(values: list[float], pct: float) -> float:
    """Simple percentile without numpy dependency."""
    s = sorted(values)
    k = (len(s) - 1) * pct / 100
    f = int(k)
    c = f + 1
    if c >= len(s):
        return s[f]
    return s[f] + (k - f) * (s[c] - s[f])


# ── Measurement functions ─────────────────────────────────────────────────────


def measure_latency(
    predict_fn: Callable[[str], object],
    samples: list[str],
    warmup: int = DEFAULT_BENCH_WARMUP,
    iterations: int = DEFAULT_BENCH_ITERATIONS,
) -> dict:
    """Measure per-call latency with warmup and percentile reporting.

    Args:
        predict_fn: Function that takes a string and returns a prediction.
        samples: List of sample texts.
        warmup: Number of warmup iterations.
        iterations: Number of measurement iterations.
    """
    for _ in range(warmup):
        for p in samples:
            predict_fn(p)

    times_all: list[float] = []
    times_by_len: dict[str, list[float]] = {"short": [], "medium": [], "long": []}

    for _ in range(iterations):
        for p in samples:
            t0 = time.perf_counter()
            predict_fn(p)
            elapsed = time.perf_counter() - t0
            times_all.append(elapsed)
            bucket = "short" if len(p) < 100 else ("medium" if len(p) < 300 else "long")
            times_by_len[bucket].append(elapsed)

    return {
        "total_calls": len(times_all),
        "p50_ms": _percentile(times_all, 50) * 1000,
        "p95_ms": _percentile(times_all, 95) * 1000,
        "p99_ms": _percentile(times_all, 99) * 1000,
        "mean_ms": sum(times_all) / len(times_all) * 1000,
        "min_ms": min(times_all) * 1000,
        "max_ms": max(times_all) * 1000,
        "by_length": {
            bucket: {
                "count": len(vals),
                "p50_ms": _percentile(vals, 50) * 1000 if vals else 0,
                "p95_ms": _percentile(vals, 95) * 1000 if vals else 0,
            }
            for bucket, vals in times_by_len.items()
        },
    }


def measure_memory(
    predict_fn: Callable[[str], object],
    samples: list[str],
    iterations: int = 10,
) -> dict:
    """Measure peak memory during inference."""
    proc = psutil.Process()
    rss_before = proc.memory_info().rss
    tracemalloc.start()

    for _ in range(iterations):
        for p in samples:
            predict_fn(p)

    _current_py, peak_py = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_after = proc.memory_info().rss

    return {
        "rss_before_mb": rss_before / 1024 / 1024,
        "rss_after_mb": rss_after / 1024 / 1024,
        "rss_delta_mb": (rss_after - rss_before) / 1024 / 1024,
        "python_peak_mb": peak_py / 1024 / 1024,
    }


def measure_cpu(
    predict_fn: Callable[[str], object],
    samples: list[str],
    duration_secs: float = 5.0,
) -> dict:
    """Measure CPU utilization during sustained inference."""
    proc = psutil.Process()
    proc.cpu_percent()
    t_start = time.perf_counter()
    calls = 0

    while time.perf_counter() - t_start < duration_secs:
        for p in samples:
            predict_fn(p)
            calls += 1

    elapsed = time.perf_counter() - t_start
    cpu_pct = proc.cpu_percent()

    return {
        "duration_secs": elapsed,
        "total_calls": calls,
        "throughput_cps": calls / elapsed,
        "cpu_percent": cpu_pct,
        "cpu_count": psutil.cpu_count(),
    }


def measure_resources(
    predict_fn: Callable[[str], object],
    samples: list[str],
    warmup: int = DEFAULT_BENCH_WARMUP,
    iterations: int = DEFAULT_BENCH_ITERATIONS,
) -> ResourceReport:
    """Full resource measurement: latency + memory + CPU.

    Returns a ResourceReport with all measurements populated.
    """
    lat = measure_latency(predict_fn, samples, warmup=warmup, iterations=iterations)
    mem = measure_memory(predict_fn, samples)
    cpu = measure_cpu(predict_fn, samples)

    return ResourceReport(
        latency_p50_ms=lat["p50_ms"],
        latency_p95_ms=lat["p95_ms"],
        latency_p99_ms=lat["p99_ms"],
        latency_mean_ms=lat["mean_ms"],
        latency_min_ms=lat["min_ms"],
        latency_max_ms=lat["max_ms"],
        rss_peak_mb=max(mem["rss_after_mb"], mem["python_peak_mb"]),
        rss_delta_mb=mem["rss_delta_mb"],
        cpu_percent=cpu["cpu_percent"],
        throughput_cps=cpu["throughput_cps"],
        total_calls=lat["total_calls"],
        by_length=lat["by_length"],
    )


# ── Thread / process limits ──────────────────────────────────────────────────


def apply_thread_limits(max_threads: int = DEFAULT_MAX_CORES) -> None:
    """Set BLAS/OpenMP thread limits. MUST be called before numpy/sklearn imports."""
    n = str(max_threads)
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "BLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[var] = n


def apply_process_limits(max_cores: int = DEFAULT_MAX_CORES) -> None:
    """Lower process priority and pin to specific CPU cores."""
    try:
        proc = psutil.Process()
        if sys.platform == "win32":
            proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        else:
            os.nice(10)
        all_cpus = list(range(psutil.cpu_count(logical=True)))
        if len(all_cpus) > max_cores:
            proc.cpu_affinity(all_cpus[:max_cores])
    except (OSError, psutil.AccessDenied):
        pass


# ── Utility ───────────────────────────────────────────────────────────────────


def format_size(size_bytes: int) -> str:
    """Human-readable file size."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024**2:
        return f"{size_bytes / 1024:.1f} KB"
    else:
        return f"{size_bytes / 1024**2:.1f} MB"

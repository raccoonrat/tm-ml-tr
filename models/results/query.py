"""results/query.py — small cross-run query helpers.

Sits on top of ``loader.RunResult``. Pure list comprehensions; no DB,
no caching — the loader is fast enough that recomputing on every call
is cheaper than reasoning about staleness.

These functions are the "instead of SQL" part of the cheaper middle
path: they're enough for the report layout we currently render and for
ad-hoc analysis from a notebook / REPL.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

from models.results.loader import (
    BenchmarkResult,
    RunResult,
    SystemResult,
    load_all_runs,
)


def all_benchmarks(runs: Iterable[RunResult]) -> list[str]:
    """Sorted union of every benchmark name seen across *runs*."""
    seen: set[str] = set()
    for r in runs:
        seen.update(r.benchmarks.keys())
    return sorted(seen)


def all_systems(runs: Iterable[RunResult]) -> list[str]:
    """Sorted union of every system name seen across *runs*."""
    seen: set[str] = set()
    for r in runs:
        seen.update(r.systems)
    return sorted(seen)


def for_benchmark(
    runs: Iterable[RunResult], benchmark: str,
) -> list[tuple[RunResult, BenchmarkResult]]:
    """Pairs (run, benchmark_result) for every run that scored *benchmark*."""
    return [
        (r, r.benchmarks[benchmark])
        for r in runs
        if benchmark in r.benchmarks
    ]


def system_results(
    runs: Iterable[RunResult], benchmark: str, system: str,
) -> list[tuple[RunResult, SystemResult]]:
    """Every (run, system_result) pair where *system* scored *benchmark*."""
    pairs: list[tuple[RunResult, SystemResult]] = []
    for r in runs:
        bench = r.benchmarks.get(benchmark)
        if bench is None:
            continue
        sys_ = bench.systems.get(system)
        if sys_ is not None:
            pairs.append((r, sys_))
    return pairs


def best_per_benchmark(
    runs: Iterable[RunResult],
    *,
    metric: str = "auroc",
    exclude_systems: Iterable[str] = ("VirtueGuard", "Controls-core", "DTLGuard"),
) -> dict[str, tuple[str, str, float]]:
    """For each benchmark, return ``(run_id, system, metric_value)`` of the winner.

    Baselines are excluded by default — the lookup is meant to surface
    the strongest *trained* combo per benchmark. Pass ``exclude_systems=()``
    to include baselines.
    """
    runs = list(runs)
    excluded = frozenset(exclude_systems)
    out: dict[str, tuple[str, str, float]] = {}
    for benchmark in all_benchmarks(runs):
        best: tuple[str, str, float] | None = None
        for run, bench in for_benchmark(runs, benchmark):
            for sys_name, sys_ in bench.systems.items():
                if sys_name in excluded:
                    continue
                v = sys_.metrics.get(metric)
                if v is None:
                    continue
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    continue
                if best is None or fv > best[2]:
                    best = (run.run_id, sys_name, fv)
        if best is not None:
            out[benchmark] = best
    return out


def metric_matrix(
    runs: Iterable[RunResult],
    *,
    metric: str = "auroc",
) -> dict[str, dict[str, dict[str, float]]]:
    """``{benchmark: {system: {run_id: value}}}`` — handy for tables / heatmaps."""
    runs = list(runs)
    out: dict[str, dict[str, dict[str, float]]] = defaultdict(
        lambda: defaultdict(dict),
    )
    for run in runs:
        for bench_name, bench in run.benchmarks.items():
            for sys_name, sys_ in bench.systems.items():
                v = sys_.metrics.get(metric)
                if v is None:
                    continue
                try:
                    out[bench_name][sys_name][run.run_id] = float(v)
                except (TypeError, ValueError):
                    continue
    # Convert defaultdicts back to plain dicts for pretty repr.
    return {b: {s: dict(rs) for s, rs in sysd.items()} for b, sysd in out.items()}


def filter_runs(
    family: str | None = None,
    name_contains: str | None = None,
) -> list[RunResult]:
    """Quick filtered fetch — wraps ``load_all_runs`` for the common case."""
    runs = load_all_runs()
    if family is not None:
        runs = [r for r in runs if r.family == family]
    if name_contains is not None:
        runs = [r for r in runs if name_contains in r.name]
    return runs

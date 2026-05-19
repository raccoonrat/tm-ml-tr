"""results/loader.py — typed read-side over per-experiment JSON sidecars.

Walks ``.experiments/<family>/<name>/reports/compare_latest.json`` (plus
the neighbouring ``meta.json``) and lifts them into dataclasses. Lets UI
code take typed inputs instead of re-parsing JSON every call, and turns
cross-experiment queries from "walk 30 dirs" into list comprehensions.

Intentionally tiny — no caching, no DB, no schema migrations. The
on-disk format remains the source of truth; this module is the typed
view over it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from models.cli.experiment_cmd import DETECTOR_FAMILIES, EXPERIMENTS_DIR


# ── Records ─────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class SystemResult:
    """One detector's evaluation on one benchmark within one run."""

    system: str
    benchmark: str
    metrics: dict
    threshold: float | str | None = None
    roc: list = field(default_factory=list)
    per_category: dict = field(default_factory=dict)
    ensemble_members: list = field(default_factory=list)
    worst_errors: list = field(default_factory=list)

    # ── convenience accessors over the metrics dict ─────────────────────

    @property
    def auroc(self) -> float | None:
        return _safe_float(self.metrics.get("auroc"))

    @property
    def pauc(self) -> float | None:
        return _safe_float(self.metrics.get("pauc"))

    @property
    def recall(self) -> float | None:
        return _safe_float(self.metrics.get("recall"))

    @property
    def fpr(self) -> float | None:
        return _safe_float(self.metrics.get("fpr"))

    @property
    def precision(self) -> float | None:
        return _safe_float(self.metrics.get("precision"))

    @property
    def f1(self) -> float | None:
        return _safe_float(self.metrics.get("f1"))

    def recall_at_fpr(self, key: str = "0.010") -> float | None:
        rf = self.metrics.get("recall_at_fpr") or {}
        return _safe_float(rf.get(key))

    def latency(self, percentile: str = "p99_ms") -> float | None:
        lat = self.metrics.get("latency_ms") or {}
        return _safe_float(lat.get(percentile))


@dataclass(frozen=True)
class BenchmarkResult:
    """All systems' results on one benchmark within one run."""

    name: str
    n_samples: int
    n_malicious: int
    n_benign: int
    n_pre_filter: int | None
    overlap_pct: float | None
    systems: dict[str, SystemResult] = field(default_factory=dict)


@dataclass(frozen=True)
class RunResult:
    """Everything load-able about a single ``.experiments/<family>/<name>/`` run."""

    family: str
    name: str
    benchmarks: dict[str, BenchmarkResult] = field(default_factory=dict)
    # Provenance from meta.json (subset; full dict in ``meta``).
    git_hash: str | None = None
    git_dirty: bool | None = None
    data_hash: str | None = None
    pipeline_version: str | None = None
    meta: dict = field(default_factory=dict)
    # On-disk paths (handy for downstream lookups).
    run_dir: Path | None = None
    compare_path: Path | None = None

    @property
    def run_id(self) -> str:
        return f"{self.family}/{self.name}"

    @property
    def systems(self) -> set[str]:
        out: set[str] = set()
        for b in self.benchmarks.values():
            out.update(b.systems.keys())
        return out

    def metric(
        self,
        benchmark: str,
        system: str,
        metric: str = "auroc",
    ) -> float | None:
        """``runs[0].metric("harmbench", "DTLGuard")`` → AUROC, or None."""
        bench = self.benchmarks.get(benchmark)
        if bench is None:
            return None
        sys_ = bench.systems.get(system)
        if sys_ is None:
            return None
        return _safe_float(sys_.metrics.get(metric))


# ── Loaders ─────────────────────────────────────────────────────────────────


def load_run(family: str, name: str, *, root: Path | None = None) -> RunResult | None:
    """Load one run by ``(family, name)``. Returns None when missing."""
    base = (root or EXPERIMENTS_DIR) / family / name
    compare = base / "reports" / "compare_latest.json"
    if not compare.exists():
        return None
    return _build_run(family, name, base, compare)


def load_family(family: str, *, root: Path | None = None) -> list[RunResult]:
    """Every run with a ``compare_latest.json`` under one family."""
    fam_dir = (root or EXPERIMENTS_DIR) / family
    if not fam_dir.is_dir():
        return []
    runs: list[RunResult] = []
    for run_dir in sorted(fam_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        compare = run_dir / "reports" / "compare_latest.json"
        if not compare.exists():
            continue
        run = _build_run(family, run_dir.name, run_dir, compare)
        if run is not None:
            runs.append(run)
    return runs


def load_all_runs(*, root: Path | None = None) -> list[RunResult]:
    """Every run across every known detector family."""
    out: list[RunResult] = []
    for fam in DETECTOR_FAMILIES:
        out.extend(load_family(fam, root=root))
    return out


# ── Internals ───────────────────────────────────────────────────────────────


def _build_run(family: str, name: str, run_dir: Path, compare_path: Path) -> RunResult | None:
    try:
        compare = json.loads(compare_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    benchmarks: dict[str, BenchmarkResult] = {}
    for ds_name, ds in (compare.get("datasets") or {}).items():
        if not isinstance(ds, dict):
            continue
        systems: dict[str, SystemResult] = {}
        for sys_name, sys_data in (ds.get("systems") or {}).items():
            if not isinstance(sys_data, dict):
                continue
            systems[sys_name] = SystemResult(
                system=sys_name,
                benchmark=ds_name,
                metrics=dict(sys_data.get("metrics") or {}),
                threshold=sys_data.get("threshold"),
                roc=list(sys_data.get("roc") or []),
                per_category=dict(sys_data.get("per_category") or {}),
                ensemble_members=list(sys_data.get("ensemble_members") or []),
                worst_errors=list(sys_data.get("worst_errors") or []),
            )
        benchmarks[ds_name] = BenchmarkResult(
            name=ds_name,
            n_samples=int(ds.get("n_samples", 0) or 0),
            n_malicious=int(ds.get("n_malicious", 0) or 0),
            n_benign=int(ds.get("n_benign", 0) or 0),
            n_pre_filter=_safe_int(ds.get("n_pre_filter")),
            overlap_pct=_safe_float(ds.get("overlap_pct")),
            systems=systems,
        )

    meta_path = run_dir / "meta.json"
    meta: dict = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            meta = {}

    return RunResult(
        family=family,
        name=name,
        benchmarks=benchmarks,
        git_hash=meta.get("git_hash"),
        git_dirty=meta.get("git_dirty"),
        data_hash=meta.get("data_hash"),
        pipeline_version=meta.get("pipeline_version"),
        meta=meta,
        run_dir=run_dir,
        compare_path=compare_path,
    )


def _safe_float(v) -> float | None:
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _safe_int(v) -> int | None:
    if v is None:
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None

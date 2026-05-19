"""models.results — typed read-side over per-experiment JSON sidecars.

Single-purpose: lift the on-disk shape of
``.experiments/<family>/<name>/reports/compare_latest.json`` (plus the
neighbouring ``meta.json``) into typed records so the UI / charts /
cross-experiment queries don't have to re-parse JSON every call.

Public surface — re-exported here for short imports:

* ``load_run(family, name)``           single run.
* ``load_family(family)``              every run within a family.
* ``load_all_runs()``                  every run across every family.
* ``RunResult`` / ``BenchmarkResult`` / ``SystemResult`` dataclasses.

The loader is intentionally lazy and does NOT cache — re-reading is cheap
(JSON is tens of KB per run) and avoids a second cache-invalidation
problem. UI code is free to call ``load_all_runs()`` on every render.
"""

from models.results.loader import (
    BenchmarkResult,
    RunResult,
    SystemResult,
    load_all_runs,
    load_family,
    load_run,
)

__all__ = [
    "BenchmarkResult",
    "RunResult",
    "SystemResult",
    "load_all_runs",
    "load_family",
    "load_run",
]

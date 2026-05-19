"""test_imports.py — sub-second smoke for the package.

Catches refactor breakage without running an experiment. Verifies:

  * Every module under ``models/`` is importable (no syntax errors, no
    circular imports, no broken refs from a moved module).
  * The Typer ``app`` loads with the expected command surface.
  * Critical config paths resolve to actual filesystem locations.
  * Each public class / factory function in the service layer is
    constructable (can be referenced by the eval pipeline).

Runs in well under a second. Use this as the verification step between
refactor sub-phases when the full smoke (``models experiment -c
smoke_test``) is too slow.
"""

from __future__ import annotations

import importlib
import pkgutil
from pathlib import Path

import pytest

import models


def _all_submodules(pkg) -> list[str]:
    return [
        name
        for _finder, name, _ispkg in pkgutil.walk_packages(
            pkg.__path__, prefix=f"{pkg.__name__}.",
        )
    ]


def test_cli_surface_imports() -> None:
    """The CLI's transitive import closure loads cleanly.

    Cheap (~0.6 s): only walks what ``models.cli.app`` actually pulls in
    (the CLI commands lazy-import their heavy deps inside command
    bodies). Catches any import-level break in the user-facing flows.
    """
    from models.cli.app import app  # noqa: F401


@pytest.mark.slow
def test_all_modules_import() -> None:
    """Every module under ``models.`` imports without error.

    Slow (~6 s on cold load) because most modules pull in heavy ML deps
    (sklearn, scipy, lightgbm, xgboost). Run with ``pytest -m "not slow"``
    to skip during tight dev loops; CI / pre-commit runs the full suite
    so renames or moved-symbol regressions surface.
    """
    failures: list[tuple[str, Exception]] = []
    for name in _all_submodules(models):
        try:
            importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001 — surface every failure
            failures.append((name, exc))
    if failures:
        msg = "\n".join(f"  {n}: {type(e).__name__}: {e}" for n, e in failures)
        raise AssertionError(f"{len(failures)} module(s) failed to import:\n{msg}")


def test_cli_app_surface() -> None:
    """The Typer app exposes exactly the two user flows + the rebuild command."""
    from models.cli.app import app

    command_names = {c.name for c in app.registered_commands}
    group_names = {g.name for g in app.registered_groups}

    assert "aggregate-report" in command_names, (
        f"missing aggregate-report command — registered: {command_names}"
    )
    assert {"experiment", "report"} <= group_names, (
        f"missing experiment/report sub-app — registered: {group_names}"
    )


def test_config_paths_resolve() -> None:
    """Critical filesystem paths from ``models.config`` exist or are derivable."""
    from models.config import (
        DATASETS_DIR,
        EMBEDDER_DIR,
        PROJECT_ROOT,
        TEST_DIR,
        TRAIN_DIR,
    )

    assert PROJECT_ROOT.is_dir(), f"PROJECT_ROOT missing: {PROJECT_ROOT}"
    # DATASETS_DIR / TRAIN_DIR / TEST_DIR may be absent on a fresh
    # checkout; we just check that the path computation didn't shed a
    # required component.
    for p in (DATASETS_DIR, TRAIN_DIR, TEST_DIR, EMBEDDER_DIR):
        assert isinstance(p, Path) and len(p.parts) > 1, p


def test_service_client_constructible() -> None:
    """Pipe client + VG bridge classes are referenceable without spawning."""
    from models.service.client import ControlsLocalServiceClient
    from models.service.virtueguard import VirtueGuardJavaClient

    # Just construct — neither ``start()`` nor ``open()`` is called, so
    # no subprocess is spawned and no filesystem dependency must exist.
    client = ControlsLocalServiceClient()
    assert client._handle is None
    assert client._proc is None

    vg = VirtueGuardJavaClient()
    assert vg._proc is None


def test_data_load_module_reexports() -> None:
    """``from models.data import X`` keeps working post-restructure."""
    from models.data import (
        _dedup_key,
        build_sample_weights,
        list_datasets,
        load_test_data,
        load_training_data,
        load_validation_data,
        rebuild_suite,
    )

    # Sanity — every symbol is callable (functions, not None).
    for fn in (
        _dedup_key,
        build_sample_weights,
        list_datasets,
        load_test_data,
        load_training_data,
        load_validation_data,
        rebuild_suite,
    ):
        assert callable(fn), fn


def test_eval_extractors_pure() -> None:
    """CC / DTL extractors are pure functions over a dict-shaped response."""
    from models.eval.compare import cc_score_from_response
    from models.eval.dtlguard_eval import dtl_prob_from_response

    empty: dict = {}
    # No detections at all → 0 probability / 0 noisy-OR.
    assert dtl_prob_from_response(empty) == 0.0
    assert cc_score_from_response(empty) == 0.0

    # DTL match present → confidence flows through unchanged.
    dtl_resp = {
        "detections": {
            "DTLGuard": {"matches": [{"confidence": 0.71}]},
        },
    }
    assert dtl_prob_from_response(dtl_resp) == pytest.approx(0.71)

    # Rule-detector match above threshold contributes to noisy-OR.
    cc_resp = {
        "detections": {
            "PromptInjection": {"matches": [{"confidence": 0.9}]},
            "DTLGuard": {"matches": [{"confidence": 0.95}]},  # blocklisted
        },
    }
    score = cc_score_from_response(cc_resp, confidence_threshold=0.5)
    # Blocklist filters DTLGuard; only PromptInjection contributes.
    # Noisy-OR over a single 0.9 match clamped to 0.999 ⇒ score ≈ 0.9.
    assert 0.85 <= score <= 0.91

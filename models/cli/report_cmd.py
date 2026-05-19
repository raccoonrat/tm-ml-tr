"""report_cmd.py — `models report` CLI.

Builds a *family-level* HTML report at
``experiments/<family>/report.html`` by aggregating every
``run_*/reports/compare_latest.json`` inside the family folder. The
family is resolved from one of:

  - bare family name (``-e prompt_injection``);
  - ``<family>/<run_name>`` (``-e prompt_injection/run_pi_2m_50pct``)
    — the run is treated as a hint, only the family matters;
  - bare run name (``-e run_pi_2m_50pct``) — searched under each known
    family folder using the same logic as ``_resolve_config``.

Per-run ``report.html`` is no longer emitted by ``models report``.
"""

from __future__ import annotations

from pathlib import Path

import typer

from models.cli.console import console
from models.cli.experiment_cmd import DETECTOR_FAMILIES, EXPERIMENTS_DIR

report_app = typer.Typer(help="Build per-family HTML report.")


def _resolve_family_dir(experiment: str) -> Path:
    """Resolve `experiment` into the family directory to render.

    Accepts a bare family name, a `family/run_name` hint, or a bare run
    name (looked up under each known family). Returns the family dir
    (``experiments/<family>/``). Raises FileNotFoundError if no family
    can be determined.
    """
    # Strip trailing separators so ``-e prompt_injection/`` works too.
    name = experiment.replace("\\", "/").strip("/")

    # 1) Direct family-name match.
    if name in DETECTOR_FAMILIES:
        cand = EXPERIMENTS_DIR / name
        if cand.exists():
            return cand

    # 2) "<family>/<rest>" — treat first segment as the family hint.
    if "/" in name:
        head, _ = name.split("/", 1)
        if head in DETECTOR_FAMILIES:
            cand = EXPERIMENTS_DIR / head
            if cand.exists():
                return cand
        # Legacy flat path: ``experiments/<head>/<rest>`` as a one-off
        # (pre-family-reorg layout). Treat the head as the family.
        cand = EXPERIMENTS_DIR / head
        if cand.exists() and cand.is_dir():
            return cand

    # 3) Bare run name — search every family for a matching subfolder.
    for family in DETECTOR_FAMILIES:
        if (EXPERIMENTS_DIR / family / name).exists():
            return EXPERIMENTS_DIR / family

    # 4) Last-ditch: an `experiments/<name>/` flat folder. Treat that
    # folder itself as the family (legacy layout).
    cand = EXPERIMENTS_DIR / name
    if cand.exists() and cand.is_dir():
        return cand

    raise FileNotFoundError(
        f"Could not resolve a family directory from '{experiment}'. "
        f"Known families: {', '.join(DETECTOR_FAMILIES)}.",
    )


@report_app.callback(invoke_without_command=True)
def report(
    experiment: str = typer.Option(
        ..., "--experiment", "-e",
        help=(
            "Family name (e.g. prompt_injection), or "
            "<family>/<run_name>, or a bare run name — the renderer "
            "always aggregates every run inside the resolved family."
        ),
    ),
):
    """Rebuild ``experiments/<family>/report.html`` from every run's data.

    Charts are inline SVG inside ``report.html`` — the family report is
    the single source of truth, no sidecar chart files anywhere.
    """
    from models.report.builder import build_report

    try:
        family_dir = _resolve_family_dir(experiment)
    except FileNotFoundError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1) from e

    out = build_report(family_dir)
    console.print(f"[green]Wrote {out}[/green]")

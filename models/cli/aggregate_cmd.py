"""aggregate_cmd.py — Cross-family aggregate report.

Discovers the newest ONNX artifact under ``experiments/<family>/*/artifacts/``
for each detector family and evaluates them all against a common test suite.
Output is a SINGLE self-contained HTML at::

    reports/aggregate_<timestamp>.html

containing:

  - Aggregate matrix — rows = models (one per family + baselines),
    columns = benchmark × {pAUC@0.1, TPR@0.5%, TPR@1%, TPR@2%}.
  - All per-benchmark ROC curves stacked in one SVG block.
  - Per-benchmark Precision-Recall curves.
  - Recall @ FPR ≤ target bar chart.
  - Per-benchmark detail tables.

No sidecar files (no SUMMARY.md / no compare.json / no separate PNGs).

Example::

    models aggregate-report                       # all families, all held-out
    models aggregate-report --family prompt_injection --family general
    models aggregate-report --target-fpr 0.005
"""

from __future__ import annotations

from datetime import datetime, timezone
from html import escape
from pathlib import Path

import typer

from models.cli.console import console
from models.cli.experiment_cmd import DETECTOR_FAMILIES, EXPERIMENTS_DIR
from models.config import PROJECT_ROOT


def _discover_all_per_experiment(
    families: list[str],
) -> dict[str, list[Path]]:
    """Return ``{family: [one_onnx_per_run_*]}`` — every detector under
    ``experiments/<family>/<run_*>/artifacts/`` gets a row in the matrix.

    For each ``run_*`` directory we keep the freshest non-stacking,
    non-ensemble, non-dim_reducer ONNX. This way the report shows one
    detector per experiment (not one per family), so a family with
    several runs (e.g. ``run_pi_2m_1pct``, ``run_pi_2m_50pct``,
    ``run_pi_2m_full``) contributes a separate row for each.
    """
    out: dict[str, list[Path]] = {}
    for fam in families:
        fam_dir = EXPERIMENTS_DIR / fam
        if not fam_dir.is_dir():
            continue
        picked: list[Path] = []
        for exp_dir in sorted(fam_dir.iterdir()):
            if not exp_dir.is_dir():
                continue
            art_dir = exp_dir / "artifacts"
            if not art_dir.is_dir():
                continue
            run_candidates: list[Path] = []
            for jp in art_dir.glob("*.onnx"):
                stem = jp.stem
                if stem.startswith(("stacking_", "ensemble_", "dim_")):
                    continue
                run_candidates.append(jp)
            if not run_candidates:
                continue
            picked.append(
                max(run_candidates, key=lambda p: p.stat().st_mtime),
            )
        if picked:
            out[fam] = picked
    return out


def aggregate_report(
    family: list[str] = typer.Option(
        [],
        "--family",
        "-f",
        help=(
            "Detector family to include. Repeatable. "
            f"Available: {', '.join(DETECTOR_FAMILIES)}. "
            "Default: all present."
        ),
    ),
    test: list[str] = typer.Option(
        [],
        "--test",
        "-t",
        help=(
            "Test benchmark name (stem, under datasets/test/). Repeatable. "
            "Default: every benchmark listed in config.BENCHMARK_DATASETS."
        ),
    ),
    target_fpr: float = typer.Option(
        0.01, "--target-fpr", help="FPR used for the summary bar chart.",
    ),
    out: str | None = typer.Option(
        None,
        "--out",
        help=(
            "Output HTML path. Default: reports/aggregate-latest.html. "
            "If the file already exists, it is renamed to "
            "<stem>-<YYYYMMDD-HHMMSS>.<ext> (using its mtime) before the "
            "fresh report is written, so the latest run always lives at "
            "the canonical path and prior runs stay archived alongside."
        ),
    ),
    skip_vg: bool = typer.Option(
        False,
        "--skip-vg",
        help="Skip VirtueGuard baseline (only compare DTL families).",
    ),
    skip_dtl: bool = typer.Option(
        False,
        "--skip-dtl",
        help="Skip DTLGuard baseline (faster runs when comparing only "
             "trained ML detectors against VG / Controls-core).",
    ),
    vg_full: bool = typer.Option(
        False,
        "--vg-full",
        help=(
            "Bypass the per-run VirtueGuard cap (default: 100 prompts per "
            "benchmark per run, with cache resume across runs). Use this "
            "to populate every VG cache in one shot — slow."
        ),
    ),
    vg_overwrite: bool = typer.Option(
        False,
        "--vg-overwrite",
        help=(
            "Re-score prompts already in the VG cache instead of "
            "skipping them. Use after a VG model swap that didn't "
            "change the signature, or to refresh stale predictions."
        ),
    ),
) -> None:
    """Build a cross-family aggregate comparison report (single HTML).

    Default behaviour (no ``--family``): score EVERY discovered model
    from EVERY family against the UNION of benchmarks listed in
    ``config.BENCHMARK_DATASETS``. That puts harmful_content models on
    prompt_injection benchmarks (and vice versa) so the report shows
    how each detector generalizes outside its training family — and
    feeds the verdict's ensemble builder with cross-family pool members.
    """
    fams = list(family) or list(DETECTOR_FAMILIES)
    invalid = [f for f in fams if f not in DETECTOR_FAMILIES]
    if invalid:
        raise typer.BadParameter(
            f"Unknown family: {invalid}. Allowed: {DETECTOR_FAMILIES}",
        )

    cross_family = len(fams) > 1
    if cross_family:
        console.print(
            f"[bold cyan]Cross-family report[/bold cyan]: "
            f"{len(fams)} families × union of benchmarks. "
            f"Every model gets scored on every benchmark.",
        )

    # 1. Discover one artifact per experiment dir (NOT one per family).
    # Every detector under experiments/<family>/<run_*>/artifacts/ gets
    # a row in the matrix, so e.g. run_pi_2m_1pct vs run_pi_2m_50pct vs
    # run_pi_2m_full all show up side-by-side.
    console.print(f"[bold]Discovering artifacts for:[/bold] {', '.join(fams)}")
    family_picks = _discover_all_per_experiment(fams)
    if not family_picks:
        console.print("[red]No ONNX artifacts found in any family.[/red]")
        raise typer.Exit(1)
    # Flat list of (family, path) for downstream rendering, plus a flat
    # list of just paths for the comparison engine.
    picks: list[tuple[str, Path]] = []
    for fam in fams:
        for path in family_picks.get(fam, []):
            picks.append((fam, path))
            mtime = datetime.fromtimestamp(path.stat().st_mtime).strftime(
                "%Y-%m-%d %H:%M",
            )
            rel = path.relative_to(PROJECT_ROOT) if path.is_absolute() else path
            console.print(
                f"  [cyan]{fam:18s}[/cyan] {rel} ([dim]{mtime}[/dim])",
            )
    missing = [f for f in fams if f not in family_picks]
    if missing:
        console.print(
            f"[yellow]  skipped (no artifact): {', '.join(missing)}[/yellow]",
        )
    console.print(f"[bold]Total detectors:[/bold] {len(picks)}")

    # 2. Resolve the test suite.
    from models.config import BENCHMARK_DATASETS, TEST_DIR

    test_names = list(test) or list(BENCHMARK_DATASETS)
    dataset_paths: dict[str, Path] = {}
    for name in test_names:
        p = TEST_DIR / f"{name}.csv"
        if p.exists():
            dataset_paths[name] = p
        else:
            console.print(f"[yellow]  test missing: {name}[/yellow]")
    if not dataset_paths:
        console.print("[red]No test benchmarks resolved.[/red]")
        raise typer.Exit(1)
    console.print(f"[bold]Benchmarks:[/bold] {', '.join(dataset_paths)}")

    # 3. Output path — single canonical HTML at reports/aggregate-latest.html.
    # Prior runs are archived (not overwritten) so the user can keep
    # comparing yesterday's report against today's. See
    # ``_archive_existing`` for the rename rules.
    if out is None:
        out_path = PROJECT_ROOT / ".reports" / "aggregate-latest.html"
    else:
        out_path = Path(out)
        if not out_path.is_absolute():
            out_path = PROJECT_ROOT / out_path
        if out_path.suffix.lower() != ".html":
            out_path = out_path.with_suffix(".html")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 4. Run the comparison.
    from models.eval.compare import run_comparison

    model_paths = [str(p) for _fam, p in picks]
    console.print(
        f"[bold]Scoring[/bold] ({len(model_paths)} models × "
        f"{len(dataset_paths)} benchmarks)...",
    )

    import time as _time
    _last_print = [_time.monotonic()]

    def _progress(msg: str, cur: int, total: int) -> None:
        # Throttle: at most one line per second to keep output readable.
        now = _time.monotonic()
        if now - _last_print[0] < 1.0:
            return
        _last_print[0] = now
        console.print(f"  [dim][{cur + 1}/{total}] {msg}[/dim]")

    result = run_comparison(
        model_paths=model_paths,
        dataset_paths=dataset_paths,
        use_virtueguard=not skip_vg,
        use_dtlguard=not skip_dtl,
        use_controls_core=True,
        vg_full_cache=vg_full,
        vg_overwrite=vg_overwrite,
        progress_callback=_progress,
    )

    # 5. Coverage audit — surface any (model, benchmark) gaps so the
    # user knows what's missing before they read the report. The matrix
    # always shows a row for every model + CC + VG, but a missing entry
    # renders as "—" so it's worth flagging here.
    _print_coverage(result, picks=picks, skip_vg=skip_vg)

    # 6. Render the single HTML.
    console.print("[bold]Rendering[/bold]...")
    html = _render_html(
        result=result,
        picks=picks,
        missing=missing,
        target_fpr=target_fpr,
    )
    archived = _archive_existing(out_path)
    out_path.write_text(html, encoding="utf-8")

    console.print()
    if archived:
        console.print(
            f"[dim]Archived previous report → {archived}[/dim]",
        )
    console.print(f"[bold green]Wrote aggregate report:[/bold green] {out_path}")


def _archive_existing(out_path: Path) -> Path | None:
    """Rename an existing file at ``out_path`` to ``<stem>-<mtime>.<ext>``.

    Uses the file's modification time so the archived filename reflects
    when the report was generated. Returns the archived Path, or None
    if nothing existed at ``out_path``. Collisions (same-second runs)
    fall back to ``<stem>-<mtime>-N.<ext>``.
    """
    if not out_path.exists():
        return None
    mtime = datetime.fromtimestamp(out_path.stat().st_mtime)
    ts = mtime.strftime("%Y%m%d-%H%M%S")
    archived = out_path.with_name(f"{out_path.stem}-{ts}{out_path.suffix}")
    n = 1
    while archived.exists():
        archived = out_path.with_name(
            f"{out_path.stem}-{ts}-{n}{out_path.suffix}",
        )
        n += 1
    out_path.rename(archived)
    return archived


def _print_coverage(
    result: dict,
    *,
    picks: list[tuple[str, Path]],
    skip_vg: bool,
) -> None:
    """Console summary of (model, benchmark) coverage and baseline presence."""
    datasets = result.get("datasets") or {}
    if not datasets:
        return

    # Surface baseline load failures loudly — these explain whole-row
    # gaps in the matrix and are otherwise easy to miss in stderr.
    baseline_status = result.get("baseline_status") or {}
    if baseline_status:
        for name, msg in baseline_status.items():
            console.print(f"[red]✗ {name} did not load:[/red] {msg}")
        console.print(
            "[red]  → matrix rows for these baselines will be all-dashes "
            "until the underlying issue is fixed.[/red]",
        )

    model_stems = [p.stem for _fam, p in picks]
    expected_baselines: list[str] = ["Controls-core"]
    if not skip_vg:
        expected_baselines.append("VirtueGuard")

    skipped_benches: list[str] = []
    missing: list[tuple[str, str, str]] = []  # (system, benchmark, reason)

    for ds_name, ds in datasets.items():
        if ds.get("skipped"):
            skipped_benches.append(ds_name)
            continue
        sys_map = ds.get("systems") or {}
        for stem in model_stems:
            entry = sys_map.get(stem)
            if entry is None:
                missing.append((stem, ds_name, "not scored"))
            elif entry.get("error"):
                missing.append((stem, ds_name, f"error: {entry['error']}"))
        for b in expected_baselines:
            if b not in sys_map:
                missing.append((b, ds_name, "not scored"))

    n_models = len(model_stems)
    n_baselines = len(expected_baselines)
    n_bench = len(datasets)
    n_active_bench = n_bench - len(skipped_benches)
    expected = (n_models + n_baselines) * n_active_bench
    actual = expected - len(missing)

    console.print(
        f"[bold]Coverage:[/bold] {actual}/{expected} cells scored "
        f"({n_models} models + {n_baselines} baselines × "
        f"{n_active_bench}/{n_bench} benchmarks)",
    )
    if skipped_benches:
        console.print(
            f"  [yellow]skipped benchmarks "
            f"(clean subset too small): "
            f"{', '.join(skipped_benches)}[/yellow]",
        )
    if missing:
        # Group by system so the output stays compact even when a whole
        # row is missing (e.g. VG never loaded).
        by_system: dict[str, list[str]] = {}
        for s, b, _r in missing:
            by_system.setdefault(s, []).append(b)
        for s, benches in by_system.items():
            console.print(
                f"  [yellow]{s}: missing on {len(benches)} bench"
                f"({'es' if len(benches) != 1 else ''}): "
                f"{', '.join(benches)}[/yellow]",
            )


def _render_html(
    *,
    result: dict,
    picks: list[tuple[str, Path]],
    missing: list[str],
    target_fpr: float,
) -> str:
    """Assemble the single-file HTML for the aggregate report.

    Charts: vendored Plotly (interactive ROC w/ log-X by default + PR +
    grouped bar). Falls back to inline SVG if the Plotly bundle is
    missing — keeps the report self-contained either way.
    """
    from models.report.builder import (
        _CSS,
        _INLINE_JS,
        _build_aggregate_matrix,
        _build_perbench_tables,
        _build_toolbar,
        _build_verdict_strip,
    )

    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
    title = f"Aggregate comparison — {datetime.now().strftime('%Y-%m-%d %H:%M')}"

    parts: list[str] = []
    parts.append("<!doctype html><html><head><meta charset='utf-8'>")
    parts.append(f"<title>{escape(title)}</title>")
    parts.append(f"<style>{_CSS}</style></head><body>")
    parts.append("<nav class='toc'></nav>")
    parts.append(f"<h1>{escape(title)}</h1>")

    # Caption: detector count + test suite.
    n_bench = len(result.get("datasets") or {})
    n_families = len({fam for fam, _p in picks})
    parts.append(
        f"<p class='caption'>{len(picks)} detectors across {n_families} "
        f"families × {n_bench} benchmarks. "
        f"One ONNX per experiment (freshest non-stacking/ensemble).</p>",
    )
    parts.append(_build_toolbar())

    # Verdict strip + aggregate matrix (rows=systems, cols=bench×metric).
    parts.append("<section class='screenshot'>")
    parts.extend(_build_verdict_strip(result))
    parts.extend(_build_aggregate_matrix(result))
    parts.append("</section>")

    # Interactive Plotly charts (ROC log-X, PR, recall bars).
    # ``plotly_assets()`` raises FileNotFoundError if the vendored JS is
    # missing — that's a hard failure (no SVG fallback) since plotly is
    # the project's only chart renderer.
    if result.get("datasets"):
        from models.report.plotly import (
            chart_helpers_script,
            plotly_assets,
            pr_chart_html,
            recall_bar_chart_html,
            roc_chart_html,
        )
        parts.append(plotly_assets())
        parts.append(chart_helpers_script())
        parts.append("<h2 class='page-break'>ROC</h2>")
        parts.append(roc_chart_html(result))
        parts.append("<h2 class='page-break'>Precision-Recall</h2>")
        parts.append(pr_chart_html(result))
        parts.append(
            f"<h2 class='page-break'>Recall @ FPR &le; "
            f"{target_fpr * 100:.1f}%</h2>",
        )
        parts.append(recall_bar_chart_html(result, target_fpr=target_fpr))

    # Per-benchmark detail tables (full metric grid per benchmark).
    parts.extend(_build_perbench_tables(result))

    # Artifact provenance — moved to the end so the matrix + charts
    # (the actual signal) own the top of the page; provenance is for
    # auditing once you've found something interesting.
    parts.append("<h2 class='page-break'>Artifacts</h2>")
    parts.append(
        "<table><thead><tr><th>Family</th><th>Experiment</th>"
        "<th>Artifact</th><th>Modified</th></tr></thead><tbody>",
    )
    for fam, path in picks:
        mtime = datetime.fromtimestamp(path.stat().st_mtime).strftime(
            "%Y-%m-%d %H:%M",
        )
        try:
            rel = path.relative_to(PROJECT_ROOT)
        except ValueError:
            rel = path
        # Experiment dir is the path's grandparent (artifacts/<file>.onnx
        # → run_<name>/artifacts/<file>.onnx, so parents[1] is run_<name>).
        exp_name = path.parents[1].name if len(path.parents) >= 2 else "—"
        parts.append(
            f"<tr><td>{escape(fam)}</td>"
            f"<td><code>{escape(exp_name)}</code></td>"
            f"<td><code>{escape(str(rel))}</code></td>"
            f"<td class='dim'>{escape(mtime)}</td></tr>",
        )
    if missing:
        parts.append(
            f"<tr><td colspan='4' class='dim'>"
            f"skipped (no artifact): {escape(', '.join(missing))}</td></tr>",
        )
    parts.append("</tbody></table>")

    parts.append(
        f"<p class='dim' style='margin-top:32px'>Generated {escape(now_iso)} "
        f"— <code>models aggregate-report</code> to rebuild.</p>",
    )
    parts.append(f"<script>{_INLINE_JS}</script>")
    parts.append("</body></html>")

    return "\n".join(parts)

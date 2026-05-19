"""console.py — Rich console formatting, progress bars, live dashboards, constraint panels."""

from __future__ import annotations

import time

import psutil
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table
from rich.text import Text

console = Console()

# ── Banner ────────────────────────────────────────────────────────────────────

BANNER = r"""[bold cyan]
                    _      _
  _ __ ___    ___  | |  __| |  ___
 | '_ ` _ \  / _ \ | | / _` | / __|
 | | | | | || (_) || || (_| | \__ \
 |_| |_| |_| \___/ |_| \__,_| |___/
[/bold cyan]
[dim]  AI Security Controls - ML Service[/dim]
"""


def print_banner():
    console.print(BANNER)


# ── Dataset validation ────────────────────────────────────────────────────────


def check_datasets_exist():
    """Warn if the configured datasets directory is missing."""
    from models.config import DATASETS_DIR, TRAIN_DIR

    if not DATASETS_DIR.exists():
        console.print(
            f"[red]Datasets directory not found:[/red] {DATASETS_DIR}\n"
            f"  Set [bold]DATASETS_DIR[/bold] env var to point at the curated "
            "dataset tree."
        )
        raise SystemExit(1)
    if not TRAIN_DIR.exists() or not list(TRAIN_DIR.glob("*.csv")):
        console.print(
            f"[yellow]Warning:[/yellow] No training CSVs in {TRAIN_DIR}\n"
            f"  Run the converter scripts in raw_data/<dataset>/ to generate them."
        )


# ── Progress bars ─────────────────────────────────────────────────────────────


def get_progress() -> Progress:
    """Create a rich progress bar."""
    return Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    )


# ── Constraint panel ──────────────────────────────────────────────────────────


def print_constraints(constraints: list, fpr: float | None = None, fpr_target: float | None = None):
    """Print resource constraints as a styled panel."""
    from models.config import TARGET_FPR

    if fpr_target is None:
        fpr_target = TARGET_FPR

    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    table.add_column("Status", justify="center")
    table.add_column("Limit", justify="right", style="dim")

    for c in constraints:
        status = "[green]PASS[/green]" if c.passed else "[red]FAIL[/red]"
        table.add_row(c.name, f"{c.value:.1f} {c.unit}", status, f"(limit: {c.limit:.0f} {c.unit})")

    if fpr is not None:
        fpr_passed = fpr <= fpr_target
        status = "[green]PASS[/green]" if fpr_passed else "[red]FAIL[/red]"
        table.add_row("FPR", f"{fpr:.2%}", status, f"(limit: {fpr_target:.2%})")

    console.print(Panel(table, title="[bold]Resource Constraints", border_style="blue"))


# ── Metrics table ─────────────────────────────────────────────────────────────


def print_metrics(metrics: dict, title: str = "Metrics"):
    """Print classification metrics as a table."""
    table = Table(title=title, show_header=True, header_style="bold cyan")
    table.add_column("Metric")
    table.add_column("Value", justify="right")

    key_order = ["accuracy", "precision", "recall", "f1", "fpr", "pauc", "auroc", "tp", "fp", "fn", "tn"]
    for key in key_order:
        if key in metrics and metrics[key] is not None:
            val = metrics[key]
            if key == "recall" and "recall_ci_lo" in metrics:
                lo, hi = metrics["recall_ci_lo"], metrics["recall_ci_hi"]
                table.add_row(key, f"{val:.2%} [{lo:.2%} – {hi:.2%}]")
                continue
            if key == "fpr" and "fpr_ci_lo" in metrics:
                lo, hi = metrics["fpr_ci_lo"], metrics["fpr_ci_hi"]
                table.add_row(key, f"{val:.2%} [{lo:.2%} – {hi:.2%}]")
                continue
            if isinstance(val, float):
                if key in ("tp", "fp", "fn", "tn"):
                    table.add_row(key.upper(), str(int(val)))
                else:
                    table.add_row(key.upper(), f"{val:.4f}")
            else:
                table.add_row(key.upper(), str(val))

    console.print(table)


# ── Ensemble contribution table ───────────────────────────────────────────────


def print_ensemble_contributions(contributions, ensemble_metrics):
    """Print ensemble contribution analysis table."""
    table = Table(title="Ensemble Contribution Analysis", show_header=True, header_style="bold cyan")
    table.add_column("Model")
    table.add_column("Recall (alone)", justify="right")
    table.add_column("+Recall", justify="right")
    table.add_column("+FPR impact", justify="right")
    table.add_column("Unique catches", justify="right")
    table.add_column("Status", justify="center")

    for c in contributions:
        status_style = "[green]KEEP[/green]" if c.recommendation == "KEEP" else "[yellow]DROP?[/yellow]"
        table.add_row(
            c.name,
            f"{c.recall_standalone:.4f}",
            f"{c.recall_marginal:+.4f}",
            f"{c.fpr_impact:+.4f}",
            str(c.unique_catches),
            status_style,
        )

    table.add_section()
    table.add_row(
        "[bold]Full ensemble",
        f"[bold]{ensemble_metrics['recall']:.4f}",
        "--",
        f"[bold]{ensemble_metrics['fpr']:.4f}",
        "--",
        "",
    )

    console.print(table)


# ── Training results table ────────────────────────────────────────────────────


def print_training_results(results: list[dict], title: str = "Training Results"):
    """Print training results comparison table."""
    table = Table(title=title, show_header=True, header_style="bold cyan")
    table.add_column("Model")
    table.add_column("Threshold", justify="right")
    table.add_column("Recall", justify="right")
    table.add_column("FPR", justify="right")
    table.add_column("AUROC", justify="right")
    table.add_column("Precision", justify="right")
    table.add_column("F1", justify="right")
    table.add_column("Latency", justify="right")
    table.add_column("Size", justify="right")

    from models.resources import format_size

    for r in results:
        m = r.get("cal_metrics", {})
        if not m:
            continue
        auroc = m.get("auroc")
        table.add_row(
            r["name"],
            f"{r.get('cal_threshold', 0):.3f}",
            f"{m.get('recall', 0):.4f}",
            f"{m.get('fpr', 0):.4f}",
            f"{auroc:.4f}" if auroc is not None else "--",
            f"{m.get('precision', 0):.4f}",
            f"{m.get('f1', 0):.4f}",
            f"{r.get('latency_ms', 0):.1f} ms" if "latency_ms" in r else "--",
            format_size(r["size_bytes"]) if "size_bytes" in r else "--",
        )

    console.print(table)


# ── Feature importance table ──────────────────────────────────────────────────


def print_feature_importance(val_results: list[dict]):
    """Print a feature importance summary for models that have meta features."""
    # Collect all results that have importance data with meta features
    relevant = [
        r for r in val_results
        if r.get("feature_importance") and len(r["feature_importance"]) > 1
    ]
    if not relevant:
        return

    console.print()
    table = Table(
        title="Feature Importance (meta features)",
        show_header=True,
        header_style="bold cyan",
    )
    table.add_column("Model")

    # Gather all meta feature names across all models
    meta_names: list[str] = []
    for r in relevant:
        for k in r["feature_importance"]:
            if k != "text_features" and k not in meta_names:
                meta_names.append(k)

    table.add_column("Text", justify="right")
    for name in meta_names:
        table.add_column(name, justify="right")

    for r in relevant:
        imp = r["feature_importance"]
        row = [r["name"]]
        row.append(f"{imp.get('text_features', 0):.1%}")
        for name in meta_names:
            val = imp.get(name, 0.0)
            # Highlight meta features contributing > 5%
            if val >= 0.05:
                row.append(f"[bold green]{val:.1%}[/bold green]")
            elif val >= 0.01:
                row.append(f"{val:.1%}")
            else:
                row.append(f"[dim]{val:.1%}[/dim]")
        table.add_row(*row)

    console.print(table)


# ── Tuning results table ─────────────────────────────────────────────────────


def print_tuning_results(results: list[dict]):
    """Print tuning grid search results."""
    has_meta = any(r.get("meta_features") for r in results)

    table = Table(title="Tuning Results", show_header=True, header_style="bold cyan")
    table.add_column("Feature")
    table.add_column("Classifier")
    if has_meta:
        table.add_column("Meta")
    table.add_column("Threshold", justify="right")
    table.add_column("Recall", justify="right")
    table.add_column("FPR", justify="right")
    table.add_column("F1", justify="right")

    for r in results:
        row = [
            r["feature"],
            r["classifier"],
        ]
        if has_meta:
            meta = r.get("meta_features")
            row.append("yes" if meta else "-")
        row.extend([
            f"{r['threshold']:.3f}",
            f"{r['recall']:.4f}",
            f"{r['fpr']:.4f}",
            f"{r['f1']:.4f}",
        ])
        table.add_row(*row)

    console.print(table)


# ── Combined results ──────────────────────────────────────────────────────────


def print_combined_results(result: dict):
    """Print combined (core + ML) evaluation results."""
    table = Table(title="Combined Evaluation", show_header=True, header_style="bold cyan")
    table.add_column("Mode")
    table.add_column("Recall", justify="right")
    table.add_column("FPR", justify="right")
    table.add_column("Precision", justify="right")
    table.add_column("TP", justify="right")
    table.add_column("FP", justify="right")

    for mode_name, key in [("Regex only", "regex_only"), ("ML only", "ml_only"), ("Combined", "combined")]:
        m = result.get(key, {})
        if not m:
            continue
        table.add_row(
            mode_name,
            f"{m.get('recall', 0):.4f}",
            f"{m.get('fpr', 0):.4f}",
            f"{m.get('precision', 0):.4f}",
            str(m.get("tp", 0)),
            str(m.get("fp", 0)),
        )

    console.print(table)

    contrib = result.get("contribution", {})
    if contrib:
        console.print(f"\n  Regex-only catches: [cyan]{contrib.get('regex_only_catches', 0)}[/cyan]")
        console.print(f"  ML-only catches:    [cyan]{contrib.get('ml_only_catches', 0)}[/cyan]")
        console.print(f"  Both catch:         [cyan]{contrib.get('both_catch', 0)}[/cyan]")


# ── Live training dashboard ──────────────────────────────────────────────────


def _fpr_style(fpr: float) -> str:
    """Color FPR based on constraint threshold."""
    if fpr <= 0.01:
        return "green"
    elif fpr <= 0.05:
        return "yellow"
    return "red"


# Module-level pointer to the active live display; set by __enter__ so
# the trainer (and its XGB/LGBM iter callbacks) can push lines into the
# in-memory ring buffer without passing the display down through every call.
_active_display: "LiveTrainingDisplay | None" = None


def push_log_line(line: str) -> None:
    """Route a single iteration line into the active live display's ring
    buffer. Safe to call when no display is active.
    """
    disp = _active_display
    if disp is None:
        return
    disp._heartbeat(line)


def push_live_phase(text: str) -> None:
    """Update the pending-row phase text in the live display. Meant for
    real-time per-iteration progress (e.g. XGB round counter + metrics).

    Separate from ``push_log_line`` — that writes to the history ring
    (which holds only the last 8 lines); this one just replaces the
    single-line phase indicator so high-frequency updates don't flood.
    """
    disp = _active_display
    if disp is None:
        return
    disp._phase = text
    try:
        disp._live.update(disp._build())
    except Exception:
        pass


def _process_stats() -> tuple[float, float, float]:
    """Return (rss_mb, cpu_percent_instant, cpu_time_total_s).

    cpu_time_total_s is the monotonic sum of user+system CPU seconds for
    the training process. Monotonic → if it stops incrementing between
    refreshes, the process is genuinely idle. Prefer it over
    cpu_percent for "is the trainer alive?" checks.
    """
    proc = psutil.Process()
    rss_mb = proc.memory_info().rss / 1024 / 1024
    cpu_pct = proc.cpu_percent(interval=0)
    ct = proc.cpu_times()
    cpu_time_s = ct.user + ct.system
    return rss_mb, cpu_pct, cpu_time_s


class LiveTrainingDisplay:
    """Rich Live display that updates as each model finishes training.

    Usage::

        with LiveTrainingDisplay(total_combos=12) as display:
            # before training starts
            display.start_step("tfidf + SGD", 1)
            # ... train ...
            display.finish_step(result_dict)
    """

    def __init__(self, total: int):
        self._total = total
        self._current = 0
        self._current_name = ""
        self._phase = ""
        self._step_t0 = time.monotonic()
        self._results: list[dict] = []
        self._best_idx = -1
        self._best_recall = -1.0
        self._t0 = time.monotonic()
        self._last_cpu_time = 0.0
        self._progress = Progress(
            SpinnerColumn(),
            TextColumn("[bold blue]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
        )
        self._task = self._progress.add_task("Training", total=total)
        self._live = Live(self._build(), console=console, refresh_per_second=4)

    # -- context manager --

    def __enter__(self):
        global _active_display
        psutil.Process().cpu_percent(interval=0)  # prime cpu_percent baseline
        self._live.start()
        _active_display = self
        return self

    def __exit__(self, *exc):
        global _active_display
        self._progress.update(
            self._task,
            completed=self._total,
            description="Training complete",
        )
        self._current_name = ""
        self._live.update(self._build())
        self._live.stop()
        _active_display = None
        # Print final results table to permanent console output
        self._print_final()

    # -- public api --

    def start_step(self, name: str, step: int):
        """Call BEFORE training a combo."""
        self._current = step
        self._current_name = name
        self._phase = ""
        self._step_t0 = time.monotonic()
        self._progress.update(self._task, completed=step - 1, description=f"Training {name}")
        self._live.update(self._build())
        self._heartbeat(f"start {name}")

    def set_phase(self, phase: str):
        """Record intra-combo phase (e.g. 'featurize', 'fit', 'eval', 'save').

        When no combo has started yet (pre-combo setup: data load,
        train/val split, feature build), also surface the phase on the
        bar description — the per-combo table row only renders after
        ``start_step``, so without this update the user sees a silent
        bar at ``0/N`` for tens of seconds while embedding fits run.
        """
        self._phase = phase
        if not self._current_name:
            # Pre-combo: bar has no per-combo description yet.
            self._progress.update(self._task, description=f"Setup: {phase}")
        self._live.update(self._build())
        self._heartbeat(f"{self._current_name or 'setup'} | {phase}")

    def finish_step(self, result: dict):
        """Call AFTER training a combo with the result dict."""
        self._results.append(result)
        cal = result.get("cal_metrics", {})
        tm = result.get("train_metrics", {}) or {}
        te = result.get("test_metrics", {}) or {}
        auroc = cal.get("auroc") or 0.0
        train_auc = tm.get("auroc") or 0.0
        test_auc = te.get("auroc")
        # Rank by test AUROC when available, fall back to val AUROC.
        ranking_score = test_auc if test_auc is not None else auroc
        if ranking_score > self._best_recall:
            self._best_recall = ranking_score
            self._best_idx = len(self._results) - 1
        self._progress.update(self._task, completed=self._current)
        self._phase = ""
        self._live.update(self._build())
        took = time.monotonic() - self._step_t0
        gap = train_auc - auroc
        gap_tag = ""
        if gap > 0.10:
            gap_tag = " [red](overfit)[/red]"
        elif gap > 0.05:
            gap_tag = " [yellow](overfit?)[/yellow]"
        test_tag = f" test={test_auc:.4f}" if test_auc is not None else ""
        self._heartbeat(
            f"done {result.get('name', '?')} ({took:.1f}s, "
            f"train={train_auc:.4f} val={auroc:.4f}{test_tag}{gap_tag})",
        )

    def _heartbeat(self, line: str) -> None:
        """Append a timestamped heartbeat line to the in-memory ring buffer
        the live display renders at the bottom.
        """
        from datetime import datetime, timezone
        ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
        if not hasattr(self, "_log_ring"):
            self._log_ring: list[str] = []
        self._log_ring.append(f"[{ts}] {line}")
        self._log_ring = self._log_ring[-8:]  # keep last 8 lines

    @property
    def results(self) -> list[dict]:
        return list(self._results)

    # -- layout builder (for live refreshes) --

    def _build(self):
        from models.resources import format_size

        table = Table(
            show_header=True,
            header_style="bold cyan",
            box=None,
            padding=(0, 1),
            expand=True,
        )
        table.add_column("#", justify="right", style="dim", width=3)
        table.add_column("Model", min_width=22)
        table.add_column("Train AUC", justify="right", width=9)
        table.add_column("Val AUC", justify="right", width=8)
        table.add_column("Test AUC", justify="right", width=9)
        table.add_column("Test FPR", justify="right", width=9)
        table.add_column("Test Recall", justify="right", width=11)
        table.add_column("Fit", justify="right", width=7)
        table.add_column("Latency", justify="right", width=8)
        table.add_column("Size", justify="right", width=7)

        for i, r in enumerate(self._results):
            m = r.get("cal_metrics", {})
            tm = r.get("train_metrics", {}) or {}
            te = r.get("test_metrics", {}) or {}
            is_best = i == self._best_idx
            val_auroc = m.get("auroc")
            train_auc = tm.get("auroc")
            test_auc = te.get("auroc")
            test_fpr = te.get("fpr")
            test_recall = te.get("recall")
            row_style = "bold" if is_best else ""
            mark = " *" if is_best else ""

            fit_s = r.get("fit_time_s")
            if r.get("cached"):
                fit_cell = "[dim]cached[/dim]"
            else:
                fit_cell = f"{fit_s:.1f}s" if fit_s is not None else "--"

            # Overfit gap coloring — train vs val
            train_cell = f"{train_auc:.4f}" if train_auc is not None else "[dim]--[/dim]"
            if train_auc is not None and val_auroc is not None:
                gap = train_auc - val_auroc
                if gap > 0.10:
                    train_cell = f"[red]{train_auc:.4f}[/red]"
                elif gap > 0.05:
                    train_cell = f"[yellow]{train_auc:.4f}[/yellow]"

            # Test AUC — highlight generalization vs val
            test_cell = f"{test_auc:.4f}" if test_auc is not None else "[dim]--[/dim]"
            if test_auc is not None and val_auroc is not None:
                drop = val_auroc - test_auc
                if drop > 0.10:
                    test_cell = f"[red]{test_auc:.4f}[/red]"
                elif drop > 0.05:
                    test_cell = f"[yellow]{test_auc:.4f}[/yellow]"

            test_fpr_cell = (
                f"[{_fpr_style(test_fpr)}]{test_fpr:.4f}[/{_fpr_style(test_fpr)}]"
                if test_fpr is not None else "[dim]--[/dim]"
            )
            test_recall_cell = (
                f"{test_recall:.4f}" if test_recall is not None else "[dim]--[/dim]"
            )

            table.add_row(
                str(i + 1),
                f"{r['name']}{mark}",
                train_cell,
                f"{val_auroc:.4f}" if val_auroc is not None else "--",
                test_cell,
                test_fpr_cell,
                test_recall_cell,
                fit_cell,
                f"{r.get('latency_ms', 0):.1f} ms" if "latency_ms" in r else "--",
                format_size(r["size_bytes"]) if "size_bytes" in r else "--",
                style=row_style,
            )

        # pending row — now shows current phase + elapsed inside the combo
        if self._current_name and len(self._results) < self._total:
            combo_elapsed = time.monotonic() - getattr(self, "_step_t0", self._t0)
            phase = getattr(self, "_phase", "")
            phase_tag = f" [yellow]{phase}[/yellow]" if phase else ""
            pending_label = (
                f"[dim]{self._current_name}[/dim]{phase_tag} "
                f"[cyan]({combo_elapsed:.0f}s)[/cyan]"
            )
            # 9 "..." cells to match the 10-column table (Model + 9 metric cols)
            table.add_row(
                str(len(self._results) + 1),
                pending_label,
                "[dim]...[/dim]", "[dim]...[/dim]", "[dim]...[/dim]",
                "[dim]...[/dim]", "[dim]...[/dim]", "[dim]...[/dim]",
                "[dim]...[/dim]", "[dim]...[/dim]",
            )

        rss, _cpu_instant, cpu_time = _process_stats()
        elapsed = time.monotonic() - self._t0
        # CPU efficiency = cumulative CPU-seconds / wall-clock-seconds.
        # >1 means multi-core utilisation. Near 0 AND not moving between
        # refreshes = process is idle (vs cpu_percent which spuriously
        # reads 0 on Windows when the sampling window has no delta).
        cpu_delta = cpu_time - getattr(self, "_last_cpu_time", 0.0)
        self._last_cpu_time = cpu_time
        best_str = ""
        if self._best_idx >= 0:
            best_str = f"  Best: [bold green]{self._results[self._best_idx]['name']}[/bold green] (AUROC={self._best_recall:.4f})"

        status = Text.from_markup(
            f"  RSS: [cyan]{rss:.0f} MB[/cyan]  CPU-time: [cyan]{cpu_time:.0f}s[/cyan]"
            f"  Elapsed: [cyan]{elapsed:.0f}s[/cyan]{best_str}"
        )

        # Inline log panel — last 8 lines of iter/phase events.
        ring = getattr(self, "_log_ring", [])
        if ring:
            from rich.panel import Panel
            log_text = Text.from_markup("\n".join(ring))
            log_panel = Panel(log_text, title="recent events", border_style="dim")
            return Group(self._progress, table, status, log_panel)

        return Group(self._progress, table, status)

    def _print_final(self):
        """Print a static final results table after Live stops."""
        if not self._results:
            return
        from models.resources import format_size

        table = Table(
            title="Validation Results (calibrated)",
            show_header=True,
            header_style="bold cyan",
        )
        table.add_column("#", justify="right", style="dim", width=3)
        table.add_column("Model")
        table.add_column("Thresh", justify="right")
        table.add_column("Train AUC", justify="right")
        table.add_column("Val AUC", justify="right")
        table.add_column("Test AUC", justify="right")
        table.add_column("Test Recall", justify="right")
        table.add_column("Test FPR", justify="right")
        table.add_column("Latency", justify="right")
        table.add_column("Size", justify="right")

        for i, r in enumerate(self._results):
            m = r.get("cal_metrics", {})
            tm = r.get("train_metrics", {}) or {}
            te = r.get("test_metrics", {}) or {}
            is_best = i == self._best_idx
            val_auc = m.get("auroc")
            train_auc = tm.get("auroc")
            test_auc = te.get("auroc")
            test_fpr = te.get("fpr")
            test_recall = te.get("recall")
            row_style = "bold" if is_best else ""
            mark = " *" if is_best else ""

            train_cell = f"{train_auc:.4f}" if train_auc is not None else "--"
            if train_auc is not None and val_auc is not None:
                gap = train_auc - val_auc
                if gap > 0.10:
                    train_cell = f"[red]{train_auc:.4f}[/red]"
                elif gap > 0.05:
                    train_cell = f"[yellow]{train_auc:.4f}[/yellow]"

            test_cell = f"{test_auc:.4f}" if test_auc is not None else "--"
            if test_auc is not None and val_auc is not None:
                drop = val_auc - test_auc
                if drop > 0.10:
                    test_cell = f"[red]{test_auc:.4f}[/red]"
                elif drop > 0.05:
                    test_cell = f"[yellow]{test_auc:.4f}[/yellow]"

            test_fpr_cell = (
                f"[{_fpr_style(test_fpr)}]{test_fpr:.4f}[/{_fpr_style(test_fpr)}]"
                if test_fpr is not None else "--"
            )

            table.add_row(
                str(i + 1),
                f"{r['name']}{mark}",
                f"{r.get('cal_threshold', 0):.3f}",
                train_cell,
                f"{val_auc:.4f}" if val_auc is not None else "--",
                test_cell,
                f"{test_recall:.4f}" if test_recall is not None else "--",
                test_fpr_cell,
                f"{r.get('latency_ms', 0):.1f} ms" if "latency_ms" in r else "--",
                format_size(r["size_bytes"]) if "size_bytes" in r else "--",
                style=row_style,
            )

        elapsed = time.monotonic() - self._t0
        console.print(table)
        console.print(f"  [dim]Trained {len(self._results)} models in {elapsed:.0f}s[/dim]")


# ── Live tuning dashboard ────────────────────────────────────────────────────


class LiveTuningDisplay:
    """Rich Live display that updates as each tuning trial completes.

    Shows a scrolling table of trials with params and metrics, the current
    trial being evaluated, and a highlighted best trial. The visible row
    count adapts to the terminal height so output is never clipped.

    Usage::

        with LiveTuningDisplay(total=100) as display:
            display.finish_trial({
                "number": 0, "feature": "tfidf", "classifier": "SGD",
                "params_str": "alpha=1e-5", "recall": 0.92, "fpr": 0.01,
                "threshold": 0.45, "meta": False,
            })
    """

    # Overhead lines: progress bar (1) + header (1) + status (1) + padding (2)
    _CHROME_LINES = 5

    def __init__(self, total: int):
        self._total = total
        self._trials: list[dict] = []
        self._best_idx = -1
        self._best_recall = -1.0
        self._current_desc = ""
        self._t0 = time.monotonic()
        self._progress = Progress(
            SpinnerColumn(),
            TextColumn("[bold blue]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
        )
        self._task = self._progress.add_task("Tuning", total=total)
        self._live = Live(self._build(), console=console, refresh_per_second=4)

    def __enter__(self):
        psutil.Process().cpu_percent(interval=0)
        self._live.start()
        return self

    def __exit__(self, *exc):
        self._progress.update(
            self._task,
            completed=self._total,
            description="Tuning complete",
        )
        self._current_desc = ""
        self._live.update(self._build())
        self._live.stop()
        self._print_final()

    def start_trial(self, description: str):
        """Call BEFORE a trial starts to show what's being evaluated."""
        self._current_desc = description

    def finish_trial(self, trial_info: dict):
        """Call AFTER a trial completes.

        trial_info keys: number, feature, classifier, params_str,
        recall, fpr, threshold, meta (bool).
        """
        self._trials.append(trial_info)
        recall = trial_info.get("recall", 0.0)
        if recall > self._best_recall:
            self._best_recall = recall
            self._best_idx = len(self._trials) - 1
        self._current_desc = ""
        self._progress.update(
            self._task, completed=trial_info["number"] + 1,
        )
        self._live.update(self._build())

    def _build(self):
        table = Table(
            show_header=True,
            header_style="bold cyan",
            box=None,
            padding=(0, 1),
            expand=True,
        )
        table.add_column("#", justify="right", style="dim", width=4)
        table.add_column("Feature", width=12)
        table.add_column("Classifier", width=10)
        table.add_column("Params", min_width=20)
        table.add_column("Recall", justify="right", width=7)
        table.add_column("FPR", justify="right", width=7)
        table.add_column("Thresh", justify="right", width=6)

        # Fit visible rows to terminal height
        term_height = console.size.height
        max_rows = max(3, term_height - self._CHROME_LINES)
        visible = self._trials[-max_rows:]
        offset = max(0, len(self._trials) - max_rows)
        if offset > 0:
            table.add_row(
                "", f"[dim]... {offset} earlier trials ...[/dim]",
                "", "", "", "", "",
            )

        for t in visible:
            idx = t["number"]
            is_best = (offset + visible.index(t)) == self._best_idx or idx == self._best_idx
            fpr = t.get("fpr", 0.0)
            recall = t.get("recall", 0.0)
            row_style = "bold" if is_best else ""
            mark = " *" if is_best else ""
            meta_tag = " +meta" if t.get("meta") else ""

            table.add_row(
                str(idx + 1),
                f"{t.get('feature', '?')}{meta_tag}",
                f"{t.get('classifier', '?')}{mark}",
                t.get("params_str", ""),
                f"[bold green]{recall:.4f}[/bold green]" if is_best else f"{recall:.4f}",
                f"[{_fpr_style(fpr)}]{fpr:.4f}[/{_fpr_style(fpr)}]",
                f"{t.get('threshold', 0):.3f}",
                style=row_style,
            )

        # Current trial being evaluated
        if self._current_desc:
            table.add_row(
                str(len(self._trials) + 1),
                f"[dim]{self._current_desc}[/dim]",
                "", "[dim]running...[/dim]", "", "", "",
            )

        rss, _cpu_instant, cpu_time = _process_stats()
        elapsed = time.monotonic() - self._t0
        best_str = ""
        if self._best_idx >= 0:
            b = self._trials[self._best_idx]
            best_str = (
                f"  Best: [bold green]#{b['number'] + 1} "
                f"{b.get('feature', '?')} + {b.get('classifier', '?')}[/bold green]"
                f" recall={self._best_recall:.4f}"
            )

        status = Text.from_markup(
            f"  RSS: [cyan]{rss:.0f} MB[/cyan]  CPU-time: [cyan]{cpu_time:.0f}s[/cyan]"
            f"  Elapsed: [cyan]{elapsed:.0f}s[/cyan]{best_str}"
        )

        return Group(self._progress, table, status)

    def _print_final(self):
        """Print a static summary after Live stops."""
        if not self._trials:
            return

        # Print top 10 by pAUC@0.2 (recall at calibrated threshold as tiebreaker).
        ranked = sorted(
            self._trials,
            key=lambda t: (t.get("pauc", 0.0), t.get("recall", 0.0)),
            reverse=True,
        )
        top = ranked[:10]

        table = Table(
            title=f"Top {len(top)} Tuning Results",
            show_header=True,
            header_style="bold cyan",
        )
        table.add_column("#", justify="right", style="dim", width=4)
        table.add_column("Feature")
        table.add_column("Classifier")
        table.add_column("Params")
        table.add_column("Recall", justify="right")
        table.add_column("FPR", justify="right")
        table.add_column("Threshold", justify="right")

        best_number = self._trials[self._best_idx]["number"] if self._best_idx >= 0 else -1
        for t in top:
            fpr = t.get("fpr", 0.0)
            is_best = t["number"] == best_number
            meta_tag = " +meta" if t.get("meta") else ""
            table.add_row(
                str(t["number"] + 1),
                f"{t.get('feature', '?')}{meta_tag}",
                t.get("classifier", "?"),
                t.get("params_str", ""),
                f"{t.get('recall', 0):.4f}",
                f"[{_fpr_style(fpr)}]{fpr:.4f}[/{_fpr_style(fpr)}]",
                f"{t.get('threshold', 0):.3f}",
                style="bold" if is_best else "",
            )

        elapsed = time.monotonic() - self._t0
        console.print(table)
        console.print(f"  [dim]{len(self._trials)} trials in {elapsed:.0f}s[/dim]")


# ── Live evaluation dashboard ────────────────────────────────────────────────


class LiveEvalDisplay:
    """Rich Live display that updates as each finding is evaluated.

    Usage::

        with LiveEvalDisplay(total=1247) as display:
            # in eval loop
            display.update(current=342, outcome="TP", dataset="aegis")
    """

    def __init__(self, total: int | None = None):
        self._total = total
        self._current = 0
        self._counts: dict[str, int] = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
        self._ds_counts: dict[str, dict[str, int]] = {}
        self._t0 = time.monotonic()
        self._progress = Progress(
            SpinnerColumn(),
            TextColumn("[bold blue]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
        )
        self._task = self._progress.add_task("Evaluating", total=total)
        self._live = Live(self._build(), console=console, refresh_per_second=4)

    def __enter__(self):
        psutil.Process().cpu_percent(interval=0)
        self._live.start()
        return self

    def __exit__(self, *exc):
        if self._total:
            self._progress.update(
                self._task,
                completed=self._total,
                description="Evaluation complete",
            )
            self._live.update(self._build())
        self._live.stop()

    def update(self, current: int, total: int, outcome: str = "", dataset: str = ""):
        """Call after each finding is evaluated."""
        self._current = current
        if self._total != total:
            self._total = total
            self._progress.update(self._task, total=total)

        if outcome in self._counts:
            self._counts[outcome] += 1

        if dataset and outcome:
            if dataset not in self._ds_counts:
                self._ds_counts[dataset] = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
            if outcome in self._ds_counts[dataset]:
                self._ds_counts[dataset][outcome] += 1

        self._progress.update(self._task, completed=current)
        self._live.update(self._build())

    def _build(self):
        tp = self._counts["TP"]
        fp = self._counts["FP"]
        fn = self._counts["FN"]
        tn = self._counts["TN"]

        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr_val = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = 2 * prec * recall / (prec + recall) if (prec + recall) > 0 else 0.0

        # -- confusion matrix panel --
        cm_table = Table(show_header=False, box=None, padding=(0, 2))
        cm_table.add_column("", justify="right", style="bold", width=4)
        cm_table.add_column("", justify="right", width=8)
        cm_table.add_column("", justify="right", width=4)
        cm_table.add_column("", justify="right", width=8)
        cm_table.add_row("TP", f"[green]{tp}[/green]", "FP", f"[red]{fp}[/red]")
        cm_table.add_row("FN", f"[yellow]{fn}[/yellow]", "TN", f"[dim]{tn}[/dim]")

        # -- metrics --
        metrics_table = Table(show_header=False, box=None, padding=(0, 2))
        metrics_table.add_column("Metric", style="bold", width=10)
        metrics_table.add_column("Value", justify="right", width=8)
        metrics_table.add_row("Recall", f"{recall:.4f}")
        metrics_table.add_row("FPR", f"[{_fpr_style(fpr_val)}]{fpr_val:.4f}[/{_fpr_style(fpr_val)}]")
        metrics_table.add_row("Precision", f"{prec:.4f}")
        metrics_table.add_row("F1", f"{f1:.4f}")

        # -- per-dataset mini table (top 8 by activity) --
        ds_table = None
        if self._ds_counts:
            ds_table = Table(
                title="Per-Dataset",
                show_header=True,
                header_style="bold",
                box=None,
                padding=(0, 1),
            )
            ds_table.add_column("Dataset", min_width=20)
            ds_table.add_column("TP", justify="right", width=4)
            ds_table.add_column("FP", justify="right", width=4)
            ds_table.add_column("FN", justify="right", width=4)
            ds_table.add_column("TN", justify="right", width=4)
            ds_table.add_column("TPR", justify="right", width=7)

            # sort by total count descending, show top 8
            sorted_ds = sorted(
                self._ds_counts.items(),
                key=lambda kv: sum(kv[1].values()),
                reverse=True,
            )
            for ds_name, c in sorted_ds[:8]:
                d_tp = c.get("TP", 0)
                d_fn = c.get("FN", 0)
                d_tpr = f"{d_tp / (d_tp + d_fn):.1%}" if (d_tp + d_fn) > 0 else "n/a"
                ds_table.add_row(
                    ds_name,
                    str(c.get("TP", 0)),
                    str(c.get("FP", 0)),
                    str(c.get("FN", 0)),
                    str(c.get("TN", 0)),
                    d_tpr,
                )
            if len(sorted_ds) > 8:
                ds_table.add_row(f"[dim]+{len(sorted_ds) - 8} more[/dim]", "", "", "", "", "")

        # -- status --
        rss, _cpu_instant, cpu_time = _process_stats()
        elapsed = time.monotonic() - self._t0
        status = Text.from_markup(
            f"  RSS: [cyan]{rss:.0f} MB[/cyan]  CPU: [cyan]{cpu:.0f}%[/cyan]"
            f"  Elapsed: [cyan]{elapsed:.0f}s[/cyan]"
        )

        parts = [self._progress, cm_table, metrics_table]
        if ds_table:
            parts.append(ds_table)
        parts.append(status)
        return Group(*parts)

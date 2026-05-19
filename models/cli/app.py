"""app.py — Root CLI application.

Entry point for `models`. Single user-facing flow is `models experiment -c <name>`;
`models report -e <name>` rebuilds the HTML without retraining.
"""

from __future__ import annotations

import warnings

# Apply thread limits FIRST, before any numpy/sklearn imports.
from models.resources import apply_thread_limits

apply_thread_limits()

# LightGBM/XGBoost sklearn wrappers auto-generate feature names during fit;
# predict on sparse matrices without names triggers a harmless warning.
warnings.filterwarnings("ignore", message="X does not have valid feature names")

import typer

from models.cli.aggregate_cmd import aggregate_report
from models.cli.console import console
from models.cli.experiment_cmd import experiment_app
from models.cli.report_cmd import report_app


def _version_callback(value: bool):
    if value:
        from models import __version__
        console.print(f"ml-training v{__version__}")
        raise typer.Exit()


app = typer.Typer(
    name="models",
    help="AI Security Controls — ML training and evaluation.",
    no_args_is_help=True,
    pretty_exceptions_enable=False,
)

app.add_typer(experiment_app, name="experiment",
              help="Run an end-to-end experiment: train → compare → report.")
app.add_typer(report_app, name="report",
              help="Rebuild the HTML report for an existing experiment.")
app.command(
    "aggregate-report",
    help=(
        "Cross-family aggregate report: discover detector artifacts, "
        "evaluate on a common test suite, write a single self-contained HTML."
    ),
)(aggregate_report)


@app.callback()
def callback(
    version: bool = typer.Option(
        False, "--version", "-v",
        help="Show version",
        callback=_version_callback,
        is_eager=True,
    ),
):
    """AI Security Controls — ML training + evaluation."""


def main():
    """Entry point for the `models` CLI."""
    app()


if __name__ == "__main__":
    main()

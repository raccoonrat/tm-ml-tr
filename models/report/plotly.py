"""plotly_charts.py — Plotly.js-backed publication-grade chart generators.

Replaces ``js_charts.py`` (Chart.js) with Plotly. Plotly's polish + native
log-axis support fixes the two blockers Chart.js had:

  - ROC at low FPR is the production-interesting region. Plotly renders
    a true log X-axis so 0.001..1 spans evenly across the panel — the
    operating region (FPR ≤ 1%) is half the chart, not a 1px sliver.
  - The built-in modebar (zoom / pan / autoscale / reset / download PNG)
    is publication-grade out of the box. No custom JS needed for the
    interactive features.

Each top-level function takes the same ``comparison_result`` dict shape
that ``compare.run_comparison()`` produces and returns an HTML string
ready for direct concatenation into the report.

Self-contained: vendored Plotly bundle ships under ``models/vendor/``;
NO CDN references.
"""

from __future__ import annotations

import json
from html import escape
from pathlib import Path

import numpy as np


# ── Vendor bundle ───────────────────────────────────────────────────────────


_VENDOR_DIR = Path(__file__).resolve().parent.parent / "vendor"
_VENDOR_FILE = _VENDOR_DIR / "plotly-basic.min.js"


def plotly_assets() -> str:
    """Return one ``<script>`` tag with the inlined Plotly bundle.

    Emit this ONCE per HTML page, before any chart-specific scripts.
    The basic bundle (~1 MB) supports scatter, line, and bar — all
    three chart types we need.
    """
    if not _VENDOR_FILE.exists():
        raise FileNotFoundError(
            f"Vendored Plotly asset missing: {_VENDOR_FILE}.",
        )
    body = _VENDOR_FILE.read_text(encoding="utf-8", errors="replace")
    body = body.replace("</script>", "<\\/script>")
    return f"<script>{body}</script>"


# ── Palette + display-name helpers ──────────────────────────────────────────


_BASELINE_COLORS: dict[str, str] = {
    "Controls-core": "#000000",
    "VirtueGuard": "#888888",
    "DTLGuard": "#a25cff",
}

# Tableau 10 — designed for categorical comparisons; tested for
# colorblind safety. Notable upgrade over the prior matplotlib-style
# palette which produced muddy reds/browns at small sizes.
_ML_PALETTE: tuple[str, ...] = (
    "#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#76b7b2",
    "#edc948", "#b07aa1", "#ff9da7", "#9c755f", "#bab0ac",
)


def _mean_auroc_per_system(datasets: dict) -> dict[str, float]:
    sums: dict[str, float] = {}
    cnts: dict[str, int] = {}
    for ds in datasets.values():
        for s_name, s_data in (ds.get("systems") or {}).items():
            a = (s_data.get("metrics") or {}).get("auroc")
            if a is None:
                continue
            try:
                af = float(a)
            except (TypeError, ValueError):
                continue
            sums[s_name] = sums.get(s_name, 0.0) + af
            cnts[s_name] = cnts.get(s_name, 0) + 1
    return {s: sums[s] / max(cnts[s], 1) for s in sums}


def _assign_colors(datasets: dict) -> dict[str, str]:
    mean_auroc = _mean_auroc_per_system(datasets)
    seen: list[str] = []
    for ds in datasets.values():
        for s in (ds.get("systems") or {}):
            if s not in seen:
                seen.append(s)
    ml_systems = [s for s in seen if s not in _BASELINE_COLORS]
    ml_systems.sort(key=lambda s: (-mean_auroc.get(s, 0.0), s))
    colors: dict[str, str] = {}
    for i, s in enumerate(ml_systems):
        colors[s] = _ML_PALETTE[i % len(_ML_PALETTE)]
    for s in seen:
        if s in _BASELINE_COLORS:
            colors[s] = _BASELINE_COLORS[s]
    return colors


def _system_display_name(systems: dict, s_name: str) -> str:
    info = systems.get(s_name) or {}
    return info.get("display_name") or s_name


def _filter_note(ds: dict) -> str:
    n_excluded = int(ds.get("n_excluded_overlap") or 0)
    if n_excluded <= 0:
        return ""
    overlap_pct = ds.get("overlap_pct")
    if overlap_pct is None:
        return f"−{n_excluded} leaked"
    return f"−{n_excluded} leaked ({float(overlap_pct):.1%})"


# ── Script emission helpers ─────────────────────────────────────────────────


_chart_counter = [0]


def _next_chart_id(prefix: str) -> str:
    _chart_counter[0] += 1
    return f"{prefix}-{_chart_counter[0]}"


def _sanitize_floats(obj):
    """Recursively replace NaN / ±Inf with None so json.dumps emits ``null``.

    Plotly's data validator rejects (or silently aborts on) raw NaN /
    Infinity literals — and ``json.dumps``'s ``default`` hook is *not*
    invoked for floats, so we have to walk the tree ourselves before
    serialization. None becomes ``null`` in JSON which Plotly correctly
    treats as a missing data point (gap in the line / bar).
    """
    if isinstance(obj, float):
        if obj != obj or obj == float("inf") or obj == float("-inf"):
            return None
        return obj
    if isinstance(obj, dict):
        return {k: _sanitize_floats(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_floats(v) for v in obj]
    if isinstance(obj, np.floating):
        f = float(obj)
        if f != f or f == float("inf") or f == float("-inf"):
            return None
        return f
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_floats(obj.tolist())
    return obj


def _safe_json(obj) -> str:
    """JSON-encode for embedding in a <script> tag.

    - Sanitises NaN / ±Inf → null (json.dumps would otherwise emit raw
      ``NaN``/``Infinity`` literals, which Plotly aborts on).
    - Escapes ``</`` → ``<\\/`` so a stray closing-script sequence in any
      label can't break out of the wrapping <script> tag.
    """
    cleaned = _sanitize_floats(obj)
    s = json.dumps(cleaned, allow_nan=False, separators=(",", ":"))
    return s.replace("</", "<\\/")


# ── Layout defaults — applied to every chart for visual consistency ─────────


_FONT = {
    "family": (
        "ui-sans-serif, -apple-system, BlinkMacSystemFont, "
        "\"Segoe UI\", system-ui, sans-serif"
    ),
    "size": 12,
    "color": "#1f2328",
}

_HOVER_LABEL = {
    "bgcolor": "#1f2328",
    "bordercolor": "#1f2328",
    "font": {"color": "#ffffff", "family": _FONT["family"], "size": 12},
}


def _base_layout(
    *,
    title: str,
    subtitle: str,
    height: int = 420,
) -> dict:
    return {
        "title": {
            "text": (
                f"<b>{title}</b>"
                + (
                    f"<br><span style='font-size:11px;color:#6e7781'>"
                    f"{subtitle}</span>"
                    if subtitle else ""
                )
            ),
            "font": {"size": 14, "color": _FONT["color"]},
            "x": 0.0,
            "xanchor": "left",
            "pad": {"l": 0, "t": 4, "b": 4},
        },
        "font": _FONT,
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "#ffffff",
        "margin": {"l": 64, "r": 16, "t": 56, "b": 56},
        "height": height,
        "hoverlabel": _HOVER_LABEL,
        "hovermode": "closest",
        "legend": {
            "x": 1.02,
            "y": 1.0,
            "xanchor": "left",
            "yanchor": "top",
            "bgcolor": "rgba(255,255,255,0.0)",
            "bordercolor": "rgba(0,0,0,0)",
            "font": {"size": 11},
        },
    }


def _config(*, download_filename: str = "chart") -> dict:
    return {
        "displaylogo": False,
        "responsive": True,
        "displayModeBar": True,
        "modeBarButtonsToRemove": [
            "select2d", "lasso2d", "autoScale2d", "toggleSpikelines",
        ],
        "toImageButtonOptions": {
            "format": "png",
            "filename": download_filename,
            "scale": 2,
        },
    }


def _emit_chart(
    div_id: str,
    traces: list[dict],
    layout: dict,
    cfg: dict,
    *,
    height: int,
) -> str:
    """Render one Plotly chart as a self-contained <div> + <script> block."""
    return (
        f"<div class='chart-panel'>"
        f"<div id='{div_id}' style='width:100%;height:{height}px;'></div>"
        f"<script>"
        f"(function(){{"
        f" var d=document.getElementById('{div_id}');"
        f" if(!d || !window.Plotly) return;"
        f" Plotly.newPlot(d,{_safe_json(traces)},"
        f"   {_safe_json(layout)},{_safe_json(cfg)});"
        f"}})();"
        f"</script>"
        f"</div>"
    )


# ── ROC ─────────────────────────────────────────────────────────────────────


def roc_chart_html(comparison_result: dict) -> str:
    """One Plotly ROC scatter per benchmark.

    X-axis: **linear** FPR ∈ [0, 1] (toggle removed — was confusing
    when curves jumped between log + linear scales mid-comparison).
    Modebar still offers zoom (use the zoom tool to focus on the
    low-FPR operating region), pan, reset, download PNG.
    """
    datasets = comparison_result.get("datasets") or {}
    if not datasets:
        return "<div class='js-charts js-charts-empty'></div>"

    colors = _assign_colors(datasets)
    out: list[str] = ["<div class='js-charts js-roc'>"]

    for ds_name, ds in datasets.items():
        if ds.get("skipped"):
            reason = ds.get("skip_reason") or "skipped"
            out.append(
                f"<div class='chart-panel skipped'>"
                f"<h3 class='chart-panel-title'>{escape(ds_name)}</h3>"
                f"<p class='chart-panel-reason'>{escape(reason)}</p>"
                f"</div>"
            )
            continue

        systems = ds.get("systems") or {}
        plot_entries: list[tuple[str, dict, float]] = []
        for s_name, s_data in systems.items():
            roc = s_data.get("roc") or []
            if not roc:
                continue
            auroc = (s_data.get("metrics") or {}).get("auroc")
            if auroc is None:
                continue
            try:
                plot_entries.append((s_name, s_data, float(auroc)))
            except (TypeError, ValueError):
                continue
        if not plot_entries:
            continue
        plot_entries.sort(key=lambda e: -e[2])  # best first in legend

        traces = []
        # Random-classifier reference y = x.
        traces.append({
            "x": [0.0, 1.0],
            "y": [0.0, 1.0],
            "type": "scatter",
            "mode": "lines",
            "line": {"color": "#cccccc", "width": 1, "dash": "dash"},
            "name": "random",
            "hoverinfo": "skip",
            "showlegend": False,
        })
        for s_name, s_data, auroc in plot_entries:
            disp = _system_display_name(systems, s_name)
            color = colors.get(s_name) or "#777777"
            roc_pts = s_data.get("roc") or []
            xs = [float(p[0]) for p in roc_pts]
            ys = [float(p[1]) for p in roc_pts]
            is_baseline = s_name in _BASELINE_COLORS
            traces.append({
                "x": xs,
                "y": ys,
                "type": "scatter",
                "mode": "lines",
                "line": {
                    "color": color,
                    "width": 2.5 if is_baseline else 2,
                    "dash": "dot" if is_baseline else "solid",
                    # Linear interpolation between ROC points instead
                    # of "hv" (stair-stepped). Mathematically the
                    # operating curve IS a step function, but the
                    # straight-line connection is the convention for
                    # ROC visualizations and reads as the smooth shape
                    # the user expects.
                    "shape": "linear",
                },
                "name": f"{disp} (AUROC {auroc:.3f})",
                "hovertemplate": (
                    f"<b>{escape(disp)}</b><br>"
                    f"FPR=%{{x:.3%}}<br>TPR=%{{y:.3%}}<extra></extra>"
                ),
            })

        n = ds.get("n_samples", 0) or 0
        title = ds_name.replace("_", " ").title()
        subtitle_bits = [f"n = {n:,}"]
        note = _filter_note(ds)
        if note:
            subtitle_bits.append(note)
        subtitle = " · ".join(subtitle_bits)

        layout = _base_layout(title=title, subtitle=subtitle, height=440)
        layout["xaxis"] = {
            "title": {"text": "False Positive Rate"},
            "range": [0, 1.001],
            "tickformat": ".0%",
            "showgrid": True,
            "gridcolor": "rgba(127,127,127,0.18)",
            "zeroline": False,
            "linecolor": "#9ca3af",
            "ticks": "outside",
            "tickcolor": "#9ca3af",
        }
        layout["yaxis"] = {
            "title": {"text": "True Positive Rate"},
            "range": [0, 1.001],
            "tickformat": ".0%",
            "showgrid": True,
            "gridcolor": "rgba(127,127,127,0.18)",
            "zeroline": False,
            "linecolor": "#9ca3af",
            "ticks": "outside",
            "tickcolor": "#9ca3af",
        }
        div_id = _next_chart_id("roc")
        out.append(
            f"<div class='chart-panel'>"
            f"<div id='{div_id}' style='width:100%;height:440px;'></div>"
            f"<script>"
            f"(function(){{"
            f" var d=document.getElementById('{div_id}');"
            f" if(!d || !window.Plotly) return;"
            f" Plotly.newPlot(d,{_safe_json(traces)},"
            f"   {_safe_json(layout)},{_safe_json(_config(download_filename=f'roc-{ds_name}'))});"
            f"}})();"
            f"</script>"
            f"</div>"
        )

    out.append("</div>")
    return "\n".join(out)


# ── PR ──────────────────────────────────────────────────────────────────────


def _pr_curve(
    probs: np.ndarray, y_true: np.ndarray,
) -> tuple[list[tuple[float, float]], float]:
    if len(np.unique(y_true)) < 2:
        return [], 0.0
    try:
        from sklearn.metrics import (
            average_precision_score,
            precision_recall_curve,
        )
        p, r, _ = precision_recall_curve(y_true, probs)
        ap = float(average_precision_score(y_true, probs))
        pts = sorted(zip(r.tolist(), p.tolist()), key=lambda rp: rp[0])
        return pts, ap
    except Exception:
        return [], 0.0


def pr_chart_html(comparison_result: dict) -> str:
    datasets = comparison_result.get("datasets") or {}
    if not datasets:
        return "<div class='js-charts js-charts-empty'></div>"

    colors = _assign_colors(datasets)
    out: list[str] = ["<div class='js-charts js-pr'>"]

    for ds_name, ds in datasets.items():
        if ds.get("skipped"):
            reason = ds.get("skip_reason") or "skipped"
            out.append(
                f"<div class='chart-panel skipped'>"
                f"<h3 class='chart-panel-title'>{escape(ds_name)}</h3>"
                f"<p class='chart-panel-reason'>{escape(reason)}</p>"
                f"</div>"
            )
            continue
        systems = ds.get("systems") or {}
        n_mal = int(ds.get("n_malicious") or 0)
        n_ben = int(ds.get("n_benign") or 0)
        n_total = n_mal + n_ben
        if n_total <= 0:
            continue
        baseline = n_mal / max(n_total, 1)
        y_true = np.concatenate(
            [np.ones(n_mal), np.zeros(n_ben)],
        ).astype(int)

        plot_entries: list[tuple[str, list[tuple[float, float]], float]] = []
        for s_name, s_data in systems.items():
            probs_raw = s_data.get("probs")
            if probs_raw is None:
                continue
            probs = np.asarray(probs_raw, dtype=float)
            if len(probs) != len(y_true):
                continue
            pts, ap = _pr_curve(probs, y_true)
            if not pts:
                continue
            plot_entries.append((s_name, pts, ap))
        if not plot_entries:
            continue
        plot_entries.sort(key=lambda e: -e[2])

        traces = []
        for s_name, pts, ap in plot_entries:
            disp = _system_display_name(systems, s_name)
            color = colors.get(s_name) or "#777777"
            xs = [float(r) for r, _ in pts]
            ys = [float(p) for _, p in pts]
            is_baseline = s_name in _BASELINE_COLORS
            traces.append({
                "x": xs,
                "y": ys,
                "type": "scatter",
                "mode": "lines",
                "line": {
                    "color": color,
                    "width": 2.5 if is_baseline else 2,
                    "dash": "dot" if is_baseline else "solid",
                },
                "name": f"{disp} (AP {ap:.3f})",
                "hovertemplate": (
                    f"<b>{escape(disp)}</b><br>"
                    f"recall=%{{x:.3f}}<br>precision=%{{y:.3f}}<extra></extra>"
                ),
            })

        title = ds_name.replace("_", " ").title()
        subtitle_bits = [f"n = {n_total:,}", f"prevalence = {baseline:.2f}"]
        note = _filter_note(ds)
        if note:
            subtitle_bits.append(note)
        subtitle = " · ".join(subtitle_bits)

        layout = _base_layout(title=title, subtitle=subtitle, height=420)
        layout["xaxis"] = {
            "title": {"text": "Recall"},
            "range": [0, 1.001],
            "tickformat": ".0%",
            "showgrid": True,
            "gridcolor": "rgba(127,127,127,0.18)",
            "zeroline": False,
            "linecolor": "#9ca3af",
            "ticks": "outside",
            "tickcolor": "#9ca3af",
        }
        layout["yaxis"] = {
            "title": {"text": "Precision"},
            "range": [0, 1.001],
            "tickformat": ".0%",
            "showgrid": True,
            "gridcolor": "rgba(127,127,127,0.18)",
            "zeroline": False,
            "linecolor": "#9ca3af",
            "ticks": "outside",
            "tickcolor": "#9ca3af",
        }
        # Baseline prevalence horizontal reference line via a shape.
        layout["shapes"] = [{
            "type": "line",
            "xref": "paper", "yref": "y",
            "x0": 0, "x1": 1,
            "y0": baseline, "y1": baseline,
            "line": {"color": "#cccccc", "width": 1, "dash": "dash"},
        }]
        layout["annotations"] = [{
            "xref": "paper", "yref": "y",
            "x": 1.0, "y": baseline,
            "xanchor": "right", "yanchor": "bottom",
            "text": f"prevalence {baseline:.2f}",
            "showarrow": False,
            "font": {"size": 10, "color": "#6e7781"},
        }]

        div_id = _next_chart_id("pr")
        out.append(_emit_chart(
            div_id, traces, layout,
            _config(download_filename=f"pr-{ds_name}"),
            height=420,
        ))

    out.append("</div>")
    return "\n".join(out)


# ── Recall@FPR bar chart ────────────────────────────────────────────────────


def recall_bar_chart_html(
    comparison_result: dict,
    *,
    target_fpr: float = 0.01,
) -> str:
    """Grouped bar chart — recall@target_fpr per (system, benchmark)."""
    datasets = comparison_result.get("datasets") or {}
    if not datasets:
        return "<div class='js-charts js-charts-empty'></div>"

    bench_names = [
        b for b, ds in datasets.items() if not ds.get("skipped")
    ]
    if not bench_names:
        return "<div class='js-charts js-charts-empty'></div>"

    all_systems: list[str] = []
    for b in bench_names:
        for s in (datasets[b].get("systems") or {}):
            if s not in all_systems:
                all_systems.append(s)

    colors = _assign_colors(datasets)
    key_a = f"{target_fpr:.3f}"
    key_b = f"{target_fpr:.2f}"

    def _recall(metrics: dict) -> float | None:
        rf = metrics.get("recall_at_fpr") or {}
        v = rf.get(key_a)
        if v is None:
            v = rf.get(key_b)
        if v is None:
            return None
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    ml_systems = [s for s in all_systems if s not in _BASELINE_COLORS]
    baselines = [s for s in all_systems if s in _BASELINE_COLORS]
    sys_means: dict[str, float] = {}
    for s in ml_systems:
        vals = []
        for b in bench_names:
            m = (
                ((datasets[b].get("systems") or {}).get(s) or {})
                .get("metrics") or {}
            )
            v = _recall(m)
            if v is not None:
                vals.append(v)
        sys_means[s] = sum(vals) / len(vals) if vals else float("-inf")
    ml_systems.sort(key=lambda s: -sys_means.get(s, float("-inf")))
    ordered_systems = ml_systems + baselines

    traces = []
    for s in ordered_systems:
        first_systems = datasets[bench_names[0]].get("systems") or {}
        disp = _system_display_name(first_systems, s)
        color = colors.get(s) or "#777777"
        ys = []
        for b in bench_names:
            m = (
                ((datasets[b].get("systems") or {}).get(s) or {})
                .get("metrics") or {}
            )
            v = _recall(m)
            ys.append(v if v is not None else None)
        traces.append({
            "x": [b.replace("_", " ") for b in bench_names],
            "y": ys,
            "type": "bar",
            "name": disp,
            "marker": {"color": color, "line": {"color": color, "width": 0}},
            "hovertemplate": (
                f"<b>{escape(disp)}</b><br>"
                f"%{{x}}<br>recall=%{{y:.1%}}<extra></extra>"
            ),
        })

    height = max(420, 28 * len(ordered_systems) + 220)
    layout = _base_layout(
        title=f"Recall @ FPR ≤ {target_fpr * 100:.1f}% per benchmark",
        subtitle="",
        height=height,
    )
    layout["barmode"] = "group"
    layout["bargap"] = 0.18
    layout["bargroupgap"] = 0.05
    layout["xaxis"] = {
        "tickangle": -25,
        "showgrid": False,
        "linecolor": "#9ca3af",
        "ticks": "outside",
        "tickcolor": "#9ca3af",
    }
    layout["yaxis"] = {
        "title": {
            "text": f"Recall @ FPR ≤ {target_fpr * 100:.1f}%",
        },
        "range": [0, 1.001],
        "tickformat": ".0%",
        "showgrid": True,
        "gridcolor": "rgba(127,127,127,0.18)",
        "zeroline": False,
        "linecolor": "#9ca3af",
        "ticks": "outside",
        "tickcolor": "#9ca3af",
    }
    layout["legend"] = {**layout["legend"], "tracegroupgap": 4}

    div_id = _next_chart_id("rbar")
    out = [
        "<div class='js-charts js-bars'>",
        _emit_chart(
            div_id, traces, layout,
            _config(download_filename="recall-bars"),
            height=height,
        ),
        "</div>",
    ]
    return "\n".join(out)


def chart_helpers_script() -> str:
    """No external chart helpers needed — Plotly's modebar covers
    zoom/pan/autoscale/reset/PNG download natively. Kept as a no-op
    for symmetry with the previous API so html_report's import block
    stays uniform.
    """
    return ""

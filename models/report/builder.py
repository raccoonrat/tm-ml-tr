"""html_report.py — Build a self-contained `report.html` per experiment.

Reads `meta.json` (provenance), `dataset.toml` (corpus composition),
and `reports/compare_latest.json` (per-benchmark metrics). Charts are
rendered as inline SVG (see ``models.eval.svg_charts``) with a small
inline JS block providing hover tooltips, line highlighting, and
legend toggles.

No Jinja2, no JS frameworks — just f-string assembly with vanilla CSS.
The renderer applies the Wave-2 design system: GitHub-style monochrome
foreground, continuous per-column color tints, per-column winner bolding,
hover tooltips for CIs / deltas / significance, and a verdict strip
at the top.

All metrics are reported on the training-disjoint clean subset only —
``compare.run_comparison`` filters out training-overlap rows BEFORE
running the models. Filter notes ("filtered N of M rows") attach to
chart panel subtitles and per-benchmark detail headings so the
contamination cost is visible.
"""

from __future__ import annotations

import json
import math
import tomllib
from datetime import datetime, timezone
from html import escape
from pathlib import Path



from models.report.theme import (
    _ACCENT,
    _BORDER,
    _BASELINES,
    _CSS,
    _DIM,
    _FG,
    _LOSS,
    _MONO,
    _NUM,
    _RULE,
    _SANS,
    _TIE,
    _TINT_T_MAX,
    _WIN,
)
from models.report.js import _INLINE_JS



# ── Small helpers ────────────────────────────────────────────────────────────


def _fmt_num(v, digits: int = 4) -> str:
    if v is None or v == "":
        return "—"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return escape(str(v))
    if math.isnan(f):
        return "—"
    return f"{f:.{digits}f}"


def _fmt_signed(v, digits: int = 3) -> str:
    if v is None:
        return "—"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "—"
    if math.isnan(f):
        return "—"
    sign = "+" if f >= 0 else "−"
    return f"{sign}{abs(f):.{digits}f}"


def _filter_note(ds: dict) -> str:
    """One-line "filtered N of M rows" string for a dataset block.

    Returns ``""`` for legacy ``compare_latest.json`` files written
    before the clean-mask filter landed (no ``n_pre_filter`` field) —
    the report degrades to "as-if 100% clean" silently.
    """
    pre = ds.get("n_pre_filter")
    excl = ds.get("n_excluded_overlap") or 0
    if not pre or not excl:
        return ""
    return f"filtered {int(excl):,} of {int(pre):,} rows for training overlap"


def _load_corpus_table(dataset_toml: Path | None) -> list[dict]:
    if not dataset_toml or not dataset_toml.exists():
        return []
    with open(dataset_toml, "rb") as f:
        raw = tomllib.load(f)
    return raw.get("source") or []


def _display(systems_by_ds: list[tuple[str, dict]], s_name: str) -> str:
    """Resolve a system's display name across benchmarks."""
    for _, ds in systems_by_ds:
        d = (ds.get("systems") or {}).get(s_name) or {}
        if d.get("display_name"):
            return d["display_name"]
    return s_name


def _pauc_value(metrics: dict) -> float | None:
    """Pull pAUC@0.1 with backward-compat fallback to pauc_0_2 / pauc."""
    for k in ("pauc_0_1", "pauc_0_2", "pauc"):
        v = metrics.get(k)
        if v is not None:
            try:
                return float(v)
            except (TypeError, ValueError):
                continue
    return None


def _safe_float(v) -> float | None:
    try:
        f = float(v) if v is not None else None
    except (TypeError, ValueError):
        return None
    if f is None or math.isnan(f):
        return None
    return f


def _legacy_key(d: dict, key: str):
    """Look up `key` with fallback to legacy stripped form (`0.01`)."""
    val = d.get(key)
    if val is None and "." in key:
        val = d.get(key.rstrip("0").rstrip("."))
    return val


def _get_tpr(metrics: dict, key: str) -> float | None:
    return _safe_float(_legacy_key(metrics.get("recall_at_fpr") or {}, key))


def _get_tpr_ci(metrics: dict, key: str) -> tuple[float | None, float | None]:
    ci = _legacy_key(metrics.get("recall_at_fpr_ci") or {}, key)
    if not ci:
        return (None, None)
    return (_safe_float(ci.get("lo")), _safe_float(ci.get("hi")))


def _mix(target_hex: str, t: float) -> str:
    """Mix `#ffffff` toward `target_hex` by `t` ∈ [0, 1] (clamped)."""
    t = max(0.0, min(1.0, t))
    h = target_hex.lstrip("#")
    r1, g1, b1 = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return "#{:02x}{:02x}{:02x}".format(
        round(255 + (r1 - 255) * t),
        round(255 + (g1 - 255) * t),
        round(255 + (b1 - 255) * t),
    )


def _lerp_to_hex(
    value: float | None,
    vmin: float | None,
    vmax: float | None,
    target: str = _WIN,
    t_max: float = _TINT_T_MAX,
) -> str:
    """Lerp white → ``target`` by ``(value - vmin) / (vmax - vmin)``.

    Returns ``"#ffffff"`` for None / NaN inputs or a degenerate range
    (``vmax <= vmin``). The strongest cell stops at ``t_max``.
    """
    v = _safe_float(value)
    if v is None or vmin is None or vmax is None or vmax <= vmin:
        return "#ffffff"
    return _mix(target, (v - vmin) / (vmax - vmin) * t_max)


def _lerp_divergent(
    value: float | None,
    abs_max: float | None,
    neg: str = _LOSS,
    pos: str = _WIN,
    t_max: float = _TINT_T_MAX,
) -> str:
    """White at zero, toward ``neg`` for negatives, ``pos`` for positives."""
    v = _safe_float(value)
    if v is None or not abs_max or abs_max <= 0:
        return "#ffffff"
    return _mix(pos if v > 0 else neg, abs(v) / abs_max * t_max)


def _bg_style(hex_color: str) -> str:
    if not hex_color or hex_color.lower() == "#ffffff":
        return ""
    return f" style='background:{hex_color};'"


# ── Tooltip builders ─────────────────────────────────────────────────────────


def _ci_str(point: float, lo, hi) -> str:
    lo_f, hi_f = _safe_float(lo), _safe_float(hi)
    if lo_f is None or hi_f is None:
        return f"{point:.3f}"
    return f"{point:.3f} [{lo_f:.3f}–{hi_f:.3f}]"


def _make_pauc_tip(metrics: dict) -> str:
    """pAUC tooltip. Returns "" when no CI / vs_vg enrichment.

    Clean-vs-full split is gone — every metric in the JSON is computed
    on the training-disjoint subset. Legacy ``pauc_0_1_clean`` keys
    written by older runs are surfaced as "(legacy clean run)" for
    transparency but no longer drive a separate display path.
    """
    pauc = _pauc_value(metrics)
    if pauc is None:
        return ""
    lo = _safe_float(metrics.get("pauc_0_1_ci_lo"))
    hi = _safe_float(metrics.get("pauc_0_1_ci_hi"))
    has_extra = lo is not None
    lines = [f"pAUC@0.1: {_ci_str(pauc, lo, hi)}"]
    vs_vg = metrics.get("vs_vg") or {}
    d = _safe_float(vs_vg.get("delta_vs_vg"))
    if d is not None:
        has_extra = True
        sig = vs_vg.get("significance")
        sig_part = f" (significance: {sig})" if sig else ""
        lines.append(f"delta_vs_vg: {_fmt_signed(d, 3)}{sig_part}")
    return "\n".join(lines) if has_extra else ""


def _make_tpr_tip(metrics: dict, key: str, n_positive: int | None = None) -> str:
    val = _get_tpr(metrics, key)
    if val is None:
        return ""
    lo, hi = _get_tpr_ci(metrics, key)
    fpr_label = f"{float(key) * 100:g}%"
    lines = [f"TPR @ FPR ≤ {fpr_label}: {_ci_str(val, lo, hi)}"]
    if n_positive is not None and n_positive >= 0:
        lines.append(f"n_positive={n_positive}")
    if len(lines) == 1 and lo is None:
        return ""
    return "\n".join(lines)


def _make_vsvg_tip(metrics: dict) -> str:
    vs_vg = metrics.get("vs_vg") or {}
    d = _safe_float(vs_vg.get("delta_vs_vg"))
    if d is None:
        return ""
    lo = _safe_float(vs_vg.get("delta_vs_vg_ci_lo"))
    hi = _safe_float(vs_vg.get("delta_vs_vg_ci_hi"))
    head = f"delta_vs_vg = {_fmt_signed(d, 3)}"
    if lo is not None and hi is not None:
        head += f"  [CI {lo:.3f}–{hi:.3f}]"
    lines = [head]
    p = _safe_float(vs_vg.get("delta_vs_vg_p"))
    if p is not None:
        lines.append(f"p = {p:.3f}")
    sig = vs_vg.get("significance")
    if sig:
        lines.append(f"significance: {sig}")
    return "\n".join(lines)


# ── Cell renderers ───────────────────────────────────────────────────────────


def _td_open(
    *,
    bg: str,
    is_winner: bool,
    tip: str,
    has_value: bool,
    sort_value: float | None = None,
) -> str:
    """Build the opening `<td …>` for a metric cell."""
    classes = ["num"]
    if is_winner:
        classes.append("col-winner")
    attrs = ""
    if tip:
        classes.append("cell-tip")
        attrs = f" data-tip=\"{escape(tip)}\""
    if sort_value is not None:
        attrs += f" data-sort='{sort_value:.6f}'"
    style = _bg_style(bg) if has_value else ""
    return f"<td class='{' '.join(classes)}'{style}{attrs}>"


def _td_metric(
    value: float | None,
    *,
    bg: str,
    is_winner: bool,
    tip: str,
    digits: int = 3,
    as_percent: bool = False,
) -> str:
    """Tinted, optionally-bolded numeric cell with hover tooltip.

    ``as_percent`` formats the number as ``N.M%`` (value × 100 with one
    decimal). Used for the aggregate matrix where pAUC / TPR@FPR cells
    are conceptually rates and the user prefers reading them as percents.
    The ``data-sort`` attribute always carries the raw 0..1 value so
    table sorting stays correct regardless of display format.
    """
    if value is None:
        body = "<span class='muted'>—</span>"
    elif as_percent:
        body = f"{value * 100.0:.1f}%"
    else:
        body = f"{value:.{digits}f}"
    return _td_open(
        bg=bg, is_winner=is_winner, tip=tip, has_value=value is not None,
        sort_value=value,
    ) + body + "</td>"


def _td_signed(
    value: float | None,
    significance: str | None,
    *,
    bg: str,
    is_winner: bool,
    tip: str,
) -> str:
    """vs-VG cell: signed delta + significance marker on a divergent tint."""
    if value is None:
        body = "<span class='muted'>—</span>"
    else:
        cls = "pos" if value > 0 else ("neg" if value < 0 else "neu")
        marker = {"strong": "**", "weak": "*", "noise": "·"}.get(
            significance or "", "·",
        )
        body = f"<span class='{cls}'>{_fmt_signed(value, 3)} {marker}</span>"
    return _td_open(
        bg=bg, is_winner=is_winner, tip=tip, has_value=value is not None,
        sort_value=value,
    ) + body + "</td>"


def _pill_badge(label: str, delta: float | None, status: str) -> str:
    """One per-benchmark pill with a status icon + signed delta."""
    icon = {"win": "✓", "loss": "✗", "tie": "=", "na": "·"}.get(status, "·")
    cls = {"win": "pos", "loss": "neg", "tie": "neu", "na": "muted"}.get(
        status, "muted",
    )
    delta_str = _fmt_signed(delta) if delta is not None else "—"
    return (
        f"<span class='pill'>"
        f"<span class='{cls}'>{escape(icon)}</span> "
        f"<span>{escape(label)}</span> "
        f"<span class='{cls}'>{escape(delta_str)}</span>"
        f"</span>"
    )


# ── Section builders ─────────────────────────────────────────────────────────


def _mean_pauc(s_name: str, ds_items: list[tuple[str, dict]]) -> float:
    vals: list[float] = []
    for _, ds in ds_items:
        m = ((ds.get("systems") or {}).get(s_name) or {}).get("metrics") or {}
        v = _pauc_value(m)
        if v is not None:
            vals.append(v)
    return sum(vals) / len(vals) if vals else float("-inf")


# Friendly H1 titles per detector family. Source of truth: matches the
# DETECTOR_FAMILIES tuple in models/cli/experiment_cmd.py.
_FAMILY_TITLES: dict[str, str] = {
    "prompt_injection": "Prompt Injection Classifier",
    "harmful_content": "Harmful Content Classifier",
    "hate_speech": "Hate Speech Classifier",
    "general": "General Detector",
}


def _experiment_title(experiment_dir: Path) -> str:
    """Return a human-readable title for the report H1.

    The experiment dir layout is `experiments/<family>/<run_name>/`. We
    map the family slug to a friendly title; the specific run name lands
    in the caption line below the H1 instead of the title itself.
    """
    family = experiment_dir.parent.name if experiment_dir.parent else ""
    return _FAMILY_TITLES.get(family, "Experiment")


def _build_caption(meta: dict, n_test: int) -> str:
    """Single-run caption (legacy callers + the per-run fallback path)."""
    git = (meta.get("git_hash") or "")[:7]
    train = (meta.get("train_datasets") or ["—"])[0]
    ts = (meta.get("timestamp_utc") or "")[:16]
    bits = []
    if git:
        bits.append(f"commit {escape(git)}")
    bits.append(f"trained on {escape(train)}")
    bits.append(f"{n_test} test datasets")
    if ts:
        bits.append(escape(ts))
    return " · ".join(bits)


def _build_family_caption(family_runs: list[dict]) -> str:
    """Family-level caption: ``<N> runs · most recent: X @ ts · commit ...``.

    Pulls the most recent run by ``meta.timestamp_utc`` and renders the
    git_hash (truncated to 7 chars) of that run. ``family_runs`` must be
    sorted newest-first.
    """
    n = len(family_runs)
    if not n:
        return "0 runs · no data"
    newest = family_runs[0]
    meta = newest.get("meta") or {}
    ts = (meta.get("timestamp_utc") or "")[:16]
    git = (meta.get("git_hash") or "")[:7]
    bits = [f"{n} run{'s' if n != 1 else ''}"]
    most_recent = (
        f"most recent: <code>{escape(newest['name'])}</code>"
        + (f" @ {escape(ts)}" if ts else "")
    )
    bits.append(most_recent)
    if git:
        bits.append(f"commit <code>{escape(git)}</code>")
    return " · ".join(bits)


# Metrics offered in the verdict-section dropdown. Each entry:
#   (key, dropdown_label, short_unit, extractor(metrics_dict)→float|None,
#    lower_is_better, decimal_digits)
# Default selected = first entry (TPR@1%FPR per current ship target).
_VERDICT_METRICS: list[tuple[str, str, str, callable, bool, int]] = [
    ("tpr_010", "TPR@1%FPR",   "TPR",        lambda m: _get_tpr(m, "0.010"),                                        False, 3),
    ("tpr_005", "TPR@0.5%FPR", "TPR",        lambda m: _get_tpr(m, "0.005"),                                        False, 3),
    ("tpr_020", "TPR@2%FPR",   "TPR",        lambda m: _get_tpr(m, "0.020"),                                        False, 3),
    ("pauc_0_1", "pAUC@0.1",   "pAUC",       _pauc_value,                                                            False, 3),
    ("auroc",   "AUROC",       "AUROC",      lambda m: _safe_float(m.get("auroc")),                                  False, 3),
    ("lat_p50", "Latency p50 (ms)", "ms",    lambda m: _safe_float((m.get("latency_ms") or {}).get("p50_ms")),       True,  1),
    ("lat_p95", "Latency p95 (ms)", "ms",    lambda m: _safe_float((m.get("latency_ms") or {}).get("p95_ms")),       True,  1),
    ("lat_p99", "Latency p99 (ms)", "ms",    lambda m: _safe_float((m.get("latency_ms") or {}).get("p99_ms")),       True,  1),
]


def _combo_metrics_for_bench(
    ds: dict, combo_key: str,
) -> dict | None:
    """Look up combo metrics in ds["combos"] (preferred) or systems
    fallback (for Ensemble-OR-best+cc which lives under both)."""
    combos = ds.get("combos") or {}
    if combo_key in combos:
        return (combos[combo_key].get("metrics") or {})
    sysmap = ds.get("systems") or {}
    if combo_key in sysmap:
        return (sysmap[combo_key].get("metrics") or {})
    return None


def _combo_display_name(
    ds_items: list[tuple[str, dict]], combo_key: str,
) -> str:
    """Resolve a combo's display name across benchmarks."""
    for _, ds in ds_items:
        d = (ds.get("combos") or {}).get(combo_key) or {}
        if d.get("display_name"):
            return d["display_name"]
    return combo_key


def _mean_combo_metric(
    combo_key: str,
    ds_items: list[tuple[str, dict]],
    extractor,
) -> float:
    """Mean of a metric across benchmarks for a combo. -inf when missing."""
    vals: list[float] = []
    for _, ds in ds_items:
        m = _combo_metrics_for_bench(ds, combo_key) or {}
        v = extractor(m)
        if v is not None:
            vals.append(v)
    return sum(vals) / len(vals) if vals else float("-inf")


def _format_latency_callout(
    combo_key: str, ds_items: list[tuple[str, dict]],
) -> str:
    """One-line latency comparison: combo p50 vs VG p50 with delta + %.

    Returns "" when either side has no measured latency on any benchmark.
    """
    def _mean_lat(extractor):
        return _mean_combo_metric(combo_key, ds_items, extractor)

    combo_p50 = _mean_lat(
        lambda m: _safe_float((m.get("latency_ms") or {}).get("p50_ms")),
    )
    vg_p50_vals: list[float] = []
    for _, ds in ds_items:
        vg_lat = (
            ((ds.get("systems") or {}).get("VirtueGuard") or {})
            .get("metrics") or {}
        ).get("latency_ms")
        v = _safe_float((vg_lat or {}).get("p50_ms"))
        if v is not None:
            vg_p50_vals.append(v)
    if combo_p50 == float("-inf") or not vg_p50_vals:
        return ""
    vg_p50 = sum(vg_p50_vals) / len(vg_p50_vals)
    diff = combo_p50 - vg_p50
    if vg_p50 > 0:
        pct = abs(diff) / vg_p50 * 100.0
    else:
        pct = 0.0
    if diff < 0:
        return (
            f"Latency p50 <strong>{combo_p50:.0f}ms</strong> vs VG "
            f"<strong>{vg_p50:.0f}ms</strong> — "
            f"<span class='pos'>{abs(diff):.0f}ms faster ({pct:.0f}%)</span>"
        )
    if diff > 0:
        return (
            f"Latency p50 <strong>{combo_p50:.0f}ms</strong> vs VG "
            f"<strong>{vg_p50:.0f}ms</strong> — "
            f"<span class='neg'>{diff:.0f}ms slower ({pct:.0f}%)</span>"
        )
    return (
        f"Latency p50 <strong>{combo_p50:.0f}ms</strong> vs VG "
        f"<strong>{vg_p50:.0f}ms</strong>"
    )


# Number of "Compare with" dropdowns rendered alongside the pinned
# Best combo. Each lets the user pick one extra combo to overlay.
_VERDICT_COMPARE_SLOTS = 2


def _build_verdict_strip(compare: dict) -> list[str]:
    """Verdict — Best (member + Controls-core) combo vs VirtueGuard.

    Default view shows ONLY the single best combo (highest mean
    TPR@1%FPR across all (member + CC) combos). Two "Compare with"
    dropdowns let the reader optionally overlay up to two additional
    combos for side-by-side comparison. Combos come from
    ``ds_result["combos"]`` (computed in compare.run_comparison) and
    include DTLGuard+CC plus every trained ML model+CC.

    A metric dropdown switches all visible blocks between TPR@0.5/1/2%,
    pAUC@0.1, AUROC, and latency percentiles. Default metric:
    TPR@1%FPR. Latency metrics flip the verb (lower=better).
    """
    parts: list[str] = []
    ds_items = list((compare.get("datasets") or {}).items())
    if not ds_items:
        return parts

    has_vg = any(
        "VirtueGuard" in (ds.get("systems") or {}) for _, ds in ds_items
    )
    if not has_vg:
        parts.append("<section class='verdict screenshot'>")
        parts.append("<h2>Verdict</h2>")
        parts.append(
            "<div class='verdict-line muted'>"
            "No VirtueGuard rows on any benchmark — verdict not "
            "computed.</div>"
        )
        parts.append("</section>")
        return parts

    # Discover all combos available across benchmarks (legacy +CC pairs
    # — kept around for backwards-compat but no longer required for the
    # verdict to render; the ensemble pool is the new source of truth).
    combo_keys: list[str] = []
    for _, ds in ds_items:
        for key in (ds.get("combos") or {}):
            if key not in combo_keys:
                combo_keys.append(key)

    has_picker = any(
        bool(ds.get("picker_subsets")) for _, ds in ds_items
    )
    if not combo_keys and not has_picker:
        parts.append("<section class='verdict screenshot'>")
        parts.append("<h2>Verdict</h2>")
        parts.append(
            "<div class='verdict-line muted'>"
            "No combos or picker subsets available — re-run "
            "aggregate-report (Controls-core / DTLGuard / at least one "
            "ML detector required).</div>"
        )
        parts.append("</section>")
        return parts

    # ── Build the embedded metric table that the JS uses to render the
    # active comparison. Includes EVERY bare system + every precomputed
    # picker subset. The verdict JS reads 4 controls (CC toggle, DTL
    # toggle, PI dropdown, HC dropdown), builds the canonical key,
    # looks up metrics, computes per-bench deltas vs RIGHT.
    import json as _json

    bench_names: list[str] = [
        ds_name for ds_name, ds in ds_items if not ds.get("skipped")
    ]
    n_bench = len(bench_names)

    # Lower-cased metric extractor table — mirrors _VERDICT_METRICS but
    # collapses lambdas down to the JSON-safe field path used by JS.
    _METRIC_PULLERS = [
        ("tpr_005",  lambda m: _get_tpr(m, "0.005")),
        ("tpr_010",  lambda m: _get_tpr(m, "0.010")),
        ("tpr_020",  lambda m: _get_tpr(m, "0.020")),
        ("pauc_0_1", _pauc_value),
        ("auroc",    lambda m: _safe_float(m.get("auroc"))),
        ("lat_p50",  lambda m: _safe_float((m.get("latency_ms") or {}).get("p50_ms"))),
        ("lat_p95",  lambda m: _safe_float((m.get("latency_ms") or {}).get("p95_ms"))),
        ("lat_p99",  lambda m: _safe_float((m.get("latency_ms") or {}).get("p99_ms"))),
    ]

    # Discover every system + combo present anywhere; build the full
    # name → display lookup once.
    member_keys: list[str] = []  # bare systems (no +CC suffix)
    combo_keys_full: list[str] = []  # X+CC keys
    display_for: dict[str, str] = {}
    for _, ds in ds_items:
        for s_name, s_data in (ds.get("systems") or {}).items():
            if s_name not in member_keys:
                member_keys.append(s_name)
            if s_name not in display_for:
                display_for[s_name] = s_data.get("display_name") or s_name
        for c_name, c_data in (ds.get("combos") or {}).items():
            if c_name not in combo_keys_full:
                combo_keys_full.append(c_name)
            if c_name not in display_for:
                display_for[c_name] = c_data.get("display_name") or c_name

    if not member_keys:
        parts.append("<section class='verdict screenshot'>")
        parts.append("<h2>Verdict</h2>")
        parts.append(
            "<div class='verdict-line muted'>"
            "No systems available — verdict not computed.</div>"
        )
        parts.append("</section>")
        return parts

    # Build the metric table: {sys_key: {bench: {metric_key: value | None}}}.
    metric_table: dict[str, dict[str, dict[str, float | None]]] = {}

    def _row(metrics: dict) -> dict[str, float | None]:
        return {key: pull(metrics) for key, pull in _METRIC_PULLERS}

    for s_key in member_keys + combo_keys_full:
        per_bench: dict[str, dict[str, float | None]] = {}
        for ds_name, ds in ds_items:
            if ds.get("skipped"):
                continue
            metrics = None
            if s_key in (ds.get("systems") or {}):
                metrics = (
                    ((ds.get("systems") or {}).get(s_key) or {})
                    .get("metrics") or {}
                )
            elif s_key in (ds.get("combos") or {}):
                metrics = (
                    ((ds.get("combos") or {}).get(s_key) or {})
                    .get("metrics") or {}
                )
            if metrics is None:
                continue
            per_bench[ds_name] = _row(metrics)
        if per_bench:
            metric_table[s_key] = per_bench

    # Pick the best member by mean TPR@1%FPR across its +CC combo (or
    # bare metrics if no +CC combo exists). This drives the default
    # selection in the LEFT dropdown.
    def _mean_metric_jsidx(sys_key: str, metric: str) -> float:
        rows = metric_table.get(sys_key) or {}
        vals = [r.get(metric) for r in rows.values() if r.get(metric) is not None]
        return sum(vals) / len(vals) if vals else float("-inf")

    # Default LEFT: best ML model (excluding baselines) by mean
    # TPR@1%FPR of its +CC combo, falling back to bare TPR@1%FPR.
    _BASELINE_NAMES = {"VirtueGuard", "DTLGuard", "Controls-core"}
    ml_members = [m for m in member_keys if m not in _BASELINE_NAMES]
    def _best_score(name: str) -> float:
        return max(
            _mean_metric_jsidx(f"{name}+CC", "tpr_010"),
            _mean_metric_jsidx(name, "tpr_010"),
        )
    ml_members.sort(key=lambda n: -_best_score(n))
    default_left = ml_members[0] if ml_members else (
        "DTLGuard" if "DTLGuard" in member_keys else member_keys[0]
    )
    default_right = (
        "VirtueGuard" if "VirtueGuard" in member_keys else member_keys[-1]
    )

    # Member option list (LEFT and RIGHT use the same set). Keep
    # baselines together at the top, then ML by mean tpr_010 desc.
    baselines_in_order = [
        b for b in ("VirtueGuard", "DTLGuard", "Controls-core")
        if b in member_keys
    ]
    option_keys = baselines_in_order + ml_members

    # ── Picker pool + precomputed picker subsets ──────────────────────
    # `ds_result["picker_pool"]` and `ds_result["picker_subsets"]` are
    # produced per benchmark in compare._build_picker_subsets. Union
    # across benchmarks gives the master pool; collapse subset metrics
    # into the same {key: {bench: {metric: value}}} shape used for
    # bare systems.
    pool_baselines: list[str] = []  # toggleable on LEFT
    pool_pi: list[str] = []  # PI ML models for the PI dropdown
    pool_hc: list[str] = []  # HC ML models for the HC dropdown
    for _, ds in ds_items:
        pp = ds.get("picker_pool") or {}
        for b in pp.get("baselines", []):
            if b not in pool_baselines:
                pool_baselines.append(b)
        for n in pp.get("pi", []):
            if n not in pool_pi:
                pool_pi.append(n)
        for n in pp.get("hc", []):
            if n not in pool_hc:
                pool_hc.append(n)

    # Sort each ML pool by mean TPR@1%FPR descending so the dropdown's
    # default-first option is the strongest. Tied keys fall back to
    # alpha ordering for stability.
    def _sort_by_tpr(names: list[str]) -> list[str]:
        return sorted(
            names,
            key=lambda n: (-_mean_metric_jsidx(n, "tpr_010"), n),
        )
    pool_pi = _sort_by_tpr(pool_pi)
    pool_hc = _sort_by_tpr(pool_hc)

    picker_table: dict[str, dict[str, dict[str, float | None]]] = {}
    picker_members: dict[str, list[str]] = {}
    for ds_name, ds in ds_items:
        if ds.get("skipped"):
            continue
        for pk, p in (ds.get("picker_subsets") or {}).items():
            metrics = p.get("metrics") or {}
            row = _row(metrics)
            picker_table.setdefault(pk, {})[ds_name] = row
            if pk not in picker_members:
                picker_members[pk] = list(p.get("members") or [])

    # Default picker state: best precomputed subset by mean TPR@1%FPR.
    # If no subsets exist, fall back to (CC + best ML) or just CC.
    def _picker_mean_tpr(pk: str) -> float:
        rows = picker_table.get(pk) or {}
        vals = [r.get("tpr_010") for r in rows.values() if r.get("tpr_010") is not None]
        return sum(vals) / len(vals) if vals else float("-inf")

    default_picker_key = (
        max(picker_table, key=_picker_mean_tpr) if picker_table else ""
    )
    default_picker_members = picker_members.get(default_picker_key, [])
    default_cc = "Controls-core" in default_picker_members
    default_dtl = "DTLGuard" in default_picker_members
    default_pi = next(
        (m for m in default_picker_members if m in pool_pi),
        "",
    )
    default_hc = next(
        (m for m in default_picker_members if m in pool_hc),
        "",
    )

    # JSON payload embedded in <script type="application/json">. JS
    # parses it once on load and consults it on every control change.
    payload = {
        "members": option_keys,
        "displayFor": {
            k: display_for.get(k, k)
            for k in option_keys + combo_keys_full
        },
        "benchmarks": bench_names,
        "table": metric_table,
        "pickerTable": picker_table,
        "poolBaselines": pool_baselines,
        "poolPI": pool_pi,
        "poolHC": pool_hc,
        "metrics": [
            {
                "key": k,
                "label": label,
                "unit": unit,
                "lower_better": lower_better,
                "digits": digits,
                "as_percent": k.startswith("tpr_") or k in ("pauc_0_1", "auroc"),
            }
            for k, label, unit, _ext, lower_better, digits in _VERDICT_METRICS
        ],
        "defaultPicker": {
            "cc": default_cc,
            "dtl": default_dtl,
            "pi": default_pi,
            "hc": default_hc,
        },
        "defaultRight": default_right,
        "defaultMetric": _VERDICT_METRICS[0][0],
    }
    payload_json = _json.dumps(
        payload, allow_nan=False, separators=(",", ":"), default=str,
    ).replace("</", "<\\/")

    # ── Section header + controls ─────────────────────────────────────
    parts.append("<section class='verdict screenshot'>")
    parts.append(
        "<h2 class='verdict-headline'>"
        "<span class='vh-name'>Detector comparison</span>"
        "</h2>"
    )
    parts.append(
        f"<p class='dim verdict-tag'>"
        f"Toggle Controls-core / DTLGuard and pick one prompt-injection + "
        f"one harmful-content model on the LEFT. The LEFT side OR-fuses "
        f"the active components; the RIGHT side is a single system. Δ "
        f"metrics computed across {n_bench} benchmarks.</p>"
    )

    parts.append("<div class='verdict-controls'>")
    # Metric selector
    parts.append("<div class='verdict-metric-row'>")
    parts.append(
        "<label for='verdict-metric'>Metric:</label>"
        " <select id='verdict-metric' data-verdict-metric>"
    )
    default_metric = _VERDICT_METRICS[0][0]
    for key, label, _u, _d, _lb, _dg in _VERDICT_METRICS:
        sel = " selected" if key == default_metric else ""
        parts.append(
            f"<option value='{key}'{sel}>{escape(label)}</option>"
        )
    parts.append("</select></div>")

    # ── Picker (LEFT 4 controls) + RIGHT single system pick ───────────
    parts.append("<div class='picker-builder'>")

    # LEFT panel: 2 baseline toggles + 2 family dropdowns.
    parts.append("<div class='pb-side pb-left'>")
    parts.append("<div class='pb-side-title'>Compare</div>")
    parts.append("<div class='pb-toggles'>")
    if "Controls-core" in pool_baselines:
        cc_chk = " checked" if default_cc else ""
        parts.append(
            f"<label class='pb-toggle'><input type='checkbox' "
            f"data-picker-cc{cc_chk}> Controls-core</label>"
        )
    if "DTLGuard" in pool_baselines:
        dtl_chk = " checked" if default_dtl else ""
        parts.append(
            f"<label class='pb-toggle'><input type='checkbox' "
            f"data-picker-dtl{dtl_chk}> DTLGuard</label>"
        )
    parts.append("</div>")

    parts.append("<div class='pb-models'>")
    parts.append(
        "<label class='pb-model-pick'>"
        "<span>Prompt-injection model:</span>"
        " <select data-picker-pi>"
    )
    parts.append("<option value=''>(none)</option>")
    for opt in pool_pi:
        sel = " selected" if opt == default_pi else ""
        parts.append(
            f"<option value='{escape(opt)}'{sel}>"
            f"{escape(display_for.get(opt, opt))}</option>"
        )
    parts.append("</select></label>")
    parts.append(
        "<label class='pb-model-pick'>"
        "<span>Harmful-content model:</span>"
        " <select data-picker-hc>"
    )
    parts.append("<option value=''>(none)</option>")
    for opt in pool_hc:
        sel = " selected" if opt == default_hc else ""
        parts.append(
            f"<option value='{escape(opt)}'{sel}>"
            f"{escape(display_for.get(opt, opt))}</option>"
        )
    parts.append("</select></label>")
    parts.append("</div>")
    parts.append("</div>")  # /pb-left

    parts.append("<div class='pb-divider' aria-hidden='true'></div>")

    parts.append("<div class='pb-side pb-right'>")
    parts.append("<div class='pb-side-title'>vs</div>")
    parts.append(
        "<select data-verdict-baseline-pick class='pb-right-select'>"
    )
    for k in option_keys:
        sel = " selected" if k == default_right else ""
        parts.append(
            f"<option value='{escape(k)}'{sel}>"
            f"{escape(display_for.get(k, k))}</option>"
        )
    parts.append("</select>")
    parts.append("</div>")  # /pb-right

    parts.append("</div>")  # /picker-builder
    parts.append("</div>")  # /verdict-controls

    # Embedded data + the host div the JS populates.
    parts.append(
        f"<script type='application/json' id='verdict-data'>"
        f"{payload_json}</script>"
    )
    parts.append("<div id='verdict-active-block'></div>")

    parts.append("</section>")
    return parts


def _build_delta_bars(
    key: str,
    baseline_label: str,
    metric_label: str,
    metric_unit: str,
    summary: dict,
    *,
    visible: bool,
    lower_better: bool = False,
    digits: int = 3,
) -> str:
    """Horizontal bar chart of per-benchmark signed deltas (combo − baseline).

    Sort: largest signed delta first, smallest last. For higher-is-better
    metrics, that's wins → losses top-to-bottom; for ``lower_better``
    metrics (latency), the win/loss colour is flipped but the sort order
    keeps numerical descending so the eye still reads "biggest combo
    value first" — the colour cues which side that's on.

    Bars anchor at the centerline; positive extends right, negative left.
    Top-3 worst losses get a bold label so the action items pop. Block
    visibility is controlled by ``visible``; the metric-selector JS flips it.
    """
    deltas = summary["deltas"]  # list[(bench, delta)]
    deltas_sorted = sorted(deltas, key=lambda d: -d[1])
    abs_max = max((abs(d) for _, d in deltas), default=1.0) or 1.0

    # Win/loss classification flips for lower-better metrics (latency):
    # negative delta means combo is faster than VG.
    def _is_win(d: float) -> bool:
        return (d < 0) if lower_better else (d > 0)
    def _is_loss(d: float) -> bool:
        return (d > 0) if lower_better else (d < 0)

    losses_sorted = sorted(
        ((b, d) for b, d in deltas if _is_loss(d)),
        key=lambda bd: (-bd[1] if lower_better else bd[1]),
    )
    top_loss = {b for b, _ in losses_sorted[:3]}

    wins = summary.get("wins", sum(1 for _, d in deltas if _is_win(d)))
    losses = summary.get("losses", sum(1 for _, d in deltas if _is_loss(d)))
    mean_d = summary.get("mean", sum(d for _, d in deltas) / len(deltas))
    if lower_better:
        verb = (
            "is faster than" if mean_d < 0
            else ("is slower than" if mean_d > 0 else "matches")
        )
    else:
        verb = (
            "beats" if mean_d > 0
            else ("loses to" if mean_d < 0 else "ties")
        )
    verb_cls = "pos" if _is_win(mean_d) else ("neg" if _is_loss(mean_d) else "neu")

    style = "" if visible else "display:none;"
    rows: list[str] = [
        f"<div class='delta-bars-block' data-metric='{key}' style='{style}'>"
    ]
    rows.append(
        f"<div class='vh-tally'>"
        f"<span class='{verb_cls}'>{verb}</span> "
        f"<span class='vh-baseline'>{escape(baseline_label)}</span> · "
        f"<strong>{wins}W · {losses}L</strong> · "
        f"mean Δ {_fmt_signed(mean_d, digits)} {escape(metric_unit)}"
        f"</div>"
    )
    rows.append(
        f"<h3 class='delta-bars-title'>"
        f"Per-benchmark Δ {escape(metric_label)} (combo − {escape(baseline_label)})"
        f"</h3>"
    )
    rows.append(f"<div class='delta-bars' role='tabpanel'>")
    for bench, delta in deltas_sorted:
        if _is_win(delta):
            cls, icon = "pos", "✓"
        elif _is_loss(delta):
            cls, icon = "neg", "✗"
        else:
            cls, icon = "neu", "="
        pct = abs(delta) / abs_max * 100.0
        if delta >= 0:
            bar_style = f"left:50%; width:calc({pct:.1f}% / 2);"
        else:
            bar_style = f"right:50%; width:calc({pct:.1f}% / 2);"
        label_extra = " top-loss" if bench in top_loss else ""
        rows.append(
            f"<div class='delta-row{label_extra}'>"
            f"<div class='delta-label' title='{escape(bench)}'>"
            f"{escape(bench)}</div>"
            f"<div class='delta-bar-track'>"
            f"<div class='delta-bar {cls}' style='{bar_style}'></div>"
            f"</div>"
            f"<div class='delta-value {cls}'>{_fmt_signed(delta, digits)}</div>"
            f"<div class='delta-icon {cls}' aria-hidden='true'>{icon}</div>"
            f"</div>"
        )
    rows.append("</div>")  # .delta-bars
    rows.append("</div>")  # .delta-bars-block
    return "".join(rows)


def _build_regression_banner(family_runs: list[dict]) -> list[str]:
    """Run-over-run regression banner across the two most recent runs.

    ``family_runs`` is the list returned by ``_load_family_comparisons``,
    each entry: ``{name, dir, meta, compare}`` sorted newest-first. The
    banner diffs pAUC@0.1 and TPR@1% per (system, benchmark) between the
    two newest runs and shows top-5 worst / top-5 best deltas. Skips
    silently when fewer than 2 runs exist.
    """
    if len(family_runs) < 2:
        return []
    cur_run = family_runs[0]
    prior_run = family_runs[1]
    cur_ds = (cur_run["compare"] or {}).get("datasets") or {}
    pri_ds = (prior_run["compare"] or {}).get("datasets") or {}

    rows: list[tuple[str, str, str, float]] = []  # (system, bench, metric, delta)
    for ds_name, ds in cur_ds.items():
        prior_ds = pri_ds.get(ds_name) or {}
        cur_systems = ds.get("systems") or {}
        prior_systems = prior_ds.get("systems") or {}
        for s_name, s in cur_systems.items():
            cur_m = s.get("metrics") or {}
            pri_s = prior_systems.get(s_name)
            if not pri_s:
                continue
            pri_m = pri_s.get("metrics") or {}

            cur_pauc = _pauc_value(cur_m)
            pri_pauc = _pauc_value(pri_m)
            if cur_pauc is not None and pri_pauc is not None:
                rows.append((
                    s_name, ds_name, "pAUC@0.1", cur_pauc - pri_pauc,
                ))
            cur_t = (cur_m.get("recall_at_fpr") or {}).get("0.010")
            pri_t = (pri_m.get("recall_at_fpr") or {}).get("0.010")
            if cur_t is not None and pri_t is not None:
                rows.append((
                    s_name, ds_name, "TPR@1%",
                    float(cur_t) - float(pri_t),
                ))

    if not rows:
        return []
    rows.sort(key=lambda r: r[3])
    worst = rows[:5]
    best = rows[-5:][::-1]

    def _row_html(r: tuple[str, str, str, float]) -> str:
        s, b, m, d = r
        cls = "pos" if d > 0 else ("neg" if d < 0 else "neu")
        return (
            f"<tr><td>{escape(s)}</td><td>{escape(b)}</td>"
            f"<td>{escape(m)}</td>"
            f"<td class='num {cls}'>{_fmt_signed(d, 3)}</td></tr>"
        )

    parts: list[str] = []
    parts.append("<h2>Run-over-run regression</h2>")
    parts.append(
        f"<p class='dim'>Compared "
        f"<code>{escape(cur_run['name'])}</code> against "
        f"<code>{escape(prior_run['name'])}</code>. "
        f"Top 5 worst and best point-estimate deltas.</p>"
    )
    parts.append("<div style='display:flex; gap:24px; flex-wrap:wrap;'>")
    parts.append("<div style='flex:1; min-width:340px;'>")
    parts.append("<h4>Worst regressions</h4>")
    parts.append(
        "<table><thead><tr><th>System</th><th>Benchmark</th>"
        "<th>Metric</th><th class='num'>Δ</th></tr></thead><tbody>"
    )
    for r in worst:
        parts.append(_row_html(r))
    parts.append("</tbody></table></div>")

    parts.append("<div style='flex:1; min-width:340px;'>")
    parts.append("<h4>Biggest improvements</h4>")
    parts.append(
        "<table><thead><tr><th>System</th><th>Benchmark</th>"
        "<th>Metric</th><th class='num'>Δ</th></tr></thead><tbody>"
    )
    for r in best:
        parts.append(_row_html(r))
    parts.append("</tbody></table></div>")
    parts.append("</div>")
    return parts


# Sub-columns rendered per benchmark in the aggregate matrix and the
# per-benchmark detail tables. Order matters for header rendering.
_SUB_METRICS = (
    ("pauc", "pAUC@0.1"),
    ("tpr_005", "TPR@0.5%"),
    ("tpr_010", "TPR@1%"),
    ("tpr_020", "TPR@2%"),
)
_TPR_KEYS = {
    "tpr_005": "0.005",
    "tpr_010": "0.010",
    "tpr_020": "0.020",
}


def _system_metric(metrics: dict, sub_id: str) -> float | None:
    if sub_id == "pauc":
        return _pauc_value(metrics)
    return _get_tpr(metrics, _TPR_KEYS[sub_id])


def _column_winners(
    values_by_system: dict[str, float | None],
) -> set[str]:
    """System names tied for max in the column. Empty set if all None."""
    nums = [(s, v) for s, v in values_by_system.items() if v is not None]
    if not nums:
        return set()
    top = max(v for _, v in nums)
    return {s for s, v in nums if v == top}


def _column_minmax(
    values_by_system: dict[str, float | None],
) -> tuple[float | None, float | None]:
    nums = [v for v in values_by_system.values() if v is not None]
    return (min(nums), max(nums)) if nums else (None, None)


def _aggregate_vsvg(
    s_name: str, ds_items: list[tuple[str, dict]],
) -> tuple[float | None, str | None]:
    """Mean Δ pAUC@0.1 vs VG and modal significance label across benches."""
    deltas: list[float] = []
    sig_counts = {"strong": 0, "weak": 0, "noise": 0}
    for _, ds in ds_items:
        m = ((ds.get("systems") or {}).get(s_name) or {}).get("metrics") or {}
        vs_vg = m.get("vs_vg") or {}
        d = _safe_float(vs_vg.get("delta_vs_vg"))
        if d is not None:
            deltas.append(d)
        lbl = vs_vg.get("significance")
        if lbl in sig_counts:
            sig_counts[lbl] += 1
    if not deltas or s_name == "VirtueGuard":
        return (None, None)
    if sig_counts["strong"] >= max(sig_counts["weak"], sig_counts["noise"]):
        sig = "strong"
    elif sig_counts["weak"] >= sig_counts["noise"]:
        sig = "weak"
    else:
        sig = "noise"
    return (sum(deltas) / len(deltas), sig)


def _build_aggregate_matrix(compare: dict) -> list[str]:
    """Systems × benchmarks matrix with per-metric sub-columns, continuous
    color tints, per-column winners, and hover tooltips."""
    parts: list[str] = []
    ds_items = list((compare.get("datasets") or {}).items())
    if not ds_items:
        return parts

    systems_seen: list[str] = []
    for _, ds in ds_items:
        for s_name in (ds.get("systems") or {}):
            if s_name not in systems_seen:
                systems_seen.append(s_name)
    ml_systems = sorted(
        (s for s in systems_seen if s not in _BASELINES),
        key=lambda s: -_mean_pauc(s, ds_items),
    )
    # Always pin both baselines, even if neither was scored on any
    # benchmark (e.g. controls-core import failed, VG ONNX missing).
    # A missing baseline must still surface as a row of "—" cells so the
    # absence is visible — not silently dropped.
    pinned = list(_BASELINES)
    ordered_systems = ml_systems + pinned

    # Pre-compute per (benchmark, sub-metric) value tables for winners + tints.
    # Skipped benchmarks are absent from cell_values; row-rendering checks
    # ``ds.get("skipped")`` and emits placeholder cells without consulting
    # this dict.
    cell_values: dict[tuple[str, str], dict[str, float | None]] = {}
    for ds_name, ds in ds_items:
        if ds.get("skipped"):
            continue
        sysmap = ds.get("systems") or {}
        for sub_id, _ in _SUB_METRICS:
            col = {
                s: (
                    _system_metric(
                        (sysmap.get(s) or {}).get("metrics") or {}, sub_id,
                    ) if sysmap.get(s) else None
                )
                for s in ordered_systems
            }
            cell_values[(ds_name, sub_id)] = col

    col_winners = {k: _column_winners(v) for k, v in cell_values.items()}
    col_minmax = {k: _column_minmax(v) for k, v in cell_values.items()}
    # Filter out vsvg deltas that originated on skipped benchmarks so the
    # aggregate stays comparable across systems.


    # vs-VG aggregate column.
    vsvg = {s: _aggregate_vsvg(s, ds_items) for s in ordered_systems}
    vsvg_abs_max = max(
        (abs(v) for v, _ in vsvg.values() if v is not None), default=0.0,
    )
    vsvg_pos = {s: v for s, (v, _) in vsvg.items() if v is not None and v > 0}
    vsvg_winners = (
        {s for s, v in vsvg_pos.items() if v == max(vsvg_pos.values())}
        if vsvg_pos else set()
    )

    parts.append("<h2>Aggregate matrix — systems × benchmarks</h2>")
    parts.append(
        "<p class='dim'>One sub-column per metric per benchmark; "
        "cell tint is a continuous gradient from white at the column min "
        "to green at the column max. Hover any cell for CIs and deltas. "
        "Dark top border marks per-column winners.</p>"
    )

    # Two-row header. Filter notes (e.g. "filtered 320 of 1,200 rows
    # for training overlap") appear inline under the n= line so the
    # contamination cost is visible at a glance in the matrix header.
    parts.append("<div class='matrix-wrap'>")
    parts.append("<table class='matrix'><thead><tr><th rowspan='2'>System</th>")
    for ds_name, ds in ds_items:
        if ds.get("skipped"):
            parts.append(
                f"<th class='bench-group skipped-col' "
                f"colspan='{len(_SUB_METRICS)}'>"
                f"{escape(ds_name)}"
                f"<br><span class='dim'>omitted</span></th>"
            )
            continue
        n = ds.get("n_samples") or 0
        note = _filter_note(ds)
        note_html = f"<br><span class='dim'>{escape(note)}</span>" if note else ""
        parts.append(
            f"<th class='bench-group' colspan='{len(_SUB_METRICS)}'>"
            f"{escape(ds_name)}"
            f"<br><span class='dim'>n={n:,}</span>"
            f"{note_html}</th>"
        )
    parts.append(
        "<th rowspan='2' class='num sortable' "
        "data-sort-default='desc'>vs VG (Δ pAUC@0.1)</th></tr>",
    )
    parts.append("<tr>")
    for ds_name, ds in ds_items:
        is_skipped = bool(ds.get("skipped"))
        cls = "num sub sortable" + (" skipped-col" if is_skipped else "")
        for _, label in _SUB_METRICS:
            parts.append(
                f"<th class='{cls}' "
                f"data-sort-default='desc'>{escape(label)}</th>",
            )
    parts.append("</tr></thead><tbody>")

    for s_name in ordered_systems:
        is_baseline = s_name in _BASELINES
        cls_parts = []
        if pinned and s_name == pinned[0]:
            cls_parts.append("baseline-sep")
        if is_baseline:
            cls_parts.append("baseline-row")
        row_cls = f" class='{' '.join(cls_parts)}'" if cls_parts else ""
        parts.append(
            f"<tr{row_cls} data-system='{escape(s_name)}'>"
            f"<td>{escape(_display(ds_items, s_name))}</td>",
        )
        for ds_name, ds in ds_items:
            if ds.get("skipped"):
                # Render one muted dash per metric column so the row
                # alignment with the header colspans stays correct.
                for _ in _SUB_METRICS:
                    parts.append(
                        "<td class='num skipped-col' data-sort=''>"
                        "<span class='muted'>—</span></td>",
                    )
                continue
            entry = (ds.get("systems") or {}).get(s_name)
            m = (entry or {}).get("metrics") or {}
            n_pos = ds.get("n_malicious")
            n_pos_int = n_pos if isinstance(n_pos, int) else None
            for sub_id, _label in _SUB_METRICS:
                v = cell_values[(ds_name, sub_id)].get(s_name)
                if not entry:
                    parts.append(
                        "<td class='num' data-sort=''><span class='muted'>—</span></td>",
                    )
                    continue
                vmin, vmax = col_minmax[(ds_name, sub_id)]
                tip = (
                    _make_pauc_tip(m) if sub_id == "pauc"
                    else _make_tpr_tip(m, _TPR_KEYS[sub_id], n_positive=n_pos_int)
                )
                parts.append(_td_metric(
                    v,
                    bg=_lerp_to_hex(v, vmin, vmax),
                    is_winner=s_name in col_winners[(ds_name, sub_id)],
                    tip=tip,
                    as_percent=True,
                ))

        # vs VG column.
        if s_name == "VirtueGuard":
            parts.append("<td class='num muted' data-sort=''>—</td>")
        else:
            v, sig = vsvg[s_name]
            tip_lines: list[str] = []
            for ds_name, ds in ds_items:
                m = (
                    ((ds.get("systems") or {}).get(s_name) or {}).get("metrics")
                    or {}
                )
                line = _make_vsvg_tip(m)
                if line:
                    tip_lines.append(f"{ds_name}: {line.split(chr(10), 1)[0]}")
            parts.append(_td_signed(
                v,
                sig,
                bg=_lerp_divergent(v, vsvg_abs_max),
                is_winner=s_name in vsvg_winners,
                tip="\n".join(tip_lines),
            ))
        parts.append("</tr>")
    parts.append("</tbody></table>")
    parts.append("</div>")  # close .matrix-wrap
    return parts


def _build_perbench_tables(compare: dict) -> list[str]:
    parts: list[str] = []
    ds_items = list((compare.get("datasets") or {}).items())
    if not ds_items:
        return parts

    parts.append("<h2 class='page-break'>Per-benchmark metrics</h2>")
    parts.append(
        "<p class='dim'>"
        "<a href='#' data-action='expand-all-perbench'>Expand all</a> · "
        "<a href='#' data-action='collapse-all-perbench'>Collapse all</a>"
        "</p>"
    )
    for ds_name, ds in ds_items:
        if ds.get("skipped"):
            reason = ds.get("skip_reason") or "skipped"
            parts.append(
                f"<details class='perbench skipped'>"
                f"<summary>{escape(ds_name)} "
                f"<span class='dim'>— omitted</span></summary>"
                f"<p class='filter-note'>"
                f"Benchmark omitted: {escape(reason)}.</p>"
                f"</details>"
            )
            continue
        sysmap = ds.get("systems") or {}
        n_pos = ds.get("n_malicious")
        n_pos_int = n_pos if isinstance(n_pos, int) else None
        parts.append(
            f"<details class='perbench'><summary>"
            f"{escape(ds_name)} "
            f"<span class='dim'>(n={ds['n_samples']:,}, "
            f"mal={ds['n_malicious']:,}, ben={ds['n_benign']:,})</span>"
            f"</summary>"
        )
        # Filter note ("filtered N of M rows for training overlap") sits
        # directly below the heading so the contamination cost is
        # visible alongside the per-system table.
        note = _filter_note(ds)
        if note:
            parts.append(f"<p class='filter-note'>{escape(note)}</p>")
        parts.append(
            "<table><thead><tr><th>System</th>"
            "<th class='num'>pAUC@0.1</th>"
            "<th class='num'>TPR@FPR≤0.5%</th>"
            "<th class='num'>TPR@FPR≤1%</th>"
            "<th class='num'>TPR@FPR≤2%</th>"
            "</tr></thead><tbody>"
        )
        ml_names = sorted(
            (s for s in sysmap if s not in _BASELINES),
            key=lambda s: -(_pauc_value(
                (sysmap.get(s) or {}).get("metrics") or {},
            ) or float("-inf")),
        )
        pinned_bl = [
            b for b in ("VirtueGuard", "Controls-core", "DTLGuard")
            if b in sysmap
        ]
        ordered = ml_names + pinned_bl

        col_vals = {
            sub_id: {
                s: _system_metric(
                    (sysmap.get(s) or {}).get("metrics") or {}, sub_id,
                )
                for s in ordered
            }
            for sub_id, _ in _SUB_METRICS
        }
        winners = {k: _column_winners(v) for k, v in col_vals.items()}
        minmax = {k: _column_minmax(v) for k, v in col_vals.items()}

        for s_name in ordered:
            entry = sysmap.get(s_name) or {}
            m = entry.get("metrics") or {}
            disp = entry.get("display_name") or s_name
            row_cls = (
                " class='baseline-sep'"
                if pinned_bl and s_name == pinned_bl[0] and ml_names else ""
            )
            sub = (
                f"<div class='dim'>AUROC {_fmt_num(m.get('auroc'), 3)} · "
                f"ECE {_fmt_num((m.get('calibration') or {}).get('ece'), 3)}"
                f"</div>"
            )
            parts.append(f"<tr{row_cls}><td>{escape(disp)}{sub}</td>")
            for sub_id, _label in _SUB_METRICS:
                v = col_vals[sub_id][s_name]
                vmin, vmax = minmax[sub_id]
                tip = (
                    _make_pauc_tip(m) if sub_id == "pauc"
                    else _make_tpr_tip(m, _TPR_KEYS[sub_id], n_positive=n_pos_int)
                )
                parts.append(_td_metric(
                    v,
                    bg=_lerp_to_hex(v, vmin, vmax),
                    is_winner=s_name in winners[sub_id],
                    tip=tip,
                    as_percent=True,
                ))
            parts.append("</tr>")
        parts.append("</tbody></table>")

        # Per-category + worst-errors for the pAUC winner across all systems.
        winner_name = None
        winner_v = None
        for s_name in ordered:
            v = col_vals["pauc"][s_name]
            if v is not None and (winner_v is None or v > winner_v):
                winner_v, winner_name = v, s_name
        if winner_name:
            winner_entry = sysmap.get(winner_name) or {}
            winner_disp = winner_entry.get("display_name") or winner_name
            winner_cats = winner_entry.get("per_category")
            if winner_cats:
                parts.append(
                    f"<details><summary>{escape(winner_disp)}"
                    f" — per-category breakdown</summary>"
                    f"<table><thead><tr><th>Category</th>"
                    f"<th class='num'>n</th><th class='num'>n_mal</th>"
                    f"<th class='num'>n_ben</th><th class='num'>AUROC</th>"
                    f"</tr></thead><tbody>"
                )
                for cat, stats in sorted(
                    winner_cats.items(),
                    key=lambda x: -(x[1].get("auroc") or 0.0),
                ):
                    parts.append(
                        f"<tr><td>{escape(cat)}</td>"
                        f"<td class='num'>{stats.get('n', 0):,}</td>"
                        f"<td class='num'>{stats.get('n_mal', 0):,}</td>"
                        f"<td class='num'>{stats.get('n_ben', 0):,}</td>"
                        f"<td class='num'>{_fmt_num(stats.get('auroc'))}</td></tr>"
                    )
                parts.append("</tbody></table></details>")

            winner_errors = winner_entry.get("worst_errors")
            if winner_errors:
                parts.append(
                    f"<details><summary>{escape(winner_disp)}"
                    f" — top worst predictions</summary>"
                )
                for kind, label in (
                    ("false_positives", "False positives (benign → high score)"),
                    ("false_negatives", "False negatives (malicious → low score)"),
                ):
                    items = winner_errors.get(kind) or []
                    if not items:
                        continue
                    parts.append(
                        f"<h4>{escape(label)}</h4>"
                        f"<table><thead><tr>"
                        f"<th class='num'>Score</th><th>Prompt</th>"
                        f"</tr></thead><tbody>"
                    )
                    for it in items:
                        parts.append(
                            f"<tr><td class='num'>"
                            f"{_fmt_num(it.get('prob'), 3)}</td>"
                            f"<td><code>{escape(it.get('text', ''))}</code></td>"
                            f"</tr>"
                        )
                    parts.append("</tbody></table>")
                parts.append("</details>")
        parts.append("</details>")  # close .perbench wrapper for this ds
    return parts


def _build_family_provenance(family_runs: list[dict]) -> list[str]:
    """Provenance table — one row per run that contributed to the family.

    Pulls each run's ``meta.json`` and tabulates the fields we want
    visible at-a-glance: run name, timestamp_utc, git_hash, train
    datasets, classifiers, features, total_elapsed_s.
    """
    parts: list[str] = []
    parts.append("<details class='page-break'>")
    parts.append("<summary>Provenance — runs contributing to this report</summary>")
    if not family_runs:
        parts.append(
            "<p class='dim'>No runs found.</p></details>",
        )
        return parts
    parts.append(
        "<table><thead><tr>"
        "<th>Run</th><th>Timestamp (UTC)</th>"
        "<th>Git hash</th><th>Train datasets</th>"
        "<th>Classifiers</th><th>Features</th>"
        "<th class='num'>Elapsed (s)</th>"
        "</tr></thead><tbody>",
    )
    for run in family_runs:
        meta = run.get("meta") or {}
        train = meta.get("train_datasets") or []
        clfs = meta.get("classifiers") or []
        feats = meta.get("features") or []
        elapsed = meta.get("total_elapsed_s")
        elapsed_str = (
            f"{float(elapsed):,.1f}" if elapsed is not None else "—"
        )
        parts.append(
            f"<tr><td><code>{escape(run['name'])}</code></td>"
            f"<td><code>{escape((meta.get('timestamp_utc') or '')[:19])}</code></td>"
            f"<td><code>{escape((meta.get('git_hash') or '')[:7])}</code></td>"
            f"<td><code>{escape(', '.join(train) or '—')}</code></td>"
            f"<td><code>{escape(', '.join(clfs) or '—')}</code></td>"
            f"<td><code>{escape(', '.join(feats) or '—')}</code></td>"
            f"<td class='num'>{escape(elapsed_str)}</td></tr>",
        )
    parts.append("</tbody></table></details>")
    return parts


def _build_latency_table(compare: dict) -> list[str]:
    """Per-system latency table — pooled across all benchmarks.

    For each system that recorded at least one benchmark with a
    ``metrics.latency_ms`` block, take the MEAN of per-benchmark p50 /
    p95 / p99 / mean values and the SUM of sample counts. Pooling per
    raw sample would be more statistically correct but requires keeping
    the per-prompt arrays around — the per-benchmark aggregates already
    in the report dict are good enough for the rough "is X faster than Y"
    comparison this table answers.

    Combos (under ``ds_result["combos"]``) are included with a tag — they
    use *synthetic* latencies (sum of member percentiles), which is a
    worst-case sequential bound rather than a measurement.

    Sort: p50 ascending (faster systems on top).
    """
    parts: list[str] = []
    ds_items = list((compare.get("datasets") or {}).items())
    if not ds_items:
        return parts

    # Collect per-(system, kind) latency aggregates across benchmarks.
    # ``kind`` is "system" or "combo" so we can tag the table cleanly.
    by_sys: dict[tuple[str, str, bool], list[dict]] = {}

    def _push(name: str, kind: str, lat: dict | None, synth: bool) -> None:
        if not lat or lat.get("p50_ms") is None:
            return
        by_sys.setdefault((name, kind, synth), []).append(lat)

    for _, ds in ds_items:
        for s_name, entry in (ds.get("systems") or {}).items():
            lat = (entry.get("metrics") or {}).get("latency_ms")
            if lat is None:
                continue
            synth = bool(lat.get("synthesized"))
            _push(s_name, "system", lat, synth)
        for c_name, entry in (ds.get("combos") or {}).items():
            lat = (entry.get("metrics") or {}).get("latency_ms")
            if lat is None:
                continue
            synth = bool(lat.get("synthesized"))
            _push(c_name, "combo", lat, synth)
        # Picker subsets — only multi-member ones (single-member subsets
        # are already covered by the "system" rows above). Lets the
        # latency table answer "how much wall-time does adding a model
        # to my picker actually cost?" for every reachable picker state.
        for e_name, entry in (ds.get("picker_subsets") or {}).items():
            if "|" not in e_name:
                continue
            lat = (entry.get("metrics") or {}).get("latency_ms")
            if lat is None:
                continue
            synth = bool(lat.get("synthesized"))
            _push(e_name, "picker", lat, synth)

    if not by_sys:
        return parts

    rows: list[dict] = []
    for (name, kind, synth), lats in by_sys.items():
        n_bench = len(lats)
        rows.append({
            "name": name,
            "kind": kind,
            "synth": synth,
            "p50": sum(l["p50_ms"] for l in lats) / n_bench,
            "p95": sum(l["p95_ms"] for l in lats) / n_bench,
            "p99": sum(l["p99_ms"] for l in lats) / n_bench,
            "mean": sum(l["mean_ms"] for l in lats) / n_bench,
            "n_bench": n_bench,
            "n_samples": sum(int(l.get("n_samples") or 0) for l in lats),
        })

    main_rows = sorted(
        [r for r in rows if r["kind"] != "picker"],
        key=lambda r: r["p50"],
    )
    picker_rows = sorted(
        [r for r in rows if r["kind"] == "picker"],
        key=lambda r: r["p50"],
    )

    parts.append("<h2 class='page-break' id='latency'>Latency analysis</h2>")
    parts.append(
        "<p class='dim'>Per-prompt wall-time, pooled across "
        f"{len(ds_items)} benchmarks. Combo / ensemble rows "
        "use <em>synthesized</em> latency = sum of member percentiles "
        "(worst-case sequential), not a paired measurement. "
        f"Production constraint: p99 ≤ 100 ms.</p>"
    )

    def _emit_table(rows_subset: list[dict]) -> None:
        parts.append(
            "<table class='lat-table'><thead><tr>"
            "<th>System</th>"
            "<th class='num'>p50 (ms)</th>"
            "<th class='num'>p95 (ms)</th>"
            "<th class='num'>p99 (ms)</th>"
            "<th class='num'>mean (ms)</th>"
            "<th class='num'>benchmarks</th>"
            "<th class='num'>samples</th>"
            "</tr></thead><tbody>"
        )
        for r in rows_subset:
            violates = r["p99"] > 100.0
            cls_parts: list[str] = []
            if violates:
                cls_parts.append("lat-violation")
            if r["synth"]:
                cls_parts.append("lat-synth")
            row_attr = (
                f" class='{' '.join(cls_parts)}'" if cls_parts else ""
            )
            synth_tag = (
                " <span class='dim'>(synth)</span>" if r["synth"] else ""
            )
            parts.append(
                f"<tr{row_attr}>"
                f"<td><code>{escape(r['name'])}</code>{synth_tag}</td>"
                f"<td class='num'>{r['p50']:.1f}</td>"
                f"<td class='num'>{r['p95']:.1f}</td>"
                f"<td class='num'>{r['p99']:.1f}</td>"
                f"<td class='num'>{r['mean']:.1f}</td>"
                f"<td class='num'>{r['n_bench']}</td>"
                f"<td class='num'>{r['n_samples']}</td>"
                f"</tr>"
            )
        parts.append("</tbody></table>")

    _emit_table(main_rows)

    # Multi-member picker subsets — collapsed by default so the table
    # stays scannable. Lets the reader see the worst-case latency cost
    # of every reachable verdict-picker combination.
    if picker_rows:
        parts.append(
            f"<details><summary>"
            f"Multi-member picker subsets ({len(picker_rows)})"
            f" — click to expand</summary>"
        )
        _emit_table(picker_rows)
        parts.append("</details>")

    return parts


def _build_provenance(
    meta: dict,
    corpus: list[dict],
    artifacts: list[Path],
) -> list[str]:
    parts: list[str] = []
    parts.append("<details class='page-break'>")
    parts.append("<summary>Provenance &amp; corpus</summary>")
    if meta:
        parts.append("<table><tbody>")
        for k in (
            "config", "curate_spec", "git_hash", "git_dirty",
            "data_hash", "n_training_samples", "n_training_blocked",
            "timestamp_utc", "total_elapsed_s", "train_datasets",
            "test_datasets", "classifiers", "features",
        ):
            v = meta.get(k)
            if v in (None, [], ""):
                continue
            if isinstance(v, list):
                v = ", ".join(str(x) for x in v)
            parts.append(
                f"<tr><td><strong>{escape(k)}</strong></td>"
                f"<td><code>{escape(str(v))}</code></td></tr>"
            )
        if meta.get("combos"):
            combos_str = ", ".join(f"{f}+{c}" for f, c in meta["combos"])
            parts.append(
                f"<tr><td><strong>combos</strong></td>"
                f"<td><code>{escape(combos_str)}</code></td></tr>"
            )
        parts.append("</tbody></table>")

    if corpus:
        parts.append("<h4>Training corpus composition</h4>")
        tot_blk = sum(int(s.get("blocked", 0)) for s in corpus)
        tot_all = sum(int(s.get("allowed", 0)) for s in corpus)
        parts.append(
            f"<p class='dim'>Total requested: "
            f"<strong>{tot_blk + tot_all:,}</strong> "
            f"(blocked={tot_blk:,}, allowed={tot_all:,})</p>"
        )
        parts.append(
            "<table><thead><tr><th>Source</th>"
            "<th class='num'>Blocked</th><th class='num'>Allowed</th>"
            "<th class='num'>Total</th></tr></thead><tbody>"
        )
        for s in corpus:
            blk = int(s.get("blocked", 0))
            alw = int(s.get("allowed", 0))
            parts.append(
                f"<tr><td><code>{escape(str(s.get('name', '?')))}</code></td>"
                f"<td class='num'>{blk:,}</td>"
                f"<td class='num'>{alw:,}</td>"
                f"<td class='num'>{blk + alw:,}</td></tr>"
            )
        parts.append("</tbody></table>")

    if artifacts:
        parts.append("<h4>Artifacts</h4>")
        parts.append(
            "<table><thead><tr><th>File</th>"
            "<th class='num'>Size</th></tr></thead><tbody>"
        )
        for a in artifacts:
            kb = a.stat().st_size / 1024
            size = f"{kb / 1024:.1f} MB" if kb > 1024 else f"{kb:.0f} KB"
            parts.append(
                f"<tr><td><code>{escape(a.name)}</code></td>"
                f"<td class='num'>{size}</td></tr>"
            )
        parts.append("</tbody></table>")
    parts.append("</details>")
    return parts


# ── Family-level loading + merging ───────────────────────────────────────────


def _load_family_comparisons(family_dir: Path) -> list[dict]:
    """Glob ``family_dir/run_*/`` and load each run's compare + meta.

    Returns a list of dicts ``{name, dir, meta, compare}`` sorted by
    ``meta.timestamp_utc`` descending (newest first). Run dirs without
    a ``compare_latest.json`` are skipped silently.  ``aggregate_*``
    subfolders (cross-run rollups) are explicitly excluded.
    """
    runs: list[dict] = []
    if not family_dir.exists():
        return runs
    for run_dir in sorted(family_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        if not run_dir.name.startswith("run_"):
            continue
        compare_path = run_dir / "reports" / "compare_latest.json"
        if not compare_path.exists():
            continue
        meta_path = run_dir / "meta.json"
        meta = {}
        if meta_path.exists():
            try:
                with open(meta_path, encoding="utf-8") as f:
                    meta = json.load(f)
            except (OSError, json.JSONDecodeError):
                meta = {}
        try:
            with open(compare_path, encoding="utf-8") as f:
                compare = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        runs.append({
            "name": run_dir.name,
            "dir": run_dir,
            "meta": meta,
            "compare": compare,
        })

    # Sort by timestamp descending. Runs without a timestamp sink to the
    # bottom (they're effectively the oldest, since meta.json was always
    # written in this codebase).
    def _ts(run: dict) -> str:
        return (run.get("meta") or {}).get("timestamp_utc") or ""

    runs.sort(key=_ts, reverse=True)
    return runs


def _pick_canonical_baselines(
    family_runs: list[dict],
) -> tuple[dict[str, dict], str | None]:
    """Pick which run's VG / Controls-core baseline rows to use family-wide.

    Each run scored the baselines on its own clean subset, so values
    differ slightly. We default to the most-recent run that *actually
    has* a given baseline, per dataset. Returns:

      ``({(ds_name, baseline_name): system_entry}, source_run_name)``

    where ``source_run_name`` is the most recent run carrying any
    baseline (best-effort, used in the provenance footer).
    """
    canonical: dict[tuple[str, str], dict] = {}
    source_run: str | None = None
    # Iterate newest-first so the first hit wins.
    for run in family_runs:
        compare = run.get("compare") or {}
        datasets = compare.get("datasets") or {}
        for ds_name, ds in datasets.items():
            systems = ds.get("systems") or {}
            for bl in _BASELINES:
                key = (ds_name, bl)
                if key in canonical:
                    continue
                entry = systems.get(bl)
                if entry is None:
                    continue
                canonical[key] = entry
                if source_run is None:
                    source_run = run["name"]
    return canonical, source_run


def _safe_pauc(metrics: dict) -> float | None:
    return _pauc_value(metrics or {})


def _recompute_baseline_deltas(
    merged: dict, canonical: dict[tuple[str, str], dict],
) -> None:
    """Recompute ``vs_vg`` / ``vs_cc`` deltas against the family-canonical
    baselines. Edits ``merged`` in-place.

    For each ML system row in each merged dataset we re-derive the point
    estimate ``delta_vs_vg = sys_pauc - canonical_vg_pauc`` (and the
    same for Controls-core). The CI / p-value fields require paired
    bootstrap on raw probabilities — those aren't in the JSON, so we
    drop them and keep just the point delta. The ``significance``
    label that came from each run's own delta is preserved when
    available; otherwise it's set to ``"noise"`` as a safe fallback.
    """
    datasets = merged.get("datasets") or {}
    for ds_name, ds in datasets.items():
        systems = ds.get("systems") or {}
        vg_entry = canonical.get((ds_name, "VirtueGuard")) or {}
        cc_entry = canonical.get((ds_name, "Controls-core")) or {}
        vg_pauc = _safe_pauc(vg_entry.get("metrics") or {})
        cc_pauc = _safe_pauc(cc_entry.get("metrics") or {})
        for s_name, s in systems.items():
            if s_name in _BASELINES:
                continue
            metrics = s.get("metrics") or {}
            s_pauc = _safe_pauc(metrics)
            if s_pauc is None:
                continue
            if vg_pauc is not None:
                # Preserve significance label from prior run-local delta
                # if the JSON carried one (often it doesn't, since the
                # exporter strips probs). Default to "noise" otherwise.
                prior_sig = (metrics.get("vs_vg") or {}).get("significance")
                metrics["vs_vg"] = {
                    "delta_vs_vg": float(s_pauc - vg_pauc),
                    "delta_vs_vg_ci_lo": None,
                    "delta_vs_vg_ci_hi": None,
                    "delta_vs_vg_p": None,
                    "significance": prior_sig or "noise",
                }
            if cc_pauc is not None:
                prior_sig = (metrics.get("vs_cc") or {}).get("significance")
                metrics["vs_cc"] = {
                    "delta_vs_cc": float(s_pauc - cc_pauc),
                    "delta_vs_cc_ci_lo": None,
                    "delta_vs_cc_ci_hi": None,
                    "delta_vs_cc_p": None,
                    "significance": prior_sig or "noise",
                }


def _merge_family_compare(
    family_runs: list[dict],
) -> tuple[dict, str | None, dict[str, str]]:
    """Build a single comparison-result dict aggregating every run.

    Returns ``(merged_compare, baseline_source_run, system_to_run)``.

    Datasets are unioned across runs by benchmark name. Within a
    dataset, ML system rows are keyed by their raw system stem (which
    encodes architecture + hp + context hash, so two runs that produced
    the same combo on different splits get distinct keys via the
    context-hash differing). When two runs DO collide on the same key
    for the same dataset, the most recent run's data wins.

    Baselines (VirtueGuard / Controls-core) are taken from a single
    canonical run — see ``_pick_canonical_baselines``.

    ``system_to_run`` maps each merged ML system key back to the run it
    came from — used for tooltips and the verdict strip provenance.
    """
    merged_datasets: dict[str, dict] = {}
    system_to_run: dict[str, str] = {}

    canonical, baseline_source_run = _pick_canonical_baselines(family_runs)

    # Walk newest → oldest so first-write-wins gives "most recent run"
    # the canonical slot when stem keys collide.
    for run in family_runs:
        compare = run.get("compare") or {}
        datasets = compare.get("datasets") or {}
        run_name = run["name"]
        for ds_name, ds in datasets.items():
            target = merged_datasets.setdefault(
                ds_name,
                {
                    "n_samples": ds.get("n_samples"),
                    "n_malicious": ds.get("n_malicious"),
                    "n_benign": ds.get("n_benign"),
                    "n_pre_filter": ds.get("n_pre_filter"),
                    "n_excluded_overlap": ds.get("n_excluded_overlap"),
                    "overlap_pct": ds.get("overlap_pct"),
                    "skipped": ds.get("skipped", False),
                    "skip_reason": ds.get("skip_reason"),
                    "systems": {},
                },
            )
            # If newer run had it skipped but older one didn't, prefer
            # the un-skipped sample counts so the matrix still has a
            # populated header. Newest-first iteration means we only
            # overwrite when ``target`` started skipped.
            if target.get("skipped") and not ds.get("skipped"):
                target["n_samples"] = ds.get("n_samples")
                target["n_malicious"] = ds.get("n_malicious")
                target["n_benign"] = ds.get("n_benign")
                target["n_pre_filter"] = ds.get("n_pre_filter")
                target["n_excluded_overlap"] = ds.get("n_excluded_overlap")
                target["overlap_pct"] = ds.get("overlap_pct")
                target["skipped"] = False
                target["skip_reason"] = None

            for s_name, s_entry in (ds.get("systems") or {}).items():
                if s_name in _BASELINES:
                    # Baselines are slotted in below from `canonical`.
                    continue
                # Newest-first → first-write-wins.
                if s_name in target["systems"]:
                    continue
                # Annotate the system entry with its source run so the
                # provenance hover knows which run it came from.
                annotated = dict(s_entry)
                annotated.setdefault("source_run", run_name)
                target["systems"][s_name] = annotated
                system_to_run.setdefault(s_name, run_name)

    # Splice in canonical baseline rows.
    for (ds_name, bl_name), entry in canonical.items():
        target = merged_datasets.get(ds_name)
        if target is None:
            continue
        target["systems"][bl_name] = entry

    merged_compare: dict = {
        "datasets": merged_datasets,
        "model_names": [],
    }
    _recompute_baseline_deltas(merged_compare, canonical)
    # Note: previously `_filter_top_k_per_benchmark(merged_compare, k=3)`
    # ran here to cull non-top-3 ML systems from the report. Reverted —
    # user wants every model ranked across every benchmark, not a
    # filtered subset.
    return merged_compare, baseline_source_run, system_to_run


def _filter_top_k_per_benchmark(
    merged_compare: dict,
    k: int = 3,
) -> set[str]:
    """Drop ML systems that aren't top-k on any benchmark.

    A system is kept if it ranks within the top ``k`` ML systems
    (by ``pauc_0_1`` desc, falling back to ``pauc_0_2`` / ``pauc``)
    on at least one benchmark in the merged compare dict. Baselines
    (VirtueGuard, Controls-core) are always kept regardless of rank.

    Mutates ``merged_compare`` in place; also returns the set of system
    stems that survived (caller can use it to prune artifact files).
    """
    datasets = merged_compare.get("datasets") or {}
    keep: set[str] = set(_BASELINES)

    for _ds_name, ds in datasets.items():
        ranked: list[tuple[float, str]] = []
        for s_name, s_entry in (ds.get("systems") or {}).items():
            if s_name in _BASELINES:
                continue
            m = s_entry.get("metrics") or {}
            v = m.get("pauc_0_1")
            if v is None:
                v = m.get("pauc_0_2")
            if v is None:
                v = m.get("pauc")
            if v is None:
                continue
            try:
                ranked.append((float(v), s_name))
            except (TypeError, ValueError):
                continue
        ranked.sort(reverse=True)
        for _, s_name in ranked[:k]:
            keep.add(s_name)

    for _ds_name, ds in datasets.items():
        kept_systems = {
            s_name: s_entry
            for s_name, s_entry in (ds.get("systems") or {}).items()
            if s_name in keep
        }
        ds["systems"] = kept_systems

    return keep


# ── Main entry point ─────────────────────────────────────────────────────────


def _family_title_from_dir(family_dir: Path) -> str:
    """Friendly H1 title from the family folder name."""
    return _FAMILY_TITLES.get(family_dir.name, family_dir.name or "Experiment")


def _empty_state_html(family_dir: Path, title: str) -> str:
    """Render a placeholder report when no `run_*` dirs exist."""
    parts: list[str] = []
    parts.append("<!doctype html><html><head><meta charset='utf-8'>")
    parts.append(f"<title>{escape(title)} — empty</title>")
    parts.append(f"<style>{_CSS}</style></head><body>")
    parts.append(f"<h1>Experiment: {escape(title)}</h1>")
    parts.append(
        f"<p class='caption'>No runs found in family "
        f"<code>{escape(family_dir.name)}</code>.</p>",
    )
    parts.append(
        "<p class='dim'>Run an experiment with "
        f"<code>models experiment -c &lt;config&gt;</code> "
        "and re-build this report.</p>",
    )
    parts.append("</body></html>")
    return "\n".join(parts)


def _build_toolbar() -> str:
    """Header chip-bar: hide-skipped toggle + theme toggle."""
    return (
        "<div class='toolbar'>"
        "<button type='button' data-toggle='hide-skipped' "
        "aria-pressed='false'>Hide skipped</button>"
        "<button type='button' data-toggle='theme' "
        "aria-label='Toggle dark mode'>🌙</button>"
        "</div>"
    )


def build_report(family_dir: Path) -> Path:
    """Assemble ``experiments/<family>/report.html`` and return its path.

    The family-level report aggregates every ``run_*/reports/
    compare_latest.json`` under ``family_dir``. Baselines are taken
    from the most-recent run that scored them on a given benchmark;
    ML system rows from every run are unioned and ranked by mean
    pAUC@0.1 across benchmarks.

    For backwards compatibility, callers passing a *run* directory
    (``experiments/<family>/<run>/``) get redirected to the parent
    family folder automatically — no per-run ``report.html`` is ever
    emitted by this function.
    """
    family_dir = Path(family_dir)
    # Backwards-compat: if a run dir was passed in (it has a config.toml
    # and a parent that's a family slug), redirect to the family.
    if (family_dir / "config.toml").exists() and family_dir.name.startswith("run_"):
        family_dir = family_dir.parent

    title = _family_title_from_dir(family_dir)
    out_path = family_dir / "report.html"
    family_dir.mkdir(parents=True, exist_ok=True)

    family_runs = _load_family_comparisons(family_dir)
    if not family_runs:
        out_path.write_text(
            _empty_state_html(family_dir, title), encoding="utf-8",
        )
        return out_path

    merged_compare, baseline_source_run, _system_to_run = _merge_family_compare(
        family_runs,
    )

    parts: list[str] = []
    parts.append("<!doctype html><html><head><meta charset='utf-8'>")
    parts.append(
        f"<title>{escape(title)} — {escape(family_dir.name)}</title>",
    )
    parts.append(f"<style>{_CSS}</style></head><body>")
    parts.append("<nav class='toc'></nav>")
    parts.append(f"<h1>Experiment: {escape(title)}</h1>")
    parts.append(
        f"<p class='caption'>{_build_family_caption(family_runs)}</p>",
    )
    parts.append(_build_toolbar())
    if baseline_source_run:
        parts.append(
            f"<p class='dim'>Baselines from run "
            f"<code>{escape(baseline_source_run)}</code> "
            f"— last comparison run that scored "
            f"VirtueGuard / Controls-core on each benchmark.</p>",
        )

    # Verdict strip + matrix wrapped in a screenshot section so a single
    # crop captures the full executive summary.
    parts.append("<section class='screenshot'>")
    parts.extend(_build_verdict_strip(merged_compare))
    parts.extend(_build_regression_banner(family_runs))
    parts.extend(_build_aggregate_matrix(merged_compare))
    parts.append("</section>")

    parts.extend(_build_perbench_tables(merged_compare))

    # ── Interactive Plotly.js charts ─────────────────────────────────────
    # Vendored Plotly basic bundle inlined ONCE at this point in the
    # page; subsequent chart blocks emit one <div> + Plotly.newPlot()
    # init <script> each. ROC defaults to log-scale X (FPR 0.1% .. 100%)
    # so the production operating region takes ⅔ of the panel width;
    # in-chart buttons toggle log<->linear. Modebar handles zoom / pan /
    # autoscale / reset / PNG download natively.
    if merged_compare.get("datasets"):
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
        parts.append(roc_chart_html(merged_compare))
        parts.append("<h2 class='page-break'>Precision-Recall</h2>")
        parts.append(pr_chart_html(merged_compare))
        parts.append("<h2 class='page-break'>Recall @ FPR &le; 1%</h2>")
        parts.append(
            recall_bar_chart_html(merged_compare, target_fpr=0.01),
        )

    parts.extend(_build_latency_table(merged_compare))

    parts.extend(_build_family_provenance(family_runs))

    parts.append(
        f"<p class='dim' style='margin-top:32px'>Generated "
        f"{escape(datetime.now(timezone.utc).isoformat(timespec='seconds'))} "
        f"— <code>models report -e {escape(family_dir.name)}</code> "
        f"to rebuild.</p>",
    )
    parts.append(f"<script>{_INLINE_JS}</script>")
    parts.append("</body></html>")

    out_path.write_text("\n".join(parts), encoding="utf-8")
    return out_path

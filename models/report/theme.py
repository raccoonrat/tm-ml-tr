"""theme.py — Color, font, and CSS constants for the HTML report.

Owns the design tokens that `_CSS` substitutes into the inline
stylesheet shipped with every report. Carved out of
``models/report/builder.py`` to keep the orchestrator focused on
HTML assembly rather than visual design.
"""

from __future__ import annotations


_FG = "#1f2328"
_DIM = "#656d76"
_ACCENT = "#0969da"
_WIN = "#1a7f37"
_LOSS = "#d1242f"
_TIE = "#9a6700"
_BORDER = "#d0d7de"
_RULE = "#656d76"

# Continuous-tint cap — strongest cell stops well short of full saturation
# so values stay readable and prints to grayscale cleanly.
_TINT_T_MAX = 0.45

_BASELINES = ("VirtueGuard", "Controls-core", "DTLGuard")

_SANS = ('ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", '
         "system-ui, sans-serif")
_MONO = 'ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, monospace'
_NUM = "text-align:right; font-variant-numeric:tabular-nums slashed-zero;"


_CSS = f"""
:root {{ --fg:{_FG}; --dim:{_DIM}; --accent:{_ACCENT}; --win:{_WIN};
         --loss:{_LOSS}; --tie:{_TIE}; --border:{_BORDER}; --rule:{_RULE}; }}
* {{ box-sizing: border-box; }}
body {{ font-family: {_SANS}; font-size: 15px; line-height: 1.5;
        color: var(--fg); max-width: 1100px; margin: 1em auto; padding: 0 16px; }}
h1 {{ font-size: 22px; font-weight: 600; margin: 0 0 4px 0; }}
h2 {{ font-size: 18px; font-weight: 600; margin: 32px 0 12px 0;
      border-bottom: 1px solid var(--border); padding-bottom: 4px; }}
h3 {{ font-size: 15px; font-weight: 600; margin: 24px 0 8px 0; }}
h4 {{ font-size: 13px; font-weight: 600; margin: 16px 0 8px 0; color: var(--dim); }}
p {{ margin: 8px 0; }}
.dim {{ color: var(--dim); font-size: 13px; }}
.caption {{ color: var(--dim); font-size: 13px; margin: 0 0 24px 0; font-family: {_MONO}; }}
code {{ font-family: {_MONO}; font-size: 0.92em;
        background: #f6f8fa; padding: 0.05em 0.3em; border-radius: 3px; }}
table {{ border-collapse: collapse; width: 100%; margin: 8px 0 16px 0; font-size: 14px; }}
th, td {{ padding: 6px 10px; text-align: left;
          border-bottom: 1px solid var(--border); vertical-align: top; }}
th {{ font-weight: 600; background: #f6f8fa; border-bottom: 1px solid var(--rule); }}
th.bench-group {{ text-align: center; border-left: 1px solid var(--border);
                  border-right: 1px solid var(--border); }}
th.sub {{ font-weight: 500; font-size: 12px; color: var(--dim);
          background: #fafbfc; }}
td.num, th.num {{ {_NUM} font-family: {_MONO}; }}
tr.baseline-sep td {{ border-top: 2px double var(--rule); }}
td.col-winner {{ font-weight: 600; }}
/* Aggregate matrix: horizontal scroll on the matrix only (not the page),
   plus sticky System column so the row name stays visible while scanning
   the right-hand benchmarks. */
.matrix-wrap {{ overflow-x: auto; margin: 8px 0 16px 0;
                border: 1px solid var(--border); border-radius: 6px; }}
.matrix-wrap table.matrix {{ margin: 0; border: 0; }}
table.matrix th:first-child,
table.matrix td:first-child {{
  position: sticky; left: 0; z-index: 5;
  background: #fff;
  box-shadow: 1px 0 0 var(--border);
}}
table.matrix thead th:first-child {{ background: #f6f8fa; z-index: 6; }}
table.matrix tr.baseline-sep td:first-child {{
  /* Keep the double-border separator visible above the sticky shadow. */
  box-shadow: 1px 0 0 var(--border), inset 0 2px 0 var(--rule);
}}
/* Table of contents — fixed left sidebar that auto-builds at page load
   from h2/h3 headings. Hidden on narrow viewports where it would overlap
   the body. */
nav.toc {{
  position: fixed; left: 16px; top: 80px;
  width: 220px; max-height: calc(100vh - 120px);
  overflow-y: auto; padding: 8px 12px;
  font-size: 12px; line-height: 1.5;
  background: #fff; border: 1px solid var(--border);
  border-radius: 6px; box-shadow: 0 1px 3px rgba(0,0,0,0.04);
  z-index: 20;
}}
nav.toc::before {{
  content: 'On this page'; display: block; font-size: 11px;
  font-weight: 600; color: var(--dim); text-transform: uppercase;
  letter-spacing: 0.04em; margin-bottom: 6px;
}}
nav.toc ul {{ list-style: none; padding: 0; margin: 0; }}
nav.toc li.toc-h2 {{ margin: 4px 0; }}
nav.toc li.toc-h3 {{ margin: 2px 0 2px 12px; font-size: 11px; }}
nav.toc a {{
  color: var(--fg); text-decoration: none; display: block;
  padding: 1px 4px; border-radius: 3px;
  border-left: 2px solid transparent;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}}
nav.toc a:hover {{ background: #f6f8fa; color: var(--accent); }}
nav.toc a.active {{
  border-left-color: var(--accent);
  color: var(--accent); font-weight: 600;
  background: #f6f8fa;
}}
@media (max-width: 1400px) {{ nav.toc {{ display: none; }} }}
@media print {{ nav.toc {{ display: none; }} }}
/* Hide-skipped toggle: when body.hide-skipped is set, every element
   marked .skipped-col (matrix th/td) and .svg-panel.skipped (chart
   panels) collapses out. The toolbar button toggles the body class. */
body.hide-skipped table.matrix .skipped-col,
body.hide-skipped .svg-panel.skipped,
body.hide-skipped section.perbench.skipped {{ display: none; }}
/* Toolbar — small chip-row at the top of the report. Holds the
   hide-skipped toggle (more chips can be added without touching
   layout). */
.toolbar {{
  display: flex; gap: 8px; flex-wrap: wrap; align-items: center;
  margin: 0 0 16px 0;
}}
.toolbar button {{
  font: inherit; font-size: 12px;
  padding: 4px 10px; border-radius: 999px;
  border: 1px solid var(--border); background: #fff;
  color: var(--fg); cursor: pointer;
}}
.toolbar button:hover {{ background: #f6f8fa; }}
.toolbar button[aria-pressed='true'] {{
  background: var(--accent); color: #fff; border-color: var(--accent);
}}
/* Sortable column headers — click to sort the matrix by that column. */
table.matrix th.sortable {{ cursor: pointer; user-select: none; }}
table.matrix th.sortable:hover {{ color: var(--accent); }}
table.matrix th.sortable::after {{
  content: '↕'; opacity: 0.25; margin-left: 4px;
  font-size: 0.85em; vertical-align: middle;
}}
table.matrix th.sortable[data-sort-active='asc']::after {{
  content: '▲'; opacity: 1; color: var(--accent);
}}
table.matrix th.sortable[data-sort-active='desc']::after {{
  content: '▼'; opacity: 1; color: var(--accent);
}}
td.cell-tip {{ position: relative; cursor: help; }}
td.cell-tip:hover::after {{
  content: attr(data-tip); position: absolute; bottom: calc(100% + 4px);
  left: 50%; transform: translateX(-50%); background: #1f2328; color: #fff;
  padding: 6px 10px; border-radius: 4px; font-size: 12px; line-height: 1.4;
  white-space: pre-line; z-index: 10; pointer-events: none;
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.18); min-width: 180px;
  text-align: left; font-family: {_SANS}; font-weight: 400;
}}
.pos {{ color: var(--win); }}
.neg {{ color: var(--loss); }}
.neu {{ color: var(--tie); }}
.muted {{ color: var(--dim); }}
.verdict {{ margin: 8px 0 24px 0; padding: 12px 16px; border: 1px solid var(--border);
            border-radius: 6px; background: #f6f8fa; }}
.verdict h2 {{ border: none; padding: 0; margin: 0 0 8px 0; }}
.verdict-line {{ font-size: 14px; margin: 4px 0; }}
.pills {{ margin-top: 4px; display: flex; flex-wrap: wrap; gap: 6px; }}
.pills-caption, .verdict-explainer {{ font-size: 12px; margin: 6px 0 4px 0; }}
.pill {{ display: inline-flex; align-items: center; gap: 6px;
         padding: 3px 10px;
         border-radius: 999px; border: 1px solid var(--border); background: #fff;
         font-size: 12px; white-space: nowrap; {_NUM} }}
/* ── Verdict redesign: headline + per-benchmark Δ bar chart ────────── */
.verdict-headline {{
  display: flex; flex-wrap: wrap; align-items: baseline;
  gap: 6px 16px; font-size: 18px; line-height: 1.4;
  margin: 0 0 4px 0; padding: 0; border: 0;
}}
.verdict-headline .vh-name {{
  font-family: {_MONO}; font-size: 17px; font-weight: 600;
}}
.verdict-headline .vh-clause {{ font-size: 16px; font-weight: 400; }}
.verdict-headline .vh-baseline {{ font-weight: 600; }}
.verdict-headline .vh-tally {{
  color: var(--dim); font-size: 13px; {_NUM}
  margin-left: 2px;
}}
.verdict-tag {{ font-size: 12px; margin: 2px 0 12px 0; }}
.verdict-tag .vh-info {{
  display: inline-block; cursor: help; opacity: 0.7;
  font-style: italic; margin-left: 2px;
}}
.verdict-tag .vh-info:hover, .verdict-tag .vh-info:focus {{
  opacity: 1; outline: none;
}}
.verdict-tag .vh-info[data-tip]:hover::after,
.verdict-tag .vh-info[data-tip]:focus::after {{
  content: attr(data-tip); position: absolute;
  background: #1f2328; color: #fff; padding: 8px 12px;
  border-radius: 4px; font-size: 12px; line-height: 1.4;
  white-space: pre-line; z-index: 50; pointer-events: none;
  margin: 22px 0 0 -100px; max-width: 360px;
  font-family: {_SANS}; font-style: normal; font-weight: 400;
}}
.delta-bars {{ margin: 10px 0 0 0; }}
.delta-bars-title {{
  font-size: 13px; font-weight: 600; color: var(--dim);
  margin: 0 0 6px 0; border: 0; padding: 0;
  text-transform: uppercase; letter-spacing: 0.04em;
}}
.delta-row {{
  display: grid;
  grid-template-columns: minmax(140px, 220px) 1fr 64px 18px;
  gap: 10px; align-items: center;
  padding: 2px 0; font-size: 13px;
}}
.delta-row.top-loss .delta-label {{ font-weight: 600; }}
.delta-label {{
  color: var(--fg); white-space: nowrap;
  overflow: hidden; text-overflow: ellipsis;
}}
.delta-bar-track {{
  position: relative; height: 14px;
  /* 1px centerline marking the zero reference. */
  background:
    linear-gradient(to right,
      transparent calc(50% - 0.5px),
      var(--rule) calc(50% - 0.5px),
      var(--rule) calc(50% + 0.5px),
      transparent calc(50% + 0.5px));
}}
.delta-bar {{
  position: absolute; top: 1px; bottom: 1px;
  background: var(--win); border-radius: 2px;
}}
.delta-bar.neg {{ background: var(--loss); }}
.delta-bar.neu {{ background: var(--tie); }}
.delta-value {{
  text-align: right; {_NUM} font-family: {_MONO}; font-size: 12px;
}}
.delta-icon {{ text-align: center; font-weight: 600; }}
/* Chart.js panels — one canvas per benchmark, full width with a fixed
   render height so Chart.js's responsive layout has a real box to fill. */
.js-charts {{ display: block; margin: 8px 0 24px 0; }}
.chart-panel {{
  border: 1px solid var(--border); border-radius: 6px;
  padding: 8px 10px 12px 10px; margin: 12px 0;
  background: #ffffff;
}}
body.theme-dark .chart-panel {{ background: #ffffff; }}
.chart-canvas-wrap {{ position: relative; height: 360px; }}
.chart-presets {{
  display: flex; gap: 6px; margin: 0 0 8px 0;
}}
.chart-presets button {{
  font: inherit; font-size: 12px;
  padding: 2px 10px; border-radius: 999px;
  border: 1px solid var(--border); background: #fff;
  color: var(--fg); cursor: pointer;
}}
.chart-presets button:hover {{ background: #f6f8fa; }}
.roc-axis-toggle {{
  display: flex; gap: 4px; margin: 0 0 6px 0;
}}
.roc-axis-toggle button {{
  font: inherit; font-size: 12px;
  padding: 3px 12px; border-radius: 999px;
  border: 1px solid var(--border); background: #fff;
  color: var(--fg); cursor: pointer;
}}
.roc-axis-toggle button:hover {{ background: #f6f8fa; }}
.roc-axis-toggle button[aria-pressed='true'] {{
  background: var(--accent); color: #fff; border-color: var(--accent);
}}
body.theme-dark .roc-axis-toggle button {{
  background: #161b22; color: var(--fg);
}}
body.theme-dark .roc-axis-toggle button:hover {{ background: #21262d; }}
body.theme-dark .roc-axis-toggle button[aria-pressed='true'] {{
  background: var(--accent); color: #0d1117; border-color: var(--accent);
}}
@media print {{ .roc-axis-toggle {{ display: none; }} }}
.chart-panel.skipped {{
  background: #f6f8fa; color: var(--dim); padding: 16px;
}}
.chart-panel-title {{
  margin: 0 0 4px 0; font-size: 14px; font-weight: 600;
}}
.chart-panel-reason {{ margin: 0; font-size: 12px; color: var(--dim); }}
@media print {{
  .chart-presets {{ display: none; }}
}}
.lat-table {{ margin: 12px 0 16px 0; }}
.lat-table tr.lat-violation td {{ background: #fff2f0; }}
.lat-table tr.lat-violation td.num {{ color: #b1361e; font-weight: 600; }}
.lat-table tr.lat-synth td:first-child {{ font-style: italic; }}
body.theme-dark .lat-table tr.lat-violation td {{ background: #ffe8e3 !important; }}
.verdict-metric-row {{
  display: flex; align-items: center; gap: 8px;
  margin: 10px 0 8px 0; font-size: 13px;
}}
.verdict-metric-row label {{ color: var(--dim); font-weight: 600; }}
.verdict-metric-row select {{
  font: inherit; padding: 3px 8px; border-radius: 4px;
  border: 1px solid var(--border); background: #fff; color: var(--fg);
}}
.delta-bars-block {{ margin: 8px 0 0 0; }}
.delta-bars-block .vh-tally {{
  font-size: 14px; margin: 0 0 6px 0; color: var(--fg);
}}
.delta-bars-block .vh-tally .vh-baseline {{ font-weight: 600; }}
.delta-bars-block .vh-tally strong {{ {_NUM} }}
.verdict-controls {{
  display: flex; flex-direction: column; gap: 8px;
  padding: 10px 0; border-top: 1px solid var(--border);
  border-bottom: 1px solid var(--border); margin: 8px 0 12px 0;
}}
.verdict-compare-row {{
  display: flex; flex-wrap: wrap; align-items: center; gap: 16px;
  font-size: 13px;
}}
.verdict-compare-slot {{
  display: inline-flex; align-items: center; gap: 6px;
  color: var(--dim); font-weight: 600;
}}
.verdict-compare-slot select {{
  font: inherit; padding: 3px 8px; border-radius: 4px;
  border: 1px solid var(--border); background: #fff; color: var(--fg);
  font-weight: 400; max-width: 320px;
}}
.verdict-vs {{
  font-size: 13px; color: var(--dim); font-weight: 400;
  align-self: center;
}}
.verdict-vs strong {{ color: var(--fg); font-weight: 600; }}
body.theme-dark .verdict-compare-slot select {{
  background: #161b22; color: var(--fg); border-color: #30363d;
}}
.combo-best-badge {{
  display: inline-block; margin-left: 6px;
  padding: 1px 6px; border-radius: 3px;
  font-size: 11px; font-weight: 700; letter-spacing: 0.04em;
  background: var(--win); color: #fff;
}}
/* Picker builder: LEFT 4 controls (CC + DTL toggles + PI + HC dropdowns)
   and RIGHT single dropdown. 2-column grid with an explicit divider.
   Toggles + dropdowns stack vertically inside LEFT. */
.picker-builder {{
  display: grid;
  grid-template-columns: minmax(0, 2fr) 1px minmax(0, 1fr);
  gap: 0;
  padding: 12px 16px;
  border: 1px solid var(--border); border-radius: 6px;
  background: rgba(127,127,127,0.04);
}}
.picker-builder > .pb-divider {{
  background: var(--border); margin: 0 16px;
}}
.pb-side {{
  display: flex; flex-direction: column; gap: 10px;
  min-width: 0;
}}
.pb-side-title {{
  font-size: 11px; font-weight: 700; color: var(--dim);
  letter-spacing: 0.08em; text-transform: uppercase;
  margin: 0;
}}
.pb-toggles {{
  display: flex; flex-wrap: wrap; gap: 14px; font-size: 13px;
}}
.pb-toggle {{
  display: inline-flex; align-items: center; gap: 5px;
  cursor: pointer; font-weight: 500;
}}
.pb-models {{
  display: flex; flex-direction: column; gap: 6px; font-size: 13px;
}}
.pb-model-pick {{
  display: flex; align-items: center; gap: 8px;
}}
.pb-model-pick > span {{
  color: var(--dim); min-width: 170px;
}}
.pb-model-pick select {{
  flex: 1; font: inherit; padding: 3px 8px; border-radius: 4px;
  border: 1px solid var(--border); background: #fff; color: var(--fg);
  max-width: 360px;
}}
.pb-right-select {{
  font: inherit; padding: 3px 8px; border-radius: 4px;
  border: 1px solid var(--border); background: #fff; color: var(--fg);
  max-width: 360px;
}}
body.theme-dark .pb-model-pick select,
body.theme-dark .pb-right-select {{
  background: #161b22; color: var(--fg); border-color: #30363d;
}}
body.theme-dark .picker-builder {{ background: rgba(255,255,255,0.02); }}
@media print {{ .picker-builder {{ display: none; }} }}
.combo-block {{
  margin: 18px 0 8px 0; padding: 12px 0 4px 0;
  border-top: 1px dashed var(--border);
}}
.combo-block:first-of-type {{ border-top: none; padding-top: 4px; }}
.combo-header {{
  border: none; padding: 0; margin: 0 0 4px 0;
  font-size: 16px; font-weight: 600;
}}
.combo-header .combo-name {{ color: var(--accent); }}
.combo-latency-callout {{
  font-size: 13px; margin: 0 0 8px 0; color: var(--dim);
}}
.combo-latency-callout strong {{ {_NUM} color: var(--fg); }}
@media print {{
  .verdict-metric-row, .verdict-compare-row {{ display: none; }}
  .combo-block {{ display: block !important; }}
}}
.delta-toggle {{
  display: flex; gap: 6px; margin: 12px 0 0 0;
  border-top: 1px solid var(--border); padding-top: 10px;
}}
.delta-toggle button {{
  font: inherit; font-size: 12px;
  padding: 4px 12px; border-radius: 999px;
  border: 1px solid var(--border); background: #fff;
  color: var(--fg); cursor: pointer;
}}
.delta-toggle button:hover {{ background: #f6f8fa; }}
.delta-toggle button[aria-pressed='true'] {{
  background: var(--accent); color: #fff; border-color: var(--accent);
}}
@media print {{ .delta-toggle {{ display: none; }} }}
img.plot {{ max-width: 100%; height: auto; border: 1px solid var(--border);
            border-radius: 4px; margin: 8px 0; }}
details {{ margin: 16px 0; }}
details summary {{ cursor: pointer; font-weight: 600; padding: 4px 0; }}

/* ── Inline SVG chart styles ───────────────────────────────────────── */
.svg-charts {{ display: block; margin: 8px 0 24px 0; }}
.svg-panel {{ display: flex; gap: 16px; align-items: flex-start;
              flex-wrap: wrap; margin: 12px 0 24px 0;
              border: 1px solid var(--border); border-radius: 6px;
              padding: 12px; background: #fff; }}
.svg-panel.skipped {{ display: block; }}
.svg-panel .chart {{ flex: 1 1 720px; min-width: 480px;
                     max-width: 100%; height: auto; }}
/* ``.chart-wrap`` is the positioning context for the zoom badge;
   without ``position: relative`` the absolutely-positioned badge
   would land relative to the page. */
.chart-wrap {{ position: relative; flex: 1 1 720px;
               min-width: 480px; max-width: 100%; }}
.chart-wrap .chart {{ flex: initial; width: 100%; min-width: 0;
                      display: block; }}
.svg-charts .chart.zoomable {{ touch-action: none; }}
.svg-charts .chart.zoomable[data-zoomed='true'] {{ cursor: grab; }}
.svg-charts .chart.zoomable[data-panning='true'] {{ cursor: grabbing; }}
/* User-select off while panning so drag doesn't smear text. */
.svg-charts .chart.zoomable[data-panning='true'] {{ user-select: none; }}
/* ROC zoom preset toolbar. Sits above each chart-wrap; one row of
   pill buttons. Hidden when printing. */
.roc-presets {{
  display: flex; gap: 6px; flex-wrap: wrap;
  margin: 0 0 6px 0; font-size: 11px;
}}
.roc-presets button {{
  font: inherit; font-size: 11px;
  padding: 2px 8px; border-radius: 999px;
  border: 1px solid var(--border); background: #fff;
  color: var(--fg); cursor: pointer;
}}
.roc-presets button:hover {{ background: #f6f8fa; }}
.roc-presets button[aria-pressed='true'] {{
  background: var(--accent); color: #fff; border-color: var(--accent);
}}
@media print {{ .roc-presets {{ display: none; }} }}
.zoom-badge {{ position: absolute; top: 6px; right: 6px;
               background: rgba(31, 35, 40, 0.78); color: #fff;
               font-size: 11px; padding: 2px 8px; border-radius: 999px;
               pointer-events: none; opacity: 0; transition: opacity 0.12s;
               font-variant-numeric: tabular-nums;
               font-family: {_SANS}; }}
.zoom-badge.visible {{ opacity: 1; }}
.zoom-badge .zoom-hint {{ opacity: 0.65; margin-left: 4px;
                          font-size: 10px; }}
.svg-panel-title {{ font-size: 14px; font-weight: 600;
                    margin: 0 0 4px 0; }}
.svg-panel-reason {{ color: var(--dim); font-size: 13px; margin: 0; }}
.svg-legend {{ flex: 0 0 240px; min-width: 200px;
               display: flex; flex-direction: column; gap: 4px;
               font-size: 12px; }}
.svg-legend-note {{ color: var(--dim); font-size: 11px;
                    margin-top: 6px; padding-top: 4px;
                    border-top: 1px dashed var(--border); }}
.legend-item {{ display: flex; gap: 6px; align-items: center;
                background: none; border: 0; padding: 2px 4px;
                text-align: left; font: inherit; cursor: pointer;
                border-radius: 3px; color: var(--fg); }}
.legend-item:hover {{ background: #f6f8fa; }}
.legend-item[aria-pressed='false'] {{ opacity: 0.4; }}
.legend-swatch {{ display: inline-block; width: 12px; height: 12px;
                  border-radius: 2px; flex-shrink: 0; }}
.legend-label {{ flex: 1; overflow: hidden;
                 text-overflow: ellipsis; white-space: nowrap; }}
.legend-metric {{ color: var(--dim);
                  font-variant-numeric: tabular-nums; margin-left: 6px; }}
/* Curve highlighting on hover. ``.dimmed`` is added by the inline JS
   to every curve EXCEPT the one currently hovered. ``.hidden`` is
   added when the user toggles the legend item off. */
.svg-charts .curve.hidden {{ display: none; }}
.svg-charts .curve.dimmed .curve-line,
.svg-charts .curve.dimmed .bar {{ stroke-opacity: 0.25;
                                  fill-opacity: 0.25; }}
.svg-charts .curve.highlight .curve-line {{ stroke-width: 4; }}
.svg-charts .curve.highlight .bar {{ fill-opacity: 1; }}
/* Constant-pixel strokes under zoom — without this, viewBox zoom scales
   curve / gridline / frame strokes proportionally and a 20× zoom turns a
   2px ROC line into a 40px slab. ``non-scaling-stroke`` is universally
   supported in modern SVG renderers (Chromium, Firefox, Safari, Edge). */
.svg-charts svg [stroke] {{ vector-effect: non-scaling-stroke; }}
/* Tooltip — single floating div managed by JS, positioned absolutely. */
.svg-tooltip {{ position: fixed; pointer-events: none; z-index: 1000;
                background: #1f2328; color: #fff; padding: 6px 10px;
                border-radius: 4px; font-size: 12px; line-height: 1.4;
                white-space: pre-line; box-shadow: 0 2px 8px rgba(0,0,0,0.18);
                font-family: {_SANS}; opacity: 0; transition: opacity 0.1s;
                max-width: 320px; }}
.svg-tooltip.visible {{ opacity: 1; }}
.filter-note {{ color: var(--dim); font-size: 12px; font-style: italic;
                margin: 0 0 8px 0; }}

/* Dark mode — opt-in via ``body.theme-dark`` (set by the toolbar
   toggle, defaults to system ``prefers-color-scheme``, persisted in
   localStorage). Flips body chrome but keeps SVG chart panels on a
   near-white surface (chart text/grid colors are baked into the SVG
   and would be unreadable on dark). The matrix cell tints
   (Python-computed inline backgrounds: white → green) are kept as-is;
   we force a dark text color ONLY on cells that actually have an
   inline tint, so untinted "—" cells inherit the light body color. */
body.theme-dark {{
  --fg: #e6edf3; --dim: #8b949e;
  --border: #30363d; --rule: #6e7681;
  --accent: #58a6ff; --win: #56d364;
  --loss: #ff7b72; --tie: #d29922;
  background: #0d1117;
}}
body.theme-dark th {{ background: #161b22; }}
body.theme-dark th.sub {{ background: #131820; }}
body.theme-dark table.matrix th:first-child {{ background: #161b22; }}
body.theme-dark table.matrix td:first-child {{ background: #0d1117; }}
body.theme-dark code {{ background: #161b22; color: var(--fg); }}
body.theme-dark .verdict {{ background: #161b22; }}
body.theme-dark .pill {{ background: #161b22; color: var(--fg); }}
body.theme-dark .toolbar button {{
  background: #161b22; color: var(--fg);
}}
body.theme-dark .toolbar button:hover {{ background: #21262d; }}
body.theme-dark .toolbar button[aria-pressed='true'] {{
  background: var(--accent); color: #0d1117; border-color: var(--accent);
}}
body.theme-dark .roc-presets button {{
  background: #161b22; color: var(--fg);
}}
body.theme-dark .roc-presets button:hover {{ background: #21262d; }}
body.theme-dark .roc-presets button[aria-pressed='true'] {{
  background: var(--accent); color: #0d1117; border-color: var(--accent);
}}
body.theme-dark nav.toc {{ background: #161b22; }}
body.theme-dark nav.toc a:hover {{ background: #21262d; }}
body.theme-dark nav.toc a.active {{ background: #21262d; }}
body.theme-dark .matrix-wrap {{ background: #0d1117; }}
/* Metric cells (.num) keep a *light* visual scale even in dark mode —
   the data plane should read like the printed/light page, while only
   chrome (headers, page bg, navigation) flips dark. Without this rule,
   low-value cells inherit the dark body bg and the dim text becomes
   illegible (the bug the user hit). Tinted cells carry their colour via
   an inline ``style="background:..."`` which has higher cascade priority
   than this class rule, so they keep their green/red wash on top of the
   white default. */
body.theme-dark td.num {{
  background: #ffffff;
  color: #0d1117;
}}
body.theme-dark td.num .muted,
body.theme-dark td.num.muted {{ color: #6e7781; }}
/* Belt-and-suspenders: any tinted cell (matrix, vs-VG, per-bench) keeps
   dark text. Comes after the .num rule so for tinted cells the inline
   bg still wins (background) while colour stays dark. */
body.theme-dark td[style*='background:'] {{ color: #0d1117; }}
/* The per-bench detail tables nest a ``.dim`` AUROC/ECE summary inside
   the System cell — that span has its own color override that we need
   to relax so it stays readable on the dark body. */
body.theme-dark td .dim {{ color: var(--dim); }}
body.theme-dark .svg-panel {{
  background: #f0f3f7; border-color: #30363d;
}}
body.theme-dark .legend-item {{ color: #1f2328; }}
body.theme-dark .legend-item:hover {{ background: #e2e8ef; }}
body.theme-dark .delta-toggle button {{
  background: #161b22; color: var(--fg);
}}
body.theme-dark .delta-toggle button:hover {{ background: #21262d; }}
body.theme-dark .delta-toggle button[aria-pressed='true'] {{
  background: var(--accent); color: #0d1117; border-color: var(--accent);
}}
body.theme-dark .verdict-metric-row select {{
  background: #161b22; color: var(--fg); border-color: #30363d;
}}

@media print {{
  body {{ max-width: none; margin: 0.5em 1em; padding: 0; }}
  section.page-break, h2.page-break {{ page-break-before: always; }}
  details, table {{ page-break-inside: avoid; }}
  td.cell-tip:hover::after {{ display: none; }}
  /* Print: don't apply hover dimming so all curves stay visible on
     paper. Hide the JS-injected tooltip. Disable :hover-driven
     highlight in print so all curves render at uniform stroke. */
  .svg-charts .curve.dimmed .curve-line,
  .svg-charts .curve.dimmed .bar {{ stroke-opacity: 1; fill-opacity: 0.9; }}
  .svg-charts .curve.highlight .curve-line {{ stroke-width: 2; }}
  .svg-tooltip {{ display: none !important; }}
  .legend-item {{ cursor: default; }}
  /* Hide the zoom indicator on print. We don't reset the SVG viewBox
     for printing — viewBox isn't a CSS property — but the user's last
     pan/zoom state is rarely what they want on paper, so this is
     primarily a visual cleanup. */
  .zoom-badge {{ display: none !important; }}
  .svg-charts .chart.zoomable {{ cursor: default !important; }}
}}
"""

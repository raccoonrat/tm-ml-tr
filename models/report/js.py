"""js.py — Inline JavaScript shipped with every HTML report.

Pure vanilla JS, no external loads. Carved out of
``models/report/builder.py`` so the static asset is editable
without scrolling past 600 LOC of CSS.
"""

from __future__ import annotations

# Inline JS for chart interactivity. Vanilla JS, no dependencies, no
# external loads. Wrapped as an IIFE so the helpers don't leak onto
# `window`. Three behaviors:
#
#   1. Hover-highlight: hovering any ``.curve`` (or its child markers)
#      adds ``.highlight`` to that curve and ``.dimmed`` to every other
#      curve in the same chart panel. Mouseleave restores.
#   2. Tooltip on data points: hovering a ``.curve-pt`` (or ``.bar``)
#      shows a ``<div class='svg-tooltip'>`` near the cursor with
#      ``<system>: <X-LABEL>=v, <Y-LABEL>=v`` (plus benchmark for bars).
#      Auto-flips horizontally to stay on screen.
#   3. Legend toggles: clicking a ``.legend-item`` toggles
#      ``aria-pressed`` plus ``.hidden`` on every ``.curve`` with the
#      matching ``data-system`` in the SAME panel. Hidden curves drop
#      out of the highlight rotation as well.
_INLINE_JS = """
(function() {
  // One shared tooltip element per page — cheap to position, cheap to
  // hide. Created lazily on first chart hover so the DOM stays minimal
  // for users who never interact.
  var tip = null;
  function getTip() {
    if (tip) return tip;
    tip = document.createElement('div');
    tip.className = 'svg-tooltip';
    document.body.appendChild(tip);
    return tip;
  }
  function showTip(text, evt) {
    var t = getTip();
    t.textContent = text;
    t.classList.add('visible');
    // Position next to cursor; flip if we'd clip the right edge.
    var pad = 14;
    var x = evt.clientX + pad;
    var y = evt.clientY + pad;
    var rect = t.getBoundingClientRect();
    if (x + rect.width > window.innerWidth - 8) {
      x = evt.clientX - rect.width - pad;
    }
    if (y + rect.height > window.innerHeight - 8) {
      y = evt.clientY - rect.height - pad;
    }
    t.style.left = Math.max(4, x) + 'px';
    t.style.top = Math.max(4, y) + 'px';
  }
  function hideTip() {
    if (tip) tip.classList.remove('visible');
  }

  // Resolve the panel (``.svg-panel``) that owns a curve so legend
  // toggles + dim/highlight only affect siblings in the same chart,
  // never every chart on the page.
  function panelOf(el) {
    while (el && el !== document.body) {
      if (el.classList && el.classList.contains('svg-panel')) return el;
      el = el.parentNode;
    }
    return null;
  }

  // Highlight one curve, dim every other ``.curve`` in the same panel.
  // Hidden curves (toggled off via legend) keep their ``.hidden``
  // class and aren't touched.
  function highlight(curve) {
    var panel = panelOf(curve);
    if (!panel) return;
    var siblings = panel.querySelectorAll('.curve');
    for (var i = 0; i < siblings.length; i++) {
      var c = siblings[i];
      if (c === curve) {
        c.classList.add('highlight');
        c.classList.remove('dimmed');
      } else if (!c.classList.contains('hidden')) {
        c.classList.add('dimmed');
        c.classList.remove('highlight');
      }
    }
  }
  function clearHighlight(panel) {
    if (!panel) return;
    var siblings = panel.querySelectorAll('.curve');
    for (var i = 0; i < siblings.length; i++) {
      siblings[i].classList.remove('highlight');
      siblings[i].classList.remove('dimmed');
    }
  }

  // Walk up from any DOM target to its enclosing ``.curve`` group.
  function curveOf(el) {
    while (el && el !== document.body) {
      if (el.classList && el.classList.contains('curve')) return el;
      el = el.parentNode;
    }
    return null;
  }

  // Build the tooltip text from a marker's data-* attributes.
  function tipText(el) {
    var disp = el.getAttribute('data-display') ||
               el.getAttribute('data-system') || '';
    var xl = el.getAttribute('data-x-label') || 'x';
    var yl = el.getAttribute('data-y-label') || 'y';
    var x = el.getAttribute('data-x');
    var y = el.getAttribute('data-y');
    var bench = el.getAttribute('data-bench');
    var lines = [disp];
    if (bench) lines.push('benchmark: ' + bench);
    if (x !== null) lines.push(xl + ' = ' + parseFloat(x).toFixed(3));
    if (y !== null && yl !== xl) {
      lines.push(yl + ' = ' + parseFloat(y).toFixed(3));
    }
    return lines.join('\\n');
  }

  // Event delegation off ``.svg-charts`` keeps the listener count to
  // O(1) regardless of how many curves / markers we draw.
  document.addEventListener('mouseover', function(evt) {
    var pt = evt.target.closest && evt.target.closest('.curve-pt, .bar');
    var curve = curveOf(evt.target);
    if (curve) highlight(curve);
    if (pt) showTip(tipText(pt), evt);
  });
  document.addEventListener('mousemove', function(evt) {
    if (tip && tip.classList.contains('visible')) {
      var pad = 14;
      var x = evt.clientX + pad;
      var y = evt.clientY + pad;
      var r = tip.getBoundingClientRect();
      if (x + r.width > window.innerWidth - 8) x = evt.clientX - r.width - pad;
      if (y + r.height > window.innerHeight - 8) y = evt.clientY - r.height - pad;
      tip.style.left = Math.max(4, x) + 'px';
      tip.style.top = Math.max(4, y) + 'px';
    }
  });
  document.addEventListener('mouseout', function(evt) {
    var curve = curveOf(evt.target);
    var related = evt.relatedTarget;
    // Only clear when the pointer truly leaves the curve group — moving
    // between markers inside the same group is fine.
    if (curve && curveOf(related) !== curve) {
      clearHighlight(panelOf(curve));
    }
    if (evt.target.classList && (
        evt.target.classList.contains('curve-pt') ||
        evt.target.classList.contains('bar')
    )) {
      hideTip();
    }
  });

  // Legend toggle: click a legend-item, flip aria-pressed, and toggle
  // ``.hidden`` on every curve in the same panel with the matching
  // data-system attribute.
  document.addEventListener('click', function(evt) {
    var btn = evt.target.closest && evt.target.closest('.legend-item');
    if (!btn) return;
    evt.preventDefault();
    var sys = btn.getAttribute('data-system');
    var panel = panelOf(btn);
    if (!panel || !sys) return;
    var pressed = btn.getAttribute('aria-pressed') !== 'false';
    var newPressed = !pressed;
    btn.setAttribute('aria-pressed', String(newPressed));
    var curves = panel.querySelectorAll(
        '.curve[data-system="' + sys.replace(/"/g, '\\\\"') + '"]'
    );
    for (var i = 0; i < curves.length; i++) {
      curves[i].classList.toggle('hidden', !newPressed);
    }
  });

  // ── Zoom + pan support for ROC + PR panels ─────────────────────────
  // The interactive surface is the ``<svg class='zoomable'>`` element
  // itself; we mutate its ``viewBox`` attribute to zoom + pan. Hover
  // tooltips and legend toggles continue to work unchanged because:
  //   • markers / curves carry data-* attributes (not viewBox-derived
  //     coordinates), so tipText() reads the same numbers regardless;
  //   • the tooltip position uses ``clientX``/``clientY`` (screen
  //     space), so it stays under the cursor.
  // ``data-orig-viewbox`` is the original 0 0 W H string emitted at
  // render time — used both as the lower-bound for zoom-out and the
  // double-click reset target.
  var MAX_ZOOM = 200;
  var MIN_ZOOM = 1;

  function parseViewBox(s) {
    if (!s) return null;
    var p = s.trim().split(/[\\s,]+/).map(parseFloat);
    if (p.length !== 4 || p.some(isNaN)) return null;
    return { x: p[0], y: p[1], w: p[2], h: p[3] };
  }

  function getOrig(svg) {
    return parseViewBox(svg.getAttribute('data-orig-viewbox'));
  }

  function getCurrent(svg) {
    return parseViewBox(svg.getAttribute('viewBox'));
  }

  function setViewBox(svg, vb, orig) {
    // Clamp to bounds: cannot zoom out beyond the original; cannot
    // zoom in past MAX_ZOOM. Also clamp pan so we never reveal area
    // outside the original chart canvas.
    if (vb.w > orig.w) vb.w = orig.w;
    if (vb.h > orig.h) vb.h = orig.h;
    var minW = orig.w / MAX_ZOOM;
    var minH = orig.h / MAX_ZOOM;
    if (vb.w < minW) vb.w = minW;
    if (vb.h < minH) vb.h = minH;
    if (vb.x < orig.x) vb.x = orig.x;
    if (vb.y < orig.y) vb.y = orig.y;
    if (vb.x + vb.w > orig.x + orig.w) vb.x = orig.x + orig.w - vb.w;
    if (vb.y + vb.h > orig.y + orig.h) vb.y = orig.y + orig.h - vb.h;
    svg.setAttribute('viewBox',
        vb.x + ' ' + vb.y + ' ' + vb.w + ' ' + vb.h);
    var zoomedX = vb.w < orig.w - 0.5;
    var zoomedY = vb.h < orig.h - 0.5;
    var zoomed = zoomedX || zoomedY;
    if (zoomed) {
      svg.setAttribute('data-zoomed', 'true');
    } else {
      svg.removeAttribute('data-zoomed');
    }
    updateBadge(svg, vb, orig);
  }

  function updateBadge(svg, vb, orig) {
    var wrap = svg.parentNode;
    if (!wrap) return;
    var badge = wrap.querySelector('.zoom-badge');
    if (!badge) return;
    var zx = orig.w / vb.w;
    var zy = orig.h / vb.h;
    var z = Math.max(zx, zy);
    if (z > 1.02) {
      var fac = badge.querySelector('.zoom-factor');
      if (fac) fac.textContent = 'Zoom ' + z.toFixed(1) + 'x';
      badge.classList.add('visible');
    } else {
      badge.classList.remove('visible');
    }
  }

  // Map a clientX/Y point into viewBox coordinates given the SVG's
  // current bounding rect. Used so wheel-zoom stays anchored to the
  // cursor — the (vbX, vbY) under the cursor before the zoom equals
  // the (vbX, vbY) under the cursor after.
  function clientToViewBox(svg, clientX, clientY, vb) {
    var rect = svg.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) return { x: 0, y: 0 };
    return {
      x: vb.x + (clientX - rect.left) / rect.width * vb.w,
      y: vb.y + (clientY - rect.top) / rect.height * vb.h,
    };
  }

  document.addEventListener('wheel', function(evt) {
    var svg = evt.target.closest && evt.target.closest('svg.zoomable');
    if (!svg) return;
    var orig = getOrig(svg);
    var vb = getCurrent(svg);
    if (!orig || !vb) return;
    evt.preventDefault();
    // Wheel up (deltaY < 0) zooms in; cap at MAX_ZOOM.
    var factor = evt.deltaY < 0 ? 1.0 / 1.2 : 1.2;
    var anchor = clientToViewBox(svg, evt.clientX, evt.clientY, vb);
    var newW = vb.w * factor;
    var newH = vb.h * factor;
    // Hold (anchor.x, anchor.y) at the same fractional position
    // within the new viewBox so the pixel under the cursor doesn't
    // move.
    var fx = (anchor.x - vb.x) / vb.w;
    var fy = (anchor.y - vb.y) / vb.h;
    setViewBox(svg, {
      x: anchor.x - fx * newW,
      y: anchor.y - fy * newH,
      w: newW,
      h: newH,
    }, orig);
  }, { passive: false });

  // Click-and-drag pan. Ignore drags that start on a curve / marker /
  // legend so existing hover semantics aren't disrupted. Only enable
  // when the chart is currently zoomed-in.
  var dragState = null;
  document.addEventListener('mousedown', function(evt) {
    if (evt.button !== 0) return;
    var svg = evt.target.closest && evt.target.closest('svg.zoomable');
    if (!svg) return;
    if (svg.getAttribute('data-zoomed') !== 'true') return;
    // Don't hijack mousedown on hover-targets.
    if (evt.target.closest('.curve-pt, .legend-item, .legend-swatch')) return;
    var orig = getOrig(svg);
    var vb = getCurrent(svg);
    if (!orig || !vb) return;
    var rect = svg.getBoundingClientRect();
    if (rect.width === 0) return;
    dragState = {
      svg: svg,
      orig: orig,
      startVb: { x: vb.x, y: vb.y, w: vb.w, h: vb.h },
      startClientX: evt.clientX,
      startClientY: evt.clientY,
      pxToVbX: vb.w / rect.width,
      pxToVbY: vb.h / rect.height,
    };
    svg.setAttribute('data-panning', 'true');
    evt.preventDefault();
  });
  document.addEventListener('mousemove', function(evt) {
    if (!dragState) return;
    var dx = (evt.clientX - dragState.startClientX) * dragState.pxToVbX;
    var dy = (evt.clientY - dragState.startClientY) * dragState.pxToVbY;
    setViewBox(dragState.svg, {
      x: dragState.startVb.x - dx,
      y: dragState.startVb.y - dy,
      w: dragState.startVb.w,
      h: dragState.startVb.h,
    }, dragState.orig);
  });
  document.addEventListener('mouseup', function() {
    if (!dragState) return;
    dragState.svg.removeAttribute('data-panning');
    dragState = null;
  });

  document.addEventListener('dblclick', function(evt) {
    var svg = evt.target.closest && evt.target.closest('svg.zoomable');
    if (!svg) return;
    var orig = getOrig(svg);
    if (!orig) return;
    setViewBox(svg, {
      x: orig.x, y: orig.y, w: orig.w, h: orig.h,
    }, orig);
  });

  // ── ROC preset zoom buttons (FPR ≤ 1% / 5% / Reset) ────────────────
  // Each ROC SVG carries data-vb-fpr1 / data-vb-fpr5 viewBoxes
  // pre-computed at render time. The preset stretches the narrow
  // viewBox to fill the SVG by switching preserveAspectRatio to
  // 'none' — text labels stretch with it; that's the accepted cost
  // for seeing the operating region clearly. Reset restores the
  // original viewBox + 'xMidYMid meet'.
  document.addEventListener('click', function(evt) {
    var btn = evt.target.closest && evt.target.closest('.roc-presets button');
    if (!btn) return;
    var wrap = btn.closest('.chart-wrap');
    if (!wrap) {
      // Buttons render outside the wrap (above it) but inside the
      // .svg-panel. Walk up to .svg-panel and find the SVG within.
      var panel = btn.closest('.svg-panel');
      if (!panel) return;
      var svg = panel.querySelector('svg.roc-chart');
      if (!svg) return;
      applyPreset(svg, btn);
      return;
    }
    var svg = wrap.querySelector('svg.roc-chart');
    if (!svg) return;
    applyPreset(svg, btn);
  });
  function applyPreset(svg, btn) {
    var preset = btn.getAttribute('data-preset');
    var siblings = btn.parentNode.querySelectorAll('button');
    for (var i = 0; i < siblings.length; i++) {
      siblings[i].removeAttribute('aria-pressed');
    }
    if (preset === 'reset') {
      var orig = svg.getAttribute('data-orig-viewbox');
      if (orig) svg.setAttribute('viewBox', orig);
      svg.setAttribute('preserveAspectRatio', 'xMidYMid meet');
      svg.removeAttribute('data-zoomed');
      return;
    }
    var attr = preset === 'fpr1' ? 'data-vb-fpr1'
             : preset === 'fpr5' ? 'data-vb-fpr5' : null;
    if (!attr) return;
    var vb = svg.getAttribute(attr);
    if (!vb) return;
    svg.setAttribute('viewBox', vb);
    svg.setAttribute('preserveAspectRatio', 'none');
    svg.setAttribute('data-zoomed', 'true');
    btn.setAttribute('aria-pressed', 'true');
  }

  // ── Expand/Collapse all per-benchmark sections ─────────────────────
  document.addEventListener('click', function(evt) {
    var a = evt.target.closest && evt.target.closest('a[data-action]');
    if (!a) return;
    var act = a.getAttribute('data-action');
    if (act !== 'expand-all-perbench' && act !== 'collapse-all-perbench') return;
    evt.preventDefault();
    var open = act === 'expand-all-perbench';
    var dets = document.querySelectorAll('details.perbench');
    for (var i = 0; i < dets.length; i++) {
      dets[i].open = open;
    }
  });

  // ── Verdict metric selector (TPR@FPR / pAUC / AUROC / latency) ─────
  // One .delta-bars-block per metric per combo lives in the DOM. The
  // <select> flips display across ALL combo blocks at once so they
  // stay synchronized to the same metric. Combo visibility is owned
  // by the checkbox handler below — we only touch metric blocks here.
  document.addEventListener('change', function(evt) {
    var sel = evt.target.closest && evt.target.closest('[data-verdict-metric]');
    if (!sel) return;
    var key = sel.value;
    var section = sel.closest('section.verdict');
    if (!section) return;
    var blocks = section.querySelectorAll('.delta-bars-block');
    for (var j = 0; j < blocks.length; j++) {
      blocks[j].style.display =
        blocks[j].getAttribute('data-metric') === key ? '' : 'none';
    }
  });

  // ── Verdict block: data-driven render with ensemble builder ───────
  // LEFT side: builder UI (DTL/CC toggles + 1..N model dropdowns).
  // Builds a canonical pipe-joined sorted key from the chosen
  // members, then looks up payload.ensembleTable (precomputed
  // subsets) for metrics. Falls back to a "not precomputed" message
  // when the picked subset exceeds the cap. RIGHT side: single
  // dropdown into payload.table (bare systems + +CC combos).
  function escapeHtml(s) {
    return String(s)
      .replace(/&/g, '&amp;').replace(/</g, '&lt;')
      .replace(/>/g, '&gt;').replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }
  function fmtSigned(v, digits) {
    if (v == null || isNaN(v)) return '—';
    var s = (v >= 0 ? '+' : '') + v.toFixed(digits);
    return s;
  }
  function fmtMetric(v, m) {
    if (v == null || isNaN(v)) return '—';
    if (m.as_percent) return (v * 100).toFixed(1) + '%';
    return v.toFixed(m.digits);
  }
  function meanFromRows(rows, p) {
    var vals = [];
    for (var b in rows) {
      var v = rows[b] && rows[b][p];
      if (v != null && !isNaN(v)) vals.push(v);
    }
    if (!vals.length) return null;
    return vals.reduce(function(a,b){return a+b;},0) / vals.length;
  }
  // Canonical key matches Python's _ensemble_key — pipe-joined sorted
  // member names. Used to look up precomputed subset metrics.
  function ensembleKey(members) {
    return members.slice().sort().join('|');
  }
  function buildLatencyCallout(leftRows, rightRows, rightDisp) {
    var lp = meanFromRows(leftRows, 'lat_p50');
    var rp = meanFromRows(rightRows, 'lat_p50');
    if (lp == null || rp == null) return '';
    var diff = lp - rp;
    var pct = rp > 0 ? Math.abs(diff)/rp*100 : 0;
    var verb;
    if (diff < 0) verb = "<span class='pos'>" + Math.abs(diff).toFixed(0)
      + 'ms faster (' + pct.toFixed(0) + '%)</span>';
    else if (diff > 0) verb = "<span class='neg'>" + diff.toFixed(0)
      + 'ms slower (' + pct.toFixed(0) + '%)</span>';
    else verb = '';
    var tag = verb ? ' — ' + verb : '';
    return "<div class='combo-latency-callout'>Latency p50 <strong>"
      + lp.toFixed(0) + 'ms</strong> vs ' + escapeHtml(rightDisp)
      + ' <strong>' + rp.toFixed(0) + 'ms</strong>' + tag + '</div>';
  }
  function buildDeltaBarsBlock(metric, deltas, leftDisp, rightDisp, visible) {
    if (!deltas.length) {
      return "<div class='delta-bars-block' data-metric='" + metric.key
        + "' style='" + (visible ? '' : 'display:none;')
        + "'><div class='vh-tally muted'>No data for "
        + escapeHtml(metric.label) + '</div></div>';
    }
    var lower = metric.lower_better;
    var isWin = function(d){ return lower ? d < 0 : d > 0; };
    var isLoss = function(d){ return lower ? d > 0 : d < 0; };
    var wins = 0, losses = 0, sum = 0;
    deltas.forEach(function(e){
      if (isWin(e.d)) wins++;
      else if (isLoss(e.d)) losses++;
      sum += e.d;
    });
    var mean = sum / deltas.length;
    var verb, vclass;
    if (lower) {
      if (mean < 0) { verb = 'is faster than'; vclass = 'pos'; }
      else if (mean > 0) { verb = 'is slower than'; vclass = 'neg'; }
      else { verb = 'matches'; vclass = 'neu'; }
    } else {
      if (mean > 0) { verb = 'beats'; vclass = 'pos'; }
      else if (mean < 0) { verb = 'loses to'; vclass = 'neg'; }
      else { verb = 'ties'; vclass = 'neu'; }
    }
    var sortedDeltas = deltas.slice().sort(function(a,b){ return b.d - a.d; });
    var absMax = 0;
    deltas.forEach(function(e){ if (Math.abs(e.d) > absMax) absMax = Math.abs(e.d); });
    if (absMax === 0) absMax = 1;
    var lossesSorted = deltas.filter(function(e){return isLoss(e.d);})
      .sort(function(a,b){ return lower ? b.d - a.d : a.d - b.d; });
    var topLoss = {};
    lossesSorted.slice(0, 3).forEach(function(e){ topLoss[e.bench] = true; });
    var rows = sortedDeltas.map(function(e){
      var win = isWin(e.d), loss = isLoss(e.d);
      var cls = win ? 'pos' : (loss ? 'neg' : 'neu');
      var icon = win ? '✓' : (loss ? '✗' : '=');
      var pct = Math.abs(e.d) / absMax * 100;
      var bar;
      if (e.d >= 0) bar = "left:50%; width:calc(" + pct.toFixed(1) + "% / 2);";
      else bar = "right:50%; width:calc(" + pct.toFixed(1) + "% / 2);";
      var rowExtra = topLoss[e.bench] ? ' top-loss' : '';
      return "<div class='delta-row" + rowExtra + "'>"
        + "<div class='delta-label' title='" + escapeHtml(e.bench) + "'>"
        + escapeHtml(e.bench) + "</div>"
        + "<div class='delta-bar-track'><div class='delta-bar " + cls
        + "' style='" + bar + "'></div></div>"
        + "<div class='delta-value " + cls + "'>" + fmtSigned(e.d, metric.digits) + "</div>"
        + "<div class='delta-icon " + cls + "' aria-hidden='true'>" + icon + "</div>"
        + "</div>";
    }).join('');
    var tally = "<div class='vh-tally'>"
      + "<span class='" + vclass + "'>" + verb + "</span> "
      + "<span class='vh-baseline'>" + escapeHtml(rightDisp) + "</span> · "
      + "<strong>" + wins + "W · " + losses + "L</strong> · "
      + "mean Δ " + fmtSigned(mean, metric.digits) + " " + escapeHtml(metric.unit)
      + "</div>";
    var title = "<h3 class='delta-bars-title'>Per-benchmark Δ "
      + escapeHtml(metric.label) + " (" + escapeHtml(leftDisp) + " − "
      + escapeHtml(rightDisp) + ")</h3>";
    return "<div class='delta-bars-block' data-metric='" + metric.key
      + "' style='" + (visible ? '' : 'display:none;') + "'>"
      + tally + title + "<div class='delta-bars'>" + rows + '</div></div>';
  }
  // Read 4 LEFT picker controls into an ordered, de-duplicated list of
  // member names. Order = baselines first, then PI, then HC (consistent
  // ordering keeps the sorted canonical key stable + compact).
  function collectLeftMembers(section) {
    var members = [];
    var seen = {};
    var add = function(name) {
      if (!name) return;
      if (seen[name]) return;
      seen[name] = true;
      members.push(name);
    };
    var ccBox  = section.querySelector('[data-picker-cc]');
    var dtlBox = section.querySelector('[data-picker-dtl]');
    var piSel  = section.querySelector('[data-picker-pi]');
    var hcSel  = section.querySelector('[data-picker-hc]');
    if (ccBox  && ccBox.checked)  add('Controls-core');
    if (dtlBox && dtlBox.checked) add('DTLGuard');
    if (piSel  && piSel.value)    add(piSel.value);
    if (hcSel  && hcSel.value)    add(hcSel.value);
    return members;
  }

  // Look up rows for the picker subset (canonical sorted-pipe key).
  // Single-member: bare-system table; multi-member: precomputed picker
  // subset table.
  function rowsForLeft(data, members) {
    if (members.length === 0) return null;
    if (members.length === 1) return data.table[members[0]] || null;
    var key = ensembleKey(members);
    return (data.pickerTable && data.pickerTable[key]) || null;
  }

  function leftDisplayFor(data, members) {
    if (members.length === 0) return '(empty)';
    if (members.length === 1) return data.displayFor[members[0]] || members[0];
    return members.map(function(m){
      return data.displayFor[m] || m;
    }).join(' + ');
  }

  function renderVerdictBlock() {
    var section = document.querySelector('section.verdict');
    if (!section) return;
    var dataNode = document.getElementById('verdict-data');
    if (!dataNode) return;
    var data;
    try { data = JSON.parse(dataNode.textContent); } catch (e) { return; }
    var rightSel = section.querySelector('[data-verdict-baseline-pick]');
    var metricSel = section.querySelector('[data-verdict-metric]');
    var host = document.getElementById('verdict-active-block');
    if (!rightSel || !metricSel || !host) return;

    var leftMembers = collectLeftMembers(section);
    var leftRows = rowsForLeft(data, leftMembers);
    var leftDisp = leftDisplayFor(data, leftMembers);
    var rightKey = rightSel.value;
    var rightRows = data.table[rightKey] || null;
    var rightDisp = data.displayFor[rightKey] || rightKey;
    var defaultMetric = metricSel.value;

    if (leftMembers.length === 0) {
      host.innerHTML = "<div class='combo-block' style=''>"
        + "<div class='verdict-line muted'>"
        + "Pick at least one detector on the LEFT — toggle Controls-core "
        + "/ DTLGuard or pick a PI / HC model.</div></div>";
      return;
    }
    if (!leftRows) {
      host.innerHTML = "<div class='combo-block' style=''>"
        + "<h3 class='combo-header'>"
        + "<span class='combo-name'>" + escapeHtml(leftDisp) + "</span> "
        + "<span class='dim'>vs " + escapeHtml(rightDisp) + "</span>"
        + "</h3>"
        + "<div class='verdict-line muted'>"
        + "No precomputed metrics for this combination.</div></div>";
      return;
    }
    if (!rightRows) {
      host.innerHTML = "<div class='combo-block' style=''>"
        + "<div class='verdict-line muted'>No metrics for "
        + escapeHtml(rightDisp) + "</div></div>";
      return;
    }

    var html = "<div class='combo-block' style=''>"
      + "<h3 class='combo-header'>"
      + "<span class='combo-name'>" + escapeHtml(leftDisp) + "</span> "
      + "<span class='dim'>vs " + escapeHtml(rightDisp) + "</span>"
      + "</h3>"
      + buildLatencyCallout(leftRows, rightRows, rightDisp);
    data.metrics.forEach(function(metric) {
      var deltas = [];
      data.benchmarks.forEach(function(b) {
        var lr = leftRows[b];
        var rr = rightRows[b];
        if (!lr || !rr) return;
        var lv = lr[metric.key], rv = rr[metric.key];
        if (lv == null || rv == null) return;
        deltas.push({bench: b, d: lv - rv});
      });
      html += buildDeltaBarsBlock(
        metric, deltas, leftDisp, rightDisp,
        metric.key === defaultMetric,
      );
    });
    html += '</div>';
    host.innerHTML = html;
  }

  // Re-render whenever any of the 4 LEFT picker controls or the RIGHT
  // dropdown changes. Metric <select> is handled by the existing
  // metric-toggle visibility flip elsewhere in the page JS.
  document.addEventListener('change', function(evt) {
    var t = evt.target;
    if (!t || !t.closest) return;
    if (!t.closest('section.verdict')) return;
    if (
      t.closest('[data-picker-cc]')
      || t.closest('[data-picker-dtl]')
      || t.closest('[data-picker-pi]')
      || t.closest('[data-picker-hc]')
      || t.closest('[data-verdict-baseline-pick]')
    ) {
      renderVerdictBlock();
    }
  });
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', renderVerdictBlock);
  } else {
    renderVerdictBlock();
  }

  // ── Theme toggle (light / dark) ────────────────────────────────────
  // Initial state: localStorage value if set, else system
  // prefers-color-scheme. Toggling persists the choice so it survives
  // page reloads independent of the OS setting.
  function initThemeToggle() {
    var btn = document.querySelector('button[data-toggle="theme"]');
    if (!btn) return;
    var saved = null;
    try { saved = localStorage.getItem('mlReportTheme'); } catch (_e) {}
    var systemDark = window.matchMedia &&
      window.matchMedia('(prefers-color-scheme: dark)').matches;
    var current = saved || (systemDark ? 'dark' : 'light');
    function apply(theme) {
      document.body.classList.toggle('theme-dark', theme === 'dark');
      btn.textContent = theme === 'dark' ? '☀' : '🌙';
      btn.setAttribute(
        'aria-label',
        theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'
      );
    }
    apply(current);
    btn.addEventListener('click', function() {
      current = current === 'dark' ? 'light' : 'dark';
      try { localStorage.setItem('mlReportTheme', current); } catch (_e) {}
      apply(current);
    });
  }
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initThemeToggle);
  } else {
    initThemeToggle();
  }

  // ── Hide-skipped toggle ────────────────────────────────────────────
  // Default ON when the page has any skipped element so the report is
  // immediately scan-able; user can flip OFF to see "omitted" benches.
  function initHideSkippedToggle() {
    var btn = document.querySelector('button[data-toggle="hide-skipped"]');
    if (!btn) return;
    var hasSkipped = !!document.querySelector(
      '.skipped-col, .svg-panel.skipped, section.perbench.skipped'
    );
    if (!hasSkipped) { btn.style.display = 'none'; return; }
    function apply(on) {
      document.body.classList.toggle('hide-skipped', on);
      btn.setAttribute('aria-pressed', String(on));
      btn.textContent = on ? 'Show skipped' : 'Hide skipped';
    }
    apply(true);  // default ON
    btn.addEventListener('click', function() {
      apply(!document.body.classList.contains('hide-skipped'));
    });
  }
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initHideSkippedToggle);
  } else {
    initHideSkippedToggle();
  }

  // ── Table of contents (auto-built from h2/h3 headings) ─────────────
  function slugify(s) {
    return s.trim().toLowerCase()
      .replace(/[^\\w\\s-]/g, '')
      .replace(/\\s+/g, '-')
      .slice(0, 60);
  }
  function buildToc() {
    var nav = document.querySelector('nav.toc');
    if (!nav) return;
    var headings = document.querySelectorAll('h2, h3');
    if (!headings.length) { nav.style.display = 'none'; return; }
    var ul = document.createElement('ul');
    var seen = {};
    for (var i = 0; i < headings.length; i++) {
      var h = headings[i];
      // Skip nested headings inside .verdict (its h2 is decorative).
      if (h.closest('.verdict')) continue;
      if (!h.id) {
        var base = slugify(h.textContent) || ('section-' + i);
        var id = base;
        var n = 2;
        while (seen[id]) { id = base + '-' + n++; }
        h.id = id;
      }
      seen[h.id] = true;
      var li = document.createElement('li');
      li.className = 'toc-' + h.tagName.toLowerCase();
      var a = document.createElement('a');
      a.href = '#' + h.id;
      a.textContent = h.textContent;
      li.appendChild(a);
      ul.appendChild(li);
    }
    nav.appendChild(ul);
    // Active-section highlight via IntersectionObserver. Heading is
    // "active" when its top crosses the upper third of the viewport.
    if ('IntersectionObserver' in window) {
      var observer = new IntersectionObserver(function(entries) {
        entries.forEach(function(entry) {
          var link = nav.querySelector('a[href="#' + entry.target.id + '"]');
          if (link) link.classList.toggle('active', entry.isIntersecting);
        });
      }, { rootMargin: '-30% 0px -60% 0px', threshold: 0 });
      for (var j = 0; j < headings.length; j++) {
        if (headings[j].id) observer.observe(headings[j]);
      }
    }
  }
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', buildToc);
  } else {
    buildToc();
  }

  // ── Sortable matrix columns ────────────────────────────────────────
  // Click any sub-th to sort the matrix by that column. Baseline rows
  // (.baseline-row) stay pinned at the bottom; ML rows reorder. Cells
  // with empty data-sort sink to the end of the ML group regardless of
  // direction. Direction toggles asc/desc on subsequent clicks of the
  // same column; clicking a different column resets direction to the
  // header's data-sort-default (desc for metrics — higher is better).
  function readSortValue(td) {
    if (!td) return null;
    var raw = td.getAttribute('data-sort');
    if (raw === null) {
      // No data-sort attr at all → treat as missing.
      return null;
    }
    if (raw === '') return null;
    var n = parseFloat(raw);
    return isNaN(n) ? null : n;
  }
  function sortMatrix(table, colIndex, direction) {
    var tbody = table.tBodies[0];
    if (!tbody) return;
    var rows = Array.prototype.slice.call(tbody.rows);
    var ml = rows.filter(function(r) {
      return !r.classList.contains('baseline-row');
    });
    var baselines = rows.filter(function(r) {
      return r.classList.contains('baseline-row');
    });
    var dirMul = direction === 'asc' ? 1 : -1;
    ml.sort(function(a, b) {
      var av = readSortValue(a.cells[colIndex]);
      var bv = readSortValue(b.cells[colIndex]);
      // Missing always sinks to the bottom of the ML group regardless
      // of direction — sort is "rank ML systems by this column", and
      // a missing value isn't a valid rank.
      if (av === null && bv === null) return 0;
      if (av === null) return 1;
      if (bv === null) return -1;
      return (av - bv) * dirMul;
    });
    var frag = document.createDocumentFragment();
    ml.forEach(function(r) { r.classList.remove('baseline-sep'); frag.appendChild(r); });
    if (baselines.length) {
      baselines[0].classList.add('baseline-sep');
      baselines.forEach(function(r) { frag.appendChild(r); });
    }
    tbody.innerHTML = '';
    tbody.appendChild(frag);
  }
  document.addEventListener('click', function(evt) {
    var th = evt.target.closest && evt.target.closest('th.sortable');
    if (!th) return;
    var table = th.closest('table.matrix');
    if (!table) return;
    // Compute the visual column index of this th. Header row 1 has
    // colspan groups; row 2 holds the per-metric sub-ths. The "vs VG"
    // th is on row 1 with rowspan=2.
    var headerRow1 = table.tHead.rows[0];
    var headerRow2 = table.tHead.rows[1];
    var colIndex = -1;
    if (th.parentNode === headerRow1) {
      // Only the System (col 0) and vs-VG (last col) live on row 1.
      // System isn't sortable, so this is vs-VG → last cell index.
      var firstRow = table.tBodies[0].rows[0];
      if (firstRow) colIndex = firstRow.cells.length - 1;
    } else if (th.parentNode === headerRow2) {
      // Sub-ths in row 2: order is benchmark1.pAUC, benchmark1.TPR_005,
      // ... benchmarkN.TPR_020. Their <td> mirror is at index
      // (1 + position_in_row2).
      var row2Cells = Array.prototype.slice.call(headerRow2.cells);
      colIndex = 1 + row2Cells.indexOf(th);
    }
    if (colIndex < 0) return;
    var prevDir = th.getAttribute('data-sort-active');
    var newDir;
    if (prevDir === 'asc') newDir = 'desc';
    else if (prevDir === 'desc') newDir = 'asc';
    else newDir = th.getAttribute('data-sort-default') || 'desc';
    // Clear sort indicator on every other th in this table.
    var allTh = table.querySelectorAll('th.sortable');
    for (var i = 0; i < allTh.length; i++) {
      allTh[i].removeAttribute('data-sort-active');
    }
    th.setAttribute('data-sort-active', newDir);
    sortMatrix(table, colIndex, newDir);
  });
})();
"""

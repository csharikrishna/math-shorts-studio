  function renderAxesElement(svgTarget, el, bx, by, bw, bh, p) {
    const g = svgEl("g", { opacity: p, "data-hf-elem": el.id, "data-hf-role": "panel" });
    g.appendChild(svgEl("rect", { x: bx, y: by, width: bw, height: bh, fill: DATA.look.surface, "fill-opacity": 0.10, stroke: "none", rx: 12 }));
    const oxClamped = Math.max(bx, Math.min(bx + bw, el.axes.ox));
    const oyClamped = Math.max(by, Math.min(by + bh, el.axes.oy));
    const xr = el.axes.xr || [0, 1], yr = el.axes.yr || [0, 1];
    const xSpan = (xr[1] - xr[0]) || 1, ySpan = (yr[1] - yr[0]) || 1;
    const niceTicks = (lo, hi) => {
      const span = hi - lo;
      if (!(span > 0) || !Number.isFinite(span)) return { ticks: [lo], step: 1 };
      const cands = [];
      const basePow = Math.pow(10, Math.floor(Math.log10(span / 4)));
      for (const mul of [0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10]) {
        const step = mul * basePow;
        const eps = step * 1e-6;
        const start = Math.ceil((lo - eps) / step) * step;
        const arr = [];
        for (let k = 0; k < 24; k++) {
          const v = start + k * step;
          if (v > hi + eps) break;
          arr.push(Math.abs(v) < 1e-9 * Math.max(1, span) ? 0 : v);
        }
        if (arr.length >= 2 && arr.length <= 12) cands.push({ step, mul, ticks: arr });
      }
      const score = (c) => {
        const pen = (c.mul === 0.25 || c.mul === 2.5) ? 0.35 : 0;
        const band = (c.ticks.length >= 3 && c.ticks.length <= 5) ? 0 : 10;
        return band + Math.abs(c.ticks.length - 3.5) + pen;
      };
      cands.sort((a, b) => score(a) - score(b));
      return cands[0] || { ticks: [lo, hi], step: span };
    };
    const fmtTick = (v, step) => {
      if (Math.abs(v) < 1e-9) return "0";
      const ls = Math.floor(Math.log10(Math.abs(step)) + 1e-9);
      let dec = Math.max(0, -ls);
      const scaled = Math.abs(step) * Math.pow(10, dec);
      if (Math.abs(scaled - Math.round(scaled)) > 0.05) dec = Math.min(6, dec + 1);
      dec = Math.min(6, dec);
      const s = v.toFixed(dec);
      return dec > 0 ? s.replace(/(\.\d*?[1-9])0+$/, "$1").replace(/\.0+$/, "") : s;
    };
    const xNice = niceTicks(xr[0], xr[1]);
    const yNice = niceTicks(yr[0], yr[1]);
    for (const xVal of xNice.ticks) {
      const tx = bx + ((xVal - xr[0]) / xSpan) * bw;
      if (tx > bx + 2 && tx < bx + bw - 2) {
        g.appendChild(svgEl("line", { x1: tx, y1: by, x2: tx, y2: by + bh, stroke: DATA.look.grid_line, "stroke-width": 1, "stroke-opacity": 0.22 }));
      }
      g.appendChild(svgEl("line", { x1: tx, y1: oyClamped - 4, x2: tx, y2: oyClamped + 4, stroke: DATA.look.ink_muted, "stroke-width": 1.5 }));
      const xt = svgEl("text", { x: tx, y: by + bh + px(30, 22), fill: DATA.look.ink_muted, "font-size": px(24, 18), "text-anchor": "middle", "font-variant-numeric": "tabular-nums" });
      xt.textContent = fmtTick(xVal, xNice.step);
      g.appendChild(xt);
    }
    for (const yVal of yNice.ticks) {
      const ty = by + bh - ((yVal - yr[0]) / ySpan) * bh;
      if (ty > by + 2 && ty < by + bh - 2) {
        g.appendChild(svgEl("line", { x1: bx, y1: ty, x2: bx + bw, y2: ty, stroke: DATA.look.grid_line, "stroke-width": 1, "stroke-opacity": 0.22 }));
      }
      g.appendChild(svgEl("line", { x1: oxClamped - 4, y1: ty, x2: oxClamped + 4, y2: ty, stroke: DATA.look.ink_muted, "stroke-width": 1.5 }));
      const yt = svgEl("text", { x: bx - px(10, 8), y: ty + px(8, 6), fill: DATA.look.ink_muted, "font-size": px(24, 18), "text-anchor": "end", "font-variant-numeric": "tabular-nums" });
      yt.textContent = fmtTick(yVal, yNice.step);
      g.appendChild(yt);
    }
    g.appendChild(svgEl("line", { x1: bx, y1: oyClamped, x2: bx + bw, y2: oyClamped, stroke: DATA.look.ink_muted, "stroke-width": 2.2, "marker-end": "url(#hf-axis-arrow)" }));
    g.appendChild(svgEl("line", { x1: oxClamped, y1: by + bh, x2: oxClamped, y2: by, stroke: DATA.look.ink_muted, "stroke-width": 2.2, "marker-end": "url(#hf-axis-arrow)" }));
    if (el.x_label) {
      const xl = svgEl("text", { x: bx + bw, y: by + bh + px(64, 44), fill: DATA.look.ink_muted, "font-size": px(28, 20), "text-anchor": "end", "font-weight": "600", "font-style": "italic" });
      xl.textContent = el.x_label;
      g.appendChild(xl);
    }
    if (el.y_label) {
      const yl = svgEl("text", { x: bx, y: Math.max(px(28, 20), by - px(14, 10)), fill: DATA.look.ink_muted, "font-size": px(28, 20), "text-anchor": "start", "font-weight": "600", "font-style": "italic" });
      yl.textContent = el.y_label;
      g.appendChild(yl);
    }
    if (el.legend_items && el.legend_items.length) {
      el.legend_items.forEach((li, lIdx) => {
        const lx = bx + bw - 8;
        const ly = Math.max(px(28, 22), by + px(30, 22) + lIdx * px(34, 26));
        const shp = li.shape || "dot";
        if (shp === "cross") {
          const d = 5.2, cxL = lx - 8, cyL = ly - 5;
          g.appendChild(svgEl("line", { x1: cxL - d, y1: cyL - d, x2: cxL + d, y2: cyL + d, stroke: li.color, "stroke-width": 2.6, "stroke-linecap": "round" }));
          g.appendChild(svgEl("line", { x1: cxL - d, y1: cyL + d, x2: cxL + d, y2: cyL - d, stroke: li.color, "stroke-width": 2.6, "stroke-linecap": "round" }));
        } else if (shp === "ring") {
          g.appendChild(svgEl("circle", { cx: lx - 8, cy: ly - 5, r: 6.0, fill: DATA.look.ground, stroke: li.color, "stroke-width": 2.4 }));
          g.appendChild(svgEl("circle", { cx: lx - 8, cy: ly - 5, r: 2.2, fill: li.color }));
        } else if (shp === "diamond") {
          const cxL = lx - 8, cyL = ly - 5, d = 6.2;
          g.appendChild(svgEl("polygon", { points: `${cxL},${cyL - d} ${cxL + d},${cyL} ${cxL},${cyL + d} ${cxL - d},${cyL}`, fill: li.color }));
        } else {
          g.appendChild(svgEl("circle", { cx: lx - 8, cy: ly - 5, r: 5.5, fill: li.color }));
        }
        const lt = svgEl("text", { x: lx - px(22, 18), y: ly, fill: DATA.look.ink_primary, "font-size": px(24, 18), "text-anchor": "end", "font-weight": "600" });
        lt.textContent = li.label;
        g.appendChild(lt);
      });
    }
    svgTarget.appendChild(g);
  }

  function renderCurveElement(svgTarget, el, t, p) {
    const swi = sweepIdxFor(el, t);
    const activeLine = (swi >= 0 && el.sweep_frames_px[swi] && el.sweep_frames_px[swi].polyline_px && el.sweep_frames_px[swi].polyline_px.length > 1)
      ? el.sweep_frames_px[swi].polyline_px
      : el.polyline;
    const nVis = swi >= 0 ? activeLine.length : Math.max(2, Math.floor(activeLine.length * p));
    const ptsStr = activeLine.slice(0, nVis).map(pt => `${pt[0]},${pt[1]}`).join(" ");
    if (el.area_fill_px && p > 0.95) {
      const id = "hf-area-" + el.id;
      const def = svgEl("linearGradient", { id, x1: "0%", y1: "0%", x2: "0%", y2: "100%" });
      def.appendChild(svgEl("stop", { offset: "0%", "stop-color": el.color, "stop-opacity": 0.15 }));
      def.appendChild(svgEl("stop", { offset: "100%", "stop-color": el.color, "stop-opacity": 0.03 }));
      svgTarget.appendChild(def);
      svgTarget.appendChild(svgEl("polygon", { points: el.area_fill_px.map(pt => pt.join(",")).join(" "), fill: "url(#" + id + ")", stroke: "none" }));
    }
    svgTarget.appendChild(svgEl("polyline", {
      points: ptsStr, fill: "none", stroke: el.color, "stroke-width": 4.0, "stroke-linecap": "round", "stroke-linejoin": "round",
      "data-hf-elem": el.id
    }));
    if (el.direct_label && el.label && p > 0.9) {
      const vis = activeLine.slice(0, nVis);
      const end = vis[vis.length - 1];
      const fs = px(26, 19);
      const w = el.label.length * fs * 0.56;
      const rightLimit = DATA.width > DATA.height ? DATA.width * 0.655 : DATA.width - px(40, 24);
      const gap = px(24, 16);
      const toRight = end[0] + gap + w < rightLimit;
      const lx0 = toRight ? end[0] + gap : end[0] - gap;
      const ly = placeLabel(toRight ? lx0 + w * 0.5 : lx0 - w * 0.5, toRight ? end[1] + fs * 0.35 : end[1] - px(18, 12), w);
      const lab = svgEl("text", { x: lx0, y: ly, fill: el.color, "font-size": fs, "font-weight": "700",
        "text-anchor": toRight ? "start" : "end", "paint-order": "stroke", stroke: DATA.look.ground,
        "stroke-width": px(6, 4), "data-hf-direct-label": el.id });
      lab.textContent = el.label;
      svgTarget.appendChild(lab);
    }
  }

  function renderPointElement(svgTarget, el, bx, by, bw, t, enterDur) {
    const swi = sweepIdxFor(el, t);
    const pt = (swi >= 0 && el.sweep_frames_px[swi] && el.sweep_frames_px[swi].point_px && el.sweep_frames_px[swi].point_px.length >= 2)
      ? el.sweep_frames_px[swi].point_px
      : (el.orbit && el.orbit.length > 1
        ? el.orbit[Math.min(el.orbit.length - 1, Math.floor((el.orbit.length - 1) * easeInOutCubic((t - el.show_at) / Math.max(0.5, el.hide_at - el.show_at))))]
        : el.point);
    const spScale = springEval(t - el.show_at, enterDur, 0.72, 180);
    const mStyle = el.marker_style || "dot";
    if (mStyle === "cross") {
      const gPt = svgEl("g", { "data-hf-elem": el.id, "data-hf-style": "cross", cx: pt[0], cy: pt[1] });
      const arm = 9 * spScale;
      gPt.appendChild(svgEl("circle", { cx: pt[0], cy: pt[1], r: 13.5 * spScale, fill: DATA.look.ground, "fill-opacity": 0.86, stroke: el.color, "stroke-width": 2.0, "stroke-opacity": 0.55 }));
      gPt.appendChild(svgEl("line", { x1: pt[0] - arm, y1: pt[1] - arm, x2: pt[0] + arm, y2: pt[1] + arm, stroke: el.color, "stroke-width": 4.2, "stroke-linecap": "round" }));
      gPt.appendChild(svgEl("line", { x1: pt[0] - arm, y1: pt[1] + arm, x2: pt[0] + arm, y2: pt[1] - arm, stroke: el.color, "stroke-width": 4.2, "stroke-linecap": "round" }));
      svgTarget.appendChild(gPt);
    } else if (mStyle === "ring") {
      const gPt = svgEl("g", { "data-hf-elem": el.id, "data-hf-style": "ring", cx: pt[0], cy: pt[1] });
      gPt.appendChild(svgEl("circle", { cx: pt[0], cy: pt[1], r: 13.5 * spScale, fill: DATA.look.ground, "fill-opacity": 0.90, stroke: el.color, "stroke-width": 3.5 }));
      gPt.appendChild(svgEl("circle", { cx: pt[0], cy: pt[1], r: 4.8 * spScale, fill: el.color }));
      svgTarget.appendChild(gPt);
    } else if (mStyle === "diamond") {
      const d = 11.5 * spScale;
      svgTarget.appendChild(svgEl("polygon", {
        points: `${pt[0]},${pt[1] - d} ${pt[0] + d},${pt[1]} ${pt[0]},${pt[1] + d} ${pt[0] - d},${pt[1]}`,
        fill: el.color, stroke: DATA.look.ground, "stroke-width": 2.2, "data-hf-elem": el.id, cx: pt[0], cy: pt[1]
      }));
    } else {
      svgTarget.appendChild(svgEl("circle", { cx: pt[0], cy: pt[1], r: 9 * spScale, fill: el.color, stroke: DATA.look.ground, "stroke-width": 2, "data-hf-elem": el.id }));
    }
    if (el.point_label && el.label) {
      const tag = svgEl("text", { fill: DATA.look.ink_primary, "font-weight": "700", "text-anchor": "middle" });
      fitTeachingLabel(tag, el.label, Math.max(60, Math.min(200, bw * 0.7)), 22);
      const font = Number(tag.getAttribute("font-size"));
      teachingMeasure.font = "700 " + font + "px " + getComputedStyle(layers).fontFamily;
      const tw = teachingMeasure.measureText(el.label).width + 18;
      const x = Math.max(bx + tw / 2, Math.min(bx + bw - tw / 2, pt[0]));
      const y = pt[1] - 32 >= by ? pt[1] - 24 : pt[1] + 26;
      svgTarget.appendChild(svgEl("rect", { x: x - tw / 2, y: y - font, width: tw, height: font + 8, rx: 8, fill: DATA.look.surface, stroke: el.color, "stroke-width": 1 }));
      tag.setAttribute("x", x); tag.setAttribute("y", y); svgTarget.appendChild(tag);
    }
  }

  function renderBarChartElement(svgTarget, el, bx, by, bw, bh, t, p) {
    const g = svgEl("g", { opacity: p, "data-hf-elem": el.id, "data-hf-role": "bar_chart" });
    const swiB = sweepIdxFor(el, t);
    const swap = barSwapAt(el, t);
    const stateB = swap ? swap.from : (swiB >= 0 ? el.sweep_frames_px[swiB] : null);
    const selectedB = stateB?.bar_highlight_indices || [];
    const liveVals = (stateB?.bar_values?.length === el.bars.length) ? stateB.bar_values : null;
    const maxLive = liveVals ? Math.max(...liveVals.map(v => Math.abs(v)), el.bars_max_val || 1e-6) : (el.bars_max_val || 1);
    const n = el.bars.length;
    const padX = Math.min(44, bw * 0.08);
    const plotW = Math.max(80, bw - 2 * padX);
    const colW = plotW / Math.max(1, n);
    const barW = Math.min(88, Math.max(14, colW * 0.56));
    const baseY = by + bh * 0.84;
    const maxH = bh * 0.62;
    g.appendChild(svgEl("line", { x1: bx + padX, y1: baseY, x2: bx + padX + plotW, y2: baseY, stroke: DATA.look.ink_muted, "stroke-width": 2 }));
    [0.5, 1.0].forEach((f) => {
      const gy = baseY - f * maxH;
      g.appendChild(svgEl("line", { x1: bx + padX, y1: gy, x2: bx + padX + plotW, y2: gy, stroke: DATA.look.grid, "stroke-width": 1.2, "stroke-dasharray": "4 4" }));
    });
    el.bars.forEach((b, i) => {
      const rawVal = liveVals ? liveVals[i] : b.val;
      const fracUse = liveVals ? (Math.abs(liveVals[i]) / maxLive) : b.frac;
      const barH = el.semantic_sweep ? Math.min(maxH, fracUse * maxH) : Math.max(3, Math.min(maxH, fracUse * maxH * (swiB >= 0 ? 1 : p)));
      const baseCx = bx + padX + (i + 0.5) * colW;
      const colCx = baseCx + (swap ? (i === swap.i ? swap.progress * colW : i === swap.j ? -swap.progress * colW : 0) : 0);
      const x = colCx - 0.5 * barW;
      g.appendChild(svgEl("rect", { x: x, y: baseY - barH, width: barW, height: barH, fill: el.color, stroke: selectedB.includes(i) ? DATA.look.ink_primary : "none", "stroke-width": selectedB.includes(i) ? 4 : 0, rx: 5, opacity: 0.92, "data-hf-bar": i }));
      const nonZero = (liveVals || el.bars.map(bb => bb.val)).filter(v => Math.abs(v) > 1e-12).length;
      if ((n <= 8 || nonZero <= 8) && Number.isFinite(rawVal) && (n <= 8 || Math.abs(rawVal) > 1e-12)) {
        const vTxt = svgEl("text", { x: colCx, y: baseY - barH - px(10, 8), fill: DATA.look.ink_primary, "font-size": px(22, 17), "font-weight": "600", "text-anchor": "middle", "font-variant-numeric": "tabular-nums" });
        vTxt.setAttribute("data-hf-bar-value", i);
        vTxt.textContent = el.value_sig ? Number(rawVal.toPrecision(el.value_sig)).toString()
          : (el.semantic_sweep ? Number(rawVal.toPrecision(12)).toString() : (Math.abs(rawVal) >= 100 ? rawVal.toFixed(0) : rawVal.toFixed(2)));
        g.appendChild(vTxt);
      }
      if (i % Math.max(1, Math.ceil(n / 8)) === 0) {
        const txt = svgEl("text", { x: baseCx, y: baseY + px(32, 24), fill: DATA.look.ink_muted, "font-size": px(24, 18), "text-anchor": "middle" });
        txt.textContent = b.label;
        g.appendChild(txt);
      }
    });
    if (stateB && Number.isFinite(stateB.bar_reference_value)) {
      const refY = baseY - maxH * stateB.bar_reference_value / maxLive;
      g.appendChild(svgEl("line", { x1: bx + padX, x2: bx + padX + plotW,
        y1: refY, y2: refY, stroke: DATA.look.ink_primary, "stroke-width": 2.5,
        "stroke-dasharray": "8 5", "data-hf-bar-reference": "line" }));
      const refText = svgEl("text", { x: bx + padX, y: by + 20,
        fill: DATA.look.ink_primary, "font-size": 18, "font-weight": "600",
        "data-hf-bar-reference": "label" });
      refText.textContent = stateB.bar_reference_label;
      const refW = Math.min(plotW, Math.max(90, stateB.bar_reference_label.length * 11 + 20));
      g.appendChild(svgEl("rect", { x: bx + padX - 6, y: by + 2, width: refW, height: 26, rx: 9, fill: DATA.look.surface, stroke: DATA.look.grid_line }));
      g.appendChild(refText);
    }
    svgTarget.appendChild(g);
  }

  function renderHeatmapElement(svgTarget, el, bx, by, bw, bh, t, p) {
    const hm = el.heatmap;
    const g = svgEl("g", { opacity: p, "data-hf-elem": el.id, "data-hf-role": "heatmap" });
    const swiH = sweepIdxFor(el, t);
    const stH = swiH >= 0 ? el.sweep_frames_px[swiH] : null;
    const live = (stH && stH.bar_values && stH.bar_values.length === hm.rows * hm.cols) ? stH.bar_values : hm.values;
    const hiIdx = (stH && stH.bar_highlight_indices) ? stH.bar_highlight_indices : [];
    const labW = hm.row_labels.length ? Math.min(110, bw * 0.14) : 0;
    const labH = hm.col_labels.length ? 36 : 0;
    const titleH = hm.title ? 44 : 0;
    const cell = Math.max(20, Math.min((bw - labW - 16) / hm.cols, (bh - labH - titleH - 16) / hm.rows, 175));
    const gx = bx + labW + Math.max(0, (bw - labW - cell * hm.cols) / 2);
    const gy = by + titleH + labH + Math.max(0, (bh - titleH - labH - cell * hm.rows) / 2);
    const lerp = (a, b, f) => Math.round(a + (b - a) * f);
    const hex = (h, d) => (typeof h === "string" && /^#[0-9a-fA-F]{6}$/.test(h)) ? [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)] : d;
    const base = hex(DATA.look.surface, [32, 32, 40]);
    const pos = hex(el.color, [79, 195, 247]);
    const neg = hex(DATA.look.danger, [239, 83, 80]);
    if (hm.title) {
      const titleY = Math.max(by + 24, gy - labH - 14);
      let titleSize = Math.min(28, Math.max(20, cell * 0.22));
      const maxTitleW = Math.max(bw * 0.94, cell * hm.cols + labW);
      const fam = getComputedStyle(layers).fontFamily;
      teachingMeasure.font = "700 " + titleSize + "px " + fam;
      while (titleSize > 16 && teachingMeasure.measureText(hm.title).width > maxTitleW) {
        titleSize -= 1;
        teachingMeasure.font = "700 " + titleSize + "px " + fam;
      }
      const tt = svgEl("text", { x: gx + cell * hm.cols / 2, y: titleY, fill: DATA.look.ink_primary, "font-size": titleSize, "font-weight": "700", "text-anchor": "middle" });
      tt.textContent = hm.title; g.appendChild(tt);
    }
    for (let r = 0; r < hm.rows; r++) {
      for (let c = 0; c < hm.cols; c++) {
        const k = r * hm.cols + c, v = live[k];
        let f, col;
        if (hm.diverging) { f = Math.min(1, Math.abs(v) / Math.max(1e-9, hm.hi)); col = v >= 0 ? pos : neg; }
        else { f = Math.min(1, Math.max(0, (v - hm.lo) / Math.max(1e-9, hm.hi - hm.lo))); col = pos; }
        const fill = `rgb(${lerp(base[0], col[0], f)},${lerp(base[1], col[1], f)},${lerp(base[2], col[2], f)})`;
        const hl = hiIdx.includes(k);
        g.appendChild(svgEl("rect", { x: gx + c * cell + 2, y: gy + r * cell + 2, width: cell - 4, height: cell - 4, rx: 6, fill: fill, stroke: hl ? DATA.look.ink_primary : DATA.look.grid_line, "stroke-width": hl ? 4 : 1, "data-hf-cell": k, "data-hf-value": Number(v).toFixed(hm.digits), "data-hf-hl": hl ? 1 : 0 }));
        if (cell >= 34) {
          const txt = svgEl("text", { x: gx + (c + 0.5) * cell, y: gy + (r + 0.5) * cell + 7, fill: f > 0.55 ? DATA.look.ground : DATA.look.ink_primary, "font-size": Math.min(26, Math.max(17, cell * 0.27)), "font-weight": "600", "text-anchor": "middle", "font-variant-numeric": "tabular-nums" });
          txt.textContent = Number(v).toFixed(hm.digits);
          g.appendChild(txt);
        }
      }
    }
    const lblFs = Math.min(22, Math.max(18, cell * 0.19));
    hm.row_labels.forEach((lb, r) => {
      const tx = svgEl("text", { x: gx - 12, y: gy + (r + 0.5) * cell + 6, fill: DATA.look.ink_muted, "font-size": lblFs, "font-weight": "600", "text-anchor": "end" });
      tx.textContent = lb; g.appendChild(tx);
    });
    hm.col_labels.forEach((lb, c) => {
      const tx = svgEl("text", { x: gx + (c + 0.5) * cell, y: gy - 12, fill: DATA.look.ink_muted, "font-size": lblFs, "font-weight": "600", "text-anchor": "middle" });
      tx.textContent = lb; g.appendChild(tx);
    });
    svgTarget.appendChild(g);
  }

  function renderConceptCardPanelElement(el, bx, by, bw, bh, t, p) {
    const steps = el.concept_card.steps || [];
    const shown = el.step_times ? el.step_times.filter(at => t >= at).length : steps.length;
    const panel = document.createElement("div");
    panel.setAttribute("data-hf-elem", el.id);
    panel.setAttribute("data-hf-role", "panel");
    const padP = px(34, 22);
    panel.style.cssText = `position:absolute;left:${Math.round(bx)}px;top:${Math.round(by)}px;width:${Math.round(bw)}px;` +
      `box-sizing:border-box;padding:${padP}px ${padP}px ${Math.round(padP * 0.8)}px;border-radius:${px(22, 14)}px;` +
      `background:${DATA.look.surface};background:color-mix(in srgb, ${DATA.look.surface} 62%, transparent);` +
      `color:${DATA.look.ink_primary};opacity:${p};`;
    const title = document.createElement("div");
    renderMathText(title, el.concept_card.title || "", false);
    title.style.cssText = `font-size:${px(40, 26)}px;font-weight:700;line-height:1.15;margin-bottom:${px(22, 14)}px;color:${DATA.look.ink_primary};`;
    panel.appendChild(title);
    const rows = [];
    const hasActually = steps.some((s, j) => j < shown && /^Actually:/i.test(String(s).trim()));
    steps.forEach((txt, i) => {
      if (i >= shown) return;
      const tTrim = String(txt).trim();
      const isMythStruck = hasActually && /^Myth:/i.test(tTrim);
      const isActually = /^Actually:/i.test(tTrim);
      const row = document.createElement("div");
      const current = i === shown - 1;
      row.style.cssText = `display:flex;align-items:baseline;gap:${px(14, 10)}px;margin:${px(12, 8)}px 0;opacity:${isMythStruck ? 0.42 : (current || isActually ? 1 : 0.5)};`;
      const dot = document.createElement("span");
      const dotColor = isActually ? DATA.look.success : (isMythStruck ? DATA.look.danger : (current ? el.color : DATA.look.ink_muted));
      dot.style.cssText = `flex:0 0 auto;width:${px(10, 7)}px;height:${px(10, 7)}px;border-radius:50%;background:${dotColor};transform:translateY(-${px(4, 3)}px);`;
      const body = document.createElement("span");
      body.style.cssText = `flex:1 1 auto;min-width:0;white-space:nowrap;font-size:${px(34, 22)}px;line-height:1.3;` +
        (isMythStruck ? `text-decoration:line-through;color:${DATA.look.ink_muted};` : "") +
        (isActually ? `font-weight:700;color:${DATA.look.ink_primary};` : "");
      const formula = String(txt).includes("$") || (MATH_LINE.test(txt) && (String(txt).match(/[A-Za-z]{4,}/g) || []).length <= 3);
      body.dataset.formula = formula ? "1" : "0";
      if (!formula) body.style.whiteSpace = "normal";
      renderMathText(body, txt, formula);
      row.appendChild(dot); row.appendChild(body);
      panel.appendChild(row); rows.push(body);
    });
    overlay.appendChild(panel);
    const minFs = px(24, 17);
    for (const body of rows) {
      let fs = px(34, 22);
      if (body.dataset.formula !== "1") continue;
      while (body.scrollWidth > body.clientWidth + 1 && fs > minFs) { fs -= 1; body.style.fontSize = fs + "px"; }
      if (body.scrollWidth > body.clientWidth + 1) body.style.whiteSpace = "normal";
    }
    let guard = 0;
    while (panel.offsetHeight > bh && guard++ < 12) {
      for (const body of rows) body.style.fontSize = Math.max(minFs, parseFloat(body.style.fontSize || px(34, 22)) - 2) + "px";
    }
    panel.style.top = Math.round(by + Math.max(0, (bh - panel.offsetHeight) * 0.5)) + "px";
  }

  function renderConceptCardSvgElement(svgTarget, el, bx, by, bw, bh, t, p) {
    const g = svgEl("g", { opacity: p, "data-hf-elem": el.id, "data-hf-role": "panel" });
    const cw = Math.min(bw * 0.96, 1580);
    const ctx = document.createElement("canvas").getContext("2d");
    const family = getComputedStyle(svgTarget).fontFamily;
    const measure = (text, size, weight) => {
      ctx.font = weight + " " + size + "px " + family;
      return ctx.measureText(text).width;
    };
    const pad = Math.max(16, Math.min(36, cw * 0.045));
    const available = cw - 2 * pad;
    function wrap(text, size, weight) {
      const lines = [];
      let line = "";
      for (const word of String(text).trim().split(/\s+/)) {
        if (!word) continue;
        if (measure(word, size, weight) > available) return null;
        const candidate = line ? line + " " + word : word;
        if (line && measure(candidate, size, weight) > available) {
          lines.push(line); line = word;
        } else { line = candidate; }
      }
      if (line) lines.push(line);
      return lines;
    }
    let fit = null;
    for (let body = Math.max(24, Math.min(46, Math.floor(cw / 17))); body >= 20; body -= 2) {
      const head = Math.round(body * 1.18);
      const header = wrap(el.concept_card.title || "", head, 700);
      const practice = el.concept_card.mode === "practice";
      const isKey = (i) => /^(Answer|Exact|Result|Final)/i.test((el.concept_card.steps || [])[i] || "");
      const wrapped = (el.concept_card.steps || []).map((v, i) => wrap(practice ? v : (i + 1) + ". " + v, body, isKey(i) ? 700 : 500));
      if (!header || wrapped.some(v => v === null)) continue;
      const rows = wrapped.flatMap((lines, i) => lines.map((line, j) => ({ line, choice: practice && i > 0, first: j === 0, key: isKey(i), step: i })));
      const headH = head * 1.24, rowH = body * 1.30;
      const cardH = 2 * pad + header.length * headH + (rows.length ? 12 : 0) + rows.length * rowH + rows.filter(r => r.choice && r.first).length * 8;
      if (cardH <= bh * 0.90) {
        fit = { body, head, header, rows, headH, rowH, cardH };
        break;
      }
    }
    if (!fit) throw new Error("Concept card cannot fit readable text; split the explanation.");
    const cx0 = bx + (bw - cw) * 0.5;
    const isBottomStack = (el.panel_slot === "bottom") || (DATA.height > DATA.width && by > DATA.height * 0.42);
    const cy0 = isBottomStack ? by + (bh - fit.cardH) * 0.30 : by + (bh - fit.cardH) * 0.5;
    g.appendChild(svgEl("rect", { x: cx0, y: cy0, width: cw, height: fit.cardH, rx: 18, fill: DATA.look.surface, stroke: el.color, "stroke-width": 2.0 }));
    let y = cy0 + pad;
    fit.header.forEach(ln => {
      const txt = svgEl("text", { x: cx0 + pad, y: y + fit.head, fill: el.color, "font-size": fit.head, "font-weight": "700" });
      txt.textContent = ln; g.appendChild(txt); y += fit.headH;
    });
    if (fit.rows.length) g.appendChild(svgEl("line", { x1: cx0 + pad, x2: cx0 + cw - pad, y1: y + 3, y2: y + 3, stroke: DATA.look.grid_line, "stroke-opacity": 0.65 }));
    y += fit.rows.length ? 12 : 0;
    const shown = el.step_times ? el.step_times.filter(at => t >= at).length : Infinity;
    fit.rows.forEach(row => {
      if (row.choice && row.first) y += 8;
      if (row.step < shown) {
        if (el.step_times && row.step === shown - 1) g.appendChild(svgEl("rect", { x: cx0 + pad - 7, y: y + 1, width: available + 14, height: fit.rowH, rx: 7, fill: el.color, "fill-opacity": 0.10 }));
        const color = row.key ? el.color : DATA.look.ink_primary, weight = row.key ? "700" : "500";
        const frac = row.key ? row.line.match(/^(.*?)([−-]?\d+)\/(\d+)$/) : null;
        const prefix = frac ? frac[1] : "";
        const fw = frac ? Math.max(measure(frac[2], fit.body * 0.58, weight), measure(frac[3], fit.body * 0.58, weight)) + 8 : 0;
        if (frac && measure(prefix, fit.body, weight) + fw <= available) {
          const left = cx0 + pad + measure(prefix, fit.body, weight);
          const t0 = svgEl("text", { x: cx0 + pad, y: y + fit.body, fill: color, "font-size": fit.body, "font-weight": weight });
          t0.textContent = prefix; g.appendChild(t0);
          const top = svgEl("text", { x: left + fw / 2, y: y + fit.body * 0.56, fill: color, "font-size": fit.body * 0.58, "font-weight": weight, "text-anchor": "middle" });
          const bottom = svgEl("text", { x: left + fw / 2, y: y + fit.body * 1.22, fill: color, "font-size": fit.body * 0.58, "font-weight": weight, "text-anchor": "middle" });
          top.textContent = frac[2]; bottom.textContent = frac[3]; g.appendChild(top);
          g.appendChild(svgEl("line", { x1: left + 1, x2: left + fw - 1, y1: y + fit.body * 0.67, y2: y + fit.body * 0.67, stroke: color, "stroke-width": 1.6 }));
          g.appendChild(bottom);
        } else {
          const txt = svgEl("text", { x: cx0 + pad, y: y + fit.body, fill: color, "font-size": fit.body, "font-weight": weight });
          txt.textContent = row.line; g.appendChild(txt);
        }
      }
      y += fit.rowH;
    });
    svgTarget.appendChild(g);
  }

  function renderAtTime(t) {
    __vtimeMs = t * 1000.0;
    layers.innerHTML = "";
    overlay.innerHTML = "";
    labelSlots = [];
    if (svgStage) svgStage.setAttribute("viewBox", cameraViewBoxAt(t));

    const { activeBeat } = activeBeatAt(t);
    const activeCue = activeCueAt(t);
    renderCaptions(t, activeBeat, activeCue);

    const enterDur = DATA.motion.enter_s || 0.45;
    for (const el of DATA.elements) {
      if (t < el.show_at || t >= el.hide_at) continue;
      const elEnter = el.trace_s || enterDur;
      const p = clamp01(easeOutExpo((t - el.show_at) / elEnter));
      const [bx, by, bw, bh] = el.box;
      let tx = 0, ty = 0, rot = 0, scF = 1;
      if (el.transforms && el.transforms.length) {
        for (const tr of el.transforms) {
          if (t < tr.t0) continue;
          const tp = clamp01(easeInOutCubic((t - tr.t0) / Math.max(0.15, tr.t1 - tr.t0)));
          tx += (tr.dx_px || 0) * tp;
          ty += (tr.dy_px || 0) * tp;
          rot += -(tr.angle_deg || 0) * tp;
          if (tr.op === "scale" || tr.op === "zoom") scF *= 1 + ((tr.scale || 1) - 1) * tp;
        }
      }
      const cxEl = bx + bw * 0.5, cyEl = by + bh * 0.5;
      const hasTx = Math.abs(tx) > 0.05 || Math.abs(ty) > 0.05 || Math.abs(rot) > 0.05 || Math.abs(scF - 1) > 0.002;
      const svgTarget = hasTx
        ? svgEl("g", { transform: `translate(${tx.toFixed(2)},${ty.toFixed(2)}) translate(${cxEl.toFixed(1)},${cyEl.toFixed(1)}) rotate(${rot.toFixed(2)}) scale(${scF.toFixed(4)}) translate(${(-cxEl).toFixed(1)},${(-cyEl).toFixed(1)})` })
        : layers;
      if (hasTx) layers.appendChild(svgTarget);

      if (el.kind === "axes" && el.axes) renderAxesElement(svgTarget, el, bx, by, bw, bh, p);
      else if ((el.kind === "function_plot" || el.kind === "parametric_curve" || el.kind === "waveform" || el.kind === "data_series") && el.polyline && el.polyline.length > 1) renderCurveElement(svgTarget, el, t, p);
      else if (el.kind === "band" && el.band && el.band.length >= 4) svgTarget.appendChild(svgEl("polygon", { points: el.band.map(q => q.join(",")).join(" "), fill: el.color, "fill-opacity": 0.46 * p, "fill-rule": "evenodd", stroke: "none", "data-hf-elem": el.id }));
      else if ((el.kind === "polygon" || el.kind === "probability_region") && el.polygon && el.polygon.length >= 3) svgTarget.appendChild(svgEl("polygon", { points: el.polygon.map(pt => `${pt[0]},${pt[1]}`).join(" "), fill: el.color, "fill-opacity": 0.30 * p, stroke: el.color, "stroke-width": 3, opacity: p, "data-hf-elem": el.id }));
      else if (el.kind === "circle" && el.circle) svgTarget.appendChild(svgEl("circle", { cx: el.circle.cx, cy: el.circle.cy, r: el.circle.r * p, fill: "none", stroke: el.color, "stroke-width": 3.2, opacity: p, "data-hf-elem": el.id }));
      else if (el.kind === "point" && el.point) renderPointElement(svgTarget, el, bx, by, bw, t, el.trace_s || enterDur);
      else if ((el.kind === "vector" || el.kind === "line") && el.segment) {
        const swi = sweepIdxFor(el, t);
        const segX1 = (swi >= 0 && el.sweep_frames_px[swi]?.vec_start_px?.length >= 2) ? el.sweep_frames_px[swi].vec_start_px[0] : el.segment.x1;
        const segY1 = (swi >= 0 && el.sweep_frames_px[swi]?.vec_start_px?.length >= 2) ? el.sweep_frames_px[swi].vec_start_px[1] : el.segment.y1;
        const tgtX2 = (swi >= 0 && el.sweep_frames_px[swi]?.vec_end_px?.length >= 2) ? el.sweep_frames_px[swi].vec_end_px[0] : el.segment.x2;
        const tgtY2 = (swi >= 0 && el.sweep_frames_px[swi]?.vec_end_px?.length >= 2) ? el.sweep_frames_px[swi].vec_end_px[1] : el.segment.y2;
        const x2 = swi >= 0 ? tgtX2 : (segX1 + (tgtX2 - segX1) * p), y2 = swi >= 0 ? tgtY2 : (segY1 + (tgtY2 - segY1) * p);
        const attrs = { x1: segX1, y1: segY1, x2: x2, y2: y2, stroke: el.color, "stroke-width": 4.0, "data-hf-elem": el.id };
        if (el.segment.style === "dashed") attrs["stroke-dasharray"] = "9 6";
        if (el.segment.arrow && Math.hypot(x2 - segX1, y2 - segY1) > 10) attrs["marker-end"] = "url(#hf-arrow)";
        svgTarget.appendChild(svgEl("line", attrs));
      } else if (el.kind === "rectangle_set" && el.sweep_frames_px) {
        const g = svgEl("g", { opacity: p, "data-hf-elem": el.id });
        const i = Math.max(0, sweepIdxFor(el, t));
        (el.sweep_frames_px[i].rectangles_px || []).forEach((r, j) => {
          g.appendChild(svgEl("rect", { x: r[0], y: r[1], width: r[2], height: r[3], fill: el.color, "fill-opacity": 0.26, stroke: el.color, "stroke-width": 1.8, "data-hf-rect": j }));
        });
        svgTarget.appendChild(g);
      } else if (el.kind === "bar_chart" && el.bars) renderBarChartElement(svgTarget, el, bx, by, bw, bh, t, p);
      else if (el.kind === "heatmap" && el.heatmap) renderHeatmapElement(svgTarget, el, bx, by, bw, bh, t, p);
      else if (el.kind === "vector_field" && el.field_arrows) {
        const g = svgEl("g", { opacity: p * 0.85, "data-hf-elem": el.id });
        for (const a of el.field_arrows) g.appendChild(svgEl("line", { x1: a[0], y1: a[1], x2: a[2], y2: a[3], stroke: el.color, "stroke-width": 2, "marker-end": "url(#hf-arrow)" }));
        svgTarget.appendChild(g);
      } else if (el.kind === "mechanical_body" && el.mech) renderMechanicalBodyElement(svgTarget, el, t, p);
      else if (el.kind === "graph_network" && el.network) renderGraphNetworkElement(svgTarget, el, t, p);
      else if (el.kind === "particle_system" && el.particles) {
        const g = svgEl("g", { opacity: p, "data-hf-elem": el.id });
        for (const pt of el.particles) g.appendChild(svgEl("circle", { cx: pt[0], cy: pt[1], r: 4.5, fill: el.color }));
        svgTarget.appendChild(g);
      } else if (el.kind === "number_line" && el.number_line) renderNumberLineElement(svgTarget, el, bx, by, bw, bh, t, p);
      else if (el.kind === "fraction_bar" && el.frac_bar) renderFractionBarElement(svgTarget, el, bx, by, bw, bh, t, p);
      else if (el.kind === "fraction_circle" && el.frac_circle) renderFractionCircleElement(svgTarget, el, bx, by, bw, bh, t, p);
      else if (el.kind === "array_grid" && el.array_grid) renderArrayGridElement(svgTarget, el, bx, by, bw, bh, t, p);
      else if (el.kind === "counting_group" && el.counting_group) renderCountingGroupElement(svgTarget, el, bx, by, bw, bh, t, p);
      else if (el.kind === "equation_balance" && el.eq_balance) renderEquationBalanceElement(svgTarget, el, bx, by, bw, bh, t, p);
      else if (el.kind === "concept_card" && el.concept_card && el.concept_card.mode === "panel") renderConceptCardPanelElement(el, bx, by, bw, bh, t, p);
      else if (el.kind === "concept_card" && el.concept_card) renderConceptCardSvgElement(svgTarget, el, bx, by, bw, bh, t, p);
      else if (el.kind === "equation") {
        const card = document.createElement("div");
        card.className = "hf-eq-card";
        card.setAttribute("data-hf-elem", el.id);
        card.style.opacity = String(p);
        const inner = document.createElement("div");
        inner.className = el.card ? "hf-eq-inner" : "hf-eq-bare";
        if (el.card) inner.style.borderColor = el.color;
        else inner.style.color = el.color;
        if (window.katex && el.tex) {
          try { window.katex.render(String(el.tex), inner, { throwOnError: false, displayMode: false }); }
          catch (_e) { inner.textContent = el.eq_text || el.label; }
        } else {
          inner.textContent = el.eq_text || el.label;
        }
        card.appendChild(inner);
        overlay.appendChild(card);
        const availW = Math.max(200, (DATA.eq_box ? DATA.eq_box[2] : DATA.width * 0.85) - 32);
        const rectInner = inner.getBoundingClientRect();
        if (rectInner.width > availW) inner.style.transform = `scale(${Math.max(0.55, availW / rectInner.width).toFixed(3)})`;
      } else if (el.kind === "matrix" && el.matrix) {
        const mat = document.createElement("div");
        mat.className = "hf-matrix";
        mat.setAttribute("data-hf-elem", el.id);
        mat.style.opacity = String(p);
        const cols = el.matrix[0] ? el.matrix[0].length : 2;
        mat.style.gridTemplateColumns = `repeat(${cols}, auto)`;
        mat.style.left = `${Math.round(bx + bw * 0.28)}px`;
        mat.style.top = `${Math.round(by + bh * 0.30)}px`;
        for (const r of el.matrix) for (const c of r) { const cell = document.createElement("span"); cell.textContent = String(c); mat.appendChild(cell); }
        overlay.appendChild(mat);
      } else if (el.kind === "table") {
        const tbl = document.createElement("table");
        tbl.className = "hf-table";
        tbl.setAttribute("data-hf-elem", el.id);
        tbl.style.opacity = String(p);
        tbl.style.left = `${Math.round(bx + bw * 0.5)}px`;
        tbl.style.top = `${Math.round(by + bh * 0.48)}px`;
        tbl.style.transform = "translate(-50%, -50%)";
        if (el.headers && el.headers.length) {
          const tr = document.createElement("tr");
          for (const h of el.headers) { const th = document.createElement("th"); th.textContent = h; tr.appendChild(th); }
          tbl.appendChild(tr);
        }
        for (const row of (el.rows || [])) {
          const tr = document.createElement("tr");
          for (const v of row) { const td = document.createElement("td"); td.textContent = v; tr.appendChild(td); }
          tbl.appendChild(tr);
        }
        overlay.appendChild(tbl);
      } else if (el.kind === "annotation" && el.text_pos) {
        const swi = sweepIdxFor(el, t);
        const annLabel = (swi >= 0 && el.sweep_frames_px[swi]?.label) ? el.sweep_frames_px[swi].label : (el.text || el.label);
        const isReadout = annLabel.includes("=") || annLabel.includes("|");
        const fsAnn = isReadout ? Math.max(20, DATA.typo.body_px - 3) : DATA.typo.body_px;
        if (el.callout_target && el.callout_target.length === 2) {
          const fsC = px(28, 20);
          const tw = annLabel.length * fsC * 0.55, th = fsC * 1.2;
          const tx = el.text_pos[0], ty = el.text_pos[1], [gx, gy] = el.callout_target;
          const sx = Math.max(tx - tw / 2, Math.min(tx + tw / 2, gx));
          const sy = gy > ty ? ty + th * 0.35 : ty - th * 0.85;
          const gC = svgEl("g", { opacity: p, "data-hf-elem": el.id, "data-hf-role": "callout" });
          if (Math.hypot(gx - sx, gy - sy) > 14) {
            gC.appendChild(svgEl("line", { x1: sx, y1: sy, x2: gx + (sx - gx) * 0.08, y2: gy + (sy - gy) * 0.08, stroke: el.color, "stroke-width": px(3, 2.2), "marker-end": "url(#hf-arrow)" }));
          }
          gC.appendChild(svgEl("circle", { cx: gx, cy: gy, r: px(7, 5), fill: "none", stroke: el.color, "stroke-width": px(3, 2.2) }));
          const txt = svgEl("text", { x: tx, y: ty, fill: el.color, "font-size": fsC, "font-weight": "700", "text-anchor": "middle", "paint-order": "stroke", stroke: DATA.look.ground, "stroke-width": px(6, 4) });
          txt.textContent = annLabel;
          gC.appendChild(txt);
          svgTarget.appendChild(gC);
        } else if (isReadout) {
          const rw = Math.min(DATA.width * 0.42, Math.max(220, annLabel.length * fsAnn * 0.56 + 28));
          const rh = fsAnn * 1.65;
          const gAnn = svgEl("g", { opacity: p, "data-hf-elem": el.id });
          gAnn.appendChild(svgEl("rect", { x: el.text_pos[0] - rw * 0.5, y: el.text_pos[1] - rh * 0.68, width: rw, height: rh, rx: 8, fill: DATA.look.surface, stroke: DATA.look.surface_border, "stroke-width": 1.2 }));
          const txt = svgEl("text", { x: el.text_pos[0], y: el.text_pos[1], fill: el.color, "font-size": fsAnn, "font-weight": "600", "text-anchor": "middle", "font-variant-numeric": "tabular-nums" });
          txt.textContent = annLabel;
          gAnn.appendChild(txt);
          svgTarget.appendChild(gAnn);
        } else {
          const txt = svgEl("text", { x: el.text_pos[0], y: el.text_pos[1], fill: el.color, "font-size": fsAnn, "font-weight": "700", "text-anchor": "middle", opacity: p, "data-hf-elem": el.id });
          txt.textContent = annLabel;
          svgTarget.appendChild(txt);
        }
      }
    }
    if (activeBeat && activeBeat.countdown_timer && activeBeat.speech_end && t >= activeBeat.speech_end && t < activeBeat.end) {
      const remS = Math.max(0.1, activeBeat.end - t).toFixed(1);
      const pill = document.createElement("div");
      const cdTop = DATA.height > DATA.width ? 72 : 24;
      pill.style.cssText = `position:absolute;top:${cdTop}px;right:48px;padding:10px 18px;border-radius:999px;background:${DATA.look.surface};border:2px solid ${DATA.look.accent_primary};color:${DATA.look.ink_primary};font-size:22px;font-weight:700;font-variant-numeric:tabular-nums;`;
      pill.textContent = `Pause & Think: ${remS}s`;
      overlay.appendChild(pill);
    }
  }

  window.__HF_SEMANTIC_SNAPSHOT = (ids) => {
    const found = new Map();
    for (const node of layers.querySelectorAll("[data-hf-elem]")) {
      const id = node.getAttribute("data-hf-elem");
      if (ids.includes(id)) found.set(id, node);
    }
    const result = {};
    for (const id of ids) {
      const el = DATA.elements.find(e => e.id === id);
      const node = found.get(id);
      if (!el || !node) { result[id] = { visible: false }; continue; }
      const rect = node.getBoundingClientRect();
      let opacity = 1;
      for (let n = node; n && n !== layers; n = n.parentElement) opacity *= Number(getComputedStyle(n).opacity);
      const observed = { visible: opacity > 0.75 && (rect.width > 0 || rect.height > 0) && getComputedStyle(node).visibility === "visible" };
      const num = (n, k) => n && n.hasAttribute(k) ? Number(n.getAttribute(k)) : null;
      const label = () => node.querySelector("text:last-child")?.textContent || "";
      if (el.kind === "number_line") {
        const dot = node.querySelector("circle");
        observed.cx = num(dot, "cx"); observed.label = label();
      } else if (el.kind === "counting_group") {
        observed.active = Array.from(node.children).filter(n => ["rect", "circle", "polygon"].includes(n.localName) && num(n, "opacity") === 1).length;
        observed.label = label();
      } else if (el.kind === "fraction_bar" || el.kind === "fraction_circle" || el.kind === "array_grid") {
        const parts = Array.from(node.children).filter(n => n.localName === (el.kind === "fraction_circle" ? "path" : "rect"));
        observed.parts = parts.length; observed.filled = parts.filter(n => n.getAttribute("fill") === el.color).length; observed.label = label();
      } else if (el.kind === "rectangle_set") {
        const rectangles = Array.from(node.querySelectorAll("[data-hf-rect]"));
        observed.rectangle_count = rectangles.length;
        for (const r of rectangles) {
          const i = r.getAttribute("data-hf-rect");
          for (const k of ["x", "y", "width", "height"]) observed["rect_" + i + "_" + k] = num(r, k);
        }
      } else if (el.kind === "bar_chart") {
        const bars = Array.from(node.querySelectorAll("[data-hf-bar]"));
        observed.bar_count = bars.length;
        observed.bar_highlight_indices = bars.filter(b => num(b, "stroke-width") >= 3 && b.getAttribute("stroke") !== "none").map(b => Number(b.getAttribute("data-hf-bar")));
        const reference = node.querySelector('[data-hf-bar-reference="line"]');
        observed.bar_reference_present = Boolean(reference);
        if (reference) {
          observed.bar_reference_y = num(reference, "y1");
          observed.bar_reference_y2 = num(reference, "y2");
          observed.bar_reference_label = node.querySelector('[data-hf-bar-reference="label"]')?.textContent || "";
        }
        for (const bar of bars) {
          const i = bar.getAttribute("data-hf-bar");
          observed["bar_height_" + i] = num(bar, "height");
          observed["bar_value_" + i] = node.querySelector('[data-hf-bar-value="' + i + '"]')?.textContent || "";
        }
      } else if (el.kind === "equation_balance") {
        for (const k of ["lhs", "rhs", "operation"]) observed[k] = node.querySelector('[data-hf-math="' + k + '"]')?.textContent || "";
      } else if (el.kind === "point") {
        observed.cx = num(node, "cx"); observed.cy = num(node, "cy");
      } else if (el.kind === "line" || el.kind === "vector") {
        for (const k of ["x1", "y1", "x2", "y2"]) observed[k] = num(node, k);
      } else if (el.kind === "heatmap") {
        const cells = Array.from(node.querySelectorAll("[data-hf-cell]"));
        observed.cell_count = cells.length;
        observed.cell_highlight_indices = cells.filter(c => c.getAttribute("data-hf-hl") === "1").map(c => Number(c.getAttribute("data-hf-cell")));
        for (const c of cells) observed["cell_value_" + c.getAttribute("data-hf-cell")] = c.getAttribute("data-hf-value") || "";
      } else if (el.kind === "graph_network") {
        const edges = Array.from(node.querySelectorAll("[data-hf-edge]"));
        observed.node_count = node.querySelectorAll("[data-hf-node]").length;
        observed.edge_highlight_indices = edges.filter(e => e.getAttribute("data-hf-hl") === "1").map(e => Number(e.getAttribute("data-hf-edge")));
      }
      result[id] = observed;
    }
    return result;
  };

  window.__HF_SEEK = (t) => {
    const ts = Number(t) || 0;
    prevSig = computeRenderSig(ts);
    renderAtTime(ts);
    return true;
  };

  function renderMechanicalBodyElement(svgTarget, el, t, p) {
    const swiM = sweepIdxFor(el, t);
    const bodyPt = (swiM >= 0 && el.sweep_frames_px[swiM] && el.sweep_frames_px[swiM].body_px && el.sweep_frames_px[swiM].body_px.length >= 2)
      ? el.sweep_frames_px[swiM].body_px
      : el.mech.body_px;
    const ancPt = el.mech.anchor_px;
    const ck = el.mech.connector || "spring";
    const g = svgEl("g", { opacity: p, "data-hf-elem": el.id, "data-hf-role": "panel" });
    const dx = bodyPt[0] - ancPt[0], dy = bodyPt[1] - ancPt[1];
    const distM = Math.hypot(dx, dy) || 1;
    if (ck === "rod") {
      g.appendChild(svgEl("line", { x1: ancPt[0] - 42, y1: ancPt[1], x2: ancPt[0] + 42, y2: ancPt[1], stroke: DATA.look.ink_primary, "stroke-width": 4.5, "stroke-linecap": "round" }));
    } else {
      g.appendChild(svgEl("line", { x1: ancPt[0], y1: ancPt[1] - 46, x2: ancPt[0], y2: ancPt[1] + 54, stroke: DATA.look.ink_primary, "stroke-width": 4.5, "stroke-linecap": "round" }));
      for (let hi = -3; hi <= 3; hi++) {
        const hy = ancPt[1] + hi * 14;
        g.appendChild(svgEl("line", { x1: ancPt[0] - 12, y1: hy + 8, x2: ancPt[0], y2: hy, stroke: DATA.look.ink_muted, "stroke-width": 1.6 }));
      }
    }
    if (ck === "spring" || ck === "spring_damper") {
      const ux = dx / distM, uy = dy / distM, nx = -uy, ny = ux;
      const nCoils = 10;
      const ptsS = [`${ancPt[0]},${ancPt[1]}`, `${(ancPt[0] + dx * 0.08).toFixed(1)},${(ancPt[1] + dy * 0.08).toFixed(1)}`];
      for (let ci = 0; ci < nCoils; ci++) {
        const tc = 0.10 + 0.80 * (ci + 0.5) / nCoils;
        const sgn = ci % 2 === 0 ? 1 : -1;
        ptsS.push(`${(ancPt[0] + dx * tc + nx * sgn * 18).toFixed(1)},${(ancPt[1] + dy * tc + ny * sgn * 18).toFixed(1)}`);
      }
      ptsS.push(`${(ancPt[0] + dx * 0.92).toFixed(1)},${(ancPt[1] + dy * 0.92).toFixed(1)}`, `${bodyPt[0]},${bodyPt[1]}`);
      g.appendChild(svgEl("polyline", { points: ptsS.join(" "), fill: "none", stroke: DATA.look.ink_muted, "stroke-width": 3.4, "stroke-linejoin": "round" }));
    }
    if (ck === "damper" || ck === "spring_damper") {
      const offY = ck === "spring_damper" ? 30 : 0;
      const midX = ancPt[0] + dx * 0.50;
      g.appendChild(svgEl("line", { x1: ancPt[0], y1: ancPt[1] + offY, x2: midX, y2: ancPt[1] + offY + dy * 0.50, stroke: DATA.look.accent_secondary, "stroke-width": 3.2 }));
      g.appendChild(svgEl("rect", { x: midX - 20, y: ancPt[1] + offY + dy * 0.50 - 11, width: 40, height: 22, rx: 4, fill: DATA.look.surface, stroke: DATA.look.accent_secondary, "stroke-width": 2.6 }));
      g.appendChild(svgEl("line", { x1: midX, y1: ancPt[1] + offY + dy * 0.50, x2: bodyPt[0], y2: bodyPt[1] + offY, stroke: DATA.look.accent_secondary, "stroke-width": 3.0 }));
    }
    if (ck === "rod") {
      g.appendChild(svgEl("line", { x1: ancPt[0], y1: ancPt[1], x2: bodyPt[0], y2: bodyPt[1], stroke: DATA.look.ink_primary, "stroke-width": 3.4 }));
    }
    g.appendChild(svgEl("circle", { cx: ancPt[0], cy: ancPt[1], r: 7, fill: DATA.look.ink_primary }));
    if (ck === "rod") {
      g.appendChild(svgEl("circle", { cx: bodyPt[0], cy: bodyPt[1], r: 30, fill: el.color, stroke: DATA.look.ground, "stroke-width": 3 }));
    } else {
      g.appendChild(svgEl("rect", { x: bodyPt[0] - 36, y: bodyPt[1] - 32, width: 72, height: 64, rx: 10, fill: el.color, stroke: DATA.look.ground, "stroke-width": 3 }));
    }
    const massTxt = svgEl("text", { x: bodyPt[0], y: bodyPt[1] + 7, fill: DATA.look.ground, "font-size": 21, "font-weight": "700", "text-anchor": "middle" });
    massTxt.textContent = (el.label || "m").slice(0, 8);
    g.appendChild(massTxt);
    if (swiM >= 0 && el.sweep_frames_px[swiM] && el.sweep_frames_px[swiM].label) {
      const rd = svgEl("text", { x: bodyPt[0], y: bodyPt[1] + 54, fill: DATA.look.ink_primary, "font-size": 17, "font-weight": "600", "text-anchor": "middle", "font-variant-numeric": "tabular-nums" });
      rd.textContent = el.sweep_frames_px[swiM].label.split("|").pop().trim();
      g.appendChild(rd);
    }
    svgTarget.appendChild(g);
  }

  function renderGraphNetworkElement(svgTarget, el, t, p) {
    const g = svgEl("g", { opacity: p, "data-hf-elem": el.id });
    const ns = el.network.nodes || [];
    const swiNet = sweepIdxFor(el, t);
    const segNet = (el.sweep_segments || []).find(s => t >= s.t0 && t <= s.t1);
    const targetKf = segNet && el.sweep_frames_px && el.sweep_frames_px.length
      ? el.sweep_frames_px.reduce((best, k) => Math.abs(k.u - segNet.u1) < Math.abs(best.u - segNet.u1) ? k : best)
      : (swiNet >= 0 ? el.sweep_frames_px[swiNet] : null);
    const activeEdges = new Set((targetKf && targetKf.bar_highlight_indices) ? targetKf.bar_highlight_indices : []);
    const flowOp = (targetKf && targetKf.operation) ? targetKf.operation : "forward";
    const flowCol = flowOp === "backward" ? DATA.look.accent_highlight : DATA.look.accent_primary;
    const pulseFrac = segNet ? easeInOutCubic(clamp01((t - segNet.t0) / Math.max(0.15, segNet.t1 - segNet.t0))) : 1.0;
    const activeNodes = new Set();
    (el.network.edges || []).forEach((edge, eIdx) => {
      const si = parseInt(edge[0], 10), di = parseInt(edge[1], 10);
      if (!ns[si] || !ns[di]) return;
      const isHl = activeEdges.has(eIdx);
      if (isHl) { activeNodes.add(si); activeNodes.add(di); }
      const [x1, y1] = ns[si], [x2, y2] = ns[di];
      g.appendChild(svgEl("line", {
        x1, y1, x2, y2,
        stroke: isHl ? flowCol : DATA.look.accent_secondary,
        "stroke-width": isHl ? 4.2 : 2.2,
        "stroke-opacity": activeEdges.size && !isHl ? 0.35 : 0.92,
        "data-hf-edge": eIdx,
        "data-hf-hl": isHl ? 1 : 0,
      }));
      if (isHl) {
        const fFlow = flowOp === "backward" ? (1.0 - pulseFrac) : pulseFrac;
        const px = x1 + (x2 - x1) * fFlow;
        const py = y1 + (y2 - y1) * fFlow;
        g.appendChild(svgEl("circle", { cx: px, cy: py, r: 9, fill: flowCol, "fill-opacity": 0.28 }));
        g.appendChild(svgEl("circle", { cx: px, cy: py, r: 5.2, fill: flowCol, stroke: DATA.look.ground, "stroke-width": 1.6 }));
      }
    });
    const nodeVals = (targetKf && targetKf.bar_values && targetKf.bar_values.length === ns.length) ? targetKf.bar_values : null;
    ns.forEach((pt, idx) => {
      const isNodeHl = activeNodes.has(idx);
      if (isNodeHl) {
        g.appendChild(svgEl("circle", { cx: pt[0], cy: pt[1], r: 30, fill: "none", stroke: flowCol, "stroke-width": 2, "stroke-opacity": 0.45 }));
      }
      g.appendChild(svgEl("circle", {
        cx: pt[0], cy: pt[1], r: 24,
        fill: DATA.look.surface,
        stroke: isNodeHl ? flowCol : el.color,
        "stroke-width": isNodeHl ? 3.5 : 2.8,
        "data-hf-node": idx,
      }));
      const lbl = svgEl("text", { x: pt[0], y: pt[1] + 6, fill: DATA.look.ink_primary, "font-size": 18, "font-weight": "bold", "text-anchor": "middle" });
      lbl.textContent = (el.network.labels && el.network.labels[idx]) ? el.network.labels[idx] : `S${idx}`;
      g.appendChild(lbl);
      if (nodeVals && Number.isFinite(nodeVals[idx])) {
        const vTxt = svgEl("text", { x: pt[0], y: pt[1] + 42, fill: isNodeHl ? flowCol : DATA.look.ink_muted, "font-size": 15, "font-weight": "600", "text-anchor": "middle", "font-variant-numeric": "tabular-nums" });
        vTxt.textContent = Number(nodeVals[idx]).toFixed(2);
        g.appendChild(vTxt);
      }
    });
    svgTarget.appendChild(g);
  }

  function renderNumberLineElement(svgTarget, el, bx, by, bw, bh, t, p) {
    const g = svgEl("g", { opacity: p, "data-hf-elem": el.id });
    const cy = by + bh * 0.56;
    const nlX0 = bx + 28, nlX1 = bx + bw - 28;
    g.appendChild(svgEl("line", { x1: nlX0, y1: cy, x2: nlX1, y2: cy, stroke: el.color, "stroke-width": 3 }));
    const x0 = el.number_line.xr[0], x1 = el.number_line.xr[1];
    const spanN = x1 - x0;
    if (!(spanN > 0)) throw new Error("Invalid number-line range");
    const maxTicks = Math.max(2, Math.floor((nlX1 - nlX0) / 65));
    const rawStep = spanN / maxTicks;
    const pow = Math.pow(10, Math.floor(Math.log10(rawStep)));
    const stepN = ([1, 2, 5, 10].find(v => v * pow >= rawStep) || 10) * pow;
    const tickStep = Number.isInteger(x0) && Number.isInteger(x1) ? Math.max(1, Math.ceil(stepN)) : stepN;
    const firstTick = Math.ceil(x0 / tickStep) * tickStep;
    for (let j = 0; j <= maxTicks + 2; j++) {
      const v = firstTick + j * tickStep;
      if (v > x1 + 1e-9) break;
      const tx = nlX0 + (v - x0) / spanN * (nlX1 - nlX0);
      g.appendChild(svgEl("line", { x1: tx, y1: cy - 8, x2: tx, y2: cy + 8, stroke: el.color, "stroke-width": 2 }));
      const lbl = svgEl("text", { x: tx, y: cy + 32, fill: DATA.look.ink_muted, "font-size": 24, "text-anchor": "middle" });
      lbl.textContent = Number(v.toPrecision(8)).toString();
      g.appendChild(lbl);
    }
    const swiN = sweepIdxFor(el, t);
    if (swiN >= 0 && el.sweep_frames_px[swiN]) {
      const kfN = el.sweep_frames_px[swiN];
      const valX = Number(kfN.param);
      const fracN = (valX - x0) / Math.max(1e-6, x1 - x0);
      if (fracN < -1e-6 || fracN > 1 + 1e-6) throw new Error("Number-line state outside its declared range");
      const dotX = nlX0 + fracN * (nlX1 - nlX0);
      g.appendChild(svgEl("circle", { cx: dotX, cy: cy, r: 10, fill: DATA.look.accent_primary, stroke: DATA.look.ground, "stroke-width": 2.5 }));
      if (kfN.label) {
        const nLbl = svgEl("text", { x: dotX, y: cy - 22, fill: DATA.look.ink_primary, "font-size": 22, "font-weight": "700", "text-anchor": "middle" });
        const preferred = Math.min(42, Math.max(26, bw * 0.04));
        fitTeachingLabel(nLbl, kfN.label, bw * 0.88, preferred);
        teachingMeasure.font = "700 " + nLbl.getAttribute("font-size") + "px " + getComputedStyle(layers).fontFamily;
        const half = teachingMeasure.measureText(kfN.label).width / 2;
        nLbl.setAttribute("x", Math.max(bx + half + 8, Math.min(bx + bw - half - 8, dotX)));
        g.appendChild(nLbl);
      }
    }
    svgTarget.appendChild(g);
  }

  function renderFractionBarElement(svgTarget, el, bx, by, bw, bh, t, p) {
    const g = svgEl("g", { opacity: p, "data-hf-elem": el.id, "data-hf-role": "panel" });
    const swiF = sweepIdxFor(el, t);
    const kfF = (swiF >= 0 && el.sweep_frames_px[swiF]) ? el.sweep_frames_px[swiF] : null;
    const { num, den, sub, label, mode } = el.frac_bar;
    const wholeCount = el.frac_bar.wholes || 1;
    const dynSub = mode === "fill_count" ? sub : (kfF && kfF.param >= 1 ? Math.max(1, Math.round(kfF.param)) : sub);
    const dynLabel = (kfF && kfF.label) ? kfF.label : label;
    const barW = bw * 0.90;
    const gapY = Math.min(18, bh * 0.035);
    const barH = Math.min(150, (bh * 0.62 - (wholeCount - 1) * gapY) / wholeCount);
    if (!(barH > 0)) throw new Error("Fraction bars cannot fit their panel");
    const x0 = bx + (bw - barW) * 0.5;
    const y0 = by + (bh - (barH * wholeCount + gapY * (wholeCount - 1))) * 0.5;
    const partsPerWhole = den * dynSub;
    const totalParts = partsPerWhole * wholeCount;
    const filledParts = mode === "fill_count" && kfF ? Math.round(kfF.param) : num * dynSub;
    if (filledParts < 0 || filledParts > totalParts) throw new Error("Fraction fill outside represented whole(s)");
    const partW = barW / Math.max(1, partsPerWhole);
    const gapX = Math.min(3, partW * 0.12);
    for (let i = 0; i < totalParts; i++) {
      const isFilled = i < filledParts;
      const row = Math.floor(i / partsPerWhole), col = i % partsPerWhole;
      g.appendChild(svgEl("rect", {
        x: x0 + col * partW + gapX / 2, y: y0 + row * (barH + gapY),
        width: Math.max(0.5, partW - gapX), height: barH, rx: Math.min(4, partW * 0.08),
        fill: isFilled ? el.color : DATA.look.surface, stroke: DATA.look.ink_primary, "stroke-width": Math.min(2.2, partW * 0.16)
      }));
    }
    const lbl = svgEl("text", { x: bx + bw * 0.5, y: y0 - 18, fill: DATA.look.ink_primary, "font-size": 28, "font-weight": "700", "text-anchor": "middle" });
    lbl.textContent = dynLabel;
    g.appendChild(lbl);
    svgTarget.appendChild(g);
  }

  function renderFractionCircleElement(svgTarget, el, bx, by, bw, bh, t, p) {
    const g = svgEl("g", { opacity: p, "data-hf-elem": el.id, "data-hf-role": "panel" });
    const swiC = sweepIdxFor(el, t);
    const kfC = (swiC >= 0 && el.sweep_frames_px[swiC]) ? el.sweep_frames_px[swiC] : null;
    const { num, den, sub, label } = el.frac_circle;
    const dynSub = kfC && kfC.param >= 1 ? Math.max(1, Math.round(kfC.param)) : sub;
    const dynLabel = (kfC && kfC.label) ? kfC.label : label;
    const total = den * dynSub;
    const filled = num * dynSub;
    const cx = bx + bw * 0.5, cy = by + bh * 0.52;
    const rad = Math.min(bw * 0.42, bh * 0.38);
    for (let i = 0; i < total; i++) {
      const a0 = -Math.PI / 2 + (2 * Math.PI * i) / total;
      const a1 = -Math.PI / 2 + (2 * Math.PI * (i + 1)) / total;
      const x1 = cx + rad * Math.cos(a0), y1 = cy + rad * Math.sin(a0);
      const x2 = cx + rad * Math.cos(a1), y2 = cy + rad * Math.sin(a1);
      const largeArc = (a1 - a0) > Math.PI ? 1 : 0;
      const d = `M ${cx} ${cy} L ${x1.toFixed(1)} ${y1.toFixed(1)} A ${rad.toFixed(1)} ${rad.toFixed(1)} 0 ${largeArc} 1 ${x2.toFixed(1)} ${y2.toFixed(1)} Z`;
      g.appendChild(svgEl("path", { d: d, fill: i < filled ? el.color : DATA.look.surface, stroke: DATA.look.ink_primary, "stroke-width": 2.4 }));
    }
    const lbl = svgEl("text", { x: cx, y: cy - rad - 18, fill: DATA.look.ink_primary, "font-size": 28, "font-weight": "700", "text-anchor": "middle" });
    lbl.textContent = dynLabel;
    g.appendChild(lbl);
    svgTarget.appendChild(g);
  }

  function renderArrayGridElement(svgTarget, el, bx, by, bw, bh, t, p) {
    const g = svgEl("g", { opacity: p, "data-hf-elem": el.id, "data-hf-role": "panel" });
    const { rows, cols, count, label } = el.array_grid;
    const idxG = sweepIdxFor(el, t);
    const frameG = idxG >= 0 ? el.sweep_frames_px[idxG] : null;
    const countG = frameG ? Math.round(frameG.param) : count;
    const labelG = frameG && frameG.label ? frameG.label : label;
    if (countG < 0 || countG > rows * cols) throw new Error("Grid fill outside represented cells");
    const cell = Math.min(180, Math.min((bw * 0.94) / cols, (bh * 0.72) / rows));
    const gridW = cell * cols, gridH = cell * rows;
    const x0 = bx + (bw - gridW) * 0.5, y0 = by + (bh - gridH) * 0.52;
    let idx = 0;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const active = idx < countG;
        g.appendChild(svgEl("rect", {
          x: x0 + c * cell + Math.min(3, cell * 0.08), y: y0 + r * cell + Math.min(3, cell * 0.08),
          width: cell - 2 * Math.min(3, cell * 0.08), height: cell - 2 * Math.min(3, cell * 0.08),
          rx: Math.min(6, cell * 0.12), fill: active ? el.color : DATA.look.surface,
          stroke: DATA.look.ink_primary, "stroke-width": Math.min(1.8, cell * 0.09), opacity: active ? 0.92 : 0.45
        }));
        idx += 1;
      }
    }
    const lbl = svgEl("text", { x: bx + bw * 0.5, y: y0 - 16, fill: DATA.look.ink_primary, "font-size": 26, "font-weight": "700", "text-anchor": "middle" });
    fitTeachingLabel(lbl, labelG, bw * 0.94, Math.min(40, Math.max(26, bw * 0.043)));
    g.appendChild(lbl);
    svgTarget.appendChild(g);
  }

  function renderCountingGroupElement(svgTarget, el, bx, by, bw, bh, t, p) {
    const g = svgEl("g", { opacity: p, "data-hf-elem": el.id, "data-hf-role": "panel" });
    const swiG = sweepIdxFor(el, t);
    const kfG = (swiG >= 0 && el.sweep_frames_px[swiG]) ? el.sweep_frames_px[swiG] : null;
    const { count, group_size, icon, label } = el.counting_group;
    const activeCount = kfG ? Math.max(0, Math.min(count, Math.round(kfG.param))) : count;
    const dynLabel = (kfG && kfG.label) ? kfG.label : label;
    const cols = Math.min(group_size, Math.max(1, count));
    const rows = Math.max(1, Math.ceil(count / Math.max(1, group_size)));
    const step = Math.min(210, (bw * 0.94) / Math.max(1, cols), (bh * 0.72) / Math.max(1, rows));
    const rad = step * 0.40;
    const x0 = bx + (bw - cols * step) * 0.5 + step * 0.5;
    const y0 = by + (bh - rows * step) * 0.52 + step * 0.5;
    for (let i = 0; i < count; i++) {
      const r = Math.floor(i / group_size), c = i % group_size;
      const ix = x0 + c * step, iy = y0 + r * step;
      const opItem = i < activeCount ? 1.0 : 0.25;
      if (icon === "block") {
        g.appendChild(svgEl("rect", { x: ix - rad, y: iy - rad, width: rad * 2, height: rad * 2, rx: 8, fill: el.color, opacity: opItem, stroke: DATA.look.ink_primary, "stroke-width": 2.4 }));
      } else if (icon === "star") {
        const ptsS = [];
        for (let si = 0; si < 10; si++) {
          const sr = si % 2 === 0 ? rad * 1.15 : rad * 0.5;
          const sa = -Math.PI / 2 + (Math.PI * si) / 5;
          ptsS.push(`${(ix + sr * Math.cos(sa)).toFixed(1)},${(iy + sr * Math.sin(sa)).toFixed(1)}`);
        }
        g.appendChild(svgEl("polygon", { points: ptsS.join(" "), fill: el.color, opacity: opItem, stroke: DATA.look.ink_primary, "stroke-width": 2.0 }));
      } else {
        g.appendChild(svgEl("circle", { cx: ix, cy: iy, r: rad, fill: el.color, opacity: opItem, stroke: DATA.look.ground, "stroke-width": 2.4 }));
      }
    }
    const lbl = svgEl("text", { x: bx + bw * 0.5, y: y0 - step * 0.5 - 18, fill: DATA.look.ink_primary, "font-size": 28, "font-weight": "700", "text-anchor": "middle" });
    lbl.textContent = dynLabel;
    g.appendChild(lbl);
    svgTarget.appendChild(g);
  }

  function renderEquationBalanceElement(svgTarget, el, bx, by, bw, bh, t, p) {
    const g = svgEl("g", { opacity: p, "data-hf-elem": el.id, "data-hf-role": "panel" });
    const idx = sweepIdxFor(el, t);
    const frame = idx >= 0 ? el.sweep_frames_px[idx] : null;
    const lhs = frame && frame.lhs ? frame.lhs : el.eq_balance.lhs;
    const rhs = frame && frame.rhs ? frame.rhs : el.eq_balance.rhs;
    const pending = (el.sweep_segments || []).find(s => t >= s.t0 && t < s.t1);
    const nextFrame = pending ? el.sweep_frames_px.reduce((best, k) => Math.abs(k.u - pending.u1) < Math.abs(best.u - pending.u1) ? k : best) : null;
    const op = nextFrame && nextFrame.operation ? nextFrame.operation : (frame && frame.operation ? frame.operation : el.eq_balance.label);
    const cx = bx + bw * 0.5, baseY = by + bh * 0.77, beamY = by + bh * 0.56;
    const span = bw * 0.245, panW = bw * 0.40;
    const panH = Math.min(112, bh * 0.18);
    const font = Math.min(52, panH * 0.48);
    const ctx = document.createElement("canvas").getContext("2d");
    const family = getComputedStyle(svgTarget).fontFamily;
    function addText(txt, x, y, maxW, maxFont, role, color) {
      let size = maxFont;
      ctx.font = "700 " + size + "px " + family;
      while (ctx.measureText(txt).width > maxW && size > 18) {
        size -= 2; ctx.font = "700 " + size + "px " + family;
      }
      if (ctx.measureText(txt).width > maxW) throw new Error("Equation teaching text does not fit");
      const tEl = svgEl("text", { x, y, fill: color, "font-size": size, "font-weight": "700", "text-anchor": "middle", "data-hf-math": role });
      tEl.textContent = txt; g.appendChild(tEl);
    }
    addText(op, cx, by + bh * 0.22, bw * 0.86, Math.min(38, bh * 0.075), "operation", DATA.look.ink_primary);
    g.appendChild(svgEl("polygon", { points: [[cx - 36, baseY], [cx + 36, baseY], [cx, beamY + 8]].map(v => v.join(",")).join(" "), fill: DATA.look.accent_secondary }));
    g.appendChild(svgEl("line", { x1: cx - span, y1: beamY, x2: cx + span, y2: beamY, stroke: DATA.look.ink_primary, "stroke-width": 5, "stroke-linecap": "round" }));
    [[-span, lhs, "lhs"], [span, rhs, "rhs"]].forEach(([dx, txt, role]) => {
      const pxPos = cx + dx;
      g.appendChild(svgEl("rect", { x: pxPos - panW / 2, y: beamY - panH - 10, width: panW, height: panH, rx: 12, fill: DATA.look.surface, stroke: el.color, "stroke-width": 2.6 }));
      addText(txt, pxPos, beamY - panH / 2 + font * 0.25 - 10, panW * 0.88, font, role, DATA.look.ink_primary);
    });
    addText("=", cx, beamY - panH / 2 + font * 0.25 - 10, bw * 0.075, font, "equals", DATA.look.ink_muted);
    if (frame && idx > 0) addText("Same operation on both sides", cx, by + bh * 0.88, bw * 0.86, Math.min(28, bh * 0.06), "invariant", DATA.look.ink_muted);
    svgTarget.appendChild(g);
  }

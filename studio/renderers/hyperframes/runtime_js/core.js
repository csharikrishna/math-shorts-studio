  function clamp01(t) { return t < 0 ? 0 : (t > 1 ? 1 : t); }
  function easeOutExpo(t) { t = clamp01(t); return t >= 1 ? 1 : 1 - Math.pow(2, -10 * t); }
  function easeInOutCubic(t) { t = clamp01(t); return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2; }
  function springEval(t, enterS, zeta, stiffness) {
    if (t <= 0) return 0;
    const wn = Math.sqrt(Math.max(10, stiffness));
    const tau = t * (3.5 / Math.max(0.2, enterS));
    if (zeta < 0.99) {
      const wd = wn * Math.sqrt(1 - zeta * zeta);
      const env = Math.exp(-zeta * wn * tau);
      return 1 - env * (Math.cos(wd * tau) + (zeta * wn / wd) * Math.sin(wd * tau));
    }
    return easeOutExpo(t / Math.max(0.15, enterS));
  }

  let __vtimeMs = 0;
  if (window.performance && window.performance.now) {
    window.performance.now = () => __vtimeMs;
  }

  function svgEl(tag, attrs) {
    const el = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
    return el;
  }

  let prevSig = "";
  const svgStage = document.getElementById("svg-stage");

  function activeBeatAt(t) {
    let activeBeat = DATA.beats[DATA.beats.length - 1] || null;
    let activeIdx = Math.max(0, DATA.beats.length - 1);
    for (let i = 0; i < DATA.beats.length; i++) {
      if (t >= DATA.beats[i].start && t < DATA.beats[i].end) {
        activeBeat = DATA.beats[i];
        activeIdx = i;
        break;
      }
    }
    return { activeBeat, activeIdx };
  }

  function sweepUFor(el, t) {
    if (!el.sweep_frames_px || !el.sweep_frames_px.length) return -1;
    const segs = el.sweep_segments || [];
    if (segs.length) {
      let curU = segs[0].u0 !== undefined ? segs[0].u0 : (el.selected_u || 0);
      for (const s of segs) {
        if (t < s.t0) break;
        if (t >= s.t0 && t <= s.t1) {
          if (s.step_at_end) return clamp01(t >= s.t1 ? s.u1 : s.u0);
          const p = clamp01((t - s.t0) / Math.max(1e-6, s.t1 - s.t0));
          return clamp01(s.u0 + (s.u1 - s.u0) * p);
        }
        curU = s.u1;
      }
      return clamp01(curU);
    }
    if (el.sweep_t0 !== undefined && el.sweep_t1 !== undefined) {
      return clamp01((t - el.sweep_t0) / Math.max(0.25, el.sweep_t1 - el.sweep_t0));
    }
    return el.selected_u !== undefined ? clamp01(el.selected_u) : 0;
  }

  function sweepIdxFor(el, t) {
    const u = sweepUFor(el, t);
    if (u < 0 || !el.sweep_frames_px || !el.sweep_frames_px.length) return -1;
    if (el.semantic_sweep) {
      let best = 0;
      for (let i = 1; i < el.sweep_frames_px.length; i++) {
        if (Math.abs(el.sweep_frames_px[i].u - u) < Math.abs(el.sweep_frames_px[best].u - u)) best = i;
      }
      return best;
    }
    return Math.min(el.sweep_frames_px.length - 1, Math.round(u * (el.sweep_frames_px.length - 1)));
  }

  // Only animate true adjacent permutations. Keep the exact data values intact.
  function barSwapAt(el, t) {
    if (el.kind !== "bar_chart" || !el.semantic_sweep) return null;
    const frames = el.sweep_frames_px || [], u = sweepUFor(el, t);
    for (let k = 1; k < frames.length; k++) {
      const a = frames[k - 1], b = frames[k];
      if (!(a.u + 1e-7 < u && u < b.u - 1e-7)) continue;
      const av = a.bar_values || [], bv = b.bar_values || [];
      if (av.length !== bv.length || av.length !== el.bars.length ||
         a.bar_highlight_indices?.length || b.bar_highlight_indices?.length ||
         Number.isFinite(a.bar_reference_value) || Number.isFinite(b.bar_reference_value)) return null;
      const dif = av.map((v, i) => v !== bv[i] ? i : -1).filter(i => i >= 0);
      if (dif.length !== 2 || dif[1] !== dif[0] + 1 || av[dif[0]] !== bv[dif[1]] || av[dif[1]] !== bv[dif[0]]) return null;
      return { from: a, i: dif[0], j: dif[1], progress: easeInOutCubic((u - a.u) / (b.u - a.u)) };
    }
    return null;
  }

  function cameraViewBoxAt(t) {
    const zEvs = DATA.zoom_events || [];
    let vx = 0, vy = 0, vw = DATA.width, vh = DATA.height;
    for (const z of zEvs) {
      if (t >= z.t0 && t <= z.hold_end) {
        const p = clamp01(easeInOutCubic((t - z.t0) / Math.max(0.25, z.t1 - z.t0)));
        const sc = 1 + (z.scale - 1) * p;
        const nw = DATA.width / sc;
        const nh = DATA.height / sc;
        const cx = DATA.width * 0.5 + (z.cx - DATA.width * 0.5) * p;
        const cy = DATA.height * 0.5 + (z.cy - DATA.height * 0.5) * p;
        vx = Math.max(0, Math.min(DATA.width - nw, cx - nw * 0.5));
        vy = Math.max(0, Math.min(DATA.height - nh, cy - nh * 0.5));
        vw = nw;
        vh = nh;
      }
    }
    return `${vx.toFixed(1)} ${vy.toFixed(1)} ${vw.toFixed(1)} ${vh.toFixed(1)}`;
  }

  function activeCueAt(t) {
    if (!DATA.cues || !DATA.cues.length) return null;
    let chosen = null;
    for (const c of DATA.cues) {
      if (t + 1e-4 >= c.start && t <= c.end + 0.12) {
        chosen = c;
      }
    }
    return chosen;
  }

  function computeRenderSig(t) {
    const enterDur = DATA.motion.enter_s || 0.45;
    const { activeBeat, activeIdx } = activeBeatAt(t);
    const activeCue = activeCueAt(t);
    let capSig = String(activeIdx);
    if (DATA.caption_style !== "off" && activeCue) {
      const wStates = (activeCue.words || []).map(w => (t >= w.s && t <= w.e ? 1 : (t > w.e ? 2 : 0))).join("");
      capSig += `:${activeCue.cue_id}:${wStates}`;
    } else if (activeBeat && activeBeat.words && activeBeat.words.length > 0 && DATA.caption_style !== "off") {
      let activeWIdx = activeBeat.words.findIndex(w => t >= w.s && t <= w.e);
      if (activeWIdx < 0) {
        activeWIdx = Math.max(0, activeBeat.words.filter(w => t > w.e).length - 1);
      }
      const startIdx = Math.floor(activeWIdx / 6) * 6;
      const chunk = activeBeat.words.slice(startIdx, startIdx + 6);
      const wStates = chunk.map(w => (t >= w.s && t <= w.e ? 1 : (t > w.e ? 2 : 0))).join("");
      capSig += `:${startIdx}:${wStates}`;
    }
    const parts = [capSig];
    for (const el of DATA.elements) {
      if (t < el.show_at || t >= el.hide_at) continue;
      const elEnter = el.trace_s || enterDur;
      const p = clamp01(easeOutExpo((t - el.show_at) / elEnter));
      const qP = Math.round(p * 2000);
      let extra = "";
      if (el.polyline && el.polyline.length > 1) {
        const swi = sweepIdxFor(el, t);
        extra = `:${Math.max(2, Math.floor(el.polyline.length * p))}:${swi}`;
      } else if (el.kind === "point" && el.sweep_frames_px && el.sweep_frames_px.length) {
        extra = `:sw${sweepIdxFor(el, t)}`;
      } else if ((el.kind === "vector" || el.kind === "line" || el.kind === "annotation" || el.kind === "mechanical_body" || el.kind === "bar_chart" || el.kind === "fraction_bar" || el.kind === "fraction_circle" || el.kind === "counting_group" || el.kind === "number_line" || el.kind === "array_grid" || el.kind === "equation_balance" || el.kind === "rectangle_set" || el.kind === "heatmap" || el.kind === "graph_network") && el.sweep_frames_px && el.sweep_frames_px.length) {
        extra = `:sw${sweepIdxFor(el, t)}`;
        if (el.kind === "graph_network" && el.sweep_segments && el.sweep_segments.length) {
          const segN = el.sweep_segments.find(s => t >= s.t0 && t <= s.t1);
          if (segN) extra += `:nph${Math.round(clamp01((t - segN.t0) / Math.max(0.15, segN.t1 - segN.t0)) * 30)}`;
        }
      } else if (el.kind === "point" && el.orbit && el.orbit.length > 1) {
        const oIdx = Math.min(el.orbit.length - 1, Math.floor((el.orbit.length - 1) * easeInOutCubic((t - el.show_at) / Math.max(0.5, el.hide_at - el.show_at))));
        const sQ = Math.round(springEval(t - el.show_at, elEnter, 0.72, 180) * 500);
        extra = `:${oIdx}:${sQ}`;
      } else if (el.kind === "point") {
        extra = `:${Math.round(springEval(t - el.show_at, elEnter, 0.72, 180) * 500)}`;
      }
      if (el.kind === "equation_balance" && el.sweep_segments) extra += ":pending" + el.sweep_segments.findIndex(s => t >= s.t0 && t < s.t1);
      if (el.step_times) extra += ":steps" + el.step_times.filter(at => t >= at).length;
      if (el.kind === "bar_chart") { const swap = barSwapAt(el, t); if (swap) extra += ":swap" + swap.i + ":" + swap.progress.toFixed(5); }
      // Transforms must participate in static-frame signatures; otherwise an animated
      // scale/translation can freeze after its initial entrance.
      for (const tr of el.transforms || []) {
        extra += ":tr" + (t < tr.t0 ? "-1" : clamp01(easeInOutCubic((t - tr.t0) / Math.max(0.15, tr.t1 - tr.t0))).toFixed(5));
      }
      parts.push(`${el.id}@${qP}${extra}`);
    }
    parts.push(cameraViewBoxAt(t));
    if (activeBeat && activeBeat.countdown_timer && activeBeat.speech_end && t >= activeBeat.speech_end && t < activeBeat.end) {
      parts.push(`cd:${Math.ceil(activeBeat.end - t)}`);
    }
    return parts.join("|");
  }

  // Fit a single mathematical label to its own panel. No silent ellipsis.
  const teachingMeasure = document.createElement("canvas").getContext("2d");
  const labelSizes = new Map();
  function fitTeachingLabel(node, text, maxWidth, preferred = 36) {
    const family = getComputedStyle(layers).fontFamily;
    const key = JSON.stringify([text, maxWidth, preferred, family]);
    let size = labelSizes.get(key);
    if (size === undefined) {
      size = preferred;
      teachingMeasure.font = "700 " + size + "px " + family;
      while (size > 18 && teachingMeasure.measureText(text).width > maxWidth) {
        size -= 1; teachingMeasure.font = "700 " + size + "px " + family;
      }
      if (teachingMeasure.measureText(text).width > maxWidth) throw new Error("Mathematical label does not fit its panel: " + text);
      if (labelSizes.size >= 2048) labelSizes.clear();
      labelSizes.set(key, size);
    }
    node.setAttribute("font-size", size);
    node.textContent = text;
  }

  // Type scale relative to a 1080-pixel short side (ticks 24, axis labels 28, panel body 34, titles 40).
  const TS = Math.min(DATA.width, DATA.height) / 1080;
  const px = (v, floor) => Math.round(Math.max(floor || 0, v * TS));
  let labelSlots = [];
  function placeLabel(x, y, w) {
    // Nudge a direct label upward until it clears earlier labels drawn this frame.
    let yy = y;
    const stepY = px(38, 28);
    for (let k = 0; k < 6; k++) {
      const hit = labelSlots.some(s => Math.abs(s.y - yy) < stepY && Math.abs(s.x - x) < (s.w + w) * 0.55 + 10);
      if (!hit) break;
      yy -= stepY;
    }
    labelSlots.push({ x, y: yy, w });
    return yy;
  }
  const MATH_LINE = /[=≈≤≥∑Σ∫√∂∇→←·×÷±]|[₀-₉ⁿ²³]|\^|_/;
  function renderMathText(node, text, mathFont) {
    // `$...$` segments are typeset by KaTeX; formula-like lines use the math font.
    const parts = String(text).split(/(\$[^$]+\$)/g);
    for (const part of parts) {
      if (!part) continue;
      const span = document.createElement("span");
      if (part.length > 2 && part.startsWith("$") && part.endsWith("$") && window.katex) {
        try { window.katex.render(part.slice(1, -1), span, { throwOnError: false, displayMode: false }); }
        catch (_e) { span.textContent = part.slice(1, -1); }
      } else {
        const SUB = /([A-Za-z0-9)\]])_(\{[^}]+\}|[A-Za-z0-9]+)/g;
        let last = 0, m;
        while ((m = SUB.exec(part)) !== null) {
          span.appendChild(document.createTextNode(part.slice(last, m.index) + m[1]));
          const sub = document.createElement("sub");
          sub.textContent = m[2].replace(/^\{|\}$/g, "");
          sub.style.fontSize = "0.72em";
          span.appendChild(sub);
          last = m.index + m[0].length;
        }
        span.appendChild(document.createTextNode(part.slice(last)));
        if (mathFont) span.style.fontFamily = "KaTeX_Main, 'Times New Roman', serif";
      }
      node.appendChild(span);
    }
  }

  function renderCaptions(t, activeBeat, activeCue) {
    if (DATA.caption_style !== "off" && activeBeat) {
      const showSp = !!(DATA.caption_preset && DATA.caption_preset.show_speaker_badge && activeBeat.speaker);
      if (showSp && activeBeat.speaker) {
        spBadge.style.display = "inline-block";
        spBadge.textContent = activeBeat.speaker.replace("_", " ");
      } else {
        spBadge.style.display = "none";
      }
      capText.innerHTML = "";
      if (activeCue && activeCue.lines && activeCue.lines.length > 0) {
        const cueWords = activeCue.words || [];
        let wPtr = 0;
        for (const lineStr of activeCue.lines) {
          const lineDiv = document.createElement("span");
          lineDiv.className = "cap-line";
          const lineToks = lineStr.split(/\s+/).filter(Boolean);
          for (let k = 0; k < lineToks.length; k++) {
            const tok = lineToks[k];
            const wObj = cueWords[wPtr] || null;
            if (wObj) wPtr += 1;
            const span = document.createElement("span");
            const SUB = /([A-Za-z0-9)\]])_(\{[^}]+\}|[A-Za-z0-9]+)/g;
            let lastSub = 0, mSub;
            while ((mSub = SUB.exec(tok)) !== null) {
              span.appendChild(document.createTextNode(tok.slice(lastSub, mSub.index) + mSub[1]));
              const subEl = document.createElement("sub");
              subEl.textContent = mSub[2].replace(/^\{|\}$/g, "");
              span.appendChild(subEl);
              lastSub = mSub.index + mSub[0].length;
            }
            span.appendChild(document.createTextNode(tok.slice(lastSub) + (k + 1 < lineToks.length ? " " : "")));
            if (wObj) {
              if (t >= wObj.s && t <= wObj.e) span.className = wObj.emph ? "word-active-emph" : "word-active";
              else if (t > wObj.e) span.className = wObj.emph ? "word-past-emph" : "word-past";
              else span.className = "word-future";
            } else {
              span.className = "word-past";
            }
            lineDiv.appendChild(span);
          }
          capText.appendChild(lineDiv);
        }
      } else {
        const prevCue = DATA.cues ? DATA.cues.find(c => c.beat_id === activeBeat.id && t > c.end && (t - c.end) <= 0.35) : null;
        if (prevCue && prevCue.lines && prevCue.lines.length > 0) {
          for (const lineStr of prevCue.lines) {
            const lineDiv = document.createElement("span");
            lineDiv.className = "cap-line word-past";
            lineDiv.textContent = lineStr;
            capText.appendChild(lineDiv);
          }
        } else {
          capText.style.display = "none";
        }
      }
      if (capText.childNodes.length > 0) {
        capText.style.display = "";
        capText.style.fontSize = "";
        const capStyle = getComputedStyle(capText);
        let capFs = parseFloat(capStyle.fontSize) || 40;
        const maxCapH = parseFloat(capStyle.maxHeight) || 9999;
        const minCapFs = Math.max(26, Math.round(capFs * 0.72));
        while ((capText.scrollHeight > maxCapH + 1 || capText.scrollWidth > capText.clientWidth + 1) && capFs > minCapFs) {
          capFs -= 2;
          capText.style.fontSize = capFs + "px";
        }
      }
    } else if (DATA.caption_style === "off") {
      spBadge.style.display = "none";
      capText.innerHTML = "";
    }
  }

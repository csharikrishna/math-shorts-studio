"""Deterministic JavaScript timeline & vector/DOM runtime for HyperFrames."""

from __future__ import annotations

from studio.renderers.hyperframes.audit import AUDIT_JS_SNIPPET


def build_runtime_js(payload_json: str) -> str:
    """Return deterministic offline SVG/HTML Motion runtime script block."""
    return f"""
(() => {{
  const DATA = {payload_json};
  const SVG_NS = "http://www.w3.org/2000/svg";
  const layers = document.getElementById("svg-layers");
  const overlay = document.getElementById("html-overlay");
  const spBadge = document.getElementById("speaker-badge");
  const capText = document.getElementById("caption-text");

  function clamp01(t) {{ return t < 0 ? 0 : (t > 1 ? 1 : t); }}
  function easeOutExpo(t) {{ t = clamp01(t); return t >= 1 ? 1 : 1 - Math.pow(2, -10 * t); }}
  function easeInOutCubic(t) {{ t = clamp01(t); return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2; }}
  function springEval(t, enterS, zeta, stiffness) {{
    if (t <= 0) return 0;
    const wn = Math.sqrt(Math.max(10, stiffness));
    const tau = t * (3.5 / Math.max(0.2, enterS));
    if (zeta < 0.99) {{
      const wd = wn * Math.sqrt(1 - zeta * zeta);
      const env = Math.exp(-zeta * wn * tau);
      return 1 - env * (Math.cos(wd * tau) + (zeta * wn / wd) * Math.sin(wd * tau));
    }}
    return easeOutExpo(t / Math.max(0.15, enterS));
  }}

  let __vtimeMs = 0;
  if (window.performance && window.performance.now) {{
    window.performance.now = () => __vtimeMs;
  }}

  function svgEl(tag, attrs) {{
    const el = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
    return el;
  }}

  let prevSig = "";
  const svgStage = document.getElementById("svg-stage");

  function activeBeatAt(t) {{
    let activeBeat = DATA.beats[DATA.beats.length - 1] || null;
    let activeIdx = Math.max(0, DATA.beats.length - 1);
    for (let i = 0; i < DATA.beats.length; i++) {{
      if (t >= DATA.beats[i].start && t < DATA.beats[i].end) {{
        activeBeat = DATA.beats[i];
        activeIdx = i;
        break;
      }}
    }}
    return {{ activeBeat, activeIdx }};
  }}

  function sweepUFor(el, t) {{
    if (!el.sweep_frames_px || !el.sweep_frames_px.length) return -1;
    const segs = el.sweep_segments || [];
    if (segs.length) {{
      let curU = segs[0].u0 !== undefined ? segs[0].u0 : (el.selected_u || 0);
      for (const s of segs) {{
        if (t < s.t0) break;
        if (t >= s.t0 && t <= s.t1) {{
          if (s.step_at_end) return clamp01(t >= s.t1 ? s.u1 : s.u0);
          const p = clamp01((t - s.t0) / Math.max(1e-6, s.t1 - s.t0));
          return clamp01(s.u0 + (s.u1 - s.u0) * p);
        }}
        curU = s.u1;
      }}
      return clamp01(curU);
    }}
    if (el.sweep_t0 !== undefined && el.sweep_t1 !== undefined) {{
      return clamp01((t - el.sweep_t0) / Math.max(0.25, el.sweep_t1 - el.sweep_t0));
    }}
    return el.selected_u !== undefined ? clamp01(el.selected_u) : 0;
  }}

  function sweepIdxFor(el, t) {{
    const u = sweepUFor(el, t);
    if (u < 0 || !el.sweep_frames_px || !el.sweep_frames_px.length) return -1;
    if (el.semantic_sweep) {{
      let best = 0;
      for (let i=1; i<el.sweep_frames_px.length; i++) {{
        if (Math.abs(el.sweep_frames_px[i].u-u) < Math.abs(el.sweep_frames_px[best].u-u)) best=i;
      }}
      return best;
    }}
    return Math.min(el.sweep_frames_px.length - 1, Math.round(u * (el.sweep_frames_px.length - 1)));
  }}

  // Only animate true adjacent permutations. Keep the exact data values intact.
  function barSwapAt(el,t) {{
    if(el.kind!=="bar_chart" || !el.semantic_sweep) return null;
    const frames=el.sweep_frames_px||[], u=sweepUFor(el,t);
    for(let k=1;k<frames.length;k++) {{
      const a=frames[k-1], b=frames[k];
      if(!(a.u+1e-7<u && u<b.u-1e-7)) continue;
      const av=a.bar_values||[], bv=b.bar_values||[];
      if(av.length!==bv.length || av.length!==el.bars.length ||
         a.bar_highlight_indices?.length || b.bar_highlight_indices?.length ||
         Number.isFinite(a.bar_reference_value)||Number.isFinite(b.bar_reference_value)) return null;
      const dif=av.map((v,i)=>v!==bv[i]?i:-1).filter(i=>i>=0);
      if(dif.length!==2 || dif[1]!==dif[0]+1 || av[dif[0]]!==bv[dif[1]] || av[dif[1]]!==bv[dif[0]]) return null;
      return {{from:a,i:dif[0],j:dif[1],progress:easeInOutCubic((u-a.u)/(b.u-a.u))}};
    }}
    return null;
  }}

  function cameraViewBoxAt(t) {{
    const zEvs = DATA.zoom_events || [];
    let vx = 0, vy = 0, vw = DATA.width, vh = DATA.height;
    for (const z of zEvs) {{
      if (t >= z.t0 && t <= z.hold_end) {{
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
      }}
    }}
    return `${{vx.toFixed(1)}} ${{vy.toFixed(1)}} ${{vw.toFixed(1)}} ${{vh.toFixed(1)}}`;
  }}

  function activeCueAt(t) {{
    if (!DATA.cues || !DATA.cues.length) return null;
    let chosen = null;
    for (const c of DATA.cues) {{
      if (t + 1e-4 >= c.start && t <= c.end + 0.12) {{
        chosen = c;
      }}
    }}
    return chosen;
  }}

  function computeRenderSig(t) {{
    const enterDur = DATA.motion.enter_s || 0.45;
    const {{ activeBeat, activeIdx }} = activeBeatAt(t);
    const activeCue = activeCueAt(t);
    let capSig = String(activeIdx);
    if (DATA.caption_style !== "off" && activeCue) {{
      const wStates = (activeCue.words || []).map(w => (t >= w.s && t <= w.e ? 1 : (t > w.e ? 2 : 0))).join("");
      capSig += `:${{activeCue.cue_id}}:${{wStates}}`;
    }} else if (activeBeat && activeBeat.words && activeBeat.words.length > 0 && DATA.caption_style !== "off") {{
      let activeWIdx = activeBeat.words.findIndex(w => t >= w.s && t <= w.e);
      if (activeWIdx < 0) {{
        activeWIdx = Math.max(0, activeBeat.words.filter(w => t > w.e).length - 1);
      }}
      const startIdx = Math.floor(activeWIdx / 6) * 6;
      const chunk = activeBeat.words.slice(startIdx, startIdx + 6);
      const wStates = chunk.map(w => (t >= w.s && t <= w.e ? 1 : (t > w.e ? 2 : 0))).join("");
      capSig += `:${{startIdx}}:${{wStates}}`;
    }}
    const parts = [capSig];
    for (const el of DATA.elements) {{
      if (t < el.show_at || t >= el.hide_at) continue;
      const p = clamp01(easeOutExpo((t - el.show_at) / enterDur));
      const qP = Math.round(p * 2000);
      let extra = "";
      if (el.polyline && el.polyline.length > 1) {{
        const swi = sweepIdxFor(el, t);
        extra = `:${{Math.max(2, Math.floor(el.polyline.length * p))}}:${{swi}}`;
      }} else if (el.kind === "point" && el.sweep_frames_px && el.sweep_frames_px.length) {{
        extra = `:sw${{sweepIdxFor(el, t)}}`;
      }} else if ((el.kind === "vector" || el.kind === "line" || el.kind === "annotation" || el.kind === "mechanical_body" || el.kind === "bar_chart" || el.kind === "fraction_bar" || el.kind === "fraction_circle" || el.kind === "counting_group" || el.kind === "number_line" || el.kind === "array_grid" || el.kind === "equation_balance" || el.kind === "rectangle_set" || el.kind === "heatmap" || el.kind === "graph_network") && el.sweep_frames_px && el.sweep_frames_px.length) {{
        extra = `:sw${{sweepIdxFor(el, t)}}`;
        if (el.kind === "graph_network" && el.sweep_segments && el.sweep_segments.length) {{
          const segN = el.sweep_segments.find(s => t >= s.t0 && t <= s.t1);
          if (segN) extra += `:nph${{Math.round(clamp01((t - segN.t0) / Math.max(0.15, segN.t1 - segN.t0)) * 30)}}`;
        }}
      }} else if (el.kind === "point" && el.orbit && el.orbit.length > 1) {{
        const oIdx = Math.min(el.orbit.length - 1, Math.floor((el.orbit.length - 1) * easeInOutCubic((t - el.show_at) / Math.max(0.5, el.hide_at - el.show_at))));
        const sQ = Math.round(springEval(t - el.show_at, enterDur, 0.72, 180) * 500);
        extra = `:${{oIdx}}:${{sQ}}`;
      }} else if (el.kind === "point") {{
        extra = `:${{Math.round(springEval(t - el.show_at, enterDur, 0.72, 180) * 500)}}`;
      }}
      if(el.kind==="equation_balance" && el.sweep_segments) extra += ":pending"+el.sweep_segments.findIndex(s=>t>=s.t0&&t<s.t1);
      if(el.step_times) extra += ":steps"+el.step_times.filter(at=>t>=at).length;
      if(el.kind==="bar_chart") {{ const swap=barSwapAt(el,t); if(swap) extra+=":swap"+swap.i+":"+swap.progress.toFixed(5); }}
      // Transforms must participate in static-frame signatures; otherwise an animated
      // scale/translation can freeze after its initial entrance.
      for(const tr of el.transforms || []) {{
        extra += ":tr" + (t < tr.t0 ? "-1" : clamp01(easeInOutCubic((t-tr.t0)/Math.max(.15,tr.t1-tr.t0))).toFixed(5));
      }}
      parts.push(`${{el.id}}@${{qP}}${{extra}}`);
    }}
    parts.push(cameraViewBoxAt(t));
    if (activeBeat && activeBeat.countdown_timer && activeBeat.speech_end && t >= activeBeat.speech_end && t < activeBeat.end) {{
      parts.push(`cd:${{Math.ceil(activeBeat.end - t)}}`);
    }}
    return parts.join("|");
  }}

  // Fit a single mathematical label to its own panel. No silent ellipsis.
  const teachingMeasure = document.createElement("canvas").getContext("2d");
  const labelSizes = new Map();
  function fitTeachingLabel(node, text, maxWidth, preferred=36) {{
    const family = getComputedStyle(layers).fontFamily;
    const key = JSON.stringify([text,maxWidth,preferred,family]);
    let size = labelSizes.get(key);
    if(size===undefined) {{
      size=preferred;
      teachingMeasure.font="700 "+size+"px "+family;
      while(size>18 && teachingMeasure.measureText(text).width>maxWidth) {{
        size-=1; teachingMeasure.font="700 "+size+"px "+family;
      }}
      if(teachingMeasure.measureText(text).width>maxWidth) throw new Error("Mathematical label does not fit its panel: "+text);
      if(labelSizes.size>=2048) labelSizes.clear();
      labelSizes.set(key,size);
    }}
    node.setAttribute("font-size",size);
    node.textContent=text;
  }}

  // Type scale relative to a 1080-pixel short side (ticks 24, axis labels 28, panel body 34, titles 40).
  const TS = Math.min(DATA.width, DATA.height) / 1080;
  const px = (v, floor) => Math.round(Math.max(floor || 0, v * TS));
  let labelSlots = [];
  function placeLabel(x, y, w) {{
    // Nudge a direct label upward until it clears earlier labels drawn this frame.
    let yy = y;
    for (let k = 0; k < 6; k++) {{
      const hit = labelSlots.some(s => Math.abs(s.y - yy) < px(30, 22) && Math.abs(s.x - x) < (s.w + w) * 0.5 + 8);
      if (!hit) break;
      yy -= px(32, 24);
    }}
    labelSlots.push({{ x, y: yy, w }});
    return yy;
  }}
  const MATH_LINE = /[=≈≤≥∑Σ∫√∂∇→←·×÷±]|[₀-₉ⁿ²³]|\\^|_/;
  function renderMathText(node, text, mathFont) {{
    // `$...$` segments are typeset by KaTeX; formula-like lines use the math font.
    const parts = String(text).split(/(\\$[^$]+\\$)/g);
    for (const part of parts) {{
      if (!part) continue;
      const span = document.createElement("span");
      if (part.length > 2 && part.startsWith("$") && part.endsWith("$") && window.katex) {{
        try {{ window.katex.render(part.slice(1, -1), span, {{ throwOnError: false, displayMode: false }}); }}
        catch (_e) {{ span.textContent = part.slice(1, -1); }}
      }} else {{
        const SUB = /([A-Za-z0-9)\\]])_(\\{{[^}}]+\\}}|[A-Za-z0-9]+)/g;
        let last = 0, m;
        while ((m = SUB.exec(part)) !== null) {{
          span.appendChild(document.createTextNode(part.slice(last, m.index) + m[1]));
          const sub = document.createElement("sub");
          sub.textContent = m[2].replace(/^\\{{|\\}}$/g, "");
          sub.style.fontSize = "0.72em";
          span.appendChild(sub);
          last = m.index + m[0].length;
        }}
        span.appendChild(document.createTextNode(part.slice(last)));
        if (mathFont) span.style.fontFamily = "KaTeX_Main, 'Times New Roman', serif";
      }}
      node.appendChild(span);
    }}
  }}

  function renderAtTime(t) {{
    __vtimeMs = t * 1000.0;
    layers.innerHTML = "";
    overlay.innerHTML = "";
    labelSlots = [];
    if (svgStage) svgStage.setAttribute("viewBox", cameraViewBoxAt(t));

    const {{ activeBeat }} = activeBeatAt(t);
    const activeCue = activeCueAt(t);
    if (DATA.caption_style !== "off" && activeBeat) {{
      const showSp = !!(DATA.caption_preset && DATA.caption_preset.show_speaker_badge && activeBeat.speaker);
      if (showSp && activeBeat.speaker) {{
        spBadge.style.display = "inline-block";
        spBadge.textContent = activeBeat.speaker.replace("_", " ");
      }} else {{
        spBadge.style.display = "none";
      }}
      capText.innerHTML = "";
      if (activeCue && activeCue.lines && activeCue.lines.length > 0) {{
        const cueWords = activeCue.words || [];
        let wPtr = 0;
        for (const lineStr of activeCue.lines) {{
          const lineDiv = document.createElement("span");
          lineDiv.className = "cap-line";
          const lineToks = lineStr.split(/\\s+/).filter(Boolean);
          for (let k = 0; k < lineToks.length; k++) {{
            const tok = lineToks[k];
            const wObj = cueWords[wPtr] || null;
            if (wObj) wPtr += 1;
            const span = document.createElement("span");
            span.textContent = tok + (k + 1 < lineToks.length ? " " : "");
            if (wObj) {{
              if (t >= wObj.s && t <= wObj.e) span.className = wObj.emph ? "word-active-emph" : "word-active";
              else if (t > wObj.e) span.className = wObj.emph ? "word-past-emph" : "word-past";
              else span.className = "word-future";
            }} else {{
              span.className = "word-past";
            }}
            lineDiv.appendChild(span);
          }}
          capText.appendChild(lineDiv);
        }}
      }} else {{
        const prevCue = DATA.cues ? DATA.cues.find(c => c.beat_id === activeBeat.id && t > c.end && (t - c.end) <= 0.35) : null;
        if (prevCue && prevCue.lines && prevCue.lines.length > 0) {{
          for (const lineStr of prevCue.lines) {{
            const lineDiv = document.createElement("span");
            lineDiv.className = "cap-line word-past";
            lineDiv.textContent = lineStr;
            capText.appendChild(lineDiv);
          }}
        }} else {{
          capText.style.display = "none";
        }}
      }}
      if (capText.childNodes.length > 0) {{
        capText.style.display = "";
        capText.style.fontSize = "";
        let capFs = parseFloat(getComputedStyle(capText).fontSize) || 40;
        while (capText.scrollHeight > capText.clientHeight + 1 && capFs > 26) {{
          capFs -= 2;
          capText.style.fontSize = capFs + "px";
        }}
      }}
    }} else if (DATA.caption_style === "off") {{
      spBadge.style.display = "none";
      capText.innerHTML = "";
    }}

    const enterDur = DATA.motion.enter_s || 0.45;
    for (const el of DATA.elements) {{
      if (t < el.show_at || t >= el.hide_at) continue;
      const p = clamp01(easeOutExpo((t - el.show_at) / enterDur));
      const [bx, by, bw, bh] = el.box;
      let tx = 0, ty = 0, rot = 0, scF = 1;
      if (el.transforms && el.transforms.length) {{
        for (const tr of el.transforms) {{
          if (t < tr.t0) continue;
          const tp = clamp01(easeInOutCubic((t - tr.t0) / Math.max(0.15, tr.t1 - tr.t0)));
          tx += (tr.dx_px || 0) * tp;
          ty += (tr.dy_px || 0) * tp;
          rot += -(tr.angle_deg || 0) * tp;
          if (tr.op === "scale" || tr.op === "zoom") {{
            scF *= 1 + ((tr.scale || 1) - 1) * tp;
          }}
        }}
      }}
      const cxEl = bx + bw * 0.5;
      const cyEl = by + bh * 0.5;
      const hasTx = Math.abs(tx) > 0.05 || Math.abs(ty) > 0.05 || Math.abs(rot) > 0.05 || Math.abs(scF - 1) > 0.002;
      const svgTarget = hasTx
        ? svgEl("g", {{ transform: `translate(${{tx.toFixed(2)}},${{ty.toFixed(2)}}) translate(${{cxEl.toFixed(1)}},${{cyEl.toFixed(1)}}) rotate(${{rot.toFixed(2)}}) scale(${{scF.toFixed(4)}}) translate(${{(-cxEl).toFixed(1)}},${{(-cyEl).toFixed(1)}})` }})
        : layers;
      if (hasTx) layers.appendChild(svgTarget);

      if (el.kind === "axes" && el.axes) {{
        const g = svgEl("g", {{ opacity: p, "data-hf-elem": el.id, "data-hf-role": "panel" }});
        g.appendChild(svgEl("rect", {{ x: bx, y: by, width: bw, height: bh, fill: DATA.look.surface, "fill-opacity": 0.10, stroke: "none", rx: 12 }}));
        const oxClamped = Math.max(bx, Math.min(bx + bw, el.axes.ox));
        const oyClamped = Math.max(by, Math.min(by + bh, el.axes.oy));
        const xr = el.axes.xr || [0, 1], yr = el.axes.yr || [0, 1];
        const xSpan = (xr[1] - xr[0]) || 1, ySpan = (yr[1] - yr[0]) || 1;
        const niceTicks = (lo, hi) => {{
          const span = hi - lo;
          if (!(span > 0) || !Number.isFinite(span)) return {{ ticks: [lo], step: 1 }};
          const cands = [];
          const basePow = Math.pow(10, Math.floor(Math.log10(span / 4)));
          for (const mul of [0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10]) {{
            const step = mul * basePow;
            const eps = step * 1e-6;
            const start = Math.ceil((lo - eps) / step) * step;
            const arr = [];
            for (let k = 0; k < 24; k++) {{
              const v = start + k * step;
              if (v > hi + eps) break;
              arr.push(Math.abs(v) < 1e-9 * Math.max(1, span) ? 0 : v);
            }}
            if (arr.length >= 2 && arr.length <= 12) cands.push({{ step, mul, ticks: arr }});
          }}
          const score = (c) => {{
            const pen = (c.mul === 0.25 || c.mul === 2.5) ? 0.35 : 0;
            const band = (c.ticks.length >= 3 && c.ticks.length <= 5) ? 0 : 10;
            return band + Math.abs(c.ticks.length - 3.5) + pen;
          }};
          cands.sort((a, b) => score(a) - score(b));
          return cands[0] || {{ ticks: [lo, hi], step: span }};
        }};
        const fmtTick = (v, step) => {{
          if (Math.abs(v) < 1e-9) return "0";
          const ls = Math.floor(Math.log10(Math.abs(step)) + 1e-9);
          let dec = Math.max(0, -ls);
          const scaled = Math.abs(step) * Math.pow(10, dec);
          if (Math.abs(scaled - Math.round(scaled)) > 0.05) dec = Math.min(6, dec + 1);
          dec = Math.min(6, dec);
          const s = v.toFixed(dec);
          return dec > 0 ? s.replace(/(\\.\\d*?[1-9])0+$/, "$1").replace(/\\.0+$/, "") : s;
        }};
        const xNice = niceTicks(xr[0], xr[1]);
        const yNice = niceTicks(yr[0], yr[1]);
        for (const xVal of xNice.ticks) {{
          const tx = bx + ((xVal - xr[0]) / xSpan) * bw;
          if (tx > bx + 2 && tx < bx + bw - 2) {{
            g.appendChild(svgEl("line", {{ x1: tx, y1: by, x2: tx, y2: by + bh, stroke: DATA.look.grid_line, "stroke-width": 1, "stroke-opacity": 0.22 }}));
          }}
          g.appendChild(svgEl("line", {{ x1: tx, y1: oyClamped - 4, x2: tx, y2: oyClamped + 4, stroke: DATA.look.ink_muted, "stroke-width": 1.5 }}));
          const xt = svgEl("text", {{ x: tx, y: by + bh + px(30, 22), fill: DATA.look.ink_muted, "font-size": px(24, 18), "text-anchor": "middle", "font-variant-numeric": "tabular-nums" }});
          xt.textContent = fmtTick(xVal, xNice.step);
          g.appendChild(xt);
        }}
        for (const yVal of yNice.ticks) {{
          const ty = by + bh - ((yVal - yr[0]) / ySpan) * bh;
          if (ty > by + 2 && ty < by + bh - 2) {{
            g.appendChild(svgEl("line", {{ x1: bx, y1: ty, x2: bx + bw, y2: ty, stroke: DATA.look.grid_line, "stroke-width": 1, "stroke-opacity": 0.22 }}));
          }}
          g.appendChild(svgEl("line", {{ x1: oxClamped - 4, y1: ty, x2: oxClamped + 4, y2: ty, stroke: DATA.look.ink_muted, "stroke-width": 1.5 }}));
          const yt = svgEl("text", {{ x: bx - px(10, 8), y: ty + px(8, 6), fill: DATA.look.ink_muted, "font-size": px(24, 18), "text-anchor": "end", "font-variant-numeric": "tabular-nums" }});
          yt.textContent = fmtTick(yVal, yNice.step);
          g.appendChild(yt);
        }}
        g.appendChild(svgEl("line", {{ x1: bx, y1: oyClamped, x2: bx + bw, y2: oyClamped, stroke: DATA.look.ink_muted, "stroke-width": 2.2, "marker-end":"url(#hf-axis-arrow)" }}));
        g.appendChild(svgEl("line", {{ x1: oxClamped, y1: by + bh, x2: oxClamped, y2: by, stroke: DATA.look.ink_muted, "stroke-width": 2.2, "marker-end":"url(#hf-axis-arrow)" }}));
        if (el.x_label) {{
          const xl = svgEl("text", {{ x: bx + bw, y: by + bh + px(64, 44), fill: DATA.look.ink_muted, "font-size": px(28, 20), "text-anchor": "end", "font-weight": "600", "font-style": "italic" }});
          xl.textContent = el.x_label;
          g.appendChild(xl);
        }}
        if (el.y_label) {{
          const yl = svgEl("text", {{ x: bx, y: Math.max(px(28, 20), by - px(14, 10)), fill: DATA.look.ink_muted, "font-size": px(28, 20), "text-anchor": "start", "font-weight": "600", "font-style": "italic" }});
          yl.textContent = el.y_label;
          g.appendChild(yl);
        }}
        if (el.legend_items && el.legend_items.length) {{
          el.legend_items.forEach((li, lIdx) => {{
            const lx = bx + bw - 8;
            const ly = Math.max(px(28, 22), by + px(30, 22) + lIdx * px(34, 26));
            const shp = li.shape || "dot";
            if (shp === "cross") {{
              const d = 5.2, cxL = lx - 8, cyL = ly - 5;
              g.appendChild(svgEl("line", {{ x1: cxL - d, y1: cyL - d, x2: cxL + d, y2: cyL + d, stroke: li.color, "stroke-width": 2.6, "stroke-linecap": "round" }}));
              g.appendChild(svgEl("line", {{ x1: cxL - d, y1: cyL + d, x2: cxL + d, y2: cyL - d, stroke: li.color, "stroke-width": 2.6, "stroke-linecap": "round" }}));
            }} else if (shp === "ring") {{
              g.appendChild(svgEl("circle", {{ cx: lx - 8, cy: ly - 5, r: 6.0, fill: DATA.look.ground, stroke: li.color, "stroke-width": 2.4 }}));
              g.appendChild(svgEl("circle", {{ cx: lx - 8, cy: ly - 5, r: 2.2, fill: li.color }}));
            }} else if (shp === "diamond") {{
              const cxL = lx - 8, cyL = ly - 5, d = 6.2;
              g.appendChild(svgEl("polygon", {{ points: `${{cxL}},${{cyL-d}} ${{cxL+d}},${{cyL}} ${{cxL}},${{cyL+d}} ${{cxL-d}},${{cyL}}`, fill: li.color }}));
            }} else {{
              g.appendChild(svgEl("circle", {{ cx: lx - 8, cy: ly - 5, r: 5.5, fill: li.color }}));
            }}
            const lt = svgEl("text", {{ x: lx - px(22, 18), y: ly, fill: DATA.look.ink_primary, "font-size": px(24, 18), "text-anchor": "end", "font-weight": "600" }});
            lt.textContent = li.label;
            g.appendChild(lt);
          }});
        }}
        svgTarget.appendChild(g);
      }} else if ((el.kind === "function_plot" || el.kind === "parametric_curve" || el.kind === "waveform" || el.kind === "data_series") && el.polyline && el.polyline.length > 1) {{
        const swi = sweepIdxFor(el, t);
        const activeLine = (swi >= 0 && el.sweep_frames_px[swi] && el.sweep_frames_px[swi].polyline_px && el.sweep_frames_px[swi].polyline_px.length > 1)
          ? el.sweep_frames_px[swi].polyline_px
          : el.polyline;
        const nVis = swi >= 0 ? activeLine.length : Math.max(2, Math.floor(activeLine.length * p));
        const ptsStr = activeLine.slice(0, nVis).map(pt => `${{pt[0]}},${{pt[1]}}`).join(" ");
        if(el.area_fill_px && p>.95) {{
          const id="hf-area-"+el.id;
          const def=svgEl("linearGradient",{{id,x1:"0%",y1:"0%",x2:"0%",y2:"100%"}});
          def.appendChild(svgEl("stop",{{offset:"0%","stop-color":el.color,"stop-opacity":.15}}));
          def.appendChild(svgEl("stop",{{offset:"100%","stop-color":el.color,"stop-opacity":.03}}));
          svgTarget.appendChild(def);
          svgTarget.appendChild(svgEl("polygon",{{points:el.area_fill_px.map(pt=>pt.join(",")).join(" "),fill:"url(#"+id+")",stroke:"none"}}));
        }}
        svgTarget.appendChild(svgEl("polyline", {{
          points: ptsStr, fill: "none", stroke: el.color, "stroke-width": 4.0, "stroke-linecap": "round", "stroke-linejoin": "round",
          "data-hf-elem": el.id
        }}));
        if (el.direct_label && el.label && p > 0.9) {{
          // Label the curve at its right-most visible point instead of using a legend box.
          const vis = activeLine.slice(0, nVis);
          const end = vis[vis.length - 1];
          const fs = px(26, 19);
          const w = el.label.length * fs * 0.56;
          const rightLimit = DATA.width > DATA.height ? DATA.width * 0.655 : DATA.width - px(40, 24);
          const gap = px(24, 16);
          const toRight = end[0] + gap + w < rightLimit;
          const lx0 = toRight ? end[0] + gap : end[0] - gap;
          const ly = placeLabel(toRight ? lx0 + w * 0.5 : lx0 - w * 0.5, toRight ? end[1] + fs * 0.35 : end[1] - px(18, 12), w);
          const lab = svgEl("text", {{ x: lx0, y: ly, fill: el.color, "font-size": fs, "font-weight": "700",
            "text-anchor": toRight ? "start" : "end", "paint-order": "stroke", stroke: DATA.look.ground,
            "stroke-width": px(6, 4), "data-hf-direct-label": el.id }});
          lab.textContent = el.label;
          svgTarget.appendChild(lab);
        }}
      }} else if (el.kind === "band" && el.band && el.band.length >= 4) {{
        svgTarget.appendChild(svgEl("polygon", {{
          points: el.band.map(q => q.join(",")).join(" "), fill: el.color, "fill-opacity": 0.46 * p, "fill-rule": "evenodd",
          stroke: "none", "data-hf-elem": el.id
        }}));
      }} else if ((el.kind === "polygon" || el.kind === "probability_region") && el.polygon && el.polygon.length >= 3) {{
        const ptsStr = el.polygon.map(pt => `${{pt[0]}},${{pt[1]}}`).join(" ");
        svgTarget.appendChild(svgEl("polygon", {{
          points: ptsStr, fill: el.color, "fill-opacity": 0.30 * p, stroke: el.color, "stroke-width": 3, opacity: p, "data-hf-elem": el.id
        }}));
      }} else if (el.kind === "circle" && el.circle) {{
        svgTarget.appendChild(svgEl("circle", {{
          cx: el.circle.cx, cy: el.circle.cy, r: el.circle.r * p, fill: "none", stroke: el.color, "stroke-width": 3.2, opacity: p, "data-hf-elem": el.id
        }}));
      }} else if (el.kind === "point" && el.point) {{
        const swi = sweepIdxFor(el, t);
        const pt = (swi >= 0 && el.sweep_frames_px[swi] && el.sweep_frames_px[swi].point_px && el.sweep_frames_px[swi].point_px.length >= 2)
          ? el.sweep_frames_px[swi].point_px
          : (el.orbit && el.orbit.length > 1
            ? el.orbit[Math.min(el.orbit.length - 1, Math.floor((el.orbit.length - 1) * easeInOutCubic((t - el.show_at) / Math.max(0.5, el.hide_at - el.show_at))))]
            : el.point);
        const spScale = springEval(t - el.show_at, enterDur, 0.72, 180);
        const mStyle = el.marker_style || "dot";
        if (mStyle === "cross") {{
          const gPt = svgEl("g", {{ "data-hf-elem": el.id, "data-hf-style": "cross", cx: pt[0], cy: pt[1] }});
          const arm = 9 * spScale;
          gPt.appendChild(svgEl("circle", {{ cx: pt[0], cy: pt[1], r: 13.5 * spScale, fill: DATA.look.ground, "fill-opacity": 0.86, stroke: el.color, "stroke-width": 2.0, "stroke-opacity": 0.55 }}));
          gPt.appendChild(svgEl("line", {{ x1: pt[0] - arm, y1: pt[1] - arm, x2: pt[0] + arm, y2: pt[1] + arm, stroke: el.color, "stroke-width": 4.2, "stroke-linecap": "round" }}));
          gPt.appendChild(svgEl("line", {{ x1: pt[0] - arm, y1: pt[1] + arm, x2: pt[0] + arm, y2: pt[1] - arm, stroke: el.color, "stroke-width": 4.2, "stroke-linecap": "round" }}));
          svgTarget.appendChild(gPt);
        }} else if (mStyle === "ring") {{
          const gPt = svgEl("g", {{ "data-hf-elem": el.id, "data-hf-style": "ring", cx: pt[0], cy: pt[1] }});
          gPt.appendChild(svgEl("circle", {{ cx: pt[0], cy: pt[1], r: 13.5 * spScale, fill: DATA.look.ground, "fill-opacity": 0.90, stroke: el.color, "stroke-width": 3.5 }}));
          gPt.appendChild(svgEl("circle", {{ cx: pt[0], cy: pt[1], r: 4.8 * spScale, fill: el.color }}));
          svgTarget.appendChild(gPt);
        }} else if (mStyle === "diamond") {{
          const d = 11.5 * spScale;
          svgTarget.appendChild(svgEl("polygon", {{
            points: `${{pt[0]}},${{pt[1]-d}} ${{pt[0]+d}},${{pt[1]}} ${{pt[0]}},${{pt[1]+d}} ${{pt[0]-d}},${{pt[1]}}`,
            fill: el.color, stroke: DATA.look.ground, "stroke-width": 2.2, "data-hf-elem": el.id, cx: pt[0], cy: pt[1]
          }}));
        }} else {{
          svgTarget.appendChild(svgEl("circle", {{ cx: pt[0], cy: pt[1], r: 9 * spScale, fill: el.color, stroke: DATA.look.ground, "stroke-width": 2, "data-hf-elem": el.id }}));
        }}
        if (el.point_label && el.label) {{
          const tag = svgEl("text", {{fill:DATA.look.ink_primary,"font-weight":"700","text-anchor":"middle"}});
          fitTeachingLabel(tag,el.label,Math.max(60,Math.min(200,bw*.7)),22);
          const font=Number(tag.getAttribute("font-size"));
          teachingMeasure.font="700 "+font+"px "+getComputedStyle(layers).fontFamily;
          const tw=teachingMeasure.measureText(el.label).width+18;
          const x=Math.max(bx+tw/2,Math.min(bx+bw-tw/2,pt[0]));
          const y=pt[1]-32>=by?pt[1]-24:pt[1]+26;
          svgTarget.appendChild(svgEl("rect", {{x:x-tw/2,y:y-font,width:tw,height:font+8,rx:8,fill:DATA.look.surface,stroke:el.color,"stroke-width":1}}));
          tag.setAttribute("x",x);tag.setAttribute("y",y);svgTarget.appendChild(tag);
        }}
      }} else if ((el.kind === "vector" || el.kind === "line") && el.segment) {{
        const swi = sweepIdxFor(el, t);
        const segX1 = (swi >= 0 && el.sweep_frames_px[swi] && el.sweep_frames_px[swi].vec_start_px && el.sweep_frames_px[swi].vec_start_px.length >= 2) ? el.sweep_frames_px[swi].vec_start_px[0] : el.segment.x1;
        const segY1 = (swi >= 0 && el.sweep_frames_px[swi] && el.sweep_frames_px[swi].vec_start_px && el.sweep_frames_px[swi].vec_start_px.length >= 2) ? el.sweep_frames_px[swi].vec_start_px[1] : el.segment.y1;
        const tgtX2 = (swi >= 0 && el.sweep_frames_px[swi] && el.sweep_frames_px[swi].vec_end_px && el.sweep_frames_px[swi].vec_end_px.length >= 2) ? el.sweep_frames_px[swi].vec_end_px[0] : el.segment.x2;
        const tgtY2 = (swi >= 0 && el.sweep_frames_px[swi] && el.sweep_frames_px[swi].vec_end_px && el.sweep_frames_px[swi].vec_end_px.length >= 2) ? el.sweep_frames_px[swi].vec_end_px[1] : el.segment.y2;
        const x2 = swi >= 0 ? tgtX2 : (segX1 + (tgtX2 - segX1) * p);
        const y2 = swi >= 0 ? tgtY2 : (segY1 + (tgtY2 - segY1) * p);
        const attrs = {{ x1: segX1, y1: segY1, x2: x2, y2: y2, stroke: el.color, "stroke-width": 4.0, "data-hf-elem": el.id }};
        if (el.segment.style === "dashed") attrs["stroke-dasharray"] = "9 6";
        if (el.segment.arrow && Math.hypot(x2-segX1,y2-segY1)>10) attrs["marker-end"] = "url(#hf-arrow)";
        svgTarget.appendChild(svgEl("line", attrs));
      }} else if (el.kind === "rectangle_set" && el.sweep_frames_px) {{
        const g = svgEl("g", {{ opacity: p, "data-hf-elem": el.id }});
        const i = Math.max(0, sweepIdxFor(el, t));
        const rects = el.sweep_frames_px[i].rectangles_px || [];
        rects.forEach((r, j) => {{
          g.appendChild(svgEl("rect", {{ x: r[0], y: r[1], width: r[2], height: r[3],
            fill: el.color, "fill-opacity": .26, stroke: el.color, "stroke-width": 1.8,
            "data-hf-rect": j }}));
        }});
        svgTarget.appendChild(g);
      }} else if (el.kind === "bar_chart" && el.bars) {{
        const g = svgEl("g", {{ opacity: p, "data-hf-elem": el.id, "data-hf-role": "bar_chart" }});
        const swiB = sweepIdxFor(el, t);
        const swap=barSwapAt(el,t);
        const stateB = swap ? swap.from : (swiB >= 0 ? el.sweep_frames_px[swiB] : null);
        const selectedB = stateB?.bar_highlight_indices || [];
        const liveVals = (stateB?.bar_values?.length === el.bars.length)
          ? stateB.bar_values
          : null;
        const maxLive = liveVals ? Math.max(...liveVals.map(v => Math.abs(v)), el.bars_max_val || 1e-6) : (el.bars_max_val || 1);
        const n = el.bars.length;
        const padX = Math.min(44, bw * 0.08);
        const plotW = Math.max(80, bw - 2 * padX);
        const colW = plotW / Math.max(1, n);
        const barW = Math.min(88, Math.max(14, colW * 0.56));
        const baseY = by + bh * 0.84;
        const maxH = bh * 0.62;
        // Baseline and subtle horizontal guide ticks
        g.appendChild(svgEl("line", {{ x1: bx + padX, y1: baseY, x2: bx + padX + plotW, y2: baseY, stroke: DATA.look.ink_muted, "stroke-width": 2 }}));
        [0.5, 1.0].forEach((f) => {{
          const gy = baseY - f * maxH;
          g.appendChild(svgEl("line", {{ x1: bx + padX, y1: gy, x2: bx + padX + plotW, y2: gy, stroke: DATA.look.grid, "stroke-width": 1.2, "stroke-dasharray": "4 4" }}));
        }});
        el.bars.forEach((b, i) => {{
          const rawVal = liveVals ? liveVals[i] : b.val;
          const fracUse = liveVals ? (Math.abs(liveVals[i]) / maxLive) : b.frac;
          const barH = el.semantic_sweep ? Math.min(maxH, fracUse*maxH) : Math.max(3, Math.min(maxH, fracUse * maxH * (swiB >= 0 ? 1 : p)));
          const baseCx = bx + padX + (i + 0.5) * colW;
          const colCx=baseCx+(swap?(i===swap.i?swap.progress*colW:i===swap.j?-swap.progress*colW:0):0);
          const x = colCx - 0.5 * barW;
          g.appendChild(svgEl("rect", {{ x: x, y: baseY - barH, width: barW, height: barH, fill: el.color, stroke: selectedB.includes(i) ? DATA.look.ink_primary : "none", "stroke-width": selectedB.includes(i) ? 4 : 0, rx: 5, opacity: 0.92, "data-hf-bar": i }}));
          const nonZero = (liveVals || el.bars.map(bb => bb.val)).filter(v => Math.abs(v) > 1e-12).length;
          if ((n <= 8 || nonZero <= 8) && Number.isFinite(rawVal) && (n <= 8 || Math.abs(rawVal) > 1e-12)) {{
            const vTxt = svgEl("text", {{ x: colCx, y: baseY - barH - px(10, 8), fill: DATA.look.ink_primary, "font-size": px(22, 17), "font-weight": "600", "text-anchor": "middle", "font-variant-numeric": "tabular-nums" }});
            vTxt.setAttribute("data-hf-bar-value",i);
            vTxt.textContent = el.value_sig ? Number(rawVal.toPrecision(el.value_sig)).toString()
              : (el.semantic_sweep ? Number(rawVal.toPrecision(12)).toString() : (Math.abs(rawVal) >= 100 ? rawVal.toFixed(0) : rawVal.toFixed(2)));
            g.appendChild(vTxt);
          }}
          if (i % Math.max(1, Math.ceil(n / 8)) === 0) {{
            const txt = svgEl("text", {{ x: baseCx, y: baseY + px(32, 24), fill: DATA.look.ink_muted, "font-size": px(24, 18), "text-anchor": "middle" }});
            txt.textContent = b.label;
            g.appendChild(txt);
          }}
        }});
        if (stateB && Number.isFinite(stateB.bar_reference_value)) {{
          const refY = baseY - maxH * stateB.bar_reference_value / maxLive;
          g.appendChild(svgEl("line", {{ x1: bx+padX, x2: bx+padX+plotW,
            y1: refY, y2: refY, stroke: DATA.look.ink_primary, "stroke-width": 2.5,
            "stroke-dasharray": "8 5", "data-hf-bar-reference": "line" }}));
          const refText = svgEl("text", {{ x: bx+padX, y: by+20,
            fill: DATA.look.ink_primary, "font-size": 18, "font-weight": "600",
            "data-hf-bar-reference": "label" }});
          refText.textContent = stateB.bar_reference_label;
          const refW = Math.min(plotW, Math.max(90, stateB.bar_reference_label.length * 11 + 20));
          g.appendChild(svgEl("rect", {{x:bx+padX-6,y:by+2,width:refW,height:26,rx:9,fill:DATA.look.surface,stroke:DATA.look.grid_line}}));
          g.appendChild(refText);
        }}
        svgTarget.appendChild(g);
      }} else if (el.kind === "heatmap" && el.heatmap) {{
        const hm = el.heatmap;
        const g = svgEl("g", {{ opacity: p, "data-hf-elem": el.id, "data-hf-role": "heatmap" }});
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
        const hex = (h, d) => (typeof h === "string" && /^#[0-9a-fA-F]{{6}}$/.test(h)) ? [parseInt(h.slice(1,3),16), parseInt(h.slice(3,5),16), parseInt(h.slice(5,7),16)] : d;
        const base = hex(DATA.look.surface, [32, 32, 40]);
        const pos = hex(el.color, [79, 195, 247]);
        const neg = hex(DATA.look.danger, [239, 83, 80]);
        if (hm.title) {{
          const titleY = Math.max(by + 24, gy - labH - 14);
          let titleSize = Math.min(28, Math.max(20, cell * 0.22));
          const maxTitleW = Math.max(bw * 0.94, cell * hm.cols + labW);
          const fam = getComputedStyle(layers).fontFamily;
          teachingMeasure.font = "700 " + titleSize + "px " + fam;
          while (titleSize > 16 && teachingMeasure.measureText(hm.title).width > maxTitleW) {{
            titleSize -= 1;
            teachingMeasure.font = "700 " + titleSize + "px " + fam;
          }}
          const tt = svgEl("text", {{ x: gx + cell * hm.cols / 2, y: titleY, fill: DATA.look.ink_primary, "font-size": titleSize, "font-weight": "700", "text-anchor": "middle" }});
          tt.textContent = hm.title; g.appendChild(tt);
        }}
        for (let r = 0; r < hm.rows; r++) {{
          for (let c = 0; c < hm.cols; c++) {{
            const k = r * hm.cols + c, v = live[k];
            let f, col;
            if (hm.diverging) {{ f = Math.min(1, Math.abs(v) / Math.max(1e-9, hm.hi)); col = v >= 0 ? pos : neg; }}
            else {{ f = Math.min(1, Math.max(0, (v - hm.lo) / Math.max(1e-9, hm.hi - hm.lo))); col = pos; }}
            const fill = `rgb(${{lerp(base[0], col[0], f)}},${{lerp(base[1], col[1], f)}},${{lerp(base[2], col[2], f)}})`;
            const hl = hiIdx.includes(k);
            g.appendChild(svgEl("rect", {{ x: gx + c * cell + 2, y: gy + r * cell + 2, width: cell - 4, height: cell - 4, rx: 6, fill: fill, stroke: hl ? DATA.look.ink_primary : DATA.look.grid_line, "stroke-width": hl ? 4 : 1, "data-hf-cell": k, "data-hf-value": Number(v).toFixed(hm.digits), "data-hf-hl": hl ? 1 : 0 }}));
            if (cell >= 34) {{
              const txt = svgEl("text", {{ x: gx + (c + 0.5) * cell, y: gy + (r + 0.5) * cell + 7, fill: f > 0.55 ? DATA.look.ground : DATA.look.ink_primary, "font-size": Math.min(26, Math.max(17, cell * 0.27)), "font-weight": "600", "text-anchor": "middle", "font-variant-numeric": "tabular-nums" }});
              txt.textContent = Number(v).toFixed(hm.digits);
              g.appendChild(txt);
            }}
          }}
        }}
        const lblFs = Math.min(22, Math.max(18, cell * 0.19));
        hm.row_labels.forEach((lb, r) => {{
          const tx = svgEl("text", {{ x: gx - 12, y: gy + (r + 0.5) * cell + 6, fill: DATA.look.ink_muted, "font-size": lblFs, "font-weight": "600", "text-anchor": "end" }});
          tx.textContent = lb; g.appendChild(tx);
        }});
        hm.col_labels.forEach((lb, c) => {{
          const tx = svgEl("text", {{ x: gx + (c + 0.5) * cell, y: gy - 12, fill: DATA.look.ink_muted, "font-size": lblFs, "font-weight": "600", "text-anchor": "middle" }});
          tx.textContent = lb; g.appendChild(tx);
        }});
        svgTarget.appendChild(g);
      }} else if (el.kind === "vector_field" && el.field_arrows) {{
        const g = svgEl("g", {{ opacity: p * 0.85, "data-hf-elem": el.id }});
        for (const a of el.field_arrows) {{
          g.appendChild(svgEl("line", {{ x1: a[0], y1: a[1], x2: a[2], y2: a[3], stroke: el.color, "stroke-width": 2, "marker-end": "url(#hf-arrow)" }}));
        }}
        svgTarget.appendChild(g);
      }} else if (el.kind === "mechanical_body" && el.mech) {{
        const swiM = sweepIdxFor(el, t);
        const bodyPt = (swiM >= 0 && el.sweep_frames_px[swiM] && el.sweep_frames_px[swiM].body_px && el.sweep_frames_px[swiM].body_px.length >= 2)
          ? el.sweep_frames_px[swiM].body_px
          : el.mech.body_px;
        const ancPt = el.mech.anchor_px;
        const ck = el.mech.connector || "spring";
        const g = svgEl("g", {{ opacity: p, "data-hf-elem": el.id, "data-hf-role": "panel" }});
        const dx = bodyPt[0] - ancPt[0], dy = bodyPt[1] - ancPt[1];
        const distM = Math.hypot(dx, dy) || 1;
        // Fixed structural wall/ceiling anchor bracket
        if (ck === "rod") {{
          g.appendChild(svgEl("line", {{ x1: ancPt[0] - 42, y1: ancPt[1], x2: ancPt[0] + 42, y2: ancPt[1], stroke: DATA.look.ink_primary, "stroke-width": 4.5, "stroke-linecap": "round" }}));
        }} else {{
          g.appendChild(svgEl("line", {{ x1: ancPt[0], y1: ancPt[1] - 46, x2: ancPt[0], y2: ancPt[1] + 54, stroke: DATA.look.ink_primary, "stroke-width": 4.5, "stroke-linecap": "round" }}));
          for (let hi = -3; hi <= 3; hi++) {{
            const hy = ancPt[1] + hi * 14;
            g.appendChild(svgEl("line", {{ x1: ancPt[0] - 12, y1: hy + 8, x2: ancPt[0], y2: hy, stroke: DATA.look.ink_muted, "stroke-width": 1.6 }}));
          }}
        }}
        if (ck === "spring" || ck === "spring_damper") {{
          const ux = dx / distM, uy = dy / distM, nx = -uy, ny = ux;
          const nCoils = 10;
          const ptsS = [`${{ancPt[0]}},${{ancPt[1]}}`, `${{(ancPt[0] + dx * 0.08).toFixed(1)}},${{(ancPt[1] + dy * 0.08).toFixed(1)}}`];
          for (let ci = 0; ci < nCoils; ci++) {{
            const tc = 0.10 + 0.80 * (ci + 0.5) / nCoils;
            const sgn = ci % 2 === 0 ? 1 : -1;
            ptsS.push(`${{(ancPt[0] + dx * tc + nx * sgn * 18).toFixed(1)}},${{(ancPt[1] + dy * tc + ny * sgn * 18).toFixed(1)}}`);
          }}
          ptsS.push(`${{(ancPt[0] + dx * 0.92).toFixed(1)}},${{(ancPt[1] + dy * 0.92).toFixed(1)}}`, `${{bodyPt[0]}},${{bodyPt[1]}}`);
          g.appendChild(svgEl("polyline", {{ points: ptsS.join(" "), fill: "none", stroke: DATA.look.ink_muted, "stroke-width": 3.4, "stroke-linejoin": "round" }}));
        }}
        if (ck === "damper" || ck === "spring_damper") {{
          const offY = ck === "spring_damper" ? 30 : 0;
          const midX = ancPt[0] + dx * 0.50;
          g.appendChild(svgEl("line", {{ x1: ancPt[0], y1: ancPt[1] + offY, x2: midX, y2: ancPt[1] + offY + dy * 0.50, stroke: DATA.look.accent_secondary, "stroke-width": 3.2 }}));
          g.appendChild(svgEl("rect", {{ x: midX - 20, y: ancPt[1] + offY + dy * 0.50 - 11, width: 40, height: 22, rx: 4, fill: DATA.look.surface, stroke: DATA.look.accent_secondary, "stroke-width": 2.6 }}));
          g.appendChild(svgEl("line", {{ x1: midX, y1: ancPt[1] + offY + dy * 0.50, x2: bodyPt[0], y2: bodyPt[1] + offY, stroke: DATA.look.accent_secondary, "stroke-width": 3.0 }}));
        }}
        if (ck === "rod") {{
          g.appendChild(svgEl("line", {{ x1: ancPt[0], y1: ancPt[1], x2: bodyPt[0], y2: bodyPt[1], stroke: DATA.look.ink_primary, "stroke-width": 3.4 }}));
        }}
        g.appendChild(svgEl("circle", {{ cx: ancPt[0], cy: ancPt[1], r: 7, fill: DATA.look.ink_primary }}));
        if (ck === "rod") {{
          g.appendChild(svgEl("circle", {{ cx: bodyPt[0], cy: bodyPt[1], r: 30, fill: el.color, stroke: DATA.look.ground, "stroke-width": 3 }}));
        }} else {{
          g.appendChild(svgEl("rect", {{ x: bodyPt[0] - 36, y: bodyPt[1] - 32, width: 72, height: 64, rx: 10, fill: el.color, stroke: DATA.look.ground, "stroke-width": 3 }}));
        }}
        const massTxt = svgEl("text", {{ x: bodyPt[0], y: bodyPt[1] + 7, fill: DATA.look.ground, "font-size": 21, "font-weight": "700", "text-anchor": "middle" }});
        massTxt.textContent = (el.label || "m").slice(0, 8);
        g.appendChild(massTxt);
        if (swiM >= 0 && el.sweep_frames_px[swiM] && el.sweep_frames_px[swiM].label) {{
          const rd = svgEl("text", {{ x: bodyPt[0], y: bodyPt[1] + 54, fill: DATA.look.ink_primary, "font-size": 17, "font-weight": "600", "text-anchor": "middle", "font-variant-numeric": "tabular-nums" }});
          rd.textContent = el.sweep_frames_px[swiM].label.split("|").pop().trim();
          g.appendChild(rd);
        }}
        svgTarget.appendChild(g);
      }} else if (el.kind === "graph_network" && el.network) {{
        const g = svgEl("g", {{ opacity: p, "data-hf-elem": el.id }});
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
        (el.network.edges || []).forEach((edge, eIdx) => {{
          const si = parseInt(edge[0], 10), di = parseInt(edge[1], 10);
          if (!ns[si] || !ns[di]) return;
          const isHl = activeEdges.has(eIdx);
          if (isHl) {{ activeNodes.add(si); activeNodes.add(di); }}
          const [x1, y1] = ns[si], [x2, y2] = ns[di];
          g.appendChild(svgEl("line", {{
            x1, y1, x2, y2,
            stroke: isHl ? flowCol : DATA.look.accent_secondary,
            "stroke-width": isHl ? 4.2 : 2.2,
            "stroke-opacity": activeEdges.size && !isHl ? 0.35 : 0.92,
            "data-hf-edge": eIdx,
            "data-hf-hl": isHl ? 1 : 0,
          }}));
          if (isHl) {{
            const fFlow = flowOp === "backward" ? (1.0 - pulseFrac) : pulseFrac;
            const px = x1 + (x2 - x1) * fFlow;
            const py = y1 + (y2 - y1) * fFlow;
            g.appendChild(svgEl("circle", {{ cx: px, cy: py, r: 9, fill: flowCol, "fill-opacity": 0.28 }}));
            g.appendChild(svgEl("circle", {{ cx: px, cy: py, r: 5.2, fill: flowCol, stroke: DATA.look.ground, "stroke-width": 1.6 }}));
          }}
        }});
        const nodeVals = (targetKf && targetKf.bar_values && targetKf.bar_values.length === ns.length) ? targetKf.bar_values : null;
        ns.forEach((pt, idx) => {{
          const isNodeHl = activeNodes.has(idx);
          if (isNodeHl) {{
            g.appendChild(svgEl("circle", {{ cx: pt[0], cy: pt[1], r: 30, fill: "none", stroke: flowCol, "stroke-width": 2, "stroke-opacity": 0.45 }}));
          }}
          g.appendChild(svgEl("circle", {{
            cx: pt[0], cy: pt[1], r: 24,
            fill: DATA.look.surface,
            stroke: isNodeHl ? flowCol : el.color,
            "stroke-width": isNodeHl ? 3.5 : 2.8,
            "data-hf-node": idx,
          }}));
          const lbl = svgEl("text", {{ x: pt[0], y: pt[1] + 6, fill: DATA.look.ink_primary, "font-size": 18, "font-weight": "bold", "text-anchor": "middle" }});
          lbl.textContent = (el.network.labels && el.network.labels[idx]) ? el.network.labels[idx] : `S${{idx}}`;
          g.appendChild(lbl);
          if (nodeVals && Number.isFinite(nodeVals[idx])) {{
            const vTxt = svgEl("text", {{ x: pt[0], y: pt[1] + 42, fill: isNodeHl ? flowCol : DATA.look.ink_muted, "font-size": 15, "font-weight": "600", "text-anchor": "middle", "font-variant-numeric": "tabular-nums" }});
            vTxt.textContent = Number(nodeVals[idx]).toFixed(2);
            g.appendChild(vTxt);
          }}
        }});
        svgTarget.appendChild(g);
      }} else if (el.kind === "particle_system" && el.particles) {{
        const g = svgEl("g", {{ opacity: p, "data-hf-elem": el.id }});
        for (const pt of el.particles) {{
          g.appendChild(svgEl("circle", {{ cx: pt[0], cy: pt[1], r: 4.5, fill: el.color }}));
        }}
        svgTarget.appendChild(g);
      }} else if (el.kind === "number_line" && el.number_line) {{
        const g = svgEl("g", {{ opacity: p, "data-hf-elem": el.id }});
        const cy = by + bh * 0.56;
        const nlX0 = bx + 28, nlX1 = bx + bw - 28;
        g.appendChild(svgEl("line", {{ x1: nlX0, y1: cy, x2: nlX1, y2: cy, stroke: el.color, "stroke-width": 3 }}));
        const x0 = el.number_line.xr[0], x1 = el.number_line.xr[1];
        const spanN = x1 - x0;
        if (!(spanN > 0)) throw new Error("Invalid number-line range");
        const maxTicks = Math.max(2, Math.floor((nlX1-nlX0)/65));
        const rawStep = spanN / maxTicks;
        const pow = Math.pow(10, Math.floor(Math.log10(rawStep)));
        const stepN = ([1, 2, 5, 10].find(v => v*pow >= rawStep) || 10) * pow;
        const tickStep = Number.isInteger(x0) && Number.isInteger(x1) ? Math.max(1, Math.ceil(stepN)) : stepN;
        const firstTick = Math.ceil(x0/tickStep)*tickStep;
        for (let j=0; j<=maxTicks+2; j++) {{
          const v = firstTick + j*tickStep;
          if (v > x1 + 1e-9) break;
          const tx = nlX0 + (v-x0)/spanN*(nlX1-nlX0);
          g.appendChild(svgEl("line", {{ x1: tx, y1: cy - 8, x2: tx, y2: cy + 8, stroke: el.color, "stroke-width": 2 }}));
          const lbl = svgEl("text", {{ x: tx, y: cy + 32, fill: DATA.look.ink_muted, "font-size": 24, "text-anchor": "middle" }});
          lbl.textContent = Number(v.toPrecision(8)).toString();
          g.appendChild(lbl);
        }}
        const swiN = sweepIdxFor(el, t);
        if (swiN >= 0 && el.sweep_frames_px[swiN]) {{
          const kfN = el.sweep_frames_px[swiN];
          const valX = Number(kfN.param);
          const fracN = (valX - x0) / Math.max(1e-6, x1 - x0);
          if (fracN < -1e-6 || fracN > 1+1e-6) throw new Error("Number-line state outside its declared range");
          const dotX = nlX0 + fracN * (nlX1 - nlX0);
          g.appendChild(svgEl("circle", {{ cx: dotX, cy: cy, r: 10, fill: DATA.look.accent_primary, stroke: DATA.look.ground, "stroke-width": 2.5 }}));
          if (kfN.label) {{
            const nLbl = svgEl("text", {{ x: dotX, y: cy - 22, fill: DATA.look.ink_primary, "font-size": 22, "font-weight": "700", "text-anchor": "middle" }});
            const preferred = Math.min(42,Math.max(26,bw*.04));
            fitTeachingLabel(nLbl,kfN.label,bw*.88,preferred);
            teachingMeasure.font = "700 "+nLbl.getAttribute("font-size")+"px "+getComputedStyle(layers).fontFamily;
            const half = teachingMeasure.measureText(kfN.label).width/2;
            nLbl.setAttribute("x",Math.max(bx+half+8,Math.min(bx+bw-half-8,dotX)));
            g.appendChild(nLbl);
          }}
        }}
        svgTarget.appendChild(g);
      }} else if (el.kind === "fraction_bar" && el.frac_bar) {{
        const g = svgEl("g", {{ opacity: p, "data-hf-elem": el.id, "data-hf-role": "panel" }});
        const swiF = sweepIdxFor(el, t);
        const kfF = (swiF >= 0 && el.sweep_frames_px[swiF]) ? el.sweep_frames_px[swiF] : null;
        const {{ num, den, sub, label, mode }} = el.frac_bar;
        const wholeCount=el.frac_bar.wholes||1;
        const dynSub = mode==="fill_count" ? sub : (kfF && kfF.param >= 1 ? Math.max(1, Math.round(kfF.param)) : sub);
        const dynLabel = (kfF && kfF.label) ? kfF.label : label;
        const barW = bw * 0.90;
        const gapY = Math.min(18,bh*0.035);
        const barH = Math.min(150,(bh*0.62-(wholeCount-1)*gapY)/wholeCount);
        if(!(barH>0)) throw new Error("Fraction bars cannot fit their panel");
        const x0 = bx + (bw - barW) * 0.5;
        const y0 = by + (bh - (barH*wholeCount+gapY*(wholeCount-1))) * 0.5;
        const partsPerWhole = den * dynSub;
        const totalParts = partsPerWhole * wholeCount;
        const filledParts = mode==="fill_count" && kfF ? Math.round(kfF.param) : num * dynSub;
        if(filledParts<0||filledParts>totalParts) throw new Error("Fraction fill outside represented whole(s)");
        const partW = barW / Math.max(1, partsPerWhole);
        const gapX = Math.min(3,partW*0.12);
        for (let i = 0; i < totalParts; i++) {{
          const isFilled = i < filledParts;
          const row=Math.floor(i/partsPerWhole),col=i%partsPerWhole;
          g.appendChild(svgEl("rect", {{
            x: x0 + col * partW + gapX/2, y: y0+row*(barH+gapY),
            width: Math.max(0.5, partW-gapX), height: barH, rx: Math.min(4,partW*0.08),
            fill: isFilled ? el.color : DATA.look.surface, stroke: DATA.look.ink_primary, "stroke-width": Math.min(2.2,partW*0.16)
          }}));
        }}
        const lbl = svgEl("text", {{ x: bx + bw * 0.5, y: y0 - 18, fill: DATA.look.ink_primary, "font-size": 28, "font-weight": "700", "text-anchor": "middle" }});
        lbl.textContent = dynLabel;
        g.appendChild(lbl);
        svgTarget.appendChild(g);
      }} else if (el.kind === "fraction_circle" && el.frac_circle) {{
        const g = svgEl("g", {{ opacity: p, "data-hf-elem": el.id, "data-hf-role": "panel" }});
        const swiC = sweepIdxFor(el, t);
        const kfC = (swiC >= 0 && el.sweep_frames_px[swiC]) ? el.sweep_frames_px[swiC] : null;
        const {{ num, den, sub, label }} = el.frac_circle;
        const dynSub = kfC && kfC.param >= 1 ? Math.max(1, Math.round(kfC.param)) : sub;
        const dynLabel = (kfC && kfC.label) ? kfC.label : label;
        const total = den * dynSub;
        const filled = num * dynSub;
        const cx = bx + bw * 0.5, cy = by + bh * 0.52;
        const rad = Math.min(bw * 0.42, bh * 0.38);
        for (let i = 0; i < total; i++) {{
          const a0 = -Math.PI / 2 + (2 * Math.PI * i) / total;
          const a1 = -Math.PI / 2 + (2 * Math.PI * (i + 1)) / total;
          const x1 = cx + rad * Math.cos(a0), y1 = cy + rad * Math.sin(a0);
          const x2 = cx + rad * Math.cos(a1), y2 = cy + rad * Math.sin(a1);
          const largeArc = (a1 - a0) > Math.PI ? 1 : 0;
          const d = `M ${{cx}} ${{cy}} L ${{x1.toFixed(1)}} ${{y1.toFixed(1)}} A ${{rad.toFixed(1)}} ${{rad.toFixed(1)}} 0 ${{largeArc}} 1 ${{x2.toFixed(1)}} ${{y2.toFixed(1)}} Z`;
          g.appendChild(svgEl("path", {{ d: d, fill: i < filled ? el.color : DATA.look.surface, stroke: DATA.look.ink_primary, "stroke-width": 2.4 }}));
        }}
        const lbl = svgEl("text", {{ x: cx, y: cy - rad - 18, fill: DATA.look.ink_primary, "font-size": 28, "font-weight": "700", "text-anchor": "middle" }});
        lbl.textContent = dynLabel;
        g.appendChild(lbl);
        svgTarget.appendChild(g);
      }} else if (el.kind === "array_grid" && el.array_grid) {{
        const g = svgEl("g", {{ opacity: p, "data-hf-elem": el.id, "data-hf-role": "panel" }});
        const {{ rows, cols, count, label }} = el.array_grid;
        const idxG=sweepIdxFor(el,t);
        const frameG=idxG>=0?el.sweep_frames_px[idxG]:null;
        const countG=frameG?Math.round(frameG.param):count;
        const labelG=frameG&&frameG.label?frameG.label:label;
        if(countG<0||countG>rows*cols) throw new Error("Grid fill outside represented cells");
        const cell = Math.min(180, Math.min((bw * 0.94) / cols, (bh * 0.72) / rows));
        const gridW = cell * cols, gridH = cell * rows;
        const x0 = bx + (bw - gridW) * 0.5, y0 = by + (bh - gridH) * 0.52;
        let idx = 0;
        for (let r = 0; r < rows; r++) {{
          for (let c = 0; c < cols; c++) {{
            const active = idx < countG;
            g.appendChild(svgEl("rect", {{
              x: x0 + c * cell + Math.min(3,cell*.08), y: y0 + r * cell + Math.min(3,cell*.08), width: cell-2*Math.min(3,cell*.08), height: cell-2*Math.min(3,cell*.08),
              rx: Math.min(6,cell*.12), fill: active ? el.color : DATA.look.surface, stroke: DATA.look.ink_primary, "stroke-width": Math.min(1.8,cell*.09), opacity: active ? 0.92 : 0.45
            }}));
            idx += 1;
          }}
        }}
        const lbl = svgEl("text", {{ x: bx + bw * 0.5, y: y0 - 16, fill: DATA.look.ink_primary, "font-size": 26, "font-weight": "700", "text-anchor": "middle" }});
        fitTeachingLabel(lbl,labelG,bw*.94,Math.min(40,Math.max(26,bw*.043)));
        g.appendChild(lbl);
        svgTarget.appendChild(g);
      }} else if (el.kind === "counting_group" && el.counting_group) {{
        const g = svgEl("g", {{ opacity: p, "data-hf-elem": el.id, "data-hf-role": "panel" }});
        const swiG = sweepIdxFor(el, t);
        const kfG = (swiG >= 0 && el.sweep_frames_px[swiG]) ? el.sweep_frames_px[swiG] : null;
        const {{ count, group_size, icon, label }} = el.counting_group;
        const activeCount = kfG ? Math.max(0, Math.min(count, Math.round(kfG.param))) : count;
        const dynLabel = (kfG && kfG.label) ? kfG.label : label;
        const cols = Math.min(group_size, Math.max(1, count));
        const rows = Math.max(1, Math.ceil(count / Math.max(1, group_size)));
        const step = Math.min(210, (bw * 0.94) / Math.max(1, cols), (bh * 0.72) / Math.max(1, rows));
        const rad = step * 0.40;
        const x0 = bx + (bw - cols * step) * 0.5 + step * 0.5;
        const y0 = by + (bh - rows * step) * 0.52 + step * 0.5;
        for (let i = 0; i < count; i++) {{
          const r = Math.floor(i / group_size), c = i % group_size;
          const ix = x0 + c * step, iy = y0 + r * step;
          const isOn = i < activeCount;
          const opItem = isOn ? 1.0 : 0.25;
          if (icon === "block") {{
            g.appendChild(svgEl("rect", {{ x: ix - rad, y: iy - rad, width: rad * 2, height: rad * 2, rx: 8, fill: el.color, opacity: opItem, stroke: DATA.look.ink_primary, "stroke-width": 2.4 }}));
          }} else if (icon === "star") {{
            const ptsS = [];
            for (let si = 0; si < 10; si++) {{
              const sr = si % 2 === 0 ? rad * 1.15 : rad * 0.5;
              const sa = -Math.PI / 2 + (Math.PI * si) / 5;
              ptsS.push(`${{(ix + sr * Math.cos(sa)).toFixed(1)}},${{(iy + sr * Math.sin(sa)).toFixed(1)}}`);
            }}
            g.appendChild(svgEl("polygon", {{ points: ptsS.join(" "), fill: el.color, opacity: opItem, stroke: DATA.look.ink_primary, "stroke-width": 2.0 }}));
          }} else {{
            g.appendChild(svgEl("circle", {{ cx: ix, cy: iy, r: rad, fill: el.color, opacity: opItem, stroke: DATA.look.ground, "stroke-width": 2.4 }}));
          }}
        }}
        const lbl = svgEl("text", {{ x: bx + bw * 0.5, y: y0 - step * 0.5 - 18, fill: DATA.look.ink_primary, "font-size": 28, "font-weight": "700", "text-anchor": "middle" }});
        lbl.textContent = dynLabel;
        g.appendChild(lbl);
        svgTarget.appendChild(g);
      }} else if (el.kind === "equation_balance" && el.eq_balance) {{
        const g = svgEl("g", {{ opacity: p, "data-hf-elem": el.id, "data-hf-role": "panel" }});
        const idx = sweepIdxFor(el,t);
        const frame = idx >= 0 ? el.sweep_frames_px[idx] : null;
        const lhs = frame && frame.lhs ? frame.lhs : el.eq_balance.lhs;
        const rhs = frame && frame.rhs ? frame.rhs : el.eq_balance.rhs;
        const pending=(el.sweep_segments||[]).find(s=>t>=s.t0&&t<s.t1);
        const nextFrame=pending?el.sweep_frames_px.reduce((best,k)=>Math.abs(k.u-pending.u1)<Math.abs(best.u-pending.u1)?k:best):null;
        const op = nextFrame&&nextFrame.operation?nextFrame.operation:(frame && frame.operation ? frame.operation : el.eq_balance.label);
        const cx = bx + bw * 0.5, baseY = by + bh * 0.77, beamY = by + bh * 0.56;
        const span = bw * 0.245, panW = bw * 0.40;
        const panH = Math.min(112,bh*0.18);
        const font = Math.min(52,panH*0.48);
        const ctx = document.createElement("canvas").getContext("2d");
        const family = getComputedStyle(svgTarget).fontFamily;
        function addText(txt, x, y, maxW, maxFont, role, color) {{
          let size = maxFont;
          ctx.font = "700 " + size + "px " + family;
          while (ctx.measureText(txt).width > maxW && size > 18) {{
            size -= 2; ctx.font = "700 " + size + "px " + family;
          }}
          if(ctx.measureText(txt).width > maxW) throw new Error("Equation teaching text does not fit");
          const tEl=svgEl("text", {{x,y,fill:color,"font-size":size,"font-weight":"700","text-anchor":"middle","data-hf-math":role}});
          tEl.textContent=txt;g.appendChild(tEl);
        }}
        addText(op,cx,by+bh*0.22,bw*0.86,Math.min(38,bh*0.075),"operation",DATA.look.ink_primary);
        g.appendChild(svgEl("polygon", {{ points: [[cx-36,baseY],[cx+36,baseY],[cx,beamY+8]].map(v=>v.join(",")).join(" "), fill: DATA.look.accent_secondary }}));
        g.appendChild(svgEl("line", {{ x1: cx-span, y1:beamY, x2:cx+span, y2:beamY, stroke:DATA.look.ink_primary,"stroke-width":5,"stroke-linecap":"round" }}));
        [[-span,lhs,"lhs"],[span,rhs,"rhs"]].forEach(([dx,txt,role])=>{{
          const px=cx+dx;
          g.appendChild(svgEl("rect", {{x:px-panW/2,y:beamY-panH-10,width:panW,height:panH,rx:12,fill:DATA.look.surface,stroke:el.color,"stroke-width":2.6}}));
          addText(txt,px,beamY-panH/2+font*0.25-10,panW*0.88,font,role,DATA.look.ink_primary);
        }});
        addText("=",cx,beamY-panH/2+font*0.25-10,bw*0.075,font,"equals",DATA.look.ink_muted);
        if(frame && idx>0) addText("Same operation on both sides",cx,by+bh*0.88,bw*0.86,Math.min(28,bh*0.06),"invariant",DATA.look.ink_muted);
        svgTarget.appendChild(g);
      }} else if (el.kind === "concept_card" && el.concept_card && el.concept_card.mode === "panel") {{
        const steps = el.concept_card.steps || [];
        const shown = el.step_times ? el.step_times.filter(at => t >= at).length : steps.length;
        const panel = document.createElement("div");
        panel.setAttribute("data-hf-elem", el.id);
        panel.setAttribute("data-hf-role", "panel");
        const padP = px(34, 22);
        panel.style.cssText = `position:absolute;left:${{Math.round(bx)}}px;top:${{Math.round(by)}}px;width:${{Math.round(bw)}}px;` +
          `box-sizing:border-box;padding:${{padP}}px ${{padP}}px ${{Math.round(padP * 0.8)}}px;border-radius:${{px(22, 14)}}px;` +
          `background:${{DATA.look.surface}};background:color-mix(in srgb, ${{DATA.look.surface}} 62%, transparent);` +
          `color:${{DATA.look.ink_primary}};opacity:${{p}};`;
        const title = document.createElement("div");
        renderMathText(title, el.concept_card.title || "", false);
        title.style.cssText = `font-size:${{px(40, 26)}}px;font-weight:700;line-height:1.15;margin-bottom:${{px(22, 14)}}px;color:${{DATA.look.ink_primary}};`;
        panel.appendChild(title);
        const rows = [];
        steps.forEach((txt, i) => {{
          if (i >= shown) return;
          const row = document.createElement("div");
          const current = i === shown - 1;
          row.style.cssText = `display:flex;align-items:baseline;gap:${{px(14, 10)}}px;margin:${{px(12, 8)}}px 0;` +
            `opacity:${{current ? 1 : 0.5}};`;
          const dot = document.createElement("span");
          dot.style.cssText = `flex:0 0 auto;width:${{px(10, 7)}}px;height:${{px(10, 7)}}px;border-radius:50%;` +
            `background:${{current ? el.color : DATA.look.ink_muted}};transform:translateY(-${{px(4, 3)}}px);`;
          const body = document.createElement("span");
          body.style.cssText = `flex:1 1 auto;min-width:0;white-space:nowrap;font-size:${{px(34, 22)}}px;line-height:1.3;`;
          const formula = String(txt).includes("$") || (MATH_LINE.test(txt) && (String(txt).match(/[A-Za-z]{{4,}}/g) || []).length <= 3);
          body.dataset.formula = formula ? "1" : "0";
          if (!formula) body.style.whiteSpace = "normal";
          renderMathText(body, txt, formula);
          row.appendChild(dot); row.appendChild(body);
          panel.appendChild(row); rows.push(body);
        }});
        overlay.appendChild(panel);
        // Fit: shrink a line (never below 24 px at 1080p) rather than wrapping inside a formula;
        // only plain sentences that still do not fit are allowed to wrap between words.
        const minFs = px(24, 17);
        for (const body of rows) {{
          let fs = px(34, 22);
          if (body.dataset.formula !== "1") continue;
          while (body.scrollWidth > body.clientWidth + 1 && fs > minFs) {{ fs -= 1; body.style.fontSize = fs + "px"; }}
          if (body.scrollWidth > body.clientWidth + 1) body.style.whiteSpace = "normal";
        }}
        let guard = 0;
        while (panel.offsetHeight > bh && guard++ < 12) {{
          for (const body of rows) body.style.fontSize = Math.max(minFs, parseFloat(body.style.fontSize || px(34, 22)) - 2) + "px";
        }}
        panel.style.top = Math.round(by + Math.max(0, (bh - panel.offsetHeight) * 0.5)) + "px";
      }} else if (el.kind === "concept_card" && el.concept_card) {{
        const g = svgEl("g", {{ opacity: p, "data-hf-elem": el.id, "data-hf-role": "panel" }});
        const cw = Math.min(bw * 0.96, 1580);
        const ctx = document.createElement("canvas").getContext("2d");
        const family = getComputedStyle(svgTarget).fontFamily;
        const measure = (text, size, weight) => {{
          ctx.font = weight + " " + size + "px " + family;
          return ctx.measureText(text).width;
        }};
        const pad = Math.max(16, Math.min(36, cw * 0.045));
        const available = cw - 2 * pad;
        function wrap(text, size, weight) {{
          const lines = [];
          let line = "";
          for (const word of String(text).trim().split(/\\s+/)) {{
            if (!word) continue;
            if (measure(word, size, weight) > available) return null;
            const candidate = line ? line + " " + word : word;
            if (line && measure(candidate, size, weight) > available) {{
              lines.push(line); line = word;
            }} else {{ line = candidate; }}
          }}
          if (line) lines.push(line);
          return lines;
        }}
        let fit = null;
        for (let body = Math.max(24, Math.min(46, Math.floor(cw / 17))); body >= 20; body -= 2) {{
          const head = Math.round(body * 1.18);
          const header = wrap(el.concept_card.title || "", head, 700);
          const practice = el.concept_card.mode === "practice";
          const isKey=(i)=>/^(Answer|Exact|Result|Final)/i.test((el.concept_card.steps||[])[i]||"");
          const wrapped = (el.concept_card.steps || []).map((v, i) => wrap(practice ? v : (i + 1) + ". " + v, body, isKey(i)?700:500));
          if (!header || wrapped.some(v => v === null)) continue;
          const rows = wrapped.flatMap((lines,i)=>lines.map((line,j)=>({{line,choice:practice&&i>0,first:j===0,key:isKey(i),step:i}})));
          const headH = head * 1.24, rowH = body * 1.30;
          const cardH = 2 * pad + header.length * headH + (rows.length ? 12 : 0) + rows.length * rowH + rows.filter(r=>r.choice&&r.first).length*8;
          if (cardH <= bh * 0.90) {{
            fit = {{body, head, header, rows, headH, rowH, cardH}};
            break;
          }}
        }}
        if (!fit) throw new Error("Concept card cannot fit readable text; split the explanation.");
        const cx0 = bx + (bw - cw) * 0.5;
        const isBottomStack = (el.panel_slot === "bottom") || (DATA.height > DATA.width && by > DATA.height * 0.42);
        const cy0 = isBottomStack
          ? by + (bh - fit.cardH) * 0.30
          : by + (bh - fit.cardH) * 0.5;
        g.appendChild(svgEl("rect", {{x: cx0, y: cy0, width: cw, height: fit.cardH, rx: 18, fill: DATA.look.surface, stroke: el.color, "stroke-width": 2.0}}));
        let y = cy0 + pad;
        fit.header.forEach(ln => {{
          const txt = svgEl("text", {{x: cx0 + pad, y: y + fit.head, fill: el.color, "font-size": fit.head, "font-weight": "700"}});
          txt.textContent = ln; g.appendChild(txt); y += fit.headH;
        }});
        if(fit.rows.length) g.appendChild(svgEl("line", {{x1:cx0+pad,x2:cx0+cw-pad,y1:y+3,y2:y+3,stroke:DATA.look.grid_line,"stroke-opacity":.65}}));
        y += fit.rows.length ? 12 : 0;
        const shown = el.step_times ? el.step_times.filter(at=>t>=at).length : Infinity;
        fit.rows.forEach(row => {{
          if(row.choice&&row.first) y+=8;
          if(row.step<shown) {{
            if(el.step_times && row.step===shown-1) g.appendChild(svgEl("rect",{{x:cx0+pad-7,y:y+1,width:available+14,height:fit.rowH,rx:7,fill:el.color,"fill-opacity":.10}}));
            const color=row.key?el.color:DATA.look.ink_primary, weight=row.key?"700":"500";
            const frac = row.key ? row.line.match(/^(.*?)([−-]?\\d+)\\/(\\d+)$/) : null;
            const prefix = frac ? frac[1] : "";
            const fw=frac?Math.max(measure(frac[2],fit.body*.58,weight),measure(frac[3],fit.body*.58,weight))+8:0;
            if(frac && measure(prefix,fit.body,weight)+fw<=available) {{
              const left=cx0+pad+measure(prefix,fit.body,weight);
              const t0=svgEl("text",{{x:cx0+pad,y:y+fit.body,fill:color,"font-size":fit.body,"font-weight":weight}});
              t0.textContent=prefix;g.appendChild(t0);
              const top=svgEl("text",{{x:left+fw/2,y:y+fit.body*.56,fill:color,"font-size":fit.body*.58,"font-weight":weight,"text-anchor":"middle"}});
              const bottom=svgEl("text",{{x:left+fw/2,y:y+fit.body*1.22,fill:color,"font-size":fit.body*.58,"font-weight":weight,"text-anchor":"middle"}});
              top.textContent=frac[2];bottom.textContent=frac[3];g.appendChild(top);
              g.appendChild(svgEl("line",{{x1:left+1,x2:left+fw-1,y1:y+fit.body*.67,y2:y+fit.body*.67,stroke:color,"stroke-width":1.6}}));
              g.appendChild(bottom);
            }} else {{
              const txt=svgEl("text",{{x:cx0+pad,y:y+fit.body,fill:color,"font-size":fit.body,"font-weight":weight}});
              txt.textContent=row.line;g.appendChild(txt);
            }}
          }}
          y+=fit.rowH;
        }});
        svgTarget.appendChild(g);
      }} else if (el.kind === "equation") {{
        const card = document.createElement("div");
        card.className = "hf-eq-card";
        card.setAttribute("data-hf-elem", el.id);
        card.style.opacity = String(p);
        const inner = document.createElement("div");
        inner.className = el.card ? "hf-eq-inner" : "hf-eq-bare";
        if (el.card) inner.style.borderColor = el.color;
        else inner.style.color = el.color;
        if (window.katex && el.tex) {{
          try {{
            window.katex.render(String(el.tex), inner, {{ throwOnError: false, displayMode: false }});
          }} catch (_e) {{
            inner.textContent = el.eq_text || el.label;
          }}
        }} else {{
          inner.textContent = el.eq_text || el.label;
        }}
        card.appendChild(inner);
        overlay.appendChild(card);
        const availW = Math.max(200, (DATA.eq_box ? DATA.eq_box[2] : DATA.width * 0.85) - 32);
        const rectInner = inner.getBoundingClientRect();
        if (rectInner.width > availW) {{
          const sEq = Math.max(0.55, availW / rectInner.width);
          inner.style.transform = `scale(${{sEq.toFixed(3)}})`;
        }}
      }} else if (el.kind === "matrix" && el.matrix) {{
        const mat = document.createElement("div");
        mat.className = "hf-matrix";
        mat.setAttribute("data-hf-elem", el.id);
        mat.style.opacity = String(p);
        const cols = el.matrix[0] ? el.matrix[0].length : 2;
        mat.style.gridTemplateColumns = `repeat(${{cols}}, auto)`;
        mat.style.left = `${{Math.round(bx + bw * 0.28)}}px`;
        mat.style.top = `${{Math.round(by + bh * 0.30)}}px`;
        for (const r of el.matrix) {{
          for (const c of r) {{
            const cell = document.createElement("span");
            cell.textContent = String(c);
            mat.appendChild(cell);
          }}
        }}
        overlay.appendChild(mat);
      }} else if (el.kind === "table") {{
        const tbl = document.createElement("table");
        tbl.className = "hf-table";
        tbl.setAttribute("data-hf-elem", el.id);
        tbl.style.opacity = String(p);
        tbl.style.left = `${{Math.round(bx + bw * 0.5)}}px`;
        tbl.style.top = `${{Math.round(by + bh * 0.48)}}px`;
        tbl.style.transform = "translate(-50%, -50%)";
        if (el.headers && el.headers.length) {{
          const tr = document.createElement("tr");
          for (const h of el.headers) {{ const th = document.createElement("th"); th.textContent = h; tr.appendChild(th); }}
          tbl.appendChild(tr);
        }}
        for (const row of (el.rows || [])) {{
          const tr = document.createElement("tr");
          for (const v of row) {{ const td = document.createElement("td"); td.textContent = v; tr.appendChild(td); }}
          tbl.appendChild(tr);
        }}
        overlay.appendChild(tbl);
      }} else if (el.kind === "annotation" && el.text_pos) {{
        const swi = sweepIdxFor(el, t);
        const annLabel = (swi >= 0 && el.sweep_frames_px[swi] && el.sweep_frames_px[swi].label)
          ? el.sweep_frames_px[swi].label
          : (el.text || el.label);
        const isReadout = annLabel.includes("=") || annLabel.includes("|");
        const fsAnn = isReadout ? Math.max(20, DATA.typo.body_px - 3) : DATA.typo.body_px;
        if (el.callout_target && el.callout_target.length === 2) {{
          // Callout: label on the graph with an arrow to the computed point it describes.
          const fsC = px(28, 20);
          const tw = annLabel.length * fsC * 0.55, th = fsC * 1.2;
          const tx = el.text_pos[0], ty = el.text_pos[1];
          const [gx, gy] = el.callout_target;
          const sx = Math.max(tx - tw / 2, Math.min(tx + tw / 2, gx));
          const sy = gy > ty ? ty + th * 0.35 : ty - th * 0.85;
          const gC = svgEl("g", {{ opacity: p, "data-hf-elem": el.id, "data-hf-role": "callout" }});
          if (Math.hypot(gx - sx, gy - sy) > 14) {{
            gC.appendChild(svgEl("line", {{ x1: sx, y1: sy, x2: gx + (sx - gx) * 0.08, y2: gy + (sy - gy) * 0.08,
              stroke: el.color, "stroke-width": px(3, 2.2), "marker-end": "url(#hf-arrow)" }}));
          }}
          gC.appendChild(svgEl("circle", {{ cx: gx, cy: gy, r: px(7, 5), fill: "none", stroke: el.color, "stroke-width": px(3, 2.2) }}));
          const txt = svgEl("text", {{ x: tx, y: ty, fill: el.color, "font-size": fsC, "font-weight": "700", "text-anchor": "middle",
            "paint-order": "stroke", stroke: DATA.look.ground, "stroke-width": px(6, 4) }});
          txt.textContent = annLabel;
          gC.appendChild(txt);
          svgTarget.appendChild(gC);
        }} else if (isReadout) {{
          const rw = Math.min(DATA.width * 0.42, Math.max(220, annLabel.length * fsAnn * 0.56 + 28));
          const rh = fsAnn * 1.65;
          const gAnn = svgEl("g", {{ opacity: p, "data-hf-elem": el.id }});
          gAnn.appendChild(svgEl("rect", {{ x: el.text_pos[0] - rw * 0.5, y: el.text_pos[1] - rh * 0.68, width: rw, height: rh, rx: 8, fill: DATA.look.surface, stroke: DATA.look.surface_border, "stroke-width": 1.2 }}));
          const txt = svgEl("text", {{ x: el.text_pos[0], y: el.text_pos[1], fill: el.color, "font-size": fsAnn, "font-weight": "600", "text-anchor": "middle", "font-variant-numeric": "tabular-nums" }});
          txt.textContent = annLabel;
          gAnn.appendChild(txt);
          svgTarget.appendChild(gAnn);
        }} else {{
          const txt = svgEl("text", {{ x: el.text_pos[0], y: el.text_pos[1], fill: el.color, "font-size": fsAnn, "font-weight": "700", "text-anchor": "middle", opacity: p, "data-hf-elem": el.id }});
          txt.textContent = annLabel;
          svgTarget.appendChild(txt);
        }}
      }}
    }}
    if (activeBeat && activeBeat.countdown_timer && activeBeat.speech_end && t >= activeBeat.speech_end && t < activeBeat.end) {{
      const remS = Math.max(0.1, activeBeat.end - t).toFixed(1);
      const pill = document.createElement("div");
      pill.style.cssText = `position:absolute;top:24px;right:48px;padding:10px 18px;border-radius:999px;background:${{DATA.look.surface}};border:2px solid ${{DATA.look.accent_primary}};color:${{DATA.look.ink_primary}};font-size:22px;font-weight:700;font-variant-numeric:tabular-nums;`;
      pill.textContent = `Pause & Think: ${{remS}}s`;
      overlay.appendChild(pill);
    }}
  }}

  window.__HF_SEMANTIC_SNAPSHOT = (ids) => {{
    const found = new Map();
    for(const node of layers.querySelectorAll("[data-hf-elem]")) {{
      const id = node.getAttribute("data-hf-elem");
      if(ids.includes(id)) found.set(id,node);
    }}
    const result = {{}};
    for (const id of ids) {{
      const el=DATA.elements.find(e=>e.id===id);
      const node=found.get(id);
      if(!el||!node) {{result[id]={{visible:false}};continue;}}
      const rect=node.getBoundingClientRect();
      let opacity=1;
      for(let n=node;n&&n!==layers;n=n.parentElement) opacity*=Number(getComputedStyle(n).opacity);
      const observed={{visible:opacity>0.75 && (rect.width>0 || rect.height>0) && getComputedStyle(node).visibility==="visible"}};
      const num=(n,k)=>n&&n.hasAttribute(k)?Number(n.getAttribute(k)):null;
      const label=()=>node.querySelector("text:last-child")?.textContent||"";
      if(el.kind==="number_line") {{
        const dot=node.querySelector("circle");
        observed.cx=num(dot,"cx"); observed.label=label();
      }} else if(el.kind==="counting_group") {{
        observed.active=Array.from(node.children).filter(n=>["rect","circle","polygon"].includes(n.localName)&&num(n,"opacity")===1).length;
        observed.label=label();
      }} else if(el.kind==="fraction_bar"||el.kind==="fraction_circle"||el.kind==="array_grid") {{
        const parts=Array.from(node.children).filter(n=>n.localName===(el.kind==="fraction_circle"?"path":"rect"));
        observed.parts=parts.length;observed.filled=parts.filter(n=>n.getAttribute("fill")===el.color).length;observed.label=label();
      }} else if(el.kind==="rectangle_set") {{
        const rectangles=Array.from(node.querySelectorAll("[data-hf-rect]"));
        observed.rectangle_count=rectangles.length;
        for(const r of rectangles) {{
          const i=r.getAttribute("data-hf-rect");
          for(const k of ["x","y","width","height"]) observed["rect_"+i+"_"+k]=num(r,k);
        }}
      }} else if(el.kind==="bar_chart") {{
        const bars=Array.from(node.querySelectorAll("[data-hf-bar]"));
        observed.bar_count=bars.length;
        observed.bar_highlight_indices=bars.filter(b=>num(b,"stroke-width")>=3 && b.getAttribute("stroke")!=="none").map(b=>Number(b.getAttribute("data-hf-bar")));
        const reference=node.querySelector('[data-hf-bar-reference="line"]');
        observed.bar_reference_present=Boolean(reference);
        if(reference) {{
          observed.bar_reference_y=num(reference,"y1");
          observed.bar_reference_y2=num(reference,"y2");
          observed.bar_reference_label=node.querySelector('[data-hf-bar-reference="label"]')?.textContent||"";
        }}
        for(const bar of bars) {{
          const i=bar.getAttribute("data-hf-bar");
          observed["bar_height_"+i]=num(bar,"height");
          observed["bar_value_"+i]=node.querySelector('[data-hf-bar-value="'+i+'"]')?.textContent||"";
        }}
      }} else if(el.kind==="equation_balance") {{
        for(const k of ["lhs","rhs","operation"]) observed[k]=node.querySelector('[data-hf-math="'+k+'"]')?.textContent||"";
      }} else if(el.kind==="point") {{
        observed.cx=num(node,"cx");observed.cy=num(node,"cy");
      }} else if(el.kind==="line"||el.kind==="vector") {{
        for(const k of ["x1","y1","x2","y2"]) observed[k]=num(node,k);
      }} else if(el.kind==="heatmap") {{
        const cells=Array.from(node.querySelectorAll("[data-hf-cell]"));
        observed.cell_count=cells.length;
        observed.cell_highlight_indices=cells.filter(c=>c.getAttribute("data-hf-hl")==="1").map(c=>Number(c.getAttribute("data-hf-cell")));
        for(const c of cells) observed["cell_value_"+c.getAttribute("data-hf-cell")]=c.getAttribute("data-hf-value")||"";
      }} else if(el.kind==="graph_network") {{
        const edges=Array.from(node.querySelectorAll("[data-hf-edge]"));
        observed.node_count=node.querySelectorAll("[data-hf-node]").length;
        observed.edge_highlight_indices=edges.filter(e=>e.getAttribute("data-hf-hl")==="1").map(e=>Number(e.getAttribute("data-hf-edge")));
      }}
      result[id]=observed;
    }}
    return result;
  }};

  window.__HF_SEEK = (t) => {{
    const ts = Number(t) || 0;
    prevSig = computeRenderSig(ts);
    renderAtTime(ts);
    return true;
  }};
{AUDIT_JS_SNIPPET}
  window.__HF_STEP = (t, doAudit) => {{
    const ts = Number(t) || 0;
    const sig = computeRenderSig(ts);
    const changed = sig !== prevSig;
    if (changed) {{
      prevSig = sig;
      renderAtTime(ts);
    }}
    const issues = doAudit ? window.__HF_AUDIT_LAYOUT() : [];
    return {{ changed, issues }};
  }};
  window.__HF_STEP_BATCH = (startIdx, maxRun, fps, nextAuditIdx) => {{
    const s0 = startIdx | 0;
    const ts = s0 / fps;
    const sig0 = computeRenderSig(ts);
    const changed = sig0 !== prevSig;
    if (changed) {{
      prevSig = sig0;
      renderAtTime(ts);
    }}
    const issues = (s0 === nextAuditIdx) ? window.__HF_AUDIT_LAYOUT() : [];
    let runLen = 1;
    const lim = Math.max(1, maxRun | 0);
    while (s0 !== nextAuditIdx && runLen < lim) {{
      const fi = s0 + runLen;
      if (fi === nextAuditIdx) break;
      if (computeRenderSig(fi / fps) !== prevSig) break;
      runLen += 1;
    }}
    return {{ changed, runLen, issues }};
  }};

  renderAtTime(0);
}})();
"""

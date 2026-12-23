"""HTML5/SVG document compiler for HyperFramesBackend."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from studio.ai.world_model import materialize_constructions
from studio.audio.tts import AudioTimeline, SyncedBeat, parse_script
from studio.design.spec import DesignSpec
from studio.io_utils import atomic_json
from studio.layout.solver import PixelBox, compute_adaptive_zones, resolve_composition_layout
from studio.layout.teaching_panels import allocate_panels
from studio.renderers.hyperframes.captions import build_hyperframes_captions
from studio.renderers.hyperframes.components import compile_scene_object_element
from studio.renderers.hyperframes.runtime import build_runtime_js
from studio.renderers.hyperframes.semantic_timeline import checkpoint, deadline_window
from studio.renderers.hyperframes.typography import KATEX_DIR, build_font_css

if TYPE_CHECKING:
    from studio.ai.scene_schema import SceneV3, VideoPlanV3


def _build_beat_windows(
    plan: "VideoPlanV3",
    audio_timeline: AudioTimeline | None,
) -> tuple[list[dict[str, Any]], list[SyncedBeat], float]:
    """Build per-scene beat windows and synced beats from audio alignment or estimated timing."""
    beat_windows: list[dict[str, Any]] = []
    synced_beats: list[SyncedBeat] = []
    if audio_timeline is not None and audio_timeline.beats:
        t_total = float(audio_timeline.total_duration)
        by_id = {b.id: b for b in audio_timeline.beats}
        cursor = 0.0
        for sc in plan.scenes:
            sb = by_id.get(sc.scene_id)
            if sb is not None:
                synced_beats.append(sb)
                start_s, end_s = float(sb.start_time), float(sb.end_time)
                words = [{"w": w[0], "s": round(float(w[1]), 4), "e": round(float(w[2]), 4)} for w in sb.words]
                cursor = end_s
            else:
                est = max(2.5, len(sc.narration.split()) / 2.08 + 0.3)
                start_s, end_s = cursor, cursor + est
                words = []
                cursor = end_s
            marks_map = {k: round(float(v), 4) for k, v in getattr(sb, "marks", {}).items()} if sb is not None else {}
            beat_windows.append(
                {
                    "scene_id": sc.scene_id,
                    "start": round(start_s, 4),
                    "end": round(end_s, 4),
                    "speech_end": round(float(sb.start_time + getattr(sb, "speech_duration", end_s - start_s)), 4) if sb is not None else round(end_s, 4),
                    "think_pause_s": float(getattr(sc, "think_pause_s", 0.30)),
                    "countdown_timer": bool(getattr(sc, "countdown_timer", False)),
                    "speaker": getattr(sc, "speaker", "narrator"),
                    "purpose": sc.purpose,
                    "caption": re.sub(r"<bookmark\b[^>]*>|\*", "", sc.narration).strip(),
                    "words": words,
                    "marks": marks_map,
                }
            )
        return beat_windows, synced_beats, t_total

    cursor = 0.0
    for sc in plan.scenes:
        clean_txt, script_tokens, mark_idx = parse_script(sc.narration)
        toks = [token.text for token in script_tokens]
        dur = max(2.5, len(toks) / 2.08 + 0.35)
        w_dur = (dur - 0.3) / max(1, len(toks))
        words_raw = [
            [tok, round(cursor + i * w_dur, 4), round(cursor + (i + 1) * w_dur, 4), False]
            for i, tok in enumerate(toks)
        ]
        synced_beats.append(
            SyncedBeat(
                id=sc.scene_id,
                narration=clean_txt,
                caption=sc.purpose,
                audio_path="",
                start_time=round(cursor, 4),
                end_time=round(cursor + dur, 4),
                speech_duration=round(max(0.2, dur - 0.3), 4),
                total_duration=round(dur, 4),
                words=words_raw,
                marks={name: round(cursor + min(i, len(toks)) * w_dur, 4) for name, i in mark_idx.items()},
                speaker=getattr(sc, "speaker", "narrator"),
            )
        )
        beat_windows.append(
            {
                "scene_id": sc.scene_id,
                "start": round(cursor, 4),
                "end": round(cursor + dur, 4),
                "speaker": getattr(sc, "speaker", "narrator"),
                "purpose": sc.purpose,
                "caption": clean_txt,
                "marks": dict(synced_beats[-1].marks),
                "speech_end": round(cursor + dur - 0.3, 4),
                "words": [{"w": w[0], "s": w[1], "e": w[2]} for w in words_raw],
            }
        )
        cursor += dur
    return beat_windows, synced_beats, max(0.5, cursor)


def _resolve_default_geom_ranges(sc: "SceneV3") -> tuple[list[float], list[float]]:
    """Compute fallback x/y bounds covering unaxed polygon and probability region vertices."""
    unaxed_pts = [
        pt
        for o in sc.objects
        if o.kind in ("polygon", "probability_region") and not o.axes_id and o.vertices
        for pt in o.vertices
    ]
    if not unaxed_pts:
        return [-3.5, 3.5], [-2.5, 2.5]
    ux = [float(p[0]) for p in unaxed_pts]
    uy = [float(p[1]) for p in unaxed_pts]
    pad_x = max(0.4, 0.15 * (max(ux) - min(ux) or 1.0))
    pad_y = max(0.4, 0.15 * (max(uy) - min(uy) or 1.0))
    return [min(ux) - pad_x, max(ux) + pad_x], [min(uy) - pad_y, max(uy) + pad_y]


def _retire_replaced_panel_elements(
    elements_payload: list[dict[str, Any]],
    sc: "SceneV3",
    comp: str,
    t_start: float,
    referenced_ids: set[str],
) -> None:
    """Hide prior panel elements superseded by new stage-level panel objects."""
    panel_kinds = ("axes", "table", "matrix", "bar_chart", "graph_network", "heatmap")
    if not any(o.kind in panel_kinds for o in sc.objects):
        return
    new_slots = {getattr(o, "panel_slot", "auto") for o in sc.objects if o.kind in panel_kinds}
    is_split_keep = bool(new_slots <= {"right", "bottom"}) and comp in (
        "side_by_side_comparison",
        "stacked_comparison",
        "plot_with_panel",
        "time_frequency_split",
        "multi_view_dashboard",
    )
    retire_kinds = (
        "axes", "table", "matrix", "bar_chart", "graph_network", "heatmap",
        "annotation", "function_plot", "parametric_curve", "data_series",
        "mechanical_body", "vector_field", "equation",
    )
    retired_axes: set[str] = set()
    for el in elements_payload:
        if el["hide_at"] > t_start and el["id"] not in referenced_ids and el.get("axes_id") not in referenced_ids:
            if is_split_keep and el.get("panel_slot") in ("left", "top"):
                continue
            if is_split_keep and el.get("axes_id") and any(
                p.get("id") == el.get("axes_id") and p.get("panel_slot") in ("left", "top")
                for p in elements_payload
            ):
                continue
            if el["kind"] in retire_kinds:
                el["hide_at"] = round(t_start, 4)
                if el["kind"] == "axes":
                    retired_axes.add(el["id"])
    if retired_axes:
        for el in elements_payload:
            if el["hide_at"] > t_start and el.get("axes_id") in retired_axes and el["id"] not in referenced_ids:
                el["hide_at"] = round(t_start, 4)


def _compile_scene_state_events(
    sc: "SceneV3",
    bw_info: dict[str, Any],
    marks_for_scene: dict[str, float],
    t_start: float,
    t_end: float,
    elements_payload: list[dict[str, Any]],
    obj_by_id: dict[str, Any],
    swept_model_u: dict[str, float],
    axes_specs: dict[str, tuple[list[float], list[float], tuple[float, float, float, float]]],
    default_geom_xr: list[float],
    default_geom_yr: list[float],
    stage_box: list[float],
    semantic_checkpoints: list[dict[str, Any]],
    zoom_events: list[dict[str, Any]],
) -> set[str]:
    """Compile sweep, semantic-deadline, zoom, and affine transform events for one scene."""
    scene_swept_models: set[str] = set()
    for ev in sc.events:
        if ev.op in ("animate_param", "set_param", "iterate_states", "interpolate_values"):
            sw_t0 = float(marks_for_scene[ev.anchor_mark]) if (ev.anchor_mark and ev.anchor_mark in marks_for_scene) else (t_start + 0.15)
            sw_dur = max(0.35 if ev.op == "set_param" else 0.8, float(ev.duration_s or (0.55 if ev.op == "set_param" else max(1.4, (t_end - sw_t0) * 0.85))))
            sw_t1 = round(min(t_end - 0.05, sw_t0 + sw_dur), 4)
            deadline = None
            if ev.end_anchor_mark is not None or ev.expected_end_param is not None:
                if not ev.anchor_mark or not ev.end_anchor_mark or ev.expected_end_param is None:
                    raise ValueError(f"{sc.scene_id}: incomplete semantic event")
                sw_t0, sw_t1, deadline = deadline_window(marks_for_scene, ev.anchor_mark, ev.end_anchor_mark, t_start, t_end)
                if deadline > float(bw_info.get("speech_end", t_end)) + 1e-4:
                    raise ValueError(f"{sc.scene_id}: result bookmark outside speech")
            tgt_obj = obj_by_id.get(ev.target_id)
            t_mid = str(getattr(tgt_obj, "model_id", "") or ev.target_id)
            u0_cur = float(swept_model_u.get(t_mid, 0.0))
            if ev.op == "set_param" and ev.target_param is not None:
                kfs = getattr(tgt_obj, "sweep_keyframes", []) or []
                if kfs:
                    best_i = min(range(len(kfs)), key=lambda i: abs(float(kfs[i].param) - float(ev.target_param)))
                    u1_val = float(kfs[best_i].u if kfs[best_i].u is not None else (best_i / max(1, len(kfs) - 1)))
                else:
                    u1_val = float(ev.target_param)
                u0_val = u0_cur
            elif ev.param_range and len(ev.param_range) == 2:
                u0_val, u1_val = float(ev.param_range[0]), float(ev.param_range[1])
            else:
                u0_val, u1_val = (u0_cur if ev.op == "set_param" else 0.0), 1.0
            scene_swept_models.add(t_mid)
            swept_model_u[t_mid] = u1_val
            seg_rec: dict[str, Any] = {
                "t0": round(sw_t0, 4),
                "t1": sw_t1 if deadline is not None else max(round(sw_t0 + 0.25, 4), sw_t1),
                "u0": round(u0_val, 6),
                "u1": round(u1_val, 6),
            }
            if deadline is not None and getattr(tgt_obj, "kind", "") == "equation_balance":
                seg_rec["step_at_end"] = True
            found_contract = False
            for el in elements_payload:
                if el["hide_at"] <= t_start:
                    continue
                el_mid = str(el.get("model_id") or el["id"])
                if el.get("sweep_frames_px") and (el["id"] == ev.target_id or el_mid == t_mid):
                    if deadline is not None and el["id"] == ev.target_id:
                        if any(seg["t1"] > sw_t0 + 1e-5 for seg in el.get("sweep_segments", [])):
                            raise ValueError(f"{sc.scene_id}: overlapping semantic sweeps")
                        el["semantic_sweep"] = True
                        semantic_checkpoints.append(
                            checkpoint(
                                scene_id=sc.scene_id,
                                element=el,
                                u=u1_val,
                                expected_param=float(ev.expected_end_param),
                                deadline=deadline,
                                mark=ev.end_anchor_mark,
                                completed_at=sw_t1,
                            )
                        )
                        found_contract = True
                    el.setdefault("sweep_segments", []).append(seg_rec)
                    el["sweep_t0"] = seg_rec["t0"]
                    el["sweep_t1"] = seg_rec["t1"]
            if deadline is not None and not found_contract:
                raise ValueError(f"{sc.scene_id}: missing observable sweep target {ev.target_id}")
            continue
        if ev.op not in ("move", "rotate", "scale", "zoom"):
            continue
        ev_t0 = float(marks_for_scene[ev.anchor_mark]) if (ev.anchor_mark and ev.anchor_mark in marks_for_scene) else (t_start + 0.35)
        ev_t1 = round(ev_t0 + max(0.35, float(ev.duration_s or 0.9)), 4)
        xr_e, yr_e, ax_e = axes_specs.get(
            getattr(ev, "axes_id", "") or "",
            (default_geom_xr, default_geom_yr, tuple(stage_box)),
        )
        dx_u = float(ev.shift[0]) if ev.shift and len(ev.shift) >= 1 else 0.0
        dy_u = float(ev.shift[1]) if ev.shift and len(ev.shift) >= 2 else 0.0
        sx_px = ax_e[2] / max(0.001, (xr_e[1] - xr_e[0]))
        sy_px = ax_e[3] / max(0.001, (yr_e[1] - yr_e[0]))
        if ev.op == "zoom":
            tgt_el = next((e for e in elements_payload if e["id"] == ev.target_id and e["hide_at"] > t_start), None)
            t_box = tgt_el["box"] if tgt_el else stage_box
            zoom_events.append(
                {
                    "t0": round(ev_t0, 4),
                    "t1": ev_t1,
                    "hold_end": round(t_end, 4),
                    "scale": min(1.85, max(1.06, float(ev.scale_factor or 1.28))),
                    "cx": round(t_box[0] + 0.5 * t_box[2], 1),
                    "cy": round(t_box[1] + 0.5 * t_box[3], 1),
                }
            )
            continue
        tx_record = {
            "t0": round(ev_t0, 4),
            "t1": ev_t1,
            "op": ev.op,
            "dx_px": round(dx_u * sx_px, 2),
            "dy_px": round(-dy_u * sy_px, 2),
            "angle_deg": round(float(ev.angle_deg or 0.0), 3),
            "scale": round(float(ev.scale_factor or 1.0), 4),
        }
        for el in elements_payload:
            if el["hide_at"] <= t_start:
                continue
            if el["id"] == ev.target_id:
                el.setdefault("transforms", []).append(tx_record)
    return scene_swept_models


def _sync_persisted_swept_models(
    sc: "SceneV3",
    t_start: float,
    t_end: float,
    elements_payload: list[dict[str, Any]],
    swept_model_u: dict[str, float],
    scene_swept_models: set[str],
) -> None:
    """Synchronize persisted swept models back to active_model_params or canonical selected_u."""
    active_params_sc = dict(getattr(sc, "active_model_params", {}) or {})
    for mid_k, prev_u in list(swept_model_u.items()):
        if mid_k in scene_swept_models:
            continue
        live_with_model = [
            el
            for el in elements_payload
            if el["hide_at"] > t_start and el.get("sweep_frames_px") and (el.get("model_id") == mid_k or el["id"] == mid_k)
        ]
        if not live_with_model:
            continue
        tgt_u: float | None = None
        if mid_k in active_params_sc:
            f_tgt = float(active_params_sc[mid_k])
            kfs_el = live_with_model[0].get("sweep_frames_px") or []
            if kfs_el:
                best = min(kfs_el, key=lambda kf: abs(float(kf.get("param", 0.0)) - f_tgt))
                tgt_u = float(best.get("u", live_with_model[0].get("selected_u", 0.0)))
        elif abs(prev_u - float(live_with_model[0].get("selected_u", 0.0))) > 1e-4:
            tgt_u = float(live_with_model[0].get("selected_u", 0.0))
        if tgt_u is not None and abs(tgt_u - prev_u) > 1e-4:
            t_reset1 = round(min(t_end - 0.15, t_start + 0.55), 4)
            reset_seg = {"t0": round(t_start, 4), "t1": max(round(t_start + 0.25, 4), t_reset1), "u0": round(prev_u, 6), "u1": round(tgt_u, 6)}
            for el in live_with_model:
                el.setdefault("sweep_segments", []).append(reset_seg)
            swept_model_u[mid_k] = tgt_u


def _build_caption_style_tokens(cap_ir: Any, cap_style: str, lk: Any) -> tuple[str, str, str, str, str]:
    """Resolve caption background, padding, border, backdrop blur, and shadow CSS tokens."""
    use_box = bool(cap_ir.preset and cap_ir.preset.use_box)
    editorial_capsule = cap_style == "editorial" and not use_box
    if use_box:
        cap_bg = lk.surface
        cap_pad = "10px 24px"
        cap_border = f"1px solid {lk.surface_border}"
        cap_blur = ""
    elif editorial_capsule:
        cap_bg = f"color-mix(in srgb, {lk.surface} 74%, transparent)"
        cap_pad = "7px 22px"
        cap_border = f"1px solid color-mix(in srgb, {lk.ink_muted} 16%, transparent)"
        cap_blur = "backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px);"
    else:
        cap_bg = "transparent"
        cap_pad = "4px 12px 8px"
        cap_border = "none"
        cap_blur = ""
    cap_shadow = (
        "none"
        if lk.is_light
        else ("0 8px 24px rgba(0, 0, 0, 0.32)" if (use_box or editorial_capsule) else "0 2px 10px rgba(0, 0, 0, 0.48)")
    )
    return cap_bg, cap_pad, cap_border, cap_blur, cap_shadow


def _render_html_document(
    *,
    plan_title: str,
    design: DesignSpec,
    zones: Any,
    stage_w: float,
    cap_ir: Any,
    cap_style: str,
    payload_json: str,
) -> str:
    """Render the standalone offline HTML5/SVG document embedding the runtime script."""
    sz = design.safe_zone
    lk = design.look
    tp = design.typography
    font_rules_css = build_font_css("/fonts/")
    cap_bg, cap_pad, cap_border, cap_blur, cap_shadow = _build_caption_style_tokens(cap_ir, cap_style, lk)
    has_katex = (KATEX_DIR / "katex.min.js").exists() and (KATEX_DIR / "katex.min.css").exists()
    katex_head = (
        '<link rel="stylesheet" href="/vendor/katex/katex.min.css" />\n'
        '<script src="/vendor/katex/katex.min.js"></script>\n'
        if has_katex
        else ""
    )
    safe_title = html.escape(plan_title)
    # JSON is embedded in a script element; JSON escaping alone does not escape HTML end tags.
    escaped_payload = payload_json.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    runtime_js = build_runtime_js(escaped_payload)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{safe_title}</title>
{katex_head}<style>
{font_rules_css}
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
html, body {{
  width: {sz.width}px;
  height: {sz.height}px;
  overflow: hidden;
  background: {lk.ground};
  color: {lk.ink_primary};
  font-family: {tp.body_font};
}}
#canvas-root {{
  position: relative;
  width: {sz.width}px;
  height: {sz.height}px;
  background: {lk.ground};
}}
#svg-stage {{
  position: absolute;
  left: 0;
  top: 0;
  width: {sz.width}px;
  height: {sz.height}px;
}}
#html-overlay {{
  position: absolute;
  left: 0;
  top: 0;
  width: {sz.width}px;
  height: {sz.height}px;
  pointer-events: none;
}}
.hf-eq-card {{
  position: absolute;
  left: {sz.side_margin_px + 16}px;
  right: {sz.side_margin_px + 16}px;
  top: {max(24, int(zones.equation_box.y))}px;
  min-height: 52px;
  height: auto;
  display: flex;
  align-items: center;
  justify-content: center;
  overflow: visible;
}}
.hf-eq-bare {{
  font-family: {tp.math_font};
  font-size: {min(34, max(24, int(tp.equation_px * 0.68)))}px;
  line-height: 1.25;
  font-weight: 600;
  letter-spacing: -0.01em;
  color: {lk.ink_primary};
  max-width: 100%;
  white-space: nowrap;
  transform-origin: center center;
}}
.hf-eq-inner {{
  background: {lk.surface};
  border: 1.4px solid {lk.surface_border};
  border-radius: 12px;
  padding: 6px 20px;
  font-family: {tp.math_font};
  font-size: {min(34, max(24, int(tp.equation_px * 0.66)))}px;
  line-height: 1.25;
  font-weight: 600;
  color: {lk.ink_primary};
  max-width: 100%;
  white-space: nowrap;
  transform-origin: center center;
}}
.hf-table {{
  position: absolute;
  border-collapse: collapse;
  background: {lk.surface};
  border: 1px solid {lk.surface_border};
  border-radius: 10px;
  overflow: hidden;
  font-family: {tp.body_font};
  font-size: {tp.body_px}px;
}}
.hf-table th, .hf-table td {{
  padding: 8px 14px;
  border: 1px solid {lk.surface_border};
  text-align: center;
}}
.hf-table th {{ color: {lk.accent_primary}; font-weight: 700; }}
.hf-matrix {{
  position: absolute;
  display: inline-grid;
  gap: 12px 26px;
  padding: 16px 26px;
  border-left: 3px solid {lk.ink_primary};
  border-right: 3px solid {lk.ink_primary};
  background: transparent;
  font-family: {tp.serif_font};
  font-size: {tp.math_label_px}px;
  font-weight: 700;
}}
.hf-matrix::before, .hf-matrix::after {{
  content: "";
  position: absolute;
  top: 0;
  bottom: 0;
  width: 12px;
  border-top: 3px solid {lk.ink_primary};
  border-bottom: 3px solid {lk.ink_primary};
  pointer-events: none;
}}
.hf-matrix::before {{ left: 0; }}
.hf-matrix::after {{ right: 0; }}
#caption-band {{
  position: absolute;
  left: {sz.side_margin_px}px;
  right: {sz.side_margin_px}px;
  bottom: 18px;
  min-height: {max(64, int(zones.caption_band_px) - 20)}px;
  display: {"none" if cap_style == "off" else "flex"};
  flex-direction: column;
  align-items: center;
  justify-content: center;
  text-align: center;
  gap: 6px;
  isolation: isolate;
}}
#caption-band::before {{
  content: "";
  position: absolute;
  inset: 0 -12px -18px;
  z-index: -1;
  background: linear-gradient(to bottom, transparent, {lk.ground} 45%);
  pointer-events: none;
}}
#speaker-badge {{
  font-family: {tp.display_font};
  font-size: {max(18, tp.body_px - 6)}px;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  font-weight: 700;
  padding: 3px 12px;
  border-radius: 999px;
  background: {lk.surface};
  border: 1px solid {lk.accent_secondary};
  color: {lk.accent_secondary};
  display: none;
}}
#caption-text {{
  font-family: {tp.body_font};
  font-size: {max(28, int(round(tp.caption_px * min(1.0, min(sz.width, sz.height) / 1080.0))))}px;
  line-height: 1.24;
  font-weight: {500 if cap_style in ("editorial", "minimal") else 600};
  letter-spacing: 0.005em;
  font-variant-numeric: tabular-nums;
  color: {lk.ink_primary};
  background: {cap_bg};
  border: {cap_border};
  border-radius: 14px;
  padding: {cap_pad};
  {cap_blur}
  box-shadow: {cap_shadow};
  max-width: {int(stage_w * 0.92)}px;
  max-height: {max(96, int(zones.caption_band_px) - 4)}px;
  overflow: hidden;
}}
#caption-text sub {{ font-size: 0.72em; line-height: 0; vertical-align: sub; }}
.cap-line {{ display: block; }}
.word-active {{ color: {lk.accent_primary if cap_style in ("editorial", "dialogue") else lk.ink_primary}; }}
.word-active-emph {{ color: {lk.accent_primary if cap_style in ("editorial", "dialogue") else lk.ink_primary}; }}
.word-past {{ color: {lk.ink_primary}; }}
.word-past-emph {{ color: {lk.ink_primary}; }}
.word-future {{ color: {lk.ink_primary if cap_style in ("editorial", "minimal", "accessible") else lk.ink_muted}; opacity: {0.62 if cap_style == "editorial" else (0.90 if cap_style in ("minimal", "accessible") else 0.78)}; }}
</style>
</head>
<body>
<div id="canvas-root">
  <svg id="svg-stage" viewBox="0 0 {sz.width} {sz.height}" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <marker id="hf-axis-arrow" markerWidth="7" markerHeight="7" refX="7" refY="3.5" orient="auto">
        <polygon points="0 0, 7 3.5, 0 7" fill="{lk.ink_muted}" />
      </marker>
      <marker id="hf-arrow" markerWidth="10" markerHeight="10" refX="7" refY="3.5" orient="auto">
        <polygon points="0 0, 8 3.5, 0 7" fill="{lk.accent_primary}" />
      </marker>
    </defs>
    <g id="svg-layers"></g>
  </svg>
  <div id="html-overlay"></div>
  <div id="caption-band">
    <div id="speaker-badge"></div>
    <div id="caption-text"></div>
  </div>
</div>
<script>
{runtime_js}
</script>
</body>
</html>
"""


def compile_plan_to_html(
    plan: "VideoPlanV3",
    design: DesignSpec,
    audio_timeline: AudioTimeline | None = None,
    *,
    caption_style: str | None = None,
    caption_ir: Any | None = None,
    meta_out_path: Any | None = None,
    semantic_out_path: Any | None = None,
) -> tuple[str, float]:
    """Compile VideoPlanV3 into standalone deterministic offline HTML5/SVG + Motion runtime."""
    plan = materialize_constructions(plan)
    sz = design.safe_zone
    lk = design.look
    tp = design.typography
    mt = design.motion

    any_eq = any(any(o.kind == "equation" for o in sc.objects) for sc in plan.scenes)
    zones = compute_adaptive_zones(
        design.format_name,
        has_header_banner=False,
        has_equation_strip=any_eq,
        caption_style=caption_style or "editorial",
    )
    stage_x = float(zones.stage_box.x)
    stage_y = float(zones.stage_box.y)
    stage_w = float(zones.stage_box.w)
    stage_h = float(zones.stage_box.h)
    stage_box = [stage_x, stage_y, stage_w, stage_h]

    beat_windows, synced_beats, t_total = _build_beat_windows(plan, audio_timeline)
    cap_ir, cap_style, cues_payload = build_hyperframes_captions(synced_beats, design, caption_style, caption_ir=caption_ir)

    axes_specs: dict[str, tuple[list[float], list[float], tuple[float, float, float, float]]] = {}
    elements_payload: list[dict[str, Any]] = []
    meta_map_hf: dict[str, list[dict[str, Any]]] = {}
    zoom_events: list[dict[str, Any]] = []
    obj_by_id: dict[str, Any] = {}
    swept_model_u: dict[str, float] = {}
    semantic_checkpoints: list[dict[str, Any]] = []

    for s_idx, sc in enumerate(plan.scenes):
        for obj in sc.objects:
            obj_by_id[obj.id] = obj
        bw_info = beat_windows[s_idx]
        t_start, t_end = float(bw_info["start"]), float(bw_info["end"])
        comp = resolve_composition_layout(str(getattr(sc, "composition", "auto")), [o.kind for o in sc.objects], sz.aspect_label)
        sc_zones = compute_adaptive_zones(
            design.format_name,
            has_header_banner=False,
            has_equation_strip=any(o.kind == "equation" for o in sc.objects),
            caption_style=cap_style,
        )
        sc_obstacles = [
            PixelBox(el["box"][0], el["box"][1], el["box"][2], el["box"][3], role=el["kind"])
            for el in elements_payload
            if el["hide_at"] > t_start
        ]
        has_side_ann = any(o.kind == "annotation" for o in sc.objects)
        default_geom_xr, default_geom_yr = _resolve_default_geom_ranges(sc)
        active_eq = [o for o in sc.objects if o.kind == "equation"]
        referenced_ids = (
            {e.target_id for e in sc.events}
            | {e.source_id for e in sc.events if e.source_id}
            | {o.axes_id for o in sc.objects if o.axes_id}
        )
        _retire_replaced_panel_elements(elements_payload, sc, comp, t_start, referenced_ids)

        event_show_at: dict[str, float] = {}
        event_trace_dur: dict[str, float] = {}
        marks_for_scene = bw_info.get("marks", {}) or {}
        for ev in sc.events:
            if ev.op in ("create", "draw", "reveal", "trace", "duplicate", "sequence", "parallel"):
                if ev.anchor_mark and ev.anchor_mark in marks_for_scene:
                    event_show_at[ev.target_id] = float(marks_for_scene[ev.anchor_mark])
                if ev.duration_s is not None and float(ev.duration_s) > 0:
                    event_trace_dur[ev.target_id] = float(ev.duration_s)
            if ev.op == "remove":
                rem_t = round(t_start + min(0.25, mt.exit_s), 4)
                for el in elements_payload:
                    if (el["id"] == ev.target_id or el.get("axes_id") == ev.target_id) and el["hide_at"] > t_start:
                        el["hide_at"] = rem_t

        panel_boxes = (
            allocate_panels(
                sc.objects,
                (sc_zones.stage_box.x, sc_zones.stage_box.y, sc_zones.stage_box.w, sc_zones.stage_box.h),
                portrait=sz.aspect_label == "9:16",
                composition=comp,
            )
            if plan.strategy == "k12_capability_lesson"
            else {}
        )
        ann_idx_local = 0
        for obj in sc.objects:
            hide_at = round(t_total + 1.0, 4) if obj.persist else round(t_end, 4)
            if any(e.op == "remove" and e.target_id == obj.id for e in sc.events):
                hide_at = round(t_start + min(0.4, mt.exit_s), 4)
            obj_show = event_show_at.get(obj.id, t_start)
            el, ann_idx_local = compile_scene_object_element(
                obj,
                design=design,
                sc_zones=sc_zones,
                comp=comp,
                has_side_ann=has_side_ann,
                t_start=obj_show,
                hide_at=hide_at,
                axes_specs=axes_specs,
                default_geom_xr=default_geom_xr,
                default_geom_yr=default_geom_yr,
                sc_obstacles=sc_obstacles,
                ann_idx_local=ann_idx_local,
                panel_box=panel_boxes.get(obj.id),
            )
            if obj.step_anchor_marks:
                if obj.kind != "concept_card" or len(obj.step_anchor_marks) != len(obj.steps_list):
                    raise ValueError(f"{obj.id}: one spoken anchor per card step required")
                if any(mark not in marks_for_scene for mark in obj.step_anchor_marks):
                    raise ValueError(f"{obj.id}: missing spoken card step anchor")
                step_times = [float(marks_for_scene[mark]) for mark in obj.step_anchor_marks]
                if any(not obj_show <= at < t_end for at in step_times) or any(b <= a for a, b in zip(step_times, step_times[1:])):
                    raise ValueError(f"{obj.id}: card step anchors must be ordered within visible scene")
                el["step_times"] = step_times
            if obj.id in event_trace_dur:
                el["trace_s"] = round(event_trace_dur[obj.id], 4)
            elements_payload.append(el)

        scene_swept_models = _compile_scene_state_events(
            sc,
            bw_info,
            marks_for_scene,
            t_start,
            t_end,
            elements_payload,
            obj_by_id,
            swept_model_u,
            axes_specs,
            default_geom_xr,
            default_geom_yr,
            stage_box,
            semantic_checkpoints,
            zoom_events,
        )
        _sync_persisted_swept_models(sc, t_start, t_end, elements_payload, swept_model_u, scene_swept_models)

        if active_eq:
            latest_eq_id = active_eq[-1].id
            for el in elements_payload:
                if el["kind"] == "equation" and el["id"] != latest_eq_id and el["hide_at"] > t_start:
                    el["hide_at"] = round(t_start, 4)

        meta_map_hf[sc.scene_id] = [
            {"id": el["id"], "kind": el["kind"], "box": el["box"]}
            for el in elements_payload
            if el["hide_at"] > t_start
        ]

    if meta_out_path is not None:
        mp = Path(str(meta_out_path))
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(meta_map_hf, indent=2), encoding="utf-8")

    if semantic_out_path is not None:
        atomic_json(
            Path(semantic_out_path),
            {
                "schema": 1,
                "timing_source": "audio_word_alignment" if audio_timeline is not None else "estimated_preview",
                "checkpoints": semantic_checkpoints,
            },
        )

    cap_preset_dict = cap_ir.preset.model_dump() if cap_ir.preset else {}
    payload_json = json.dumps(
        {
            "title": plan.title,
            "width": sz.width,
            "height": sz.height,
            "stage": stage_box,
            "top_band": zones.top_band_px,
            "eq_box": [zones.equation_box.x, zones.equation_box.y, zones.equation_box.w, zones.equation_box.h],
            "bottom_band": zones.caption_band_px,
            "side_margin": zones.side_margin_px,
            "duration": round(t_total, 4),
            "look": lk.model_dump(),
            "typo": tp.model_dump(),
            "motion": mt.model_dump(),
            "caption_style": cap_style,
            "caption_preset": cap_preset_dict,
            "beats": beat_windows,
            "cues": cues_payload,
            "elements": elements_payload,
            "zoom_events": zoom_events,
        },
        ensure_ascii=False,
    )
    html_doc = _render_html_document(
        plan_title=plan.title,
        design=design,
        zones=zones,
        stage_w=stage_w,
        cap_ir=cap_ir,
        cap_style=cap_style,
        payload_json=payload_json,
    )
    return html_doc, t_total

"""HTML/SVG component layout helpers and scene-object compilation for HyperFrames."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from dataclasses import replace

from studio.design.spec import DesignSpec
from studio.layout.solver import AdaptiveFrameZones, PixelBox, fit_axes_pixel_box, resolve_non_overlapping_boxes
from studio.renderers.hyperframes.svg_math import _sample_function_points, _sample_parametric_points
from studio.renderers.hyperframes.typography import _pretty_math_label, display_math_text

if TYPE_CHECKING:
    from studio.ai.scene_schema import SceneObject


def _role_color(design: DesignSpec, role: str) -> str:
    lk = design.look
    return {
        "primary": lk.accent_primary,
        "secondary": lk.accent_secondary,
        "tertiary": lk.accent_tertiary,
        "success": lk.success,
        "highlight": lk.accent_highlight,
        "danger": lk.danger,
        "ink_primary": lk.ink_primary,
    }.get(role, lk.accent_primary)


def _slot_box(
    slot: str,
    eff_comp: str,
    stage_x: float,
    stage_y: float,
    stage_w: float,
    stage_h: float,
    aspect_label: str,
) -> tuple[float, float, float, float]:
    """Compute responsive bounding box inside safe stage respecting aspect ratio."""
    pad = 16.0
    if eff_comp == "plot_with_panel" and aspect_label != "9:16":
        # Professional lesson layout: the visual gets 60% of the stage, the step panel the rest.
        if slot == "right":
            return (stage_x + stage_w * 0.63, stage_y, stage_w * 0.37, stage_h)
        return (stage_x, stage_y, stage_w * 0.60, stage_h)
    if slot == "left" or (slot == "auto" and eff_comp == "side_by_side_comparison"):
        if aspect_label == "9:16" or eff_comp == "stacked_comparison":
            return (stage_x, stage_y + stage_h * 0.08, stage_w, stage_h * 0.48)
        if slot == "left":
            return (stage_x, stage_y, stage_w * 0.48, stage_h)
    if slot == "right":
        if aspect_label == "9:16" or eff_comp == "stacked_comparison":
            return (stage_x, stage_y + stage_h * 0.60, stage_w, stage_h * 0.36)
        return (stage_x + stage_w * 0.52, stage_y, stage_w * 0.48, stage_h)
    if slot == "top":
        if aspect_label == "9:16" or eff_comp == "stacked_comparison":
            return (stage_x, stage_y + stage_h * 0.08, stage_w, stage_h * 0.48)
        return (stage_x, stage_y, stage_w, stage_h * 0.52)
    if slot == "bottom":
        if aspect_label == "9:16" or eff_comp == "stacked_comparison":
            return (stage_x, stage_y + stage_h * 0.60, stage_w, stage_h * 0.36)
        return (stage_x, stage_y + stage_h * 0.56, stage_w, stage_h * 0.44)
    if eff_comp == "main_with_equation_panel":
        return (stage_x + pad, stage_y + 18.0, stage_w - 2 * pad, stage_h - 32.0)
    return (stage_x + pad, stage_y + pad, stage_w - 2 * pad, stage_h - 2 * pad)


def compile_scene_object_element(
    obj: "SceneObject",
    *,
    design: DesignSpec,
    sc_zones: AdaptiveFrameZones,
    comp: str,
    has_side_ann: bool,
    t_start: float,
    hide_at: float,
    axes_specs: dict[str, tuple[list[float], list[float], tuple[float, float, float, float]]],
    default_geom_xr: list[float],
    default_geom_yr: list[float],
    sc_obstacles: list[PixelBox],
    ann_idx_local: int,
    panel_box: tuple[float, float, float, float] | None = None,
) -> tuple[dict[str, Any], int]:
    """Compile a single SceneObject into its deterministic pixel-space HTML/SVG spec."""
    sz = design.safe_zone
    tp = design.typography
    col = _role_color(design, obj.color_role)

    if obj.kind == "axes":
        xr = (obj.x_range or [-4.0, 4.0])[:2]
        yr = (obj.y_range or [-2.5, 2.5])[:2]
        ax_pbox = fit_axes_pixel_box(
            replace(sc_zones, stage_box=PixelBox(*panel_box, role="stage")) if panel_box else sc_zones,
            xr=xr,
            yr=yr,
            equal_aspect=bool(obj.equal_aspect),
            composition="centered_focus" if panel_box else comp,
            panel_slot="auto" if panel_box else obj.panel_slot,
            has_side_annotations=False if panel_box else has_side_ann,
        )
        box = (ax_pbox.x, ax_pbox.y, ax_pbox.w, ax_pbox.h)
        sc_obstacles.append(ax_pbox)
    elif obj.kind == "equation":
        eb = sc_zones.equation_box
        box = (eb.x + 12.0, eb.y + 4.0, max(200.0, eb.w - 24.0), max(48.0, eb.h - 8.0))
        sc_obstacles.append(PixelBox(box[0], box[1], box[2], box[3], role="equation"))
    else:
        box = panel_box or _slot_box(
            obj.panel_slot,
            comp,
            sc_zones.stage_box.x,
            sc_zones.stage_box.y,
            sc_zones.stage_box.w,
            sc_zones.stage_box.h,
            sz.aspect_label,
        )

    def _to_px(xy: list[float], b: tuple[float, float, float, float], xr_l: list[float], yr_l: list[float]) -> tuple[float, float]:
        bx, by, bw, bh = b
        px = bx + ((float(xy[0]) - xr_l[0]) / max(xr_l[1] - xr_l[0], 1e-6)) * bw
        py = by + bh - ((float(xy[1]) - yr_l[0]) / max(yr_l[1] - yr_l[0], 1e-6)) * bh
        return round(px, 2), round(py, 2)

    el: dict[str, Any] = {
        "id": obj.id,
        "kind": obj.kind,
        "axes_id": obj.axes_id,
        "panel_slot": getattr(obj, "panel_slot", "auto") or "auto",
        "model_id": obj.model_id or "",
        "model_output": obj.model_output or "",
        "selected_u": round(float(getattr(obj, "param_init", 0.0) or 0.0), 6),
        "color": col,
        "show_at": t_start,
        "hide_at": hide_at,
        "box": [round(v, 1) for v in box],
        "label": obj.label,
        "point_label": obj.point_label,
        "marker_style": getattr(obj, "marker_style", "dot") or "dot",
        "x_label": getattr(obj, "x_label", "") or "",
        "y_label": getattr(obj, "y_label", "") or "",
        "legend_items": [
            {
                "label": item[0],
                "color": _role_color(design, item[1] if len(item) > 1 else "primary"),
                "shape": item[2] if len(item) > 2 else "dot",
            }
            for item in (getattr(obj, "legend_items", []) or [])
            if item
        ],
    }

    if getattr(obj, "sweep_keyframes", None) and (
        obj.model_output in ("winding_curve", "centroid_point", "centroid_vector", "restoring_force", "spectrum_peak", "time_point", "mechanical_body", "body_point", "phase_orbit", "energy_bars", "readout", "trajectory", "loss_curve", "end_point", "sweep", "secant_chord", "secant_point")
        or obj.kind in ("fraction_bar", "fraction_circle", "counting_group", "number_line", "line", "point", "array_grid", "polygon", "equation_balance", "bar_chart", "rectangle_set", "heatmap", "vector", "graph_network")
    ):
        fb_xr = obj.x_range or ([-2.4, 2.4] if obj.kind == "mechanical_body" else default_geom_xr)
        fb_yr = obj.y_range or ([-1.5, 1.5] if obj.kind == "mechanical_body" else default_geom_yr)
        xr_sw, yr_sw, ax_sw = axes_specs.get(obj.axes_id or "", (fb_xr, fb_yr, box))
        sw_px: list[dict[str, Any]] = []
        n_kf = max(1, len(obj.sweep_keyframes) - 1)
        for ki, kf in enumerate(obj.sweep_keyframes):
            pt_sel = kf.spec_point if (obj.model_output in ("spectrum_peak", "time_point") and kf.spec_point) else kf.point
            vec_st = getattr(kf, "vector_start", None) or [0.0, 0.0]
            body_raw = getattr(kf, "body_pos", None) or kf.point
            u_val = float(kf.u) if getattr(kf, "u", None) is not None else (ki / float(n_kf))
            sw_px.append(
                {
                    "param": round(float(kf.param), 4),
                    "u": round(u_val, 6),
                    "point_px": list(_to_px(pt_sel, ax_sw, xr_sw, yr_sw)) if len(pt_sel) >= 2 else [],
                    "body_px": list(_to_px(body_raw, ax_sw, xr_sw, yr_sw)) if len(body_raw) >= 2 else [],
                    "vec_start_px": list(_to_px(vec_st, ax_sw, xr_sw, yr_sw)),
                    "vec_end_px": list(_to_px(kf.vector_end, ax_sw, xr_sw, yr_sw)) if len(kf.vector_end) >= 2 else [],
                    "polyline_px": [list(_to_px(q[:2], ax_sw, xr_sw, yr_sw)) for q in kf.curve_pts] if (kf.curve_pts and obj.model_output in ("winding_curve", "phase_orbit", "trajectory", "loss_curve")) else [],
                    "bar_values": [round(float(v), 5) for v in (getattr(kf, "bar_values", None) or [])],
                    "bar_highlight_indices": kf.bar_highlight_indices,
                    "bar_reference_value": kf.bar_reference_value,
                    "bar_reference_label": kf.bar_reference_label,
                    "rectangles_px": [
                        [min(p[0], q[0]), min(p[1], q[1]), abs(q[0]-p[0]), abs(q[1]-p[1])]
                        for p, q in [(_to_px(r[:2], ax_sw, xr_sw, yr_sw),
                                      _to_px(r[2:], ax_sw, xr_sw, yr_sw)) for r in kf.rectangles]
                    ] if obj.kind == "rectangle_set" else [],
                    "label": kf.label,
                    "lhs": kf.lhs, "rhs": kf.rhs, "operation": kf.operation,
                }
            )
        el["sweep_frames_px"] = sw_px

    if obj.kind == "axes":
        xr = (obj.x_range or [-4.0, 4.0])[:2]
        yr = (obj.y_range or [-2.5, 2.5])[:2]
        axes_specs[obj.id] = (xr, yr, box)
        ox, oy = _to_px([0.0, 0.0], box, xr, yr)
        el["axes"] = {"xr": xr, "yr": yr, "ox": ox, "oy": oy}
    elif obj.kind in ("function_plot", "parametric_curve", "waveform", "data_series"):
        xr, yr, ax_box = axes_specs.get(obj.axes_id or "", (obj.x_range or [-4.0, 4.0], obj.y_range or [-2.5, 2.5], box))
        if obj.kind == "function_plot":
            raw_pts = _sample_function_points(obj.expr or "0", xr, yr)
        elif obj.kind == "parametric_curve":
            raw_pts = _sample_parametric_points(obj.expr or "cos(t);sin(t)", obj.t_range or [0.0, 6.283185])
        elif obj.points_list:
            raw_pts = [p[:2] for p in obj.points_list]
        else:
            raw_pts = _sample_function_points(obj.expr or "sin(x)", xr, yr)
        def _clamp_pt(q: list[float]) -> tuple[float, float]:
            cx_q = max(float(xr[0]), min(float(xr[1]), float(q[0])))
            cy_q = max(float(yr[0]), min(float(yr[1]), float(q[1])))
            return _to_px([cx_q, cy_q], ax_box, xr, yr)
        el["polyline"] = [_clamp_pt(pt) for pt in raw_pts]
        el["direct_label"] = bool(obj.point_label and obj.label)
        if obj.kind == "function_plot" and obj.area_fill_interval:
            bounds = obj.area_fill_interval
            if len(bounds) != 2 or not xr[0] <= bounds[0] < bounds[1] <= xr[1] or not yr[0] <= 0 <= yr[1]:
                raise ValueError("Area fill requires an increasing interval inside axes and a visible zero baseline.")
            region = _sample_function_points(obj.expr or "0", bounds, yr)
            if len(region) < 2:
                raise ValueError("Area fill has no sampled curve.")
            el["area_fill_px"] = [_to_px([bounds[0],0],ax_box,xr,yr), *[_clamp_pt(pt) for pt in region], _to_px([bounds[1],0],ax_box,xr,yr)]
    elif obj.kind == "bar_chart" and obj.values:
        vals = [float(v) for v in obj.values]
        sw_max = max((abs(float(bv)) for kf in (getattr(obj, "sweep_keyframes", []) or []) for bv in (getattr(kf, "bar_values", []) or [])), default=0.0)
        mx = max(max((abs(v) for v in vals), default=1.0), sw_max) or 1.0
        el["bars_max_val"] = round(mx, 5)
        if obj.count:  # advanced lessons: display values with this many significant figures
            el["value_sig"] = int(obj.count)
        el["bars"] = [
            {"label": obj.bar_labels[i] if i < len(obj.bar_labels) else str(i), "val": v, "frac": round(abs(v) / mx, 4)}
            for i, v in enumerate(vals)
        ]
    elif obj.kind in ("polygon", "probability_region") and obj.vertices:
        xr, yr, ax_box = axes_specs.get(obj.axes_id or "", (default_geom_xr, default_geom_yr, box))
        el["polygon"] = [_to_px(v[:2], ax_box, xr, yr) for v in obj.vertices]
    elif obj.kind == "circle":
        xr, yr, ax_box = axes_specs.get(obj.axes_id or "", (default_geom_xr, default_geom_yr, box))
        c_px = _to_px(obj.coords or [0.0, 0.0], ax_box, xr, yr)
        r_math = float(obj.radius or 1.0)
        r_px = abs(_to_px([r_math, 0.0], ax_box, xr, yr)[0] - _to_px([0.0, 0.0], ax_box, xr, yr)[0])
        el["circle"] = {"cx": c_px[0], "cy": c_px[1], "r": round(max(6.0, r_px), 2)}
    elif obj.kind == "point":
        xr, yr, ax_box = axes_specs.get(obj.axes_id or "", (default_geom_xr, default_geom_yr, box))
        p_xy = obj.coords or [0.0, 0.0]
        if obj.param_name and obj.expr and ";" in obj.expr:
            pts_t = _sample_parametric_points(obj.expr.replace(obj.param_name, "t"), [0.0, 6.283185], n=48)
            el["point"] = _to_px(pts_t[0] if pts_t else p_xy, ax_box, xr, yr)
            el["orbit"] = [_to_px(q, ax_box, xr, yr) for q in pts_t]
        else:
            el["point"] = _to_px(p_xy[:2], ax_box, xr, yr)
    elif obj.kind in ("vector", "line"):
        xr, yr, ax_box = axes_specs.get(obj.axes_id or "", (default_geom_xr, default_geom_yr, box))
        p0 = _to_px(obj.coords or [0.0, 0.0], ax_box, xr, yr)
        p1 = _to_px(obj.end_coords or [1.0, 1.0], ax_box, xr, yr)
        el["segment"] = {"x1": p0[0], "y1": p0[1], "x2": p1[0], "y2": p1[1], "arrow": obj.kind == "vector" or obj.line_arrow, "style": obj.line_style}
    elif obj.kind == "equation":
        el["eq_text"] = _pretty_math_label(obj.tex or obj.label or "x")
        el["tex"] = obj.tex or obj.label or "x"
        el["card"] = bool(obj.card)
    elif obj.kind == "annotation":
        xr, yr, ax_box = axes_specs.get(obj.axes_id or "", (default_geom_xr, default_geom_yr, box))
        lbl_s = obj.text or obj.label or ""
        est_w = min(sc_zones.stage_box.w * 0.42, max(160.0, len(lbl_s) * tp.body_px * 0.54 + 28.0))
        est_h = float(tp.body_px) * 1.45
        if obj.coords:
            px_c = _to_px(obj.coords, ax_box, xr, yr)
            raw_b = PixelBox(px_c[0] - 0.5 * est_w, px_c[1] - 0.5 * est_h, est_w, est_h, role="annotation")
        elif obj.axes_id and obj.axes_id in axes_specs:
            pref_x = min(sc_zones.stage_box.x2 - est_w - 8.0, ax_box[0] + ax_box[2] + 20.0)
            if sz.aspect_label == "9:16":
                pref_x = sc_zones.stage_box.cx - 0.5 * est_w
                pref_y = max(sc_zones.stage_box.y + 8.0, ax_box[1] - est_h - 14.0)
            else:
                pref_y = ax_box[1] + 18.0 + ann_idx_local * (est_h + 14.0)
            raw_b = PixelBox(pref_x, pref_y, est_w, est_h, role="annotation")
        else:
            raw_b = PixelBox(
                sc_zones.stage_box.cx - 0.5 * est_w,
                sc_zones.stage_box.y + 24.0 + ann_idx_local * (est_h + 14.0),
                est_w,
                est_h,
                role="annotation",
            )
        resolved_b = resolve_non_overlapping_boxes([raw_b], sc_obstacles, sc_zones, gap_px=12.0)[0]
        sc_obstacles.append(resolved_b)
        el["text_pos"] = [round(resolved_b.cx, 1), round(resolved_b.cy + tp.body_px * 0.34, 1)]
        el["box"] = [round(resolved_b.x, 1), round(resolved_b.y, 1), round(resolved_b.w, 1), round(resolved_b.h, 1)]
        el["text"] = _pretty_math_label(lbl_s) if any(tok in lbl_s for tok in ("\\", "_", "^")) else lbl_s.replace("lambda", "λ")
        if obj.coords and obj.end_coords and obj.line_arrow:
            el["callout_target"] = list(_to_px(obj.end_coords, ax_box, xr, yr))
        ann_idx_local += 1
    elif obj.kind == "heatmap":
        vals = [float(v) for v in obj.values]
        sweep_vals = [float(v) for kf in (obj.sweep_keyframes or []) for v in (kf.bar_values or [])]
        lo, hi = min(vals + sweep_vals), max(vals + sweep_vals)
        diverging = obj.line_style == "dashed"
        if diverging:
            mag = max(abs(lo), abs(hi)) or 1.0
            lo, hi = -mag, mag
        el["heatmap"] = {"rows": int(obj.rows or 1), "cols": int(obj.cols or 1), "values": vals,
                         "row_labels": list(obj.node_labels), "col_labels": list(obj.bar_labels),
                         "lo": lo, "hi": hi if hi > lo else lo + 1.0, "diverging": diverging,
                         "digits": int(obj.count if obj.count is not None else 2), "title": obj.label}
    elif obj.kind == "band":
        xr, yr, ax_box = axes_specs.get(obj.axes_id or "", (default_geom_xr, default_geom_yr, box))
        el["band"] = [_to_px(q[:2], ax_box, xr, yr) for q in obj.points_list]
    elif obj.kind == "matrix":
        el["matrix"] = obj.matrix_rows or [["a", "b"], ["c", "d"]]
    elif obj.kind == "table":
        el["headers"] = obj.table_headers
        el["rows"] = obj.table_rows
    elif obj.kind == "graph_network":
        import math as _m

        xr, yr, ax_box = axes_specs.get(obj.axes_id or "", (default_geom_xr, default_geom_yr, box))
        pts_net = list(obj.points_list)
        edges_net = list(obj.edge_pairs)
        if not pts_net and obj.node_labels:
            n_lbls = len(obj.node_labels)
            if n_lbls <= 4:
                pts_net = [[float(-1.8 + 3.6 * i / max(1, n_lbls - 1)), 0.0] for i in range(n_lbls)]
                edges_net = [[str(i), str(i + 1)] for i in range(n_lbls - 1)]
            else:
                pts_net = [[round(1.6 * _m.cos(2 * _m.pi * i / n_lbls), 3), round(1.3 * _m.sin(2 * _m.pi * i / n_lbls), 3)] for i in range(n_lbls)]
                edges_net = [[str(i), str((i + 1) % n_lbls)] for i in range(n_lbls)]
        el["network"] = {
            "nodes": [_to_px(p[:2], ax_box, xr, yr) for p in pts_net],
            "labels": obj.node_labels,
            "edges": edges_net,
        }
    elif obj.kind == "particle_system":
        xr, yr, ax_box = axes_specs.get(obj.axes_id or "", (default_geom_xr, default_geom_yr, box))
        el["particles"] = [_to_px(p[:2], ax_box, xr, yr) for p in obj.points_list]
    elif obj.kind == "number_line":
        el["number_line"] = {"xr": (obj.x_range or [-4.0, 4.0])[:2]}
    elif obj.kind == "vector_field":
        from studio.ai.simulation import sample_vector_field_grid as _sample_vf

        xr, yr, ax_box = axes_specs.get(obj.axes_id or "", (obj.x_range or [-3.0, 3.0], obj.y_range or [-3.0, 3.0], box))
        segs = _sample_vf(
            (obj.dx_expr or obj.expr or "y").strip(),
            (obj.dy_expr or "-x - 0.25*y").strip(),
            xr,
            yr,
            var_names=getattr(obj, "var_names", None),
        )
        arrows_px: list[list[float]] = []
        for p0_d, p1_d in segs:
            p0 = _to_px(p0_d, ax_box, xr, yr)
            p1 = _to_px(p1_d, ax_box, xr, yr)
            arrows_px.append([p0[0], p0[1], p1[0], p1[1]])
        el["field_arrows"] = arrows_px
    elif obj.kind == "mechanical_body":
        xr, yr, ax_box = axes_specs.get(obj.axes_id or "", (obj.x_range or [-2.4, 2.4], obj.y_range or [-1.5, 1.5], box))
        conn = getattr(obj, "connector_kind", "spring") or "spring"
        anc = obj.anchor_coords or ([float(xr[0]) + 0.12 * (float(xr[1]) - float(xr[0])), 0.0] if conn != "rod" else [0.0, float(yr[1]) - 0.15 * (float(yr[1]) - float(yr[0]))])
        bpos = obj.coords or [0.0, 0.0]
        el["mech"] = {
            "connector": conn,
            "anchor_px": list(_to_px(anc, ax_box, xr, yr)),
            "body_px": list(_to_px(bpos, ax_box, xr, yr)),
            "stand_alone": not bool(obj.axes_id),
        }
    elif obj.kind == "fraction_bar":
        den = max(1, int(obj.denominator or 4))
        num = int(obj.numerator if obj.numerator is not None else 1)
        if not 0 <= num <= 4 * den:
            raise ValueError("Fraction bar supports zero to four represented wholes.")
        sub = max(1, int(obj.subdivisions or 1))
        el["frac_bar"] = {"num": num, "den": den, "sub": sub, "mode": obj.sweep_mode,
                          "wholes": max(1, (num + den - 1) // den), "label": obj.label or f"{num}/{den}"}
    elif obj.kind == "fraction_circle":
        den = max(1, int(obj.denominator or 4))
        num = max(0, min(den, int(obj.numerator if obj.numerator is not None else 1)))
        sub = max(1, int(obj.subdivisions or 1))
        el["frac_circle"] = {"num": num, "den": den, "sub": sub, "label": obj.label or f"{num}/{den}"}
    elif obj.kind == "array_grid":
        rows = int(obj.rows or 3)
        cols = int(obj.cols or 4)
        if not 1 <= rows <= 60 or not 1 <= cols <= 60 or rows * cols > 400:
            raise ValueError("Array dimensions exceed the supported visual capacity.")
        el["array_grid"] = {"rows": rows, "cols": cols, "count": int(obj.count) if obj.count is not None else rows * cols, "label": obj.label or f"{rows} x {cols}"}
    elif obj.kind == "counting_group":
        cnt = max(0, min(60, int(obj.count if obj.count is not None else 5)))
        gsz = max(1, min(10, int(obj.group_size or 5)))
        icon = "circle"
        if obj.text and "icon=" in obj.text:
            icon = obj.text.split("icon=", 1)[1].split()[0].strip().lower()
        el["counting_group"] = {"count": cnt, "group_size": gsz, "icon": icon, "label": obj.label or str(cnt)}
    elif obj.kind == "equation_balance":
        el["eq_balance"] = {"lhs": obj.lhs_text or obj.text or "x + 2", "rhs": obj.rhs_text or "5", "label": obj.label or "Balance"}
    elif obj.kind == "concept_card":
        el["concept_card"] = {"title": display_math_text(obj.label or "Key Idea"),
                              "steps": [display_math_text(step) for step in (obj.steps_list or ([obj.text] if obj.text else []))],
                              "mode": obj.card_mode}

    return el, ann_idx_local

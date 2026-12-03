"""Mathematical object builders (axes, plots, vectors, fields, geometry, mechanics)."""

from __future__ import annotations

import manimgx as m
import numpy as np

from scenes.composable.common import FONT_KWARGS, ROLE_TO_THEME, clip_polyline_runs
from scenes.multi_scene import plot_clipped_segments
from studio.ai.expr import compile_expr
from studio.ai.scene_schema import SceneObject
from studio.config import CAPTION_FONT
from studio.design.fonts import px_to_manim_font_size
from studio.layout import fit_mobject
from studio.layout.solver import fit_axes_pixel_box, px_box_to_manim, resolve_non_overlapping_boxes


class ComposableMathObjectsMixin:
    """Builds coordinate axes, curves, geometry primitives, fields, and physical bodies."""

    def _build_math_object(self, obj: SceneObject, color: str) -> m.Mobject | None:
        L, T = self.layout, self.theme

        if obj.kind == "axes":
            xr = obj.x_range or [-3.5, 3.5]
            yr = obj.y_range or [-1.5, 1.5]
            zones = self._cur_zones
            pbox = fit_axes_pixel_box(
                zones,
                xr=xr,
                yr=yr,
                equal_aspect=obj.equal_aspect,
                composition=self._cur_scene_comp,
                panel_slot=obj.panel_slot,
                has_side_annotations=getattr(self, "_cur_has_side_ann", False),
            )
            cx, cy, x_len, y_len = px_box_to_manim(pbox, zones, L.frame_w, L.frame_h)
            axis_col = T.text_muted if not getattr(T, "is_light", False) else T.text_primary
            has_chrome = bool(getattr(obj, "x_label", "") or getattr(obj, "y_label", "") or getattr(obj, "legend_items", None))
            eq_clearance = 0.72 if has_chrome else (0.82 if zones.equation_box.h > 0 else 0.88)
            x_fit_scale = 0.86 if has_chrome else 0.90
            y_shift = -0.06 if zones.equation_box.h > 0 else 0.0
            dx_ax = max(1e-6, float(xr[1]) - float(xr[0]))
            dy_ax = max(1e-6, float(yr[1]) - float(yr[0]))
            ax = m.Axes(
                x_range=[xr[0], xr[1], dx_ax / 4.0],
                y_range=[yr[0], yr[1], dy_ax / 4.0],
                x_length=x_len * x_fit_scale,
                y_length=y_len * eq_clearance,
                axis_config={
                    "color": axis_col,
                    "stroke_width": 2.2,
                    "include_tip": True,
                    "include_numbers": True,
                    "font_size": px_to_manim_font_size(24 if L.frame_h > L.frame_w else 20, self.profile.pixel_height),
                    "line_to_number_buff": 0.18,
                    "decimal_number_config": {"num_decimal_places": 0 if dx_ax >= 8.0 and dy_ax >= 8.0 else 1},
                },
                x_axis_config={"decimal_number_config": {"num_decimal_places": 0 if dx_ax >= 8.0 else 1}},
                y_axis_config={"decimal_number_config": {"num_decimal_places": 0 if dy_ax >= 8.0 else 1}},
                tips=True,
            ).move_to(np.array([cx, cy + y_shift, 0.0]))
            self.axes_ranges[obj.id] = (xr, yr)
            self._obj_boxes[obj.id] = pbox
            self._scene_obstacles.append(pbox)
            extras: list[m.Mobject] = [ax]
            lbl_fs = px_to_manim_font_size(max(22, self._px_scale.body_px - 2), self.profile.pixel_height)
            min_leg_h = max(L.min_text_h, 0.24)
            if getattr(obj, "x_label", ""):
                xl_mob = m.Text(str(obj.x_label), font_size=lbl_fs, font=CAPTION_FONT, color=axis_col, **FONT_KWARGS)
                fit_mobject(xl_mob, max_width=x_len * 0.44, max_height=0.34, min_height=min_leg_h)
                xl_mob.next_to(ax.x_axis, m.DOWN, buff=0.22).align_to(ax, m.RIGHT)
                extras.append(xl_mob)
            if getattr(obj, "y_label", ""):
                yl_mob = m.Text(str(obj.y_label), font_size=lbl_fs, font=CAPTION_FONT, color=axis_col, **FONT_KWARGS)
                fit_mobject(yl_mob, max_width=x_len * 0.38, max_height=0.34, min_height=min_leg_h)
                yl_mob.next_to(ax, m.UP, buff=0.14).align_to(ax, m.LEFT)
                extras.append(yl_mob)
            if getattr(obj, "legend_items", None):
                leg_rows = m.VGroup()
                for li in obj.legend_items[:3]:
                    if not li:
                        continue
                    l_role = li[1] if len(li) > 1 else "primary"
                    l_col = getattr(T, ROLE_TO_THEME.get(l_role, "accent_primary"))
                    swatch = m.Dot(radius=0.06, color=l_col)
                    l_txt = m.Text(str(li[0]), font_size=max(20, lbl_fs - 2), font=CAPTION_FONT, color=T.text_primary, **FONT_KWARGS)
                    fit_mobject(l_txt, max_width=x_len * 0.46, max_height=0.30, min_height=min_leg_h)
                    leg_rows.add(m.VGroup(swatch, l_txt).arrange(m.RIGHT, buff=0.08))
                if len(leg_rows) > 0:
                    leg_rows.arrange(m.DOWN, aligned_edge=m.RIGHT, buff=0.06)
                    leg_rows.next_to(ax, m.UP, buff=0.14).align_to(ax, m.RIGHT)
                    extras.append(leg_rows)
            if len(extras) > 1:
                ax_grp = m.VGroup(*extras)
                ax_grp.move_to(np.array([cx, cy + y_shift, 0.0]))
                ax_grp._wrapped_axes = ax  # type: ignore[attr-defined]
                return ax_grp
            return ax

        if obj.kind == "function_plot":
            if not obj.expr and (obj.points_list or getattr(obj, "sweep_keyframes", None)):
                return self._build_data_series_mob(obj, color)
            ax = self._resolve_axes(obj.axes_id)
            if isinstance(ax, m.Axes) and obj.axes_id in self.axes_ranges:
                xr, yr = self.axes_ranges[obj.axes_id]
            else:
                xr, yr = obj.x_range or [-3.5, 3.5], obj.y_range or [-1.5, 1.5]
                ax = m.Axes(x_range=[xr[0], xr[1], 1.0], y_range=[yr[0], yr[1], 1.0], x_length=L.stage_w * 0.88, y_length=L.stage_h * 0.65).move_to(L.stage_center)
            fn = compile_expr(obj.expr or "0", ("x",))
            return plot_clipped_segments(ax, fn, xr, yr, color=color, stroke_width=3.5)

        if obj.kind == "parametric_curve":
            if not obj.expr and (obj.points_list or getattr(obj, "sweep_keyframes", None)):
                return self._build_data_series_mob(obj, color)
            ax = self._resolve_axes(obj.axes_id)
            if not isinstance(ax, m.Axes):
                xr, yr = obj.x_range or [-2.0, 2.0], obj.y_range or [-2.0, 2.0]
                ax = m.Axes(x_range=[xr[0], xr[1], 1.0], y_range=[yr[0], yr[1], 1.0], x_length=L.stage_w * 0.8, y_length=L.stage_h * 0.6).move_to(L.stage_center)
            p0, p1 = (obj.expr or "cos(t); sin(t)").split(";", 1)
            fx, fy = compile_expr(p0, ("t",)), compile_expr(p1, ("t",))
            tr = obj.t_range or [0.0, float(2 * np.pi)]
            raw_pts = [[float(fx(t=t)), float(fy(t=t))] for t in np.linspace(tr[0], tr[1], 240)]
            ax_bounds = self.axes_ranges.get(obj.axes_id or "")
            if ax_bounds is not None:
                runs = clip_polyline_runs(raw_pts, ax_bounds[0], ax_bounds[1])
                if not runs:
                    return m.VGroup()
                if len(runs) == 1:
                    curve = m.VMobject()
                    curve.set_points_smoothly([ax.c2p(p[0], p[1]) for p in runs[0]])
                    curve.set_stroke(color=color, width=3.5)
                    return curve
                grp = m.VGroup()
                for run in runs:
                    sub = m.VMobject()
                    sub.set_points_smoothly([ax.c2p(p[0], p[1]) for p in run])
                    sub.set_stroke(color=color, width=3.5)
                    grp.add(sub)
                return grp
            curve = m.VMobject()
            curve.set_points_smoothly([ax.c2p(p[0], p[1]) for p in raw_pts])
            curve.set_stroke(color=color, width=3.5)
            return curve

        if obj.kind == "point":
            return self._build_point_object(obj, color)

        if obj.kind in ("line", "vector"):
            return self._build_vector_or_line(obj, color)

        if obj.kind == "polygon":
            pts = [self._to_point(v, obj.axes_id) for v in obj.vertices]
            poly = m.Polygon(*pts, color=color, fill_color=color, fill_opacity=0.28, stroke_width=3.2)
            poly._uses_axes = bool(obj.axes_id)  # type: ignore[attr-defined]
            if not obj.axes_id and obj.panel_slot in ("left", "right", "top", "bottom"):
                fit_mobject(poly, max_width=L.stage_w * 0.40, max_height=L.stage_h * 0.54)
                poly.move_to(self._slot_center(obj, getattr(self, "_cur_scene_comp", "auto")))
                pbox = self._manim_to_px_box(poly, role="polygon")
                placed_box = resolve_non_overlapping_boxes([pbox], self._scene_obstacles, self._cur_zones, gap_px=18.0)[0]
                px_cx, px_cy, _, _ = px_box_to_manim(placed_box, self._cur_zones, L.frame_w, L.frame_h)
                poly.move_to(np.array([px_cx, px_cy, 0.0]))
                self._obj_boxes[obj.id] = placed_box
                self._scene_obstacles.append(placed_box)
            return poly

        if obj.kind == "circle":
            pos = self._to_point(obj.coords or [0.0, 0.0], obj.axes_id)
            r = obj.radius or 1.0
            ax = self._resolve_axes(obj.axes_id)
            r = float(np.linalg.norm(ax.c2p(r, 0.0) - ax.c2p(0.0, 0.0))) if isinstance(ax, m.Axes) else r * self._get_geom_scale()
            c_mob = m.Circle(radius=r, color=color, stroke_width=3.2).move_to(pos)
            c_mob._uses_axes = bool(obj.axes_id)  # type: ignore[attr-defined]
            return c_mob

        if obj.kind == "number_line":
            xr = obj.x_range or [-3.0, 3.0]
            step = max(1.0, round((xr[1] - xr[0]) / 6.0, 2))
            return m.NumberLine(
                x_range=[xr[0], xr[1], step],
                length=L.stage_w * 0.85,
                color=color,
                include_numbers=True,
                label_direction=m.DOWN,
                line_to_number_buff=0.35,
                font_size=22,
            ).move_to(L.stage_center + np.array([0.0, -L.stage_h * 0.25, 0.0]))

        if obj.kind == "angle_arc":
            tracker = self.params.setdefault(obj.param_name or "theta", m.ValueTracker(obj.param_init))
            ax = self._resolve_axes(obj.axes_id)
            r_math = obj.radius or 1.0
            r_scene = float(np.linalg.norm(ax.c2p(r_math, 0.0) - ax.c2p(0.0, 0.0))) if isinstance(ax, m.Axes) else r_math
            center = ax.c2p(0.0, 0.0) if isinstance(ax, m.Axes) else L.stage_center

            def _mk_arc(t=tracker, rad=r_scene, ctr=center, c=color):
                ang = float(t.get_value())
                if abs(ang) < 1e-3:
                    return m.Dot(ctr + np.array([rad, 0.0, 0.0]), radius=0.01, color=c)
                return m.Arc(radius=rad, start_angle=0.0, angle=ang, arc_center=ctr, color=c, stroke_width=4.5)

            mob = m.always_redraw(_mk_arc)
            mob._param_tracker = tracker  # type: ignore[attr-defined]
            return mob

        if obj.kind == "projection":
            tracker = self.params.setdefault(obj.param_name or "theta", m.ValueTracker(obj.param_init))
            ax = self._resolve_axes(obj.axes_id)
            p0, p1 = (obj.expr or "cos(theta); sin(theta)").split(";", 1) if (obj.expr and ";" in obj.expr) else ("cos(theta)", "sin(theta)")
            pn = obj.param_name or "theta"
            fx, fy = compile_expr(p0, (pn,)), compile_expr(p1, (pn,))

            def _mk_proj(t=tracker, a=ax, c=color, f1=fx, f2=fy, p_name=pn):
                ang = float(t.get_value())
                cx, cy = float(f1(**{p_name: ang})), float(f2(**{p_name: ang}))
                if not isinstance(a, m.Axes):
                    return m.VGroup()
                p_pt = a.c2p(cx, cy)
                return m.VGroup(
                    m.DashedLine(p_pt, a.c2p(cx, 0.0), color=c, stroke_width=2.2),
                    m.DashedLine(p_pt, a.c2p(0.0, cy), color=T.accent_tertiary, stroke_width=2.2),
                )

            mob = m.always_redraw(_mk_proj)
            mob._param_tracker = tracker  # type: ignore[attr-defined]
            return mob

        if obj.kind == "particle_system":
            grp = m.VGroup()
            for pt in (obj.points_list or [[0.0, 0.0]]):
                grp.add(m.Dot(self._to_point(pt[:2], obj.axes_id), radius=0.055, color=color, fill_opacity=0.85))
            return grp

        if obj.kind == "graph_network":
            grp = m.VGroup()
            node_pts = [self._to_point(p[:2], obj.axes_id) for p in obj.points_list]
            for i, pos in enumerate(node_pts):
                grp.add(m.Circle(radius=0.28, color=color, fill_color=T.surface, fill_opacity=0.92, stroke_width=2.6).move_to(pos))
                lbl_str = obj.node_labels[i] if i < len(obj.node_labels) else f"S{i}"
                lbl = m.Text(lbl_str, font_size=22, font=CAPTION_FONT, color=T.text_primary, **FONT_KWARGS)
                fit_mobject(lbl, max_width=0.44, max_height=0.34)
                lbl.move_to(pos)
                grp.add(lbl)
            for edge in obj.edge_pairs:
                if len(edge) >= 2:
                    try:
                        s_i, d_i = int(edge[0]), int(edge[1])
                        if 0 <= s_i < len(node_pts) and 0 <= d_i < len(node_pts) and s_i != d_i:
                            grp.add(m.Arrow(node_pts[s_i], node_pts[d_i], buff=0.30, color=T.accent_secondary, stroke_width=2.4, tip_length=0.16))
                    except ValueError:
                        pass
            return grp

        if obj.kind == "probability_region":
            pts = [self._to_point(v[:2], obj.axes_id) for v in (obj.vertices or [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])]
            return m.Polygon(*pts, color=color, fill_color=color, fill_opacity=0.35, stroke_width=2.8)

        if obj.kind == "vector_field":
            from studio.ai.simulation import sample_vector_field_grid as _sample_vf

            ax = self._resolve_axes(obj.axes_id)
            xr, yr = self.axes_ranges.get(obj.axes_id or "", (obj.x_range or [-3.0, 3.0], obj.y_range or [-3.0, 3.0]))
            segs = _sample_vf(
                (obj.dx_expr or obj.expr or "y").strip(),
                (obj.dy_expr or "-x - 0.25*y").strip(),
                xr,
                yr,
                var_names=getattr(obj, "var_names", None),
            )
            grp = m.VGroup()
            for p0_d, p1_d in segs:
                sx_p = ax.c2p(p0_d[0], p0_d[1]) if isinstance(ax, m.Axes) else self._to_point(p0_d, obj.axes_id)
                ex_p = ax.c2p(p1_d[0], p1_d[1]) if isinstance(ax, m.Axes) else self._to_point(p1_d, obj.axes_id)
                if np.linalg.norm(ex_p - sx_p) >= 0.04:
                    grp.add(m.Arrow(sx_p, ex_p, buff=0, color=T.text_muted if not getattr(T, "is_light", False) else color, stroke_width=1.8, tip_length=0.10))
            return grp

        if obj.kind == "mechanical_body":
            return self._build_mechanical_body(obj, color)

        return None

    def _build_point_object(self, obj: SceneObject, color: str) -> m.Mobject:
        L = self.layout
        if getattr(obj, "sweep_keyframes", None):
            sw_key = f"__sweep_{obj.model_id or obj.id}"
            init_u = float(getattr(obj, "param_init", 0.0) or 0.0)
            tracker = self.params.setdefault(sw_key, m.ValueTracker(init_u))
            self._model_selected_u.setdefault(sw_key, init_u)
            kfs = list(obj.sweep_keyframes)
            self._model_keyframes.setdefault(sw_key, kfs)
            ax = self._resolve_axes(obj.axes_id)
            is_spec_pk = obj.model_output in ("spectrum_peak", "time_point")

            def _mk_sw_dot(t=tracker, frames=kfs, a=ax, c=color, spec_mode=is_spec_pk):
                u = max(0.0, min(1.0, float(t.get_value())))
                idx = min(len(frames) - 1, int(round(u * max(1, len(frames) - 1))))
                kf = frames[idx]
                xy = kf.spec_point if (spec_mode and kf.spec_point) else (kf.point or [0.0, 0.0])
                pos = a.c2p(xy[0], xy[1]) if isinstance(a, m.Axes) else (L.stage_center + np.array([xy[0], xy[1], 0.0]))
                return m.Dot(pos, radius=0.11, color=c)

            mob = m.always_redraw(_mk_sw_dot)
            mob._param_tracker = tracker  # type: ignore[attr-defined]
            mob._sweep_key = sw_key  # type: ignore[attr-defined]
            mob._sweep_keyframes = kfs  # type: ignore[attr-defined]
            return mob
        if obj.param_name and obj.expr and ";" in obj.expr:
            tracker = self.params.setdefault(obj.param_name, m.ValueTracker(obj.param_init))
            p0, p1 = obj.expr.split(";", 1)
            fx, fy = compile_expr(p0, (obj.param_name,)), compile_expr(p1, (obj.param_name,))
            ax = self._resolve_axes(obj.axes_id)

            def _mk_dot(t=tracker, f1=fx, f2=fy, a=ax, c=color, pn=obj.param_name):
                v = t.get_value()
                x, y = float(f1(**{pn: v})), float(f2(**{pn: v}))
                pos = a.c2p(x, y) if isinstance(a, m.Axes) else (L.stage_center + np.array([x, y, 0.0]))
                return m.Dot(pos, radius=0.10, color=c)

            mob = m.always_redraw(_mk_dot)
            mob._param_tracker = tracker  # type: ignore[attr-defined]
            return mob
        return m.Dot(self._to_point(obj.coords or [0.0, 0.0], obj.axes_id), radius=0.09, color=color)

    def _build_vector_or_line(self, obj: SceneObject, color: str) -> m.Mobject:
        L = self.layout
        if obj.kind == "vector" and getattr(obj, "sweep_keyframes", None):
            sw_key = f"__sweep_{obj.model_id or obj.id}"
            init_u = float(getattr(obj, "param_init", 0.0) or 0.0)
            tracker = self.params.setdefault(sw_key, m.ValueTracker(init_u))
            self._model_selected_u.setdefault(sw_key, init_u)
            kfs = list(obj.sweep_keyframes)
            self._model_keyframes.setdefault(sw_key, kfs)
            ax = self._resolve_axes(obj.axes_id)
            c0 = obj.coords or [0.0, 0.0]

            def _mk_sw_vec(t=tracker, frames=kfs, a=ax, c=color, orig=c0):
                u = max(0.0, min(1.0, float(t.get_value())))
                idx = min(len(frames) - 1, int(round(u * max(1, len(frames) - 1))))
                kf = frames[idx]
                st_xy = getattr(kf, "vector_start", None) or orig
                end_xy = kf.vector_end or kf.point or [0.01, 0.0]
                s = a.c2p(st_xy[0], st_xy[1]) if isinstance(a, m.Axes) else (L.stage_center + np.array([st_xy[0], st_xy[1], 0.0]))
                e = a.c2p(end_xy[0], end_xy[1]) if isinstance(a, m.Axes) else (L.stage_center + np.array([end_xy[0], end_xy[1], 0.0]))
                if np.linalg.norm(e - s) < 0.04:
                    return m.Dot(s, radius=0.05, color=c)
                return m.Arrow(s, e, color=c, buff=0)

            mob = m.always_redraw(_mk_sw_vec)
            mob._param_tracker = tracker  # type: ignore[attr-defined]
            mob._sweep_key = sw_key  # type: ignore[attr-defined]
            mob._sweep_keyframes = kfs  # type: ignore[attr-defined]
            return mob
        if obj.kind == "vector" and obj.param_name and obj.expr and ";" in obj.expr:
            tracker = self.params.setdefault(obj.param_name, m.ValueTracker(obj.param_init))
            p0, p1 = obj.expr.split(";", 1)
            fx, fy = compile_expr(p0, (obj.param_name,)), compile_expr(p1, (obj.param_name,))
            ax = self._resolve_axes(obj.axes_id)
            c0 = obj.coords or [0.0, 0.0]

            def _mk_vec(t=tracker, f1=fx, f2=fy, a=ax, c=color, pn=obj.param_name, orig=c0):
                v = t.get_value()
                x, y = float(f1(**{pn: v})), float(f2(**{pn: v}))
                s = a.c2p(orig[0], orig[1]) if isinstance(a, m.Axes) else (L.stage_center + np.array([orig[0], orig[1], 0.0]))
                e = a.c2p(x, y) if isinstance(a, m.Axes) else (L.stage_center + np.array([x, y, 0.0]))
                return m.Arrow(s, e, color=c, buff=0)

            mob = m.always_redraw(_mk_vec)
            mob._param_tracker = tracker  # type: ignore[attr-defined]
            return mob
        p0 = self._to_point(obj.coords or [0.0, 0.0], obj.axes_id)
        p1 = self._to_point(obj.end_coords or [1.0, 1.0], obj.axes_id)
        return m.Arrow(p0, p1, color=color, buff=0) if obj.kind == "vector" else m.Line(p0, p1, color=color, stroke_width=3.0)

    def _build_mechanical_body(self, obj: SceneObject, color: str) -> m.Mobject:
        L, T = self.layout, self.theme
        ax = self._resolve_axes(obj.axes_id)
        slot_ctr = self._slot_center(obj, getattr(self, "_cur_scene_comp", "auto"))
        xr_b, yr_b = self.axes_ranges.get(obj.axes_id or "", (obj.x_range or [-2.6, 2.6], obj.y_range or [-1.6, 1.6]))
        conn = getattr(obj, "connector_kind", "spring") or "spring"
        anc_raw = obj.anchor_coords or ([-2.3, 0.0] if conn != "rod" else [0.0, 1.3])
        pos_raw = obj.coords or [0.0, 0.0]
        sw_key = f"__sweep_{obj.model_id or obj.id}"
        kfs = list(obj.sweep_keyframes) if getattr(obj, "sweep_keyframes", None) else []
        init_u = float(getattr(obj, "param_init", 0.0) or 0.0)
        tracker = self.params.setdefault(sw_key, m.ValueTracker(init_u))
        if kfs:
            self._model_selected_u.setdefault(sw_key, init_u)
            self._model_keyframes.setdefault(sw_key, kfs)

        s_cx, s_cy = float(L.stage_center[0]), float(L.stage_center[1])
        s_left, s_right = s_cx - 0.5 * L.stage_w + 0.35, s_cx + 0.5 * L.stage_w - 0.35
        s_bot, s_top = s_cy - 0.5 * L.stage_h + 0.35, s_cy + 0.5 * L.stage_h - 0.35

        def _map_coord(xy: list[float]) -> np.ndarray:
            if isinstance(ax, m.Axes):
                p_raw = ax.c2p(float(xy[0]), float(xy[1]))
            else:
                span_x = max(1e-6, float(xr_b[1]) - float(xr_b[0]))
                span_y = max(1e-6, float(yr_b[1]) - float(yr_b[0]))
                w_sc = L.stage_w * (0.42 if obj.panel_slot in ("left", "right") else 0.72)
                h_sc = L.stage_h * (0.38 if obj.panel_slot in ("top", "bottom") else 0.56)
                nx = (float(xy[0]) - 0.5 * (float(xr_b[0]) + float(xr_b[1]))) / span_x * w_sc
                ny = (float(xy[1]) - 0.5 * (float(yr_b[0]) + float(yr_b[1]))) / span_y * h_sc
                p_raw = slot_ctr + np.array([nx, ny, 0.0])
            return np.array([max(s_left, min(s_right, float(p_raw[0]))), max(s_bot, min(s_top, float(p_raw[1]))), 0.0])

        def _spring_pts(p0: np.ndarray, p1: np.ndarray, coils: int = 8, amp: float = 0.16) -> list[np.ndarray]:
            vec = p1 - p0
            dist_v = float(np.linalg.norm(vec))
            if dist_v < 1e-4:
                return [p0, p1]
            u_v = vec / dist_v
            n_v = np.array([-u_v[1], u_v[0], 0.0])
            pts = [p0, p0 + 0.10 * vec]
            for c_i in range(coils):
                t_c = 0.12 + 0.76 * (c_i + 0.5) / float(coils)
                pts.append(p0 + t_c * vec + (1.0 if c_i % 2 == 0 else -1.0) * amp * n_v)
            pts.extend([p0 + 0.90 * vec, p1])
            return pts

        p_anchor = _map_coord(anc_raw)
        lbl_s = (obj.label or "m").strip()

        def _mk_mech(t=tracker, frames=kfs, pa=p_anchor, p_init=pos_raw, ck=conn, c_mob=color):
            cur_xy = p_init
            if frames:
                u = max(0.0, min(1.0, float(t.get_value())))
                idx = min(len(frames) - 1, int(round(u * max(1, len(frames) - 1))))
                cur_xy = getattr(frames[idx], "body_pos", None) or frames[idx].point or p_init
            pb = _map_coord(cur_xy)
            g_mech = m.VGroup()
            if ck == "rod":
                g_mech.add(m.Line(pa + np.array([-0.45, 0.0, 0.0]), pa + np.array([0.45, 0.0, 0.0]), color=T.text_primary, stroke_width=4.0))
                body = m.Circle(radius=0.28, color=c_mob, fill_color=c_mob, fill_opacity=0.88, stroke_width=2.8).move_to(pb)
                half_span = 0.28
            else:
                g_mech.add(m.Line(pa + np.array([0.0, -0.45, 0.0]), pa + np.array([0.0, 0.55, 0.0]), color=T.text_primary, stroke_width=4.0))
                body = m.RoundedRectangle(corner_radius=0.10, width=0.72, height=0.60, color=c_mob, fill_color=c_mob, fill_opacity=0.90, stroke_width=2.6).move_to(pb)
                half_span = 0.36
            vec_ap = pb - pa
            dist_ap = float(np.linalg.norm(vec_ap))
            p_edge = (pb - (vec_ap / dist_ap) * half_span) if dist_ap > half_span + 0.04 else pb
            if ck in ("spring", "spring_damper"):
                sp = m.VMobject()
                sp.set_points_as_corners(_spring_pts(pa, p_edge, coils=10, amp=0.18))
                sp.set_stroke(color=T.text_primary, width=3.4)
                g_mech.add(sp)
            if ck in ("damper", "spring_damper"):
                off = np.array([0.0, -0.28, 0.0]) if ck == "spring_damper" else np.zeros(3)
                mid = 0.5 * (pa + p_edge) + off
                g_mech.add(m.Line(pa + off, mid, color=T.accent_secondary, stroke_width=3.2))
                g_mech.add(m.RoundedRectangle(corner_radius=0.04, width=0.38, height=0.20, fill_color=T.surface, fill_opacity=0.85, stroke_color=T.accent_secondary, stroke_width=2.4).move_to(mid))
                g_mech.add(m.Line(mid, p_edge + off, color=T.accent_secondary, stroke_width=2.8))
            if ck == "rod":
                g_mech.add(m.Line(pa, p_edge, color=T.text_primary, stroke_width=3.2))
            g_mech.add(m.Dot(pa, radius=0.075, color=T.text_primary))
            g_mech.add(body)
            if lbl_s:
                bt_fs = px_to_manim_font_size(max(28, int(self._px_scale.body_px)), self.profile.pixel_height)
                bt = m.Text(lbl_s[:5], font_size=bt_fs, font=CAPTION_FONT, weight="BOLD", color=T.background, **FONT_KWARGS)
                fit_mobject(bt, max_width=half_span * 1.5, max_height=0.36, min_height=max(L.min_text_h, 0.24))
                bt.move_to(body.get_center())
                g_mech.add(bt)
            return g_mech

        mob_m = m.always_redraw(_mk_mech) if kfs else _mk_mech()
        self._obj_boxes[obj.id] = self._manim_to_px_box(_mk_mech(), role="mechanical_body")
        if kfs:
            mob_m._param_tracker = tracker  # type: ignore[attr-defined]
            mob_m._sweep_key = sw_key  # type: ignore[attr-defined]
            mob_m._sweep_keyframes = kfs  # type: ignore[attr-defined]
        return mob_m

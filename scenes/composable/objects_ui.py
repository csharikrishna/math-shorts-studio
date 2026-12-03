"""UI/tabular/educational widget builders (equations, annotations, charts, matrices, tables, cards)."""

from __future__ import annotations

import manimgx as m
import numpy as np

from scenes.composable.common import FONT_KWARGS
from studio.ai.scene_schema import SceneObject
from studio.config import CAPTION_FONT, MATH_SERIF_FONT
from studio.design.fonts import px_to_manim_font_size
from studio.layout import fit_mobject
from studio.layout.solver import px_box_to_manim, resolve_non_overlapping_boxes


class ComposableUIObjectsMixin:
    """Builds equations, annotations, bar charts, matrices, tables, and K-12 manipulatives."""

    def _build_ui_object(self, obj: SceneObject, color: str) -> m.Mobject | None:
        if obj.kind == "equation":
            return self._build_equation_object(obj, color)
        if obj.kind == "annotation":
            return self._build_annotation_object(obj, color)
        if obj.kind == "bar_chart" and obj.values:
            return self._build_bar_chart_object(obj, color)
        if obj.kind == "matrix":
            return self._build_matrix_object(obj, color)
        if obj.kind == "table":
            return self._build_table_object(obj, color)
        if obj.kind in ("fraction_bar", "fraction_circle", "array_grid", "counting_group", "equation_balance", "concept_card"):
            return self._build_pedagogic_widget(obj, color)
        return None

    def _build_equation_object(self, obj: SceneObject, color: str) -> m.Mobject:
        L, T = self.layout, self.theme
        zones = self._cur_zones
        eq_fs = px_to_manim_font_size(self._px_scale.equation_px, self.profile.pixel_height)
        eq = m.MathTex(obj.tex or "x", font_size=eq_fs, color=color)
        eq_i = getattr(self, "_cur_eq_index", 0)
        eq_tot = max(1, getattr(self, "_cur_eq_total", 1))
        is_port = L.frame_h > L.frame_w
        eb = zones.equation_box
        cx_eq, cy_eq, eq_band_w, eq_band_h = px_box_to_manim(eb, zones, L.frame_w, L.frame_h)
        eq_center = np.array([cx_eq, cy_eq, 0.0])
        max_w_ratio = 0.78 if obj.card else 0.80
        max_h_ratio = 0.86
        if eq_tot >= 2:
            if not is_port:
                slot_w = eq_band_w / eq_tot
                eq_center[0] = (eq_i - 0.5 * (eq_tot - 1)) * slot_w
                max_w_ratio = min(0.88, (slot_w * 0.86) / max(eq_band_w, 1e-6))
            else:
                slot_h = eq_band_h / eq_tot
                eq_center[1] = cy_eq + (0.5 * (eq_tot - 1) - eq_i) * slot_h
                max_h_ratio = min(0.90, (slot_h * 0.82) / max(eq_band_h, 1e-6))
        pad_x = 0.52 if obj.card else 0.0
        pad_y = 0.36 if obj.card else 0.0
        fit_h = max(0.30, (eq_band_h * max_h_ratio if obj.card else max(0.45, eq_band_h * max_h_ratio)) - pad_y)
        fit_mobject(eq, max_width=max(0.6, eq_band_w * max_w_ratio - pad_x), max_height=fit_h)
        eq.move_to(eq_center)
        if obj.card:
            pill = m.RoundedRectangle(
                corner_radius=0.14,
                width=eq.width + pad_x,
                height=eq.height + pad_y,
                fill_color=T.surface,
                fill_opacity=0.88,
                stroke_color=color if getattr(T, "is_light", False) else T.surface_border,
                stroke_opacity=0.65,
                stroke_width=1.4,
            ).move_to(eq_center)
            out_eq: m.Mobject = m.VGroup(pill, eq)
        else:
            out_eq = eq
        pbox = self._manim_to_px_box(out_eq, role="equation")
        eq_obs = [b for b in self._scene_obstacles if b.role == "equation"]
        placed_box = resolve_non_overlapping_boxes([pbox], eq_obs, zones, gap_px=10.0)[0]
        px_cx, px_cy, _, _ = px_box_to_manim(placed_box, zones, L.frame_w, L.frame_h)
        out_eq.move_to(np.array([px_cx, px_cy, 0.0]))
        self._obj_boxes[obj.id] = placed_box
        self._scene_obstacles.append(placed_box)
        return out_eq

    def _build_annotation_object(self, obj: SceneObject, color: str) -> m.Mobject:
        L = self.layout
        zones = self._cur_zones
        kfs_ann = list(getattr(obj, "sweep_keyframes", []) or [])
        longest_kf_lbl = max((kf.label for kf in kfs_ann if kf.label), key=len, default="") if kfs_ann else ""
        raw_lbl = (obj.text or obj.label or longest_kf_lbl or "").strip()
        lbl_fs = px_to_manim_font_size(self._px_scale.math_label_px, self.profile.pixel_height)
        has_tex = any(tok in raw_lbl for tok in ("\\", "_", "^"))
        if has_tex:
            try:
                txt: m.Mobject = m.MathTex(raw_lbl, font_size=lbl_fs, color=color)
            except Exception:
                txt = m.Text(raw_lbl, font_size=lbl_fs - 4, font=CAPTION_FONT, weight="SEMIBOLD", color=color, **FONT_KWARGS)
        else:
            txt = m.Text(raw_lbl, font_size=lbl_fs - 4, font=CAPTION_FONT, weight="SEMIBOLD", color=color, **FONT_KWARGS)
        is_port = L.frame_h > L.frame_w
        fit_mobject(txt, max_width=L.safe_w * (0.84 if is_port else 0.34), max_height=0.64)
        ax_mob = self._resolve_axes(obj.axes_id) if obj.axes_id else None
        if ax_mob is None and not obj.coords:
            ax_mob = next((self._resolve_axes(k) for k in self.registry if self._resolve_axes(k) is not None), None)
        ann_i = getattr(self, "_cur_ann_index", 0)
        ann_tot = max(1, getattr(self, "_cur_ann_total", 1))
        if obj.coords and len(obj.coords) >= 2 and not is_port and not obj.axes_id:
            pos = np.array([
                max(-L.safe_w * 0.45 + txt.width * 0.5, min(L.safe_w * 0.45 - txt.width * 0.5, float(obj.coords[0]))),
                max(-L.stage_h * 0.45 + txt.height * 0.5, min(L.stage_h * 0.45 - txt.height * 0.5, float(obj.coords[1]))),
                0.0,
            ])
        elif isinstance(ax_mob, m.Axes) and not is_port:
            fit_mobject(txt, max_width=L.safe_w * 0.32, max_height=0.58)
            right_x = 0.5 * (ax_mob.get_right()[0] + L.safe_w * 0.5)
            left_x = 0.5 * (-L.safe_w * 0.5 + ax_mob.get_left()[0])
            if ann_tot >= 2 and (ann_i % 2 == 1) and (left_x - txt.width * 0.5 >= -L.safe_w * 0.49):
                pref_x = left_x
            elif right_x + txt.width * 0.5 <= L.safe_w * 0.49:
                pref_x = right_x
            else:
                pref_x = min(L.safe_w * 0.48 - txt.width * 0.5, L.safe_w * 0.30)
            pref_y = ax_mob.get_top()[1] - txt.height * 0.6 - (ann_i // (2 if ann_tot >= 2 else 1)) * 0.68
            pos = np.array([pref_x, pref_y, 0.0])
        elif isinstance(ax_mob, m.Axes) and is_port:
            fit_mobject(txt, max_width=L.safe_w * 0.84, max_height=0.56)
            if ann_i % 2 == 0:
                pos = np.array([0.0, ax_mob.get_top()[1] + txt.height * 0.55 + 0.24 + (ann_i // 2) * 0.58, 0.0])
            else:
                pos = np.array([0.0, ax_mob.get_bottom()[1] - txt.height * 0.55 - 0.24 - (ann_i // 2) * 0.58, 0.0])
        elif obj.coords and len(obj.coords) >= 2:
            pos = self._to_point(obj.coords, obj.axes_id)
        else:
            y_shift = (0.5 * (ann_tot - 1) - ann_i) * 0.72
            pos = L.stage_center + np.array([0.0, L.stage_h * 0.18 + y_shift, 0.0])
        txt.move_to(pos)
        raw_box = self._manim_to_px_box(txt, role="annotation")
        placed_box = resolve_non_overlapping_boxes([raw_box], self._scene_obstacles, zones, gap_px=12.0)[0]
        px_cx, px_cy, _, _ = px_box_to_manim(placed_box, zones, L.frame_w, L.frame_h)
        txt.move_to(np.array([px_cx, px_cy, 0.0]))
        self._obj_boxes[obj.id] = placed_box
        self._scene_obstacles.append(placed_box)
        if getattr(obj, "sweep_keyframes", None):
            sw_key = f"__sweep_{obj.model_id or obj.id}"
            init_u = float(getattr(obj, "param_init", 0.0) or 0.0)
            tracker = self.params.setdefault(sw_key, m.ValueTracker(init_u))
            self._model_selected_u.setdefault(sw_key, init_u)
            kfs = list(obj.sweep_keyframes)
            self._model_keyframes.setdefault(sw_key, kfs)
            ctr_pos = np.array([px_cx, px_cy, 0.0])
            fs_ann = max(18, lbl_fs - 4)

            def _mk_sw_ann(t=tracker, frames=kfs, pos_c=ctr_pos, c=color, fs=fs_ann):
                u = max(0.0, min(1.0, float(t.get_value())))
                idx = min(len(frames) - 1, int(round(u * max(1, len(frames) - 1))))
                lbl = frames[idx].label or raw_lbl or ""
                mob_a = m.Text(lbl, font_size=fs, font=CAPTION_FONT, weight="SEMIBOLD", color=c, **FONT_KWARGS)
                fit_mobject(mob_a, max_width=L.safe_w * (0.84 if is_port else 0.34), max_height=0.58)
                return mob_a.move_to(pos_c)

            dyn_ann = m.always_redraw(_mk_sw_ann)
            dyn_ann._param_tracker = tracker  # type: ignore[attr-defined]
            dyn_ann._sweep_key = sw_key  # type: ignore[attr-defined]
            dyn_ann._sweep_keyframes = kfs  # type: ignore[attr-defined]
            return dyn_ann
        return txt

    def _build_bar_chart_object(self, obj: SceneObject, color: str) -> m.Mobject:
        L, T = self.layout, self.theme
        cur_ids = getattr(self, "_cur_scene_obj_ids", set())
        if not obj.axes_id and obj.panel_slot in ("auto", "center"):
            for k_rem, v in list(self.registry.items()):
                if k_rem in cur_ids:
                    continue
                if isinstance(v, m.Axes) or hasattr(v, "_wrapped_axes") or getattr(v, "_is_bar_chart", False) or self.obj_kinds.get(k_rem) in ("axes", "data_series", "point", "vector", "function_plot", "parametric_curve"):
                    self.remove(v)
                    self.registry.pop(k_rem, None)
        vals = obj.values
        if obj.log_scale:
            logs = [float(np.log10(max(v, 1e-12))) for v in vals]
            lo, hi = min(logs) - 0.5, max(logs)
            norm = [(v - lo) / max(hi - lo, 1e-6) for v in logs]
        else:
            hi = max(abs(v) for v in vals) or 1.0
            norm = [v / hi for v in vals]
        grp = m.VGroup()
        n = len(norm)
        is_split = obj.panel_slot in ("left", "right")
        chart_w = L.stage_w * (0.42 if is_split else 0.78)
        w = chart_w / max(1, n)
        base_y = -L.stage_h * 0.14
        max_h = L.stage_h * (0.34 if obj.panel_slot in ("top", "bottom") else 0.40)
        lbl_step = max(1, (n + 7) // 8)
        for i, frac in enumerate(norm):
            h = max(0.0, abs(frac) * max_h)
            bar_w = min(w * 0.58, 1.35)
            if h > 0.0:
                bar = m.Rectangle(width=bar_w, height=h, fill_color=color, fill_opacity=0.88, stroke_width=0)
                x_pos = -0.5 * chart_w + (i + 0.5) * w
                y_off = h * 0.5 if frac >= 0 else -h * 0.5
                bar.move_to(np.array([x_pos, base_y + y_off, 0.0]))
                grp.add(bar)
            if i < len(obj.bar_labels) and obj.bar_labels[i] and (i % lbl_step == 0 or (i == n - 1 and (n - 1) % lbl_step >= max(2, lbl_step // 2))):
                from studio.renderers.hyperframes.typography import _pretty_math_label

                lbl_str = _pretty_math_label(obj.bar_labels[i]) if "\\" in obj.bar_labels[i] or "_" in obj.bar_labels[i] else obj.bar_labels[i]
                lbl = m.Text(lbl_str, font_size=26, font=CAPTION_FONT, color=T.text_muted, **FONT_KWARGS)
                fit_mobject(lbl, max_width=w * lbl_step * 0.85, min_height=L.min_text_h)
                lbl.move_to(np.array([-0.5 * chart_w + (i + 0.5) * w, base_y - 0.34, 0.0]))
                grp.add(lbl)
        grp.move_to(self._slot_center(obj, getattr(self, "_cur_scene_comp", "auto")))
        pbox = self._manim_to_px_box(grp, role="bar_chart")
        placed_box = resolve_non_overlapping_boxes([pbox], self._scene_obstacles, self._cur_zones, gap_px=18.0)[0]
        px_cx, px_cy, _, _ = px_box_to_manim(placed_box, self._cur_zones, L.frame_w, L.frame_h)
        grp.move_to(np.array([px_cx, px_cy, 0.0]))
        self._obj_boxes[obj.id] = placed_box
        self._scene_obstacles.append(placed_box)
        grp._is_bar_chart = True  # type: ignore[attr-defined]
        grp._bar_max_h = max_h  # type: ignore[attr-defined]
        if obj.points_list and len(obj.points_list) >= 2:
            grp._step_bar_states = obj.points_list  # type: ignore[attr-defined]
        if getattr(obj, "sweep_keyframes", None) and any(getattr(kf, "bar_values", None) for kf in obj.sweep_keyframes):
            sw_kfs = [kf for kf in obj.sweep_keyframes if getattr(kf, "bar_values", None)]
            sw_key = f"__sweep_{obj.model_id or obj.id}"
            init_u = float(getattr(obj, "param_init", 0.0) or 0.0)
            tracker = self.params.setdefault(sw_key, m.ValueTracker(init_u))
            self._model_selected_u.setdefault(sw_key, init_u)
            self._model_keyframes.setdefault(sw_key, sw_kfs)
            hi_sw = max([abs(float(v)) for kf in sw_kfs for v in (kf.bar_values or [])] + [hi, 1e-6])
            ctr_b = grp.get_center().copy()
            base_y_pos = float(ctr_b[1] - max_h * 0.35)

            def _mk_sw_bars(t=tracker, frames=sw_kfs, b_ctr=ctr_b, cw=chart_w, mh=max_h, by=base_y_pos, mx_v=hi_sw, col_b=color, lbls=obj.bar_labels):
                u = max(0.0, min(1.0, float(t.get_value())))
                idx = min(len(frames) - 1, int(round(u * max(1, len(frames) - 1))))
                vals_k = frames[idx].bar_values or vals
                g_b = m.VGroup()
                w_i = cw / max(1, len(vals_k))
                for i_b, vv in enumerate(vals_k):
                    hh = max(0.03, abs(float(vv)) / mx_v * mh)
                    rb = m.Rectangle(width=w_i * 0.62, height=hh, fill_color=col_b, fill_opacity=0.88, stroke_width=0)
                    xp = b_ctr[0] - 0.5 * cw + (i_b + 0.5) * w_i
                    rb.move_to(np.array([xp, by + hh * 0.5, 0.0]))
                    g_b.add(rb)
                    if i_b < len(lbls) and lbls[i_b]:
                        tl = m.Text(str(lbls[i_b]), font_size=24, font=CAPTION_FONT, color=T.text_muted, **FONT_KWARGS)
                        fit_mobject(tl, max_width=w_i * 0.9, min_height=L.min_text_h)
                        tl.move_to(np.array([xp, by - 0.30, 0.0]))
                        g_b.add(tl)
                return g_b

            dyn_b = m.always_redraw(_mk_sw_bars)
            dyn_b._param_tracker = tracker  # type: ignore[attr-defined]
            dyn_b._sweep_key = sw_key  # type: ignore[attr-defined]
            dyn_b._sweep_keyframes = sw_kfs  # type: ignore[attr-defined]
            return dyn_b
        return grp

    def _build_matrix_object(self, obj: SceneObject, color: str) -> m.Mobject:
        L, T = self.layout, self.theme
        str_rows = [[str(cell) for cell in r] for r in (obj.matrix_rows or [["a", "b"], ["c", "d"]])]
        is_port = L.frame_h > L.frame_w

        def _mk_cell(s: str, c=color, p_mode=is_port) -> m.Mobject:
            txt = str(s)
            fs = 36 if p_mode else 32
            if any(tok in txt for tok in ("\\", "_", "^")):
                try:
                    return m.MathTex(txt, font_size=fs, color=c)
                except Exception:
                    pass
            return m.Text(txt, font_size=fs, font=MATH_SERIF_FONT, color=c, **FONT_KWARGS)

        max_cell_chars = max((len(c) for r in str_rows for c in r), default=3)
        mat_mob = m.Matrix(
            str_rows,
            v_buff=0.84,
            h_buff=max(1.45, max_cell_chars * 0.28 + 0.45),
            bracket_h_buff=0.32,
            bracket_v_buff=0.28,
            element_to_mobject=_mk_cell,
            bracket_config={"color": T.text_primary},
        )
        brs = mat_mob.get_brackets()
        brs.set_color(T.text_primary)
        brs.set_stroke(color=T.text_primary, width=2.0)
        max_w = L.stage_w * (0.44 if obj.panel_slot in ("left", "right") else (0.76 if is_port else 0.56))
        max_h = L.stage_h * (0.34 if (is_port and obj.panel_slot in ("left", "right", "top", "bottom")) else (0.44 if obj.panel_slot in ("top", "bottom") else 0.56))
        fit_mobject(mat_mob, max_width=max_w, max_height=max_h)
        mat_mob.move_to(self._slot_center(obj, getattr(self, "_cur_scene_comp", "auto")))
        raw_box = self._manim_to_px_box(mat_mob, role="matrix")
        placed_box = resolve_non_overlapping_boxes([raw_box], self._scene_obstacles, self._cur_zones, gap_px=20.0)[0]
        px_cx, px_cy, _, _ = px_box_to_manim(placed_box, self._cur_zones, L.frame_w, L.frame_h)
        mat_mob.move_to(np.array([px_cx, px_cy, 0.0]))
        self._obj_boxes[obj.id] = placed_box
        self._scene_obstacles.append(placed_box)
        return mat_mob

    def _build_table_object(self, obj: SceneObject, color: str) -> m.Mobject:
        L, T = self.layout, self.theme
        all_rows = ([obj.table_headers] if obj.table_headers else []) + list(obj.table_rows)
        n_r = max(1, len(all_rows))
        n_c = max(1, max((len(r) for r in all_rows), default=1))
        ctr = self._slot_center(obj, getattr(self, "_cur_scene_comp", "auto"))

        grid_cells: list[list[m.Mobject]] = []
        col_widths = [0.6] * n_c
        row_heights = [0.35] * n_r
        for ri, row in enumerate(all_rows):
            is_hdr = bool(obj.table_headers and ri == 0)
            c_mobs: list[m.Mobject] = []
            for ci in range(n_c):
                val = str(row[ci]) if ci < len(row) else ""
                if any(tok in val for tok in ("\\", "_", "^")):
                    try:
                        mob: m.Mobject = m.MathTex(val, font_size=26 if is_hdr else 24, color=color if is_hdr else T.text_primary)
                    except Exception:
                        mob = m.Text(val, font_size=24 if is_hdr else 22, font=CAPTION_FONT, weight="BOLD" if is_hdr else "NORMAL", color=color if is_hdr else T.text_primary, **FONT_KWARGS)
                else:
                    mob = m.Text(val, font_size=24 if is_hdr else 22, font=CAPTION_FONT, weight="BOLD" if is_hdr else "NORMAL", color=color if is_hdr else T.text_primary, **FONT_KWARGS)
                col_widths[ci] = max(col_widths[ci], mob.width + 0.48)
                row_heights[ri] = max(row_heights[ri], mob.height + 0.28)
                c_mobs.append(mob)
            grid_cells.append(c_mobs)

        total_w = sum(col_widths)
        total_h = sum(row_heights)
        is_port_tbl = L.frame_h > L.frame_w
        max_w = L.stage_w * (0.46 if (not is_port_tbl and obj.panel_slot in ("left", "right")) else 0.88)
        max_h = L.stage_h * (0.36 if (is_port_tbl and obj.panel_slot in ("left", "right", "top", "bottom")) else (0.44 if obj.panel_slot in ("top", "bottom") else 0.72))
        s_fit = min(1.0, max_w / max(total_w, 1e-6), max_h / max(total_h, 1e-6))

        grp = m.VGroup()
        x_cur = -0.5 * total_w
        col_centers = []
        for cw in col_widths:
            col_centers.append(x_cur + 0.5 * cw)
            x_cur += cw
        y_cur = 0.5 * total_h
        row_centers = []
        for rh in row_heights:
            row_centers.append(y_cur - 0.5 * rh)
            y_cur -= rh
        for ri, c_mobs in enumerate(grid_cells):
            for ci, mob in enumerate(c_mobs):
                mob.move_to(np.array([col_centers[ci], row_centers[ri], 0.0]))
                grp.add(mob)
        if obj.table_headers and n_r > 1:
            y_div = row_centers[0] - 0.5 * row_heights[0]
            grp.add(m.Line(np.array([-0.5 * total_w, y_div, 0.0]), np.array([0.5 * total_w, y_div, 0.0]), color=T.surface_border, stroke_width=1.6))
        border = m.RoundedRectangle(corner_radius=0.12, width=total_w + 0.18, height=total_h + 0.18, stroke_color=T.surface_border, stroke_width=1.8, fill_opacity=0.0)
        tbl_grp = m.VGroup(border, grp).scale(s_fit).move_to(ctr)
        pbox = self._manim_to_px_box(tbl_grp, role="table")
        placed_box = resolve_non_overlapping_boxes([pbox], self._scene_obstacles, self._cur_zones, gap_px=20.0)[0]
        px_cx, px_cy, _, _ = px_box_to_manim(placed_box, self._cur_zones, L.frame_w, L.frame_h)
        tbl_grp.move_to(np.array([px_cx, px_cy, 0.0]))
        self._obj_boxes[obj.id] = placed_box
        self._scene_obstacles.append(placed_box)
        return tbl_grp

    def _build_pedagogic_widget(self, obj: SceneObject, color: str) -> m.Mobject:
        L, T = self.layout, self.theme
        grp = m.VGroup()
        if obj.kind == "fraction_bar":
            den = max(1, int(obj.denominator or 4))
            num = max(0, min(den * 2, int(obj.numerator if obj.numerator is not None else 1)))
            sub = max(1, int(obj.subdivisions or 1))
            total, filled = den * sub, num * sub
            bar_w = min(L.stage_w * (0.42 if obj.panel_slot in ("left", "right") else 0.72), 6.2)
            part_w = bar_w / max(1, total)
            for i in range(total):
                rect = m.Rectangle(width=max(0.08, part_w - 0.04), height=0.82, fill_color=color if i < filled else T.panel_bg, fill_opacity=0.92 if i < filled else 0.35, stroke_color=T.text_primary, stroke_width=2.0)
                rect.move_to(np.array([-0.5 * bar_w + (i + 0.5) * part_w, 0.0, 0.0]))
                grp.add(rect)
            if obj.label:
                lbl = m.Text(obj.label, font_size=28, font=CAPTION_FONT, color=T.text_primary, **FONT_KWARGS)
                lbl.next_to(grp, m.UP, buff=0.22)
                grp.add(lbl)
        elif obj.kind == "fraction_circle":
            den = max(1, int(obj.denominator or 4))
            num = max(0, min(den, int(obj.numerator if obj.numerator is not None else 1)))
            sub = max(1, int(obj.subdivisions or 1))
            total, filled = den * sub, num * sub
            for i in range(total):
                grp.add(m.Sector(outer_radius=1.35, start_angle=np.pi / 2 - 2 * np.pi * (i + 1) / total, angle=2 * np.pi / total, fill_color=color if i < filled else T.panel_bg, fill_opacity=0.9 if i < filled else 0.3, stroke_color=T.text_primary, stroke_width=2.0))
            if obj.label:
                lbl = m.Text(obj.label, font_size=28, font=CAPTION_FONT, color=T.text_primary, **FONT_KWARGS)
                lbl.next_to(grp, m.UP, buff=0.22)
                grp.add(lbl)
        elif obj.kind == "array_grid":
            rows, cols = max(1, min(10, int(obj.rows or 3))), max(1, min(10, int(obj.cols or 4)))
            cnt = int(obj.count) if obj.count is not None else rows * cols
            cell = min(0.62, 4.2 / max(rows, cols))
            idx = 0
            for r_i in range(rows):
                for c_i in range(cols):
                    sq = m.Square(side_length=cell * 0.86, fill_color=color if idx < cnt else T.panel_bg, fill_opacity=0.9 if idx < cnt else 0.35, stroke_color=T.text_primary, stroke_width=1.6)
                    sq.move_to(np.array([(c_i - 0.5 * (cols - 1)) * cell, (0.5 * (rows - 1) - r_i) * cell, 0.0]))
                    grp.add(sq)
                    idx += 1
            if obj.label:
                lbl = m.Text(obj.label, font_size=28, font=CAPTION_FONT, color=T.text_primary, **FONT_KWARGS)
                lbl.next_to(grp, m.UP, buff=0.22)
                grp.add(lbl)
        elif obj.kind == "counting_group":
            cnt, gsz = max(0, min(40, int(obj.count if obj.count is not None else 5))), max(1, min(10, int(obj.group_size or 5)))
            cols, rows = min(gsz, max(1, cnt)), max(1, (cnt + gsz - 1) // gsz)
            step = min(0.7, 4.4 / max(cols, rows))
            for i in range(cnt):
                r_i, c_i = i // gsz, i % gsz
                grp.add(m.Dot(np.array([(c_i - 0.5 * (cols - 1)) * step, (0.5 * (rows - 1) - r_i) * step, 0.0]), radius=step * 0.32, color=color))
            if obj.label:
                lbl = m.Text(obj.label, font_size=28, font=CAPTION_FONT, color=T.text_primary, **FONT_KWARGS)
                lbl.next_to(grp, m.UP, buff=0.22)
                grp.add(lbl)
        elif obj.kind == "equation_balance":
            grp.add(
                m.Line(np.array([-2.4, 0.2, 0.0]), np.array([2.4, 0.2, 0.0]), color=T.text_primary, stroke_width=4.0),
                m.Triangle(fill_color=T.accent_secondary, fill_opacity=0.95, stroke_width=0).scale(0.35).move_to(np.array([0.0, -0.25, 0.0])),
                m.Text(obj.lhs_text or "x + 2", font_size=28, font=CAPTION_FONT, color=color, **FONT_KWARGS).move_to(np.array([-2.0, 0.65, 0.0])),
                m.Text(obj.rhs_text or "5", font_size=28, font=CAPTION_FONT, color=color, **FONT_KWARGS).move_to(np.array([2.0, 0.65, 0.0])),
            )
        elif obj.kind == "concept_card":
            steps = list(obj.steps_list or [])[:4]
            card_w, card_h = min(L.stage_w * 0.85, 9.5), max(1.6, 0.9 + len(steps) * 0.55)
            grp.add(m.RoundedRectangle(width=card_w, height=card_h, corner_radius=0.18, fill_color=T.panel_bg, fill_opacity=0.92, stroke_color=color, stroke_width=2.5))
            title_m = m.Text((obj.label or "Key Idea")[:64], font_size=26, font=CAPTION_FONT, color=color, **FONT_KWARGS)
            fit_mobject(title_m, max_width=card_w * 0.88, min_height=L.min_text_h)
            title_m.move_to(np.array([0.0, 0.5 * card_h - 0.42, 0.0]))
            grp.add(title_m)
            for si, st_s in enumerate(steps):
                row_m = m.Text(f"{si + 1}. {st_s}"[:74], font_size=22, font=CAPTION_FONT, color=T.text_primary, **FONT_KWARGS)
                fit_mobject(row_m, max_width=card_w * 0.88, min_height=L.min_text_h)
                row_m.move_to(np.array([0.0, 0.5 * card_h - 0.95 - si * 0.52, 0.0]))
                grp.add(row_m)
        grp.move_to(self._slot_center(obj, getattr(self, "_cur_scene_comp", "auto")))
        return grp

"""Geometry conversion helpers and AnimationEvent compiler for ComposableScene."""

from __future__ import annotations

import manimgx as m
import numpy as np

from studio.ai.scene_schema import AnimationEvent, SceneObject
from studio.layout.solver import PixelBox, px_box_to_manim, resolve_composition_layout


class ComposableEventsMixin:
    """Coordinate transforms, layout slot resolution, and animation event compilation."""

    def _manim_to_px_box(self, mob: m.Mobject, role: str = "generic") -> PixelBox:
        zones = self._cur_zones
        L = self.layout
        sx = zones.width_px / L.frame_w
        sy = zones.height_px / L.frame_h
        c = mob.get_center()
        w_px = max(24.0, float(mob.width) * sx)
        h_px = max(18.0, float(mob.height) * sy)
        cx_px = (float(c[0]) * sx) + 0.5 * zones.width_px
        cy_px = 0.5 * zones.height_px - (float(c[1]) * sy)
        return PixelBox(x=cx_px - 0.5 * w_px, y=cy_px - 0.5 * h_px, w=w_px, h=h_px, role=role)

    def _slot_center(self, obj: SceneObject, scene_comp: str = "auto") -> np.ndarray:
        L = self.layout
        zones = getattr(self, "_cur_zones", None)
        is_port = L.frame_h > L.frame_w
        aspect_lbl = "9:16" if is_port else "16:9"
        eff_comp = resolve_composition_layout(scene_comp, [obj.kind], aspect_lbl)
        if zones is not None:
            st = zones.stage_box
            slot = obj.panel_slot
            if slot == "auto" and eff_comp in ("side_by_side_comparison", "stacked_comparison"):
                slot = "left" if not is_port else "top"
            if slot == "left":
                b = PixelBox(st.x, st.y, st.w, st.h * 0.53) if is_port else PixelBox(st.x, st.y, st.w * 0.48, st.h)
            elif slot == "right":
                b = PixelBox(st.x, st.y + st.h * 0.57, st.w, st.h * 0.40) if is_port else PixelBox(st.x + st.w * 0.52, st.y, st.w * 0.48, st.h)
            elif slot == "top":
                b = PixelBox(st.x, st.y, st.w, st.h * (0.53 if is_port else 0.48))
            elif slot == "bottom":
                b = PixelBox(st.x, st.y + st.h * (0.57 if is_port else 0.52), st.w, st.h * (0.40 if is_port else 0.46))
            else:
                b = st
            cx, cy, _, _ = px_box_to_manim(b, zones, L.frame_w, L.frame_h)
            return np.array([cx, cy, 0.0])
        dx = L.stage_w * 0.24
        dy = L.stage_h * 0.22
        slot = obj.panel_slot
        if slot == "left":
            return L.stage_center + (np.array([0.0, dy, 0.0]) if is_port else np.array([-dx, 0.0, 0.0]))
        if slot == "right":
            return L.stage_center + (np.array([0.0, -dy, 0.0]) if is_port else np.array([dx, 0.0, 0.0]))
        if slot == "top":
            return L.stage_center + np.array([0.0, dy, 0.0])
        if slot == "bottom":
            return L.stage_center + np.array([0.0, -dy, 0.0])
        return L.stage_center

    def _compile_event(self, ev: AnimationEvent) -> m.Animation:
        if ev.op == "duplicate" and ev.source_id and ev.source_id in self.registry and ev.target_id not in self.registry:
            copy_mob = self.registry[ev.source_id].copy()
            if ev.shift:
                copy_mob.shift(np.array([ev.shift[0], ev.shift[1], 0.0]))
            self.registry[ev.target_id] = copy_mob
            return m.TransformFromCopy(self.registry[ev.source_id], copy_mob)
        if ev.op == "remove" and ev.target_id not in self.registry:
            return m.Wait(0.01)
        if ev.target_id not in self.registry:
            raise RuntimeError(f"AnimationEvent target_id {ev.target_id!r} not found in registry.")
        mob = self.registry[ev.target_id]

        if ev.op in ("create", "draw", "reveal"):
            obj_kind = self.obj_kinds.get(ev.target_id, "")
            if isinstance(mob, m.VMobject) and obj_kind not in ("matrix", "table", "annotation", "equation"):
                return m.Create(mob)
            return m.FadeIn(mob)
        if ev.op in ("transform", "morph"):
            if not ev.source_id or ev.source_id not in self.registry:
                raise RuntimeError(f"{ev.op} source_id {ev.source_id!r} not found in registry.")
            src = self.registry[ev.source_id]
            src_kind = self.obj_kinds.get(ev.source_id)
            dst_kind = self.obj_kinds.get(ev.target_id)
            if src_kind != dst_kind:
                return m.AnimationGroup(m.Indicate(src, scale_factor=1.06), m.FadeIn(mob))
            if src_kind == "equation" and isinstance(src, m.MathTex) and isinstance(mob, m.MathTex):
                self.registry[ev.target_id] = mob
                self.registry.pop(ev.source_id, None)
                try:
                    return m.TransformMatchingTex(src, mob)
                except Exception:
                    return m.ReplacementTransform(src, mob)
            if src_kind == "equation" and isinstance(src, m.VGroup) and isinstance(mob, m.VGroup) and len(src) >= 2 and len(mob) >= 2:
                self.registry[ev.target_id] = mob
                self.registry.pop(ev.source_id, None)
                return m.ReplacementTransform(src, mob)
            self.registry[ev.target_id] = src
            if ev.source_id in self._live_unaxed_polys:
                self._live_unaxed_polys.discard(ev.source_id)
                self._live_unaxed_polys.add(ev.target_id)
            return m.Transform(src, mob)
        if ev.op == "highlight":
            if self.obj_kinds.get(ev.target_id) == "equation" and isinstance(mob, m.VGroup) and len(mob) >= 2:
                return m.Indicate(mob[1], scale_factor=1.08, color=self.theme.accent_highlight)
            return m.Indicate(mob, scale_factor=1.08, color=self.theme.accent_highlight)
        if ev.op == "group":
            members = [mob]
            if ev.source_id and ev.source_id in self.registry:
                members.append(self.registry[ev.source_id])
            grp = m.VGroup(*members)
            self.registry[ev.target_id] = grp
            return m.AnimationGroup(*(m.Indicate(sub, scale_factor=1.05) for sub in grp), lag_ratio=0.06)
        if ev.op == "move" and ev.shift:
            s = self._get_geom_scale() if not getattr(mob, "_uses_axes", False) else 1.0
            vec = np.array([ev.shift[0] * s, ev.shift[1] * s, (ev.shift[2] * s) if len(ev.shift) > 2 else 0.0])
            return mob.animate.shift(vec)
        if ev.op == "scale" and ev.scale_factor:
            return mob.animate.scale(ev.scale_factor)
        if ev.op == "zoom":
            sf = min(float(ev.scale_factor or 1.24), max(1.04, (self.layout.safe_w * 0.88) / max(float(mob.width), 1e-3)))
            shift_to_center = (self.layout.stage_center - mob.get_center()) * 0.35
            return m.AnimationGroup(
                mob.animate.shift(shift_to_center).scale(sf),
                m.Indicate(mob, scale_factor=1.04, color=self.theme.accent_primary),
            )
        if ev.op == "rotate" and ev.angle_deg:
            if self.obj_kinds.get(ev.target_id, "") in ("matrix", "table", "equation", "axes", "annotation", "bar_chart"):
                raise ValueError(f"Cannot rotate non-geometric object {ev.target_id!r} of kind {self.obj_kinds.get(ev.target_id)!r}.")
            return m.Rotate(mob, angle=float(np.deg2rad(ev.angle_deg)))
        if ev.op == "remove":
            self.registry.pop(ev.target_id, None)
            self.obj_kinds.pop(ev.target_id, None)
            self.obj_axes.pop(ev.target_id, None)
            self._obj_boxes.pop(ev.target_id, None)
            self._live_unaxed_polys.discard(ev.target_id)
            child_fades = []
            for lid in [k for k in list(self.registry.keys()) if self.obj_axes.get(k) == ev.target_id]:
                ch_m = self.registry.pop(lid)
                self.obj_kinds.pop(lid, None)
                self.obj_axes.pop(lid, None)
                self._obj_boxes.pop(lid, None)
                child_fades.append(m.FadeOut(ch_m))
            if child_fades:
                return m.AnimationGroup(m.FadeOut(mob), *child_fades)
            return m.FadeOut(mob)
        if ev.op == "focus":
            return m.Circumscribe(mob, color=self.theme.accent_highlight)
        if ev.op == "trace":
            if isinstance(mob, m.VMobject):
                return m.Create(mob)
            raise ValueError(f"Unsupported 'trace' op on non-VMobject {ev.target_id!r}.")
        if ev.op == "sequence":
            if isinstance(mob, m.VGroup) and len(mob) > 1:
                return m.LaggedStart(*(m.FadeIn(sub) for sub in mob), lag_ratio=0.16)
            return m.Create(mob) if isinstance(mob, m.VMobject) else m.FadeIn(mob)
        if ev.op == "parallel":
            targets = [mob]
            if ev.source_id and ev.source_id in self.registry:
                targets.append(self.registry[ev.source_id])
            subs = [sub for t_m in targets for sub in (list(t_m) if isinstance(t_m, m.VGroup) and len(t_m) > 1 else [t_m])]
            return m.AnimationGroup(*(m.Create(sub) if isinstance(sub, m.VMobject) else m.FadeIn(sub) for sub in subs))
        if ev.op in ("animate_param", "set_param", "iterate_states", "interpolate_values"):
            return self._compile_param_event(ev, mob)
        return m.FadeIn(mob)

    def _compile_param_event(self, ev: AnimationEvent, mob: m.Mobject) -> m.Animation:
        tracker = getattr(mob, "_param_tracker", None)
        sw_key = getattr(mob, "_sweep_key", None)
        if sw_key:
            self._swept_models.add(str(sw_key))
        if tracker is not None and ev.op == "set_param" and ev.target_param is not None:
            kfs = getattr(mob, "_sweep_keyframes", None) or (self._model_keyframes.get(str(sw_key)) if sw_key else None)
            if kfs:
                best_i = min(range(len(kfs)), key=lambda i_k: abs(float(kfs[i_k].param) - float(ev.target_param)))
                tgt_u = float(kfs[best_i].u if getattr(kfs[best_i], "u", None) is not None else (best_i / max(1, len(kfs) - 1)))
            else:
                tgt_u = float(ev.target_param)
            return tracker.animate.set_value(tgt_u)
        if tracker is not None and ev.param_range and len(ev.param_range) == 2:
            tracker.set_value(float(ev.param_range[0]))
            return tracker.animate.set_value(float(ev.param_range[1]))
        if tracker is not None and ev.param_values:
            tracker.set_value(float(ev.param_values[0]))
            return m.Succession(*(tracker.animate.set_value(float(v)) for v in ev.param_values[1:]))
        if tracker is not None:
            tracker.set_value(0.0)
            return tracker.animate.set_value(1.0)
        step_states = getattr(mob, "_step_bar_states", None)
        if step_states and isinstance(mob, m.VGroup):
            bars_only = [sub for sub in mob if isinstance(sub, m.Rectangle)]
            if bars_only and len(step_states) >= 2:
                anims_seq: list[m.Animation] = []
                base_bottom = min(float(b.get_bottom()[1]) for b in bars_only)
                max_bh = getattr(mob, "_bar_max_h", 2.0)
                for st_vals in step_states[1:]:
                    mx_v = max([abs(v) for v in st_vals] + [1e-6])
                    st_anims = []
                    for b_rect, val in zip(bars_only, st_vals):
                        new_h = max(0.03, abs(float(val)) / mx_v * max_bh)
                        new_rect = b_rect.copy().stretch_to_fit_height(new_h)
                        new_rect.move_to(np.array([b_rect.get_center()[0], base_bottom + new_h * 0.5, 0.0]))
                        st_anims.append(m.Transform(b_rect, new_rect))
                    anims_seq.append(m.AnimationGroup(*st_anims))
                return m.Succession(*anims_seq)
        if self.obj_kinds.get(ev.target_id) == "data_series" and isinstance(mob, m.VMobject):
            return m.Create(mob)
        if isinstance(mob, m.VGroup) and len(mob) >= 1:
            if len(mob) == 1:
                return m.ShowPassingFlash(mob[0].copy().set_stroke(color=self.theme.accent_highlight, width=5.0), time_width=0.35) if isinstance(mob[0], m.VMobject) else m.Indicate(mob[0], scale_factor=1.06)
            return m.LaggedStart(*(m.Indicate(sub, scale_factor=1.06) for sub in mob), lag_ratio=0.14)
        if isinstance(mob, m.VMobject):
            return m.ShowPassingFlash(mob.copy().set_stroke(color=self.theme.accent_highlight, width=5.0), time_width=0.35)
        raise ValueError(
            f"Unsupported {ev.op} on {ev.target_id!r} ({self.obj_kinds.get(ev.target_id)}): "
            "requires a parameterized object (_param_tracker) or multi-part group."
        )

    def _get_geom_frame(self) -> tuple[float, np.ndarray]:
        if self._geom_frame is None:
            L = self.layout
            start = getattr(self, "_cur_scene_idx", 0)
            xs: list[float] = []
            ys: list[float] = []
            for sc in self._get_plan_scenes()[start:]:
                has_unaxed = False
                for o in sc.objects:
                    if o.kind == "polygon" and not o.axes_id and o.vertices:
                        has_unaxed = True
                        for v in o.vertices:
                            xs.append(float(v[0]))
                            ys.append(float(v[1]))
                if has_unaxed and all(not o.persist for o in sc.objects if o.kind == "polygon" and not o.axes_id):
                    break
            if xs and ys:
                cx = 0.5 * (min(xs) + max(xs))
                cy = 0.5 * (min(ys) + max(ys))
                span_x = max(max(xs) - min(xs), 1e-6)
                span_y = max(max(ys) - min(ys), 1e-6)
                scale = min((L.stage_w * 0.78) / span_x, (L.stage_h * 0.72) / span_y)
                self._geom_frame = (scale, np.array([cx, cy, 0.0]))
            else:
                self._geom_frame = (1.0, np.zeros(3))
        return self._geom_frame

    def _get_geom_scale(self) -> float:
        return self._get_geom_frame()[0]

    def _resolve_axes(self, aid: str | None) -> m.Axes | None:
        cand = self.registry.get(aid or "")
        if isinstance(cand, m.Axes):
            return cand
        return getattr(cand, "_wrapped_axes", None)

    def _to_point(self, coords: list[float], axes_id: str | None) -> np.ndarray:
        ax = self._resolve_axes(axes_id)
        if isinstance(ax, m.Axes):
            return ax.c2p(coords[0], coords[1])
        s, center = self._get_geom_frame()
        return self.layout.stage_center + np.array([(coords[0] - center[0]) * s, (coords[1] - center[1]) * s, 0.0])

"""Composable Object-and-Event ManimGX renderer for VideoPlan V3/V3.1."""

from __future__ import annotations

import json
import os
from pathlib import Path
import manimgx as m
import numpy as np

from scenes.composable.common import ROLE_TO_THEME, clip_polyline_runs
from scenes.composable.events import ComposableEventsMixin
from scenes.composable.objects_math import ComposableMathObjectsMixin
from scenes.composable.objects_ui import ComposableUIObjectsMixin
from studio.ai.expr import compile_expr
from studio.ai.scene_schema import AnimationEvent, SceneObject, VideoPlanV3
from studio.ai.world_model import materialize_constructions
from studio.audio.tts import BeatSpec
from studio.design.fonts import effective_px_scale
from studio.layout import CaptionCard
from studio.layout.solver import AdaptiveFrameZones, PixelBox, compute_adaptive_zones, resolve_composition_layout
from studio.paths import plans_dir
from studio.scene import StoryScene

DEFAULT_SCENE_PLAN = plans_dir() / "euler_identity_rotation.json"
SCENE_PLAN_PATH = Path(os.environ.get("STUDIO_SCENE_PLAN") or os.environ.get("STUDIO_V3_PLAN", str(DEFAULT_SCENE_PLAN)))
SCENE_PLAN = materialize_constructions(VideoPlanV3.model_validate_json(
    SCENE_PLAN_PATH.read_text(encoding="utf-8")
))


class ComposableScene(
    ComposableEventsMixin,
    ComposableMathObjectsMixin,
    ComposableUIObjectsMixin,
    StoryScene,
):
    """Persistent object-and-event educational animation engine (VideoPlan V3/V3.1)."""

    HAS_HEADER_BANNER = False
    HAS_EQUATION_BAND = any(any(o.kind == "equation" for o in sc.objects) for sc in SCENE_PLAN.scenes)

    BEATS = [
        BeatSpec(id=s.scene_id, narration=s.narration, caption=s.purpose, pause_after=0.30, speaker=s.speaker)
        for s in SCENE_PLAN.scenes
    ]

    @staticmethod
    def _get_plan_scenes() -> list:
        return list(SCENE_PLAN.scenes)

    def construct(self) -> None:
        self.setup_studio()
        L, T = self.layout, self.theme
        if not SCENE_PLAN.scenes:
            return
        self.caption_card = CaptionCard(L, T, SCENE_PLAN.scenes[0].narration, caption_style=getattr(self, "caption_style", None))
        self.add(self.caption_card.group)

        self.registry: dict[str, m.Mobject] = {}
        self.obj_kinds: dict[str, str] = {}
        self.obj_axes: dict[str, str | None] = {}
        self._obj_specs: dict[str, SceneObject] = {}
        self._obj_boxes: dict[str, PixelBox] = {}
        self._hidden_persisted: dict[str, m.Mobject] = {}
        self.axes_ranges: dict[str, tuple[list[float], list[float]]] = {}
        self.params: dict[str, m.ValueTracker] = {}
        self._swept_models: set[str] = set()
        self._model_selected_u: dict[str, float] = {}
        self._model_keyframes: dict[str, list] = {}
        self._active_eq_id: str | None = None
        self._active_ann_id: str | None = None
        self._geom_frame: tuple[float, np.ndarray] | None = None
        self._live_unaxed_polys: set[str] = set()
        self._px_scale = effective_px_scale(self.profile.pixel_width, self.profile.pixel_height)

        for idx, sc in enumerate(SCENE_PLAN.scenes):
            self._cur_scene_idx = idx
            referenced_ids = (
                {e.target_id for e in sc.events}
                | {e.source_id for e in sc.events if e.source_id}
                | {o.axes_id for o in sc.objects if o.axes_id}
            )
            referenced_ids |= {
                self.obj_axes[rid]
                for rid in list(referenced_ids)
                if self.obj_axes.get(rid)
            }
            new_eq_ids = [o.id for o in sc.objects if o.kind == "equation"]
            new_ann_ids = [o.id for o in sc.objects if o.kind == "annotation"]
            transform_srcs = {e.source_id for e in sc.events if e.op in ("transform", "morph") and e.source_id}
            has_new_apparatus = any(o.kind in ("axes", "table", "matrix", "bar_chart", "graph_network") for o in sc.objects)

            main_anims: list[m.Animation] = []
            restore_queue = list(referenced_ids)
            for rid in list(restore_queue):
                sp = self._obj_specs.get(rid)
                if sp and sp.axes_id and sp.axes_id not in restore_queue:
                    restore_queue.insert(0, sp.axes_id)
            for ref_id in restore_queue:
                if ref_id in self._hidden_persisted and ref_id not in self.registry:
                    restored_mob = self._hidden_persisted.pop(ref_id)
                    self.registry[ref_id] = restored_mob
                    if ref_id in self._obj_specs:
                        self.obj_kinds[ref_id] = self._obj_specs[ref_id].kind
                        self.obj_axes[ref_id] = self._obj_specs[ref_id].axes_id
                    main_anims.append(m.FadeIn(restored_mob))

            if has_new_apparatus:
                retire_axes: set[str] = set()
                for lid in list(self.registry.keys()):
                    lkind = self.obj_kinds.get(lid, "")
                    laxes = self.obj_axes.get(lid)
                    if lid in referenced_ids or laxes in referenced_ids:
                        continue
                    if lkind in ("axes", "table", "matrix", "bar_chart", "graph_network", "annotation", "function_plot", "parametric_curve", "data_series", "waveform", "particle_system", "mechanical_body", "vector_field"):
                        old_mob = self.registry.pop(lid)
                        self.obj_kinds.pop(lid, None)
                        self.obj_axes.pop(lid, None)
                        self._obj_boxes.pop(lid, None)
                        self._live_unaxed_polys.discard(lid)
                        if lkind == "axes":
                            retire_axes.add(lid)
                        if lid in self._obj_specs and self._obj_specs[lid].persist:
                            self._hidden_persisted[lid] = old_mob
                        main_anims.append(m.FadeOut(old_mob))
                if retire_axes:
                    for lid in list(self.registry.keys()):
                        if lid in referenced_ids:
                            continue
                        if self.obj_axes.get(lid) in retire_axes:
                            old_mob = self.registry.pop(lid)
                            l_spec = self._obj_specs.get(lid)
                            self.obj_kinds.pop(lid, None)
                            self.obj_axes.pop(lid, None)
                            self._obj_boxes.pop(lid, None)
                            if l_spec and l_spec.persist:
                                self._hidden_persisted[lid] = old_mob
                            main_anims.append(m.FadeOut(old_mob))

            if new_ann_ids and self._active_ann_id and self._active_ann_id in self.registry:
                if self._active_ann_id not in referenced_ids:
                    main_anims.append(m.FadeOut(self.registry.pop(self._active_ann_id)))
                    self._obj_boxes.pop(self._active_ann_id, None)
                self._active_ann_id = None

            if (new_eq_ids or has_new_apparatus) and self._active_eq_id and self._active_eq_id in self.registry:
                if self._active_eq_id not in referenced_ids and self._active_eq_id not in transform_srcs:
                    old_eq = self.registry.pop(self._active_eq_id)
                    self._obj_boxes.pop(self._active_eq_id, None)
                    self.obj_kinds.pop(self._active_eq_id, None)
                    main_anims.append(m.FadeOut(old_eq))
                    self._active_eq_id = None
                elif new_eq_ids:
                    self._active_eq_id = None

            axes_future_eq = False
            axes_future_port_split = False
            is_port_frame = L.frame_h > L.frame_w
            ax_persist_ids = {o.id for o in sc.objects if o.kind == "axes" and o.persist}
            if ax_persist_ids:
                for later_sc in SCENE_PLAN.scenes[idx + 1:]:
                    if any(lo.kind == "axes" for lo in later_sc.objects):
                        break
                    later_refs = {e.target_id for e in later_sc.events} | {lo.axes_id for lo in later_sc.objects if lo.axes_id}
                    keeps_axes = bool(later_refs & ax_persist_ids)
                    if any(lo.kind == "equation" for lo in later_sc.objects):
                        axes_future_eq = True
                    if is_port_frame and keeps_axes and any(lo.kind in ("matrix", "table", "bar_chart") for lo in later_sc.objects):
                        axes_future_port_split = True
                    if not keeps_axes and any(lo.kind in ("table", "matrix", "bar_chart", "graph_network") for lo in later_sc.objects):
                        break
            has_eq = bool(new_eq_ids) or bool(self._active_eq_id and self._active_eq_id in self.registry) or axes_future_eq
            self._cur_zones: AdaptiveFrameZones = compute_adaptive_zones(
                self.profile.name,
                has_header_banner=False,
                has_equation_strip=has_eq,
                caption_style=getattr(self, "caption_style", "editorial"),
            )
            self._cur_scene_comp = resolve_composition_layout(
                getattr(sc, "composition", "auto"),
                [o.kind for o in sc.objects],
                aspect_label=self._cur_zones.aspect_label,
            )
            self._cur_has_side_ann = any(o.kind == "annotation" for o in sc.objects)
            self._scene_obstacles: list[PixelBox] = [
                self._obj_boxes[oid] for oid in self.registry if oid in self._obj_boxes
            ]
            if axes_future_port_split:
                for cand in sc.objects:
                    if cand.kind == "axes" and cand.persist and cand.panel_slot in ("auto", "center"):
                        cand.panel_slot = "top"
            has_live_axes = any(self.obj_kinds.get(lid) == "axes" for lid in self.registry)
            if has_live_axes:
                for cand in sc.objects:
                    if cand.kind in ("matrix", "table", "bar_chart") and cand.panel_slot in ("auto", "center"):
                        cand.panel_slot = "bottom" if is_port_frame else "right"
            new_app = [
                o for o in sc.objects
                if o.kind in ("axes", "table", "matrix", "bar_chart", "graph_network")
                or (o.kind == "polygon" and not o.axes_id)
            ]
            if len(new_app) >= 2:
                used_slots = {o.panel_slot for o in new_app if o.panel_slot in ("left", "right", "top", "bottom")}
                s_first = "top" if is_port_frame else "left"
                s_second = "bottom" if is_port_frame else "right"
                for cand in new_app:
                    if cand.panel_slot in ("auto", "center"):
                        if s_first not in used_slots and ("left" not in used_slots if is_port_frame else "top" not in used_slots):
                            cand.panel_slot = s_first
                            used_slots.add(s_first)
                        elif s_second not in used_slots and ("right" not in used_slots if is_port_frame else "bottom" not in used_slots):
                            cand.panel_slot = s_second
                            used_slots.add(s_second)
            self._cur_ann_index = 0
            self._cur_ann_total = sum(1 for o in sc.objects if o.kind == "annotation")
            self._cur_eq_index = 0
            self._cur_eq_total = sum(1 for o in sc.objects if o.kind == "equation")
            self._cur_scene_obj_ids = {o.id for o in sc.objects}

            for obj in sc.objects:
                if obj.id in self.registry:
                    raise RuntimeError(f"Scene {sc.scene_id}: duplicate live object {obj.id!r}")
                self._obj_specs[obj.id] = obj
                self.registry[obj.id] = self._build_object(obj)
                self.obj_kinds[obj.id] = obj.kind
                self.obj_axes[obj.id] = obj.axes_id
                if obj.kind == "annotation":
                    self._cur_ann_index += 1
                if obj.kind == "equation":
                    self._cur_eq_index += 1
                if obj.kind == "polygon" and not obj.axes_id:
                    self._live_unaxed_polys.add(obj.id)

            cues: dict[str, list[AnimationEvent]] = {}
            anchored_create_ids: set[str] = set()
            created_in_scene: set[str] = set()
            for ev in sc.events:
                if ev.op in ("create", "draw", "reveal", "transform", "morph", "trace", "sequence", "parallel", "duplicate"):
                    created_in_scene.add(ev.target_id)
                if ev.anchor_mark:
                    cues.setdefault(ev.anchor_mark, []).append(ev)
                    if ev.op in ("create", "draw", "reveal", "trace"):
                        anchored_create_ids.add(ev.target_id)

            plotted_kinds = ("data_series", "function_plot", "parametric_curve", "vector", "point", "polygon", "waveform", "particle_system")
            if any(o.kind == "axes" for o in sc.objects):
                plotted_objs = [o.id for o in sc.objects if o.kind in plotted_kinds]
                unanchored_plots = [oid for oid in plotted_objs if oid not in anchored_create_ids]
                if plotted_objs and not unanchored_plots:
                    first_plot_id = plotted_objs[0]
                    for mk in list(cues.keys()):
                        kept_evs: list[AnimationEvent] = []
                        for ce in cues[mk]:
                            if ce.target_id == first_plot_id and ce.op in ("create", "draw", "reveal", "trace"):
                                main_anims.append(self._compile_event(ce))
                                anchored_create_ids.discard(first_plot_id)
                            else:
                                kept_evs.append(ce)
                        if kept_evs:
                            cues[mk] = kept_evs
                        else:
                            cues.pop(mk)

            for ev in sc.events:
                if not ev.anchor_mark:
                    src_anchored = bool(ev.source_id and ev.source_id in anchored_create_ids)
                    tgt_anchored = ev.target_id in anchored_create_ids
                    if (tgt_anchored and ev.op in ("rotate", "move", "scale", "zoom", "transform", "morph")) or (src_anchored and ev.op in ("transform", "morph")):
                        anchor_match = ev.target_id if tgt_anchored else ev.source_id
                        for _mk, evl in cues.items():
                            if any(ce.target_id == anchor_match for ce in evl):
                                evl.append(ev)
                                break
                    else:
                        main_anims.append(self._compile_event(ev))

            for o in sc.objects:
                if o.id not in created_in_scene and o.id in self.registry:
                    main_anims.append(m.FadeIn(self.registry[o.id]))

            def _compile_cue_group(evs: list[AnimationEvent]) -> list[m.Animation]:
                by_target: dict[str, list[m.Animation]] = {}
                order: list[str] = []
                for e in evs:
                    anim = self._compile_event(e)
                    if e.target_id not in by_target:
                        by_target[e.target_id] = []
                        order.append(e.target_id)
                    by_target[e.target_id].append(anim)
                return [by_target[tid][0] if len(by_target[tid]) == 1 else m.Succession(*by_target[tid]) for tid in order]

            cue_callables = {mark: (lambda evs=ev_list: _compile_cue_group(evs)) for mark, ev_list in cues.items()}
            prior_stage_live = any(
                oid not in {o.id for o in sc.objects} and self.obj_kinds.get(oid) not in ("equation", "annotation")
                for oid in self.registry
            )
            if (idx == 0 or not prior_stage_live) and sc.objects and anchored_create_ids and all(o.id in anchored_create_ids for o in sc.objects):
                first_obj = sc.objects[0]
                main_anims.append(m.FadeIn(self.registry[first_obj.id]))
                for mk, evl in list(cues.items()):
                    cues[mk] = [e for e in evl if not (e.target_id == first_obj.id and e.op in ("create", "draw", "reveal"))]
                    if not cues[mk]:
                        cues.pop(mk)
                cue_callables = {mark: (lambda evs=ev_list: _compile_cue_group(evs)) for mark, ev_list in cues.items()}

            scene_sweep_keys: set[str] = set()
            for ev_sw in sc.events:
                if ev_sw.op in ("animate_param", "set_param", "iterate_states", "interpolate_values"):
                    sp_tgt = self._obj_specs.get(ev_sw.target_id) or next((o for o in sc.objects if o.id == ev_sw.target_id), None)
                    if sp_tgt is not None:
                        scene_sweep_keys.add(f"__sweep_{getattr(sp_tgt, 'model_id', None) or ev_sw.target_id}")
            active_m_params = dict(getattr(sc, "active_model_params", {}) or {})
            for sw_k in list(self._swept_models):
                if sw_k in scene_sweep_keys or sw_k not in self.params:
                    continue
                mid_name = sw_k.replace("__sweep_", "", 1)
                tgt_u = float(self._model_selected_u.get(sw_k, 0.0))
                if mid_name in active_m_params and sw_k in self._model_keyframes:
                    kfs_m = self._model_keyframes[sw_k]
                    f_t = float(active_m_params[mid_name])
                    if kfs_m:
                        best_i = min(range(len(kfs_m)), key=lambda i_k: abs(float(kfs_m[i_k].param) - f_t))
                        tgt_u = float(kfs_m[best_i].u if getattr(kfs_m[best_i], "u", None) is not None else (best_i / max(1, len(kfs_m) - 1)))
                tr_m = self.params[sw_k]
                if abs(float(tr_m.get_value()) - tgt_u) > 1e-4:
                    main_anims.append(tr_m.animate.set_value(tgt_u))

            self.play_beat(sc.scene_id, *main_anims, cues=cue_callables or None, sfx=sc.sfx_cue)
            if new_eq_ids:
                self._active_eq_id = new_eq_ids[-1]
            if new_ann_ids:
                self._active_ann_id = new_ann_ids[-1]

            b_dir_env = os.environ.get("STUDIO_BUILD_DIR")
            if b_dir_env:
                meta_map = getattr(self, "_scene_meta_log", {})
                meta_map[sc.scene_id] = [
                    {"id": oid, "kind": self.obj_kinds.get(oid, "generic"), "box": [round(b.x, 1), round(b.y, 1), round(b.w, 1), round(b.h, 1)]}
                    for oid, b in self._obj_boxes.items()
                ]
                self._scene_meta_log = meta_map
                if idx == len(SCENE_PLAN.scenes) - 1:
                    (Path(b_dir_env) / "scene_frame_metadata.json").write_text(json.dumps(meta_map, indent=2), encoding="utf-8")

            to_drop = [self.registry.pop(o.id) for o in sc.objects if not o.persist and o.id in self.registry]
            for o in sc.objects:
                if not o.persist:
                    self._live_unaxed_polys.discard(o.id)
                    self._obj_boxes.pop(o.id, None)
                    self.obj_kinds.pop(o.id, None)
                    self.obj_axes.pop(o.id, None)
            if to_drop:
                self.remove(*to_drop)
            if not any(oid in self.registry for oid in self._live_unaxed_polys):
                self._live_unaxed_polys.clear()
                self._geom_frame = None

    def _build_object(self, obj: SceneObject) -> m.Mobject:
        color = getattr(self.theme, ROLE_TO_THEME[obj.color_role])
        if obj.kind in ("data_series", "waveform"):
            return self._build_data_series_mob(obj, color)
        mob = self._build_math_object(obj, color)
        if mob is not None:
            return mob
        mob = self._build_ui_object(obj, color)
        if mob is not None:
            return mob
        return m.Dot(self.layout.stage_center, color=color)

    def _build_data_series_mob(self, obj: SceneObject, color: str) -> m.Mobject:
        """Render polyline points_list or animated sweep_keyframes cleanly onto axes or stage."""
        L = self.layout
        T = self.theme
        if getattr(obj, "sweep_keyframes", None):
            kfs = [kf for kf in obj.sweep_keyframes if kf.curve_pts and len(kf.curve_pts) >= 2]
            if kfs:
                sw_key = f"__sweep_{obj.model_id or obj.id}"
                init_u = float(getattr(obj, "param_init", 0.0) or 0.0)
                tracker = self.params.setdefault(sw_key, m.ValueTracker(init_u))
                self._model_selected_u.setdefault(sw_key, init_u)
                self._model_keyframes.setdefault(sw_key, kfs)
                ax = self._resolve_axes(obj.axes_id)
                ax_b = self.axes_ranges.get(obj.axes_id or "")

                def _mk_sw_curve(t=tracker, frames=kfs, a=ax, bounds=ax_b, c=color):
                    u = max(0.0, min(1.0, float(t.get_value())))
                    idx = min(len(frames) - 1, int(round(u * max(1, len(frames) - 1))))
                    raw_pts = frames[idx].curve_pts
                    if bounds is not None and isinstance(a, m.Axes):
                        runs = clip_polyline_runs(raw_pts, bounds[0], bounds[1])
                        use_pts = runs[0] if runs else raw_pts
                        scene_pts = [a.c2p(p[0], p[1]) for p in use_pts]
                    elif isinstance(a, m.Axes):
                        scene_pts = [a.c2p(p[0], p[1]) for p in raw_pts]
                    else:
                        scene_pts = [L.stage_center + np.array([p[0], p[1], 0.0]) for p in raw_pts]
                    curve = m.VMobject()
                    curve.set_points_as_corners(scene_pts)
                    curve.set_stroke(color=c, width=3.4)
                    return curve

                mob = m.always_redraw(_mk_sw_curve)
                mob._param_tracker = tracker  # type: ignore[attr-defined]
                mob._sweep_key = sw_key  # type: ignore[attr-defined]
                mob._sweep_keyframes = kfs  # type: ignore[attr-defined]
                return mob
        pts_raw = obj.points_list
        if not pts_raw and obj.kind == "waveform" and obj.expr:
            fn_w = compile_expr(obj.expr, ("x",))
            xr = obj.x_range or [-3.14, 3.14]
            pts_raw = [[float(xw), float(fn_w(x=float(xw)))] for xw in np.linspace(xr[0], xr[1], 120)]
        if pts_raw and len(pts_raw) >= 2:
            ax_bounds = self.axes_ranges.get(obj.axes_id or "")
            if ax_bounds is not None:
                runs = clip_polyline_runs(pts_raw, ax_bounds[0], ax_bounds[1])
                if not runs:
                    return m.VGroup()
                if len(runs) == 1:
                    curve = m.VMobject()
                    curve.set_points_as_corners([self._to_point(p[:2], obj.axes_id) for p in runs[0]])
                    curve.set_stroke(color=color, width=3.2)
                    return curve
                grp = m.VGroup()
                for run in runs:
                    sub = m.VMobject()
                    sub.set_points_as_corners([self._to_point(p[:2], obj.axes_id) for p in run])
                    sub.set_stroke(color=color, width=3.2)
                    grp.add(sub)
                return grp
            curve = m.VMobject()
            curve.set_points_as_corners([self._to_point(p[:2], obj.axes_id) for p in pts_raw])
            curve.set_stroke(color=color, width=3.2)
            return curve
        return self._build_pedagogic_widget(obj, color)

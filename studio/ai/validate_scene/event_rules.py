"""Animation event dependency, bookmark ordering, and geometric mutation checks."""

from __future__ import annotations

import math

from studio.ai.scene_schema import SceneObject, SceneV3, VideoPlanV3
from studio.ai.validate_scene.object_rules import finite_seq
from studio.ai.world_model import has_self_intersection, rotate_polygon, translate_polygon


def validate_scene_events(
    where: str,
    plan: VideoPlanV3,
    sc: SceneV3,
    marks: set[str],
    mark_order: dict[str, int],
    state: dict[str, str],
    live_objs: dict[str, SceneObject],
    live_polys: dict[str, list[list[float]]],
    issues: list[str],
) -> None:
    """Validate event ordering, bookmark monotonicity, and geometry mutations."""
    has_unanchored_main = any(not e.anchor_mark for e in sc.events)
    if not has_unanchored_main and sc.objects:
        anchored_ids = {e.target_id for e in sc.events if e.anchor_mark}
        for o in sc.objects:
            if o.id not in anchored_ids and state.get(o.id) == "declared":
                state[o.id] = "visible"

    last_mark_idx = -1
    for ev in sc.events:
        st = state.get(ev.target_id)
        if ev.op != "duplicate" and st not in ("declared", "visible"):
            issues.append(f"{where}: event target_id {ev.target_id!r} is not live (missing or removed).")
        if ev.op in ("move", "rotate", "scale", "highlight", "focus", "remove", "animate_param", "zoom", "iterate_states", "interpolate_values") and st == "declared":
            issues.append(f"{where}: event {ev.op} on {ev.target_id!r} before it is created/drawn.")
        if ev.op == "rotate" and st in ("declared", "visible") and ev.target_id in live_objs:
            t_kind = live_objs[ev.target_id].kind
            if t_kind in ("matrix", "table", "equation", "axes", "annotation", "bar_chart"):
                issues.append(f"{where}: cannot rotate non-geometric object {ev.target_id!r} of kind {t_kind!r}.")
        if ev.op in ("create", "draw", "reveal", "trace", "sequence", "parallel", "group"):
            if ev.target_id in live_objs:
                state[ev.target_id] = "visible"
        elif ev.op in ("transform", "morph", "duplicate"):
            if not ev.source_id or state.get(ev.source_id) not in ("declared", "visible"):
                issues.append(f"{where}: {ev.op} requires live source_id (got {ev.source_id!r}).")
            state[ev.target_id] = "visible"
            if ev.op == "duplicate" and ev.source_id in live_objs:
                live_objs.setdefault(ev.target_id, live_objs[ev.source_id].model_copy(update={"id": ev.target_id}))
                if ev.source_id in live_polys:
                    live_polys.setdefault(ev.target_id, [list(p) for p in live_polys[ev.source_id]])
        elif ev.op == "move" and ev.shift and ev.target_id in live_polys:
            live_polys[ev.target_id] = translate_polygon(live_polys[ev.target_id], float(ev.shift[0]), float(ev.shift[1]))
        elif ev.op == "rotate" and ev.angle_deg and ev.target_id in live_polys:
            pts = live_polys[ev.target_id]
            cx = sum(p[0] for p in pts) / len(pts)
            cy = sum(p[1] for p in pts) / len(pts)
            live_polys[ev.target_id] = rotate_polygon(pts, math.radians(float(ev.angle_deg)), (cx, cy))
            if has_self_intersection(live_polys[ev.target_id]):
                issues.append(f"{where}: rotated polygon {ev.target_id!r} became self-intersecting.")

        if not finite_seq(ev.shift) or not finite_seq(ev.param_range):
            issues.append(f"{where}: event {ev.op} on {ev.target_id!r} has non-finite shift/param_range.")
        if ev.scale_factor is not None and not math.isfinite(ev.scale_factor):
            issues.append(f"{where}: event scale on {ev.target_id!r} has non-finite scale_factor.")
        if ev.angle_deg is not None and not math.isfinite(ev.angle_deg):
            issues.append(f"{where}: event rotate on {ev.target_id!r} has non-finite angle_deg.")
        if ev.op == "animate_param" and (not ev.param_range or len(ev.param_range) != 2):
            has_linked_rng = ev.target_id in live_objs and bool(live_objs[ev.target_id].model_id)
            if not has_linked_rng:
                issues.append(f"{where}: animate_param requires param_range=[start, end].")
        if ev.anchor_mark:
            if ev.anchor_mark not in marks:
                issues.append(f"{where}: anchor_mark {ev.anchor_mark!r} missing from narration.")
            elif mark_order[ev.anchor_mark] < last_mark_idx:
                issues.append(f"{where}: anchor_mark {ev.anchor_mark!r} appears out of narration order.")
            else:
                last_mark_idx = mark_order[ev.anchor_mark]
        target_obj = live_objs.get(ev.target_id)
        if (plan.strategy == "k12_capability_lesson" and target_obj is not None
                and target_obj.sweep_keyframes and ev.op in ("animate_param", "set_param", "iterate_states", "interpolate_values")
                and target_obj.kind in ("number_line", "counting_group", "fraction_bar", "fraction_circle", "array_grid", "equation_balance", "point", "line", "bar_chart", "rectangle_set")
                and not ev.end_anchor_mark):
            issues.append(f"{where}: keyframed school animation {ev.target_id!r} lacks a spoken endpoint contract.")
        if ev.end_anchor_mark is not None or ev.expected_end_param is not None:
            if ev.op not in ("animate_param", "set_param", "iterate_states", "interpolate_values") or not ev.anchor_mark or not ev.end_anchor_mark or ev.expected_end_param is None or not math.isfinite(ev.expected_end_param):
                issues.append(f"{where}: incomplete semantic sweep contract for {ev.target_id!r}.")
            elif ev.anchor_mark not in mark_order or ev.end_anchor_mark not in mark_order or mark_order[ev.anchor_mark] >= mark_order[ev.end_anchor_mark]:
                issues.append(f"{where}: semantic sweep bookmarks missing or out of order for {ev.target_id!r}.")
            elif target_obj is None or not target_obj.sweep_keyframes or not ev.param_range or len(ev.param_range) != 2:
                issues.append(f"{where}: semantic sweep lacks explicit keyframes or normalized range.")
            else:
                n = max(1, len(target_obj.sweep_keyframes) - 1)
                end_u = ev.param_range[1]
                selected = min(enumerate(target_obj.sweep_keyframes), key=lambda item: abs((item[1].u if item[1].u is not None else item[0] / n) - end_u))[1]
                if not math.isclose(selected.param, ev.expected_end_param, abs_tol=1e-4, rel_tol=0):
                    issues.append(f"{where}: semantic sweep endpoint contradicts its expected value.")
        if ev.op == "remove":
            state[ev.target_id] = "removed"

"""Claim-ledger checks, narration consistency, dynamic motion checks, and coverage reporting."""

from __future__ import annotations

import math
import re
from typing import Any

from studio.ai.schema import BOOKMARK_RE
from studio.ai.scene_schema import SceneObject, SceneV3, VideoPlanV3
from studio.ai.world_model import is_square

_MAT_OBLIGATION_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (r"\b(?:rows?\s+sum\s+to\s+one|row[- ]stochastic|probabilities?\s+sum\s+to\s+(?:1|one)|stationary\s+(?:distribution|equilibrium))\b", ("markov_stochastic_invariant", "probability_normalization", "markov_chain_evolution")),
    (r"\b(?:determinant\s+(?:of|equals|is))\b", ("eigenvalue_determinant", "eigen_decomposition_2x2")),
    (r"\b(?:eigenvalues?\s+(?:have|with)\s+(?:negative|positive|zero)\s+real|asymptotically\s+stable)\b", ("eigenvalue_stability_regime", "eigen_decomposition_2x2", "ode_phase_trajectory")),
    (r"\b(?:derivative\s+(?:of|equals|is))\b", ("derivative_equality", "stationary_point", "local_minimum", "gradient_descent_path")),
    (r"\b(?:posterior\s+probability|given\s+evidence)\b", ("conditional_probability", "bayes_area_model")),
    (r"\b(?:area\s+(?:conserved|equals|conservation)|pythagorean)\b", ("area_conservation", "area_equality", "pythagorean_dissection", "right_triangle")),
)

_STATE_MOTION_OPS = {
    "transform", "morph", "move", "rotate", "scale", "trace",
    "animate_param", "set_param", "iterate_states", "interpolate_values",
}
_DYNAMIC_NARR_RE = re.compile(
    r"\b(?:oscillat\w*|swing\w*|vibrat\w*|evolv\w*|sweep\w*|converg\w*|spiral\w*|decay\w*|dissipat\w*|resonat\w*|trajector\w*|simulat\w*|phase\s+space|move|moves|moving|transform\w*|shift\w*|slide\w*|orbit\w*|step[- ]by[- ]step|iteration)\b"
)


def validate_claim_ledger_and_scene_consistency(
    where: str,
    idx: int,
    plan: VideoPlanV3,
    sc: SceneV3,
    state: dict[str, str],
    live_objs: dict[str, SceneObject],
    live_polys: dict[str, list[list[float]]],
    computed_models: dict[str, dict[str, object]],
    require_claims: bool,
    issues: list[str],
    failed_claims: list[str],
    unsupported_claims: list[str],
) -> None:
    """Validate claim_ledger spans, narration/polygon coherence, and non-empty axis stages."""
    from studio.audio.tts import parse_script as _parse_scr

    norm_narr_plain = re.sub(r"\s+", " ", _parse_scr(BOOKMARK_RE.sub("", re.sub(r"\[m:[^\]]+\]", "", sc.narration)))[0]).strip().lower()
    for entry in getattr(sc, "claim_ledger", []) or []:
        span_clean = re.sub(r"\s+", " ", _parse_scr(BOOKMARK_RE.sub("", entry.exact_narration_span))[0]).strip().lower()
        if span_clean and span_clean not in norm_narr_plain:
            span_words = [w.strip(".,!?;:\"'()") for w in span_clean.split() if len(w.strip(".,!?;:\"'()")) > 2]
            narr_words = set(w.strip(".,!?;:\"'()") for w in norm_narr_plain.split())
            overlap_ratio = (sum(1 for w in span_words if w in narr_words) / len(span_words)) if span_words else 0.0
            if overlap_ratio < 0.85:
                issues.append(f"{where} claim_ledger[{entry.claim_id}]: exact_narration_span not found in scene narration.")
        if entry.model_id and entry.model_id not in computed_models:
            issues.append(f"{where} claim_ledger[{entry.claim_id}]: references unknown model_id {entry.model_id!r}.")
        missing_l = [oid for oid in entry.object_ids if oid not in live_objs]
        if missing_l:
            issues.append(f"{where} claim_ledger[{entry.claim_id}]: references missing object(s) {missing_l}.")
        if entry.status == "failed":
            failed_claims.append(f"{where}: ledger {entry.claim_id}")
        elif entry.status == "unverified":
            unsupported_claims.append(f"{where}: ledger {entry.claim_id} unverified")

    low_narr = sc.narration.lower()
    live_poly_vals = [v for k, v in live_polys.items() if state.get(k) in ("declared", "visible")]
    if "four triangles" in low_narr or "four congruent" in low_narr:
        tri_cnt = sum(1 for verts in live_poly_vals if len(verts) == 3)
        if tri_cnt < 4:
            issues.append(f"{where}: narration claims four triangles, but only {tri_cnt} live triangle(s) exist.")
    if "three squares" in low_narr:
        sq_cnt = sum(1 for verts in live_poly_vals if is_square(verts))
        if sq_cnt < 3:
            issues.append(f"{where}: narration claims three squares, but only {sq_cnt} valid live square(s) exist.")
    if live_poly_vals and re.search(r"\b(?:rotate|rotates|rotating)\b", low_narr) and not re.search(r"\b(?:never|without|not|no)\s+rotat", low_narr):
        if not any(e.op in ("rotate", "animate_param") for e in sc.events):
            issues.append(f"{where}: narration mentions rotation, but no rotate/animate_param event is present.")
    if re.search(r"\b(?:wind|winding|wraps?\s+around)\b", low_narr) and re.search(r"\b(?:center\s+of\s+mass|centroid|frequency|fourier|complex)\b", low_narr):
        has_winding_model = any(o.model_id in computed_models and o.model_output == "winding_curve" for o in sc.objects)
        has_winding_op = any(c.op == "winding_complex_curve" for c in sc.constructions)
        has_fake_trig_plot = any(o.kind == "function_plot" and o.expr and re.search(r"\b(?:cos|sin)\(", o.expr) for o in sc.objects)
        if has_fake_trig_plot and not (has_winding_model or has_winding_op):
            issues.append(f"{where}: narration describes complex winding, but stage uses a 1D cos/sin function_plot instead of winding_complex_curve/model_output='winding_curve'.")
        elif not (has_winding_model or has_winding_op or any(o.kind in ("parametric_curve", "data_series") and o.points_list for o in sc.objects)):
            issues.append(f"{where}: narration describes winding center-of-mass without a 2D winding curve object.")

    non_chrome_kinds = ("axes", "annotation", "equation", "matrix", "table")
    scene_axes_ids = [o.id for o in sc.objects if o.kind == "axes"]
    scene_non_chrome = [o for o in sc.objects if o.kind not in non_chrome_kinds]
    for ax_id in scene_axes_ids:
        has_local = any(o.axes_id == ax_id for o in scene_non_chrome) or any(getattr(c.params, "axes_id", None) == ax_id for c in sc.constructions)
        has_later = any((o.kind not in non_chrome_kinds and o.axes_id == ax_id) for later_sc in plan.scenes[idx:] for o in later_sc.objects)
        if not (has_local or (not require_claims and has_later)):
            issues.append(f"{where}: bare axes {ax_id!r} has no plotted curve, vector, trajectory, point, or polygon in this scene.")
    for o in sc.objects:
        if o.kind in ("data_series", "parametric_curve") and o.points_list and len(o.points_list) >= 2 and not getattr(o, "sweep_keyframes", None):
            xs_o, ys_o = [float(p[0]) for p in o.points_list], [float(p[1]) for p in o.points_list]
            if (max(xs_o) - min(xs_o)) < 1e-4 and (max(ys_o) - min(ys_o)) < 1e-4 and require_claims:
                issues.append(f"{where} obj {o.id}: trajectory collapsed to a single stationary point {o.points_list[0]}; start ODE away from exact equilibrium or include surrounding vector_field/orbit.")
    live_stage_kinds = {live_objs[oid].kind for oid, st_v in state.items() if oid in live_objs and st_v in ("declared", "visible")}
    live_non_chrome = [live_objs[oid] for oid, st_v in state.items() if oid in live_objs and st_v in ("declared", "visible") and live_objs[oid].kind not in non_chrome_kinds]
    if require_claims and "axes" in live_stage_kinds and not scene_non_chrome and not live_non_chrome and not any(o.kind in ("matrix", "table", "bar_chart", "graph_network", "heatmap") for o in sc.objects):
        if not any(o.axes_id for o in scene_non_chrome) and not scene_axes_ids:
            issues.append(f"{where}: empty axes stage (declare curves, vectors, polygons, or trajectories alongside axes).")


def evaluate_plan_motion_and_coverage(
    plan: VideoPlanV3,
    computed_models: dict[str, dict[str, object]],
    require_claims: bool,
    issues: list[str],
    verified_claims: list[str],
    failed_claims: list[str],
    unsupported_claims: list[str],
) -> dict[str, object]:
    """Compute narration obligations, motion coverage, parameter sync, and verification coverage."""
    narration_gaps: list[str] = []
    if require_claims:
        for sc in plan.scenes:
            cl_kinds = {c.kind for c in sc.claims}
            if "capability_evidence" in cl_kinds:
                continue
            backed = cl_kinds | {c.op for c in sc.constructions}
            low_n = sc.narration.lower()
            for pat, accepted in _MAT_OBLIGATION_PATTERNS:
                if re.search(pat, low_n) and not (backed & set(accepted)):
                    msg = f"scene {sc.scene_id}: narration asserts mathematical rule ({pat[:40]}...) without backed claim/construction {accepted[:2]}"
                    narration_gaps.append(msg)
                    unsupported_claims.append(msg)

    unclaimed_math_msgs: list[str] = []
    for sc in plan.scenes:
        if sc.claims or sc.constructions:
            continue
        formal_ids = [o.id for o in sc.objects if o.kind in ("matrix", "equation", "function_plot", "probability_region", "table", "bar_chart")]
        if formal_ids:
            unclaimed_math_msgs.append(f"scene {sc.scene_id}: formal visual(s) {formal_ids} lack a verified StructuredClaim or ConstructionOp.")
    if require_claims and narration_gaps:
        issues.extend(narration_gaps)

    unclaimed_non_constructive = len(unclaimed_math_msgs)
    explicit_ai_reviewed = sum(1 for sc in plan.scenes for cl in sc.claims if cl.verification_level == "ai_reviewed")
    source_supported_unbacked = sum(1 for sc in plan.scenes for entry in (getattr(sc, "claim_ledger", []) or []) if entry.status == "source_supported") + sum(1 for sc in plan.scenes for cl in sc.claims if cl.verification_level == "source_supported")

    dynamic_motion_gaps: list[str] = []
    parameter_sync_issues: list[str] = []
    hollow_motion_issues: list[str] = []
    animated_scenes_count = 0
    total_dynamic_scenes = 0
    _swept_models_seen: set[str] = set()
    _all_objs_seen: dict[str, SceneObject] = {o.id: o for sc in plan.scenes for o in sc.objects}

    def _event_produces_real_state_change(ev_item: Any) -> tuple[bool, str]:
        op_n = str(ev_item.op)
        if op_n not in _STATE_MOTION_OPS:
            return False, ""
        tgt_o = _all_objs_seen.get(ev_item.target_id)
        if op_n == "move":
            sh = ev_item.shift or []
            return (False, f"move on {ev_item.target_id!r} has zero displacement shift") if (len(sh) < 2 or math.hypot(float(sh[0]), float(sh[1])) <= 1e-4) else (True, "")
        if op_n == "rotate":
            return (False, f"rotate on {ev_item.target_id!r} has zero angle_deg") if abs(float(ev_item.angle_deg or 0.0)) <= 1e-2 else (True, "")
        if op_n == "scale":
            return (False, f"scale on {ev_item.target_id!r} has unit scale_factor") if abs(float(ev_item.scale_factor or 1.0) - 1.0) <= 1e-3 else (True, "")
        if op_n in ("transform", "morph"):
            return bool(ev_item.source_id), ("" if ev_item.source_id else f"{op_n} missing source_id")
        if op_n == "trace":
            if tgt_o is not None and tgt_o.kind == "point":
                if not (bool(getattr(tgt_o, "sweep_keyframes", None) and len(tgt_o.sweep_keyframes) >= 2) or bool(tgt_o.param_name and tgt_o.expr and ";" in tgt_o.expr)):
                    return False, f"trace on static unlinked point {ev_item.target_id!r} produces zero visual motion"
            if tgt_o is not None and tgt_o.kind in ("data_series", "parametric_curve") and tgt_o.points_list:
                xs_t, ys_t = [float(p[0]) for p in tgt_o.points_list], [float(p[1]) for p in tgt_o.points_list]
                if (max(xs_t) - min(xs_t)) + (max(ys_t) - min(ys_t)) <= 1e-4 and not getattr(tgt_o, "sweep_keyframes", None):
                    return False, f"trace on constant zero-length curve {ev_item.target_id!r} produces zero visual motion"
            return True, ""
        if op_n in ("animate_param", "set_param", "iterate_states", "interpolate_values"):
            if tgt_o is not None:
                has_kfs = bool(getattr(tgt_o, "sweep_keyframes", None) and len(tgt_o.sweep_keyframes) >= 2)
                has_param = bool(tgt_o.param_name or tgt_o.model_id)
                has_bar_steps = bool(tgt_o.kind == "bar_chart" and tgt_o.points_list and len(tgt_o.points_list) >= 2)
                if not (has_kfs or has_param or has_bar_steps or tgt_o.kind in ("data_series", "parametric_curve", "function_plot")):
                    return False, f"{op_n} on unparameterized {tgt_o.kind} {ev_item.target_id!r} produces zero state change"
            return True, ""
        return True, ""

    for sc in plan.scenes:
        has_substantive_anim = False
        for e in sc.events:
            if e.op in _STATE_MOTION_OPS:
                ok_ev, reason_ev = _event_produces_real_state_change(e)
                if ok_ev:
                    has_substantive_anim = True
                elif reason_ev and require_claims:
                    hollow_motion_issues.append(f"scene {sc.scene_id}: {reason_ev}.")
            if e.op == "animate_param":
                obj_m = next((o for o in sc.objects if o.id == e.target_id), None) or _all_objs_seen.get(e.target_id)
                _swept_models_seen.add(str((obj_m.model_id if obj_m else None) or e.target_id))
        if has_substantive_anim:
            animated_scenes_count += 1
        low_n = sc.narration.lower()
        if _DYNAMIC_NARR_RE.search(low_n):
            total_dynamic_scenes += 1
            if not has_substantive_anim:
                dynamic_motion_gaps.append(f"scene {sc.scene_id}: narration describes dynamic evolution/motion without a state-changing animation event that visibly alters state.")
        m_hz = re.findall(r"\b(\d+(?:\.\d+)?)\s*(?:hz|hertz)\b", low_n)
        if m_hz and len(m_hz) == 1:
            spoken_f = float(m_hz[0])
            sc_active_p = dict(getattr(sc, "active_model_params", {}) or {})
            for o in sc.objects:
                if o.model_id and o.model_id in computed_models and o.model_id in _swept_models_seen:
                    if not any(e.op in ("animate_param", "set_param") for e in sc.events) and o.model_id not in sc_active_p:
                        m_info = dict(computed_models[o.model_id].get("measurements") or {})
                        sel_f = float(m_info.get("selected_freq", spoken_f))
                        sw_frames = list(computed_models[o.model_id].get("sweep_frames") or [])
                        end_f = float(sw_frames[-1].get("param", sel_f)) if sw_frames else sel_f
                        if abs(sel_f - spoken_f) > 0.15 or abs(end_f - spoken_f) > 0.15:
                            parameter_sync_issues.append(
                                f"scene {sc.scene_id}: narration focuses on {spoken_f} Hz after sweep (ends at {end_f} Hz, selected_freq={sel_f}) while set_param/active_model_params omits {o.model_id!r}."
                            )
                            break

    coverage = {
        "deterministically_verified": len(verified_claims),
        "numerically_tested": sum(1 for sc in plan.scenes for c in sc.constructions if c.op in ("ode_phase_trajectory", "fourier_general_synthesis", "riemann_integral", "gradient_descent_path", "markov_chain_evolution", "discrete_pmf_convolution", "winding_complex_curve", "spectral_transform_from_signal", "filtered_signal_reconstruction", "general_simulation_engine", "driven_frequency_response")) + len(computed_models),
        "source_supported": source_supported_unbacked,
        "ai_reviewed": explicit_ai_reviewed,
        "unsupported": len(unsupported_claims) + (unclaimed_non_constructive if require_claims else 0),
        "failed": len(failed_claims),
        "human_review_required": 1 if (failed_claims or unsupported_claims or source_supported_unbacked > 0 or parameter_sync_issues or hollow_motion_issues or (require_claims and unclaimed_non_constructive > 0)) else 0,
    }
    issues.extend(parameter_sync_issues)
    issues.extend(hollow_motion_issues)
    return {
        "issues": issues,
        "verified": verified_claims,
        "failed": failed_claims,
        "unsupported": unsupported_claims,
        "unclaimed_math_scenes": unclaimed_math_msgs,
        "narration_gaps": narration_gaps,
        "dynamic_motion_gaps": dynamic_motion_gaps,
        "parameter_sync_issues": parameter_sync_issues,
        "animated_scenes": animated_scenes_count,
        "total_dynamic_scenes": total_dynamic_scenes,
        "verification_coverage": coverage,
    }

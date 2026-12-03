"""Pre-render state-simulating validator for VideoPlan V3."""

from __future__ import annotations

from studio.ai.schema import BOOKMARK_RE
from studio.ai.scene_schema import SceneObject, VideoPlanV3
from studio.ai.validate_scene.claim_verifiers import verify_static_or_symbolic_claim
from studio.ai.validate_scene.coverage import evaluate_plan_motion_and_coverage, validate_claim_ledger_and_scene_consistency
from studio.ai.validate_scene.event_rules import validate_scene_events
from studio.ai.validate_scene.object_rules import finite_seq as _finite_seq, validate_scene_objects
from studio.ai.validate_scene.sim_claims import verify_model_linked_claim
from studio.ai.world_model import materialize_constructions


def verify_scene_plan_detailed(plan: VideoPlanV3, require_claims: bool = False) -> dict[str, object]:
    """Simulate object lifecycle + post-transform math state; return issues and claim evidence."""
    issues: list[str] = []
    verified_claims: list[str] = []
    failed_claims: list[str] = []
    unsupported_claims: list[str] = []

    if plan.schema_version != "3.0":
        issues.append(f"Expected schema_version '3.0', got {plan.schema_version!r}.")
    if not plan.scenes:
        issues.append("VideoPlanV3 must contain at least one scene.")
        return {"issues": issues, "verified": verified_claims, "failed": failed_claims, "unsupported": unsupported_claims}

    for sc in plan.scenes:
        for con in sc.constructions:
            if con.op == "winding_complex_curve" and con.params.expr and ";" in con.params.expr:
                issues.append(
                    f"scene {sc.scene_id}: winding_complex_curve requires scalar signal expr(t) without ';'; "
                    "use dynamical_simulation or ode_phase_trajectory (or standalone parametric_curve) for 2D spirals."
                )
    if issues:
        return {"issues": issues, "verified": verified_claims, "failed": failed_claims, "unsupported": unsupported_claims}
    try:
        plan = materialize_constructions(plan)
    except Exception as exc:
        issues.append(f"Construction/model error: {exc}")
        return {"issues": issues, "verified": verified_claims, "failed": failed_claims, "unsupported": unsupported_claims}

    from studio.ai.linked_models import evaluate_linked_math_model

    computed_models: dict[str, dict[str, object]] = {}
    for m_spec in getattr(plan, "math_models", []) or []:
        if m_spec.model_id in computed_models:
            issues.append(f"Duplicate LinkedMathModelSpec model_id {m_spec.model_id!r}.")
            continue
        try:
            computed_models[m_spec.model_id] = evaluate_linked_math_model(m_spec)
        except Exception as exc:
            issues.append(f"LinkedMathModelSpec {m_spec.model_id!r} evaluation failed: {exc}")

    state: dict[str, str] = {}
    live_objs: dict[str, SceneObject] = {}
    live_polys: dict[str, list[list[float]]] = {}
    seen_scenes: set[str] = set()
    total_claims = 0

    for idx, sc in enumerate(plan.scenes, 1):
        where = f"scene {idx} ({sc.scene_id})"
        if not sc.scene_id or sc.scene_id in seen_scenes:
            issues.append(f"{where}: scene_id must be non-empty and unique.")
        seen_scenes.add(sc.scene_id)
        if not sc.narration.strip():
            issues.append(f"{where}: narration must not be empty.")

        raw_marks = BOOKMARK_RE.findall(sc.narration)
        if len(raw_marks) != len(set(raw_marks)):
            issues.append(f"{where}: duplicate bookmark names in narration.")
        marks = set(raw_marks)
        mark_order = {m_name: i for i, m_name in enumerate(raw_marks)}

        validate_scene_objects(where, sc, state, live_objs, live_polys, computed_models, issues)
        validate_scene_events(where, plan, sc, marks, mark_order, state, live_objs, live_polys, issues)

        for cl in sc.claims:
            total_claims += 1
            missing = [oid for oid in cl.object_ids if oid not in live_objs]
            if missing:
                msg = f"{where} claim {cl.kind}: references missing object(s) {missing}."
                issues.append(msg); failed_claims.append(msg)
                continue
            if verify_static_or_symbolic_claim(
                where, plan, sc, cl, live_objs, live_polys, issues, verified_claims, failed_claims, unsupported_claims,
            ):
                continue
            verify_model_linked_claim(
                where, plan, sc, cl, live_objs, computed_models, issues, verified_claims, failed_claims, unsupported_claims,
            )

        validate_claim_ledger_and_scene_consistency(
            where, idx, plan, sc, state, live_objs, live_polys, computed_models,
            require_claims, issues, failed_claims, unsupported_claims,
        )
        for obj in sc.objects:
            if not obj.persist and state.get(obj.id) in ("declared", "visible"):
                state[obj.id] = "removed"

    if require_claims and total_claims == 0:
        issues.append("Mathematical plan must include at least one StructuredClaim in scenes[].claims.")

    return evaluate_plan_motion_and_coverage(
        plan, computed_models, require_claims, issues, verified_claims, failed_claims, unsupported_claims,
    )


def validate_scene_plan(plan: VideoPlanV3, require_claims: bool = False) -> list[str]:
    """Simulate object lifecycle and validate math, geometry, claims, bookmarks, and event ordering."""
    return list(verify_scene_plan_detailed(plan, require_claims=require_claims)["issues"])  # type: ignore[arg-type]


__all__ = ["_finite_seq", "validate_scene_plan", "verify_scene_plan_detailed"]

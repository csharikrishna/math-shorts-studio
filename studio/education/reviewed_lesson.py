"""Compile one or several explicitly requested school learning objectives.

A compound lesson is an ordered sequence of independently verified modules,
not an invented capability or a claim of unrestricted curriculum coverage.
Every module retains its own examples, exercise, source scope, and seed.
"""
from __future__ import annotations

import re
from typing import Any

from studio.ai.scene_schema import VideoPlanV3
from studio.ai.validate_scene import verify_scene_plan_detailed
from studio.config import FORMATS, THEMES
from studio.creative.publication import publication_copy
from studio.education.capabilities import resolve_topic_capability
from studio.education.director import module_bridge
from studio.education.worked_inputs import validate_worked_inputs
from studio.education.objective_variants import select_variant
from studio.education.planner import (
    UnsupportedTopicError, _namespace_example_scene, generate_k12_lesson_plan,
)
from studio.education.profiles import LessonRequest
from studio.provenance import current_git_commit, current_working_tree_state, sha256_json
from studio.renderers.hyperframes.semantic_timeline import summarize_semantic_scope

DRAFT_SCHEMA = 1
MAX_MODULES = 3
MIN_MODULE_SECONDS = 90
MAX_SECONDS = 510


def check_request(req: LessonRequest, topics: list[str], seed: int, *,
                  objective_variants: list[str | None] | None = None) -> list[str]:
    """Fail before provider use if the requested workspace contract is unsupported."""
    if req.subject.strip().lower() != "mathematics" or req.language.strip().lower() != "english":
        raise ValueError("The reviewed workspace currently supports English mathematics only.")
    if req.board not in ("CBSE/NCERT", "curriculum_neutral"):
        raise ValueError("Choose curriculum-neutral or the partial CBSE/NCERT seed reference.")
    if req.format_name not in FORMATS or req.theme not in THEMES:
        raise ValueError("Choose an implemented output format and theme.")
    if not 0 <= seed <= 2**31 - 1:
        raise ValueError("Seed must be between 0 and 2147483647.")
    if req.custom_notes.strip():
        raise ValueError("Custom notes are not yet compiled by this workspace. Use supported topic objectives.")
    if not isinstance(topics, list) or not 1 <= len(topics) <= MAX_MODULES:
        raise ValueError("Choose one to three explicit learning objectives.")
    if any(not isinstance(t, str) or not t.strip() or len(t) > 200 for t in topics):
        raise ValueError("Every objective must be a nonempty topic of at most 200 characters.")
    clean = [t.strip() for t in topics]
    seconds = req.duration_minutes * 60
    if seconds < MIN_MODULE_SECONDS * len(clean) or seconds > MAX_SECONDS:
        raise ValueError(f"Allocate at least 90 seconds per objective and at most {MAX_SECONDS} seconds total.")
    # The current seeded example generator cannot honor arbitrary user equations or fixed dimensions.
    # Do not silently replace a specific numerical problem with random numbers.
    for topic in clean:
        if re.search(
            r"\d\s*(?:[+*/=×÷^]|-(?=\s*\d))|\b\d+\s+(?:percent|degrees|cm|metres|meters|by\s+\d+|x\s+\d+)\b|\b\d+\s*,\s*\d+|\b(?:sides?|width|height|base|length|opposite|adjacent)\s*(?:=|is|of)?\s*\d+\b",
            topic,
            re.I,
        ):
            raise ValueError("This workspace generates seeded examples; exact user-supplied calculations are not supported yet.")
    if req.practice_support == "retrieval" and req.grade < 6:
        raise ValueError("Independent retrieval is supported for Class 6 and above.")
    if objective_variants is not None and (not isinstance(objective_variants,list) or len(objective_variants) != len(clean)):
        raise ValueError("Specify one objective variant or null per topic.")
    seen: set[tuple[str,str]] = set()
    for i, topic in enumerate(clean):
        resolved = resolve_topic_capability(topic, req.grade)
        if not resolved.supported or resolved.capability is None:
            raise UnsupportedTopicError(resolved)
        if not resolved.grade_appropriate:
            raise ValueError(resolved.grade_fit_warning or "Objective does not match the selected grade band.")
        cid = resolved.capability.capability_id
        variant = select_variant(cid, topic, objective_variants[i] if objective_variants is not None else None)
        identity = (cid,variant)
        if identity in seen:
            raise ValueError("Two objectives resolve to the same capability and assessment goal. Choose distinct learning objectives.")
        seen.add(identity)
    return clean


def _check_independent_plan(plan: VideoPlanV3) -> None:
    """Composition currently supports scene-local school components only.

    Reject unsupported cross-module references instead of silently rewriting them.
    """
    if plan.math_models:
        raise ValueError("Compound linked-model lessons are not yet supported.")
    for scene in plan.scenes:
        if scene.constructions or scene.demo_audio or scene.active_model_params:
            raise ValueError("Compound modules must use scene-local visual objects.")
        ids = {obj.id for obj in scene.objects}
        if any(obj.persist or obj.model_id or (obj.axes_id and obj.axes_id not in ids) for obj in scene.objects):
            raise ValueError("Compound module contains an external or persistent object reference.")
        if any(e.target_id not in ids or (e.source_id and e.source_id not in ids) for e in scene.events):
            raise ValueError("Compound module contains an external animation reference.")


def compose_modules(plans: list[VideoPlanV3], req: LessonRequest, *, bridges: list[dict[str, str] | None] | None = None) -> VideoPlanV3:
    if not plans:
        raise ValueError("At least one compiled module is required.")
    if len(plans) == 1:
        return plans[0].model_copy(deep=True)
    scenes = []
    for index, plan in enumerate(plans, start=1):
        _check_independent_plan(plan)
        for offset, scene in enumerate(plan.scenes):
            compiled = _namespace_example_scene(scene, f"m{index:02d}__{scene.scene_id}")
            if offset == 0 and bridges and bridges[index-1]:
                compiled.narration = bridges[index-1]["narration"] + " " + compiled.narration
            scenes.append(compiled)
    return VideoPlanV3(
        topic="; ".join(p.topic for p in plans),
        title=f"Class {req.grade}: " + " / ".join(p.topic for p in plans),
        audience=f"Class {req.grade}",
        strategy="k12_capability_lesson",
        format=req.format_name,
        theme=plans[0].theme,
        tone=plans[0].tone,
        instructional_provenance=[entry for p in plans for entry in p.instructional_provenance],
        target_duration_s=req.duration_minutes * 60,
        scenes=scenes,
    )


def build_reviewed_draft(req: LessonRequest, *, seed: int = 42,
                         topics: list[str] | None = None, provider: Any = None,
                         worked_inputs: list[dict[str, Any] | None] | None = None,
                         objective_variants: list[str | None] | None = None) -> dict[str, Any]:
    source_commit=current_git_commit()
    source_tree=current_working_tree_state()[1]
    clean = check_request(req, topics if topics is not None else [req.topic], seed, objective_variants=objective_variants)
    # Validate ALL authored examples before invoking any provider.
    if worked_inputs is None:
        inputs = [None] * len(clean)
    elif not isinstance(worked_inputs, list) or len(worked_inputs) != len(clean):
        raise ValueError("Worked inputs must contain one object or null per objective.")
    else:
        inputs = [validate_worked_inputs(resolve_topic_capability(topic, req.grade).capability.capability_id, raw)
                  if raw is not None else None for topic, raw in zip(clean, worked_inputs)]
    variants = [select_variant(resolve_topic_capability(topic,req.grade).capability.capability_id,topic,
                               objective_variants[i] if objective_variants is not None else None)
                for i,topic in enumerate(clean)]
    modules, plans = [], []
    for i, topic in enumerate(clean):
        child = req.model_copy(update={"topic": topic, "duration_minutes": req.duration_minutes / len(clean)})
        worked_seed, practice_seed = seed + i * 1009, seed + i * 1009 + 10
        spec, plan, inst = generate_k12_lesson_plan(child, provider=provider,
                                                    worked_seed=worked_seed, practice_seed=practice_seed,
                                                    worked_inputs=inputs[i], objective_variant=variants[i] or None)
        if not inst.topic_verified or not inst.worked_example.verified or not inst.practice_question.verified:
            raise ValueError(f"Objective {topic!r} did not produce verified examples.")
        if inst.worked_example.problem == inst.practice_question.question:
            raise ValueError(f"Objective {topic!r} repeated the worked example as practice.")
        plans.append(plan)
        modules.append({
            "topic": topic,
            "worked_inputs": inputs[i],
            "objective_variant": variants[i] or None,
            "worked_seed": worked_seed,
            "practice_seed": practice_seed,
            "effective_practice_seed": inst.practice_question.seed,
            "spec": spec.model_dump(mode="json"),
            "instructional_plan": inst.model_dump(mode="json"),
            "scene_ids": [s.scene_id if len(clean) == 1 else f"m{i+1:02d}__{s.scene_id}" for s in plan.scenes],
        })
    bridges: list[dict[str, str] | None] = [None]
    for prev, current in zip(modules, modules[1:]):
        bridges.append(module_bridge(prev["instructional_plan"]["capability_id"], current["instructional_plan"]["capability_id"]))
    for mod, bridge in zip(modules, bridges):
        mod["transition_from_previous"] = bridge
    final = compose_modules(plans, req, bridges=bridges)
    report = verify_scene_plan_detailed(final, require_claims=True)
    if report.get("issues") or report.get("failed"):
        raise ValueError("Generated lesson did not pass preflight: " + "; ".join(map(str, report.get("issues", []) + report.get("failed", [])))[:1600])
    body = final.model_dump(mode="json")
    publication = publication_copy(title=final.title, topic=final.topic,
                                   narration=[sc.narration for sc in final.scenes], modules=modules,
                                   provider=provider if any(not m["instructional_plan"].get("fallback_used") for m in modules) else None)
    if source_commit!=current_git_commit() or source_tree!=current_working_tree_state()[1]:
        raise ValueError("Application revision changed during planning; generate a new preview.")
    return {
        "draft_schema": DRAFT_SCHEMA,
        "source_commit": source_commit,
        "source_tree": source_tree,
        "request": req.model_dump(mode="json"),
        "topics": clean,
        "worked_inputs": inputs,
        "objective_variants": [v or None for v in variants],
        "seed": seed,
        "modules": modules,
        # Keep the original preview response fields for single-objective clients.
        "spec": modules[0]["spec"],
        "instructional_plan": modules[0]["instructional_plan"],
        "plan": body,
        "publication": publication,
        "plan_sha256": sha256_json(body),
        "semantic_scope": summarize_semantic_scope(final),
        "preflight": {"issues": report.get("issues", []), "verified": report.get("verified", []),
                      "unsupported": report.get("unsupported", [])},
    }


def read_render_draft(payload: dict[str, Any]) -> tuple[LessonRequest, VideoPlanV3]:
    """Render only the stored server-generated plan, with no second provider call."""
    if payload.get("draft_schema") != DRAFT_SCHEMA:
        raise ValueError("Unsupported draft version; create a new preview.")
    if payload.get("source_commit") != current_git_commit() or payload.get("source_tree") != current_working_tree_state()[1]:
        raise ValueError("The application revision changed since preview; create a new preview.")
    req = LessonRequest.model_validate(payload["request"])
    check_request(req, payload["topics"], payload["seed"], objective_variants=payload.get("objective_variants"))
    if "worked_inputs" in payload:
        if len(payload["worked_inputs"]) != len(payload["modules"]):
            raise ValueError("Worked-input coverage differs from the reviewed modules.")
        for raw, mod in zip(payload["worked_inputs"],payload["modules"]):
            if raw is not None:
                expected=validate_worked_inputs(mod["instructional_plan"]["capability_id"],raw)
                if expected != mod["instructional_plan"]["worked_example"]["params"]:
                    raise ValueError("Reviewed worked example no longer matches the exact inputs.")
    if "objective_variants" in payload:
        if len(payload["objective_variants"]) != len(payload["modules"]):
            raise ValueError("Assessment-goal coverage differs from the reviewed modules.")
        for variant, mod in zip(payload["objective_variants"],payload["modules"]):
            ip=mod["instructional_plan"]
            if (mod.get("objective_variant") or "") != (variant or "") or any((ip[k].get("objective_variant") or "") != (variant or "") for k in ("worked_example","practice_question")):
                raise ValueError("Reviewed assessment goal changed.")
    if sha256_json(payload["plan"]) != payload.get("plan_sha256"):
        raise ValueError("The preview plan hash does not match.")
    plan = VideoPlanV3.model_validate(payload["plan"])
    expected_ids = [sid for mod in payload["modules"] for sid in mod["scene_ids"]]
    if [s.scene_id for s in plan.scenes] != expected_ids:
        raise ValueError("Module coverage differs from the frozen scene sequence.")
    if plan.format != req.format_name:
        raise ValueError("Draft format differs from its reviewed request.")
    if abs(plan.target_duration_s - req.duration_minutes * 60) > 1e-6:
        raise ValueError("Draft duration differs from its reviewed request.")
    return req, plan

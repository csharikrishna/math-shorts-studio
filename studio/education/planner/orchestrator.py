"""K-12 lesson planning orchestrator, compound replay builders, and director integration."""

from __future__ import annotations

import re
from typing import Any

from studio.ai.scene_schema import (
    AnimationEvent,
    SceneObject,
    SceneV3,
    VideoPlanV3,
)
from studio.ai.visual_intelligence import apply_visual_intelligence_and_fit
from studio.education.capabilities import (
    CapabilityResolution,
    MathCapability,
    resolve_topic_capability,
)
from studio.education.director import apply_directive, choose_directive
from studio.education.math_engine import (
    PracticeQuestion,
    WorkedExample,
    calculus_secant_to_tangent,
    exact_coordinate_slope,
    exact_definite_integral,
    exact_statistics_mean_median,
    generate_practice_question,
    generate_worked_example,
)
from studio.education.objective_variants import select_variant
from studio.education.planner.claims import (
    InstructionalPlan,
    UnsupportedTopicError,
    _build_capability_claim,
    _namespace_example_scene,
    verify_narration_preserves_math,
)
from studio.education.planner.visuals_elementary import build_elementary_visual_scenes
from studio.education.planner.visuals_secondary import build_secondary_visual_scenes
from studio.education.profiles import LessonRequest, LessonSpec, build_lesson_spec
from studio.education.teaching_steps import linear_states
from studio.education.worked_inputs import validate_worked_inputs
from studio.providers.base import LLMProvider
from studio.repair import repair_scene_deterministically


def _build_hook_and_visual_scenes(
    cap_id: str,
    spec: LessonSpec,
    worked: WorkedExample,
    aspect: str,
) -> tuple[SceneV3, SceneV3]:
    """Build keyframe-animated visual intuition and worked demonstration scenes from verified parameters."""
    claim = _build_capability_claim(cap_id, worked)
    comp_split = "stacked_comparison" if aspect == "9:16" else "side_by_side_comparison"
    elementary = build_elementary_visual_scenes(cap_id, spec, worked, aspect, claim, comp_split)
    if elementary is not None:
        return elementary
    return build_secondary_visual_scenes(cap_id, spec, worked, aspect, claim, comp_split)


def _compact_replay(worked: WorkedExample) -> str | None:
    """Concise verification speech for repeated complex demonstrations.

    All spoken result anchors remain explicit and in their original order.
    This is not free-form summarization of a contracted scene.
    """
    p=worked.params
    if worked.capability_id == "definite_integral_area":
        r=exact_definite_integral(p["expr"],p["a"],p["b"])
        label="exact" if r["midpoint_exact"] else "near"
        return (f"<bookmark mark='show_int'/> Four midpoint bars give "
                f"<bookmark mark='four_ready'/> {label} {r['riemann_n4_text']}. "
                f"<bookmark mark='refine_int'/> Eight narrower bars give "
                f"<bookmark mark='eight_ready'/> {label} {r['riemann_n8_text']}. "
                f"<bookmark mark='exact_ready'/> Integral equals {r['integral_exact_text']}.")
    if worked.capability_id == "coordinate_points":
        r=exact_coordinate_slope(**p)
        nar="<bookmark mark='draw_sl'/> Connect the two plotted points. <bookmark mark='line_ready'/> "
        if r["dy"]:
            nar+=(f"<bookmark mark='run_start'/> Move horizontally. <bookmark mark='run_ready'/> Run {r['dx']}. "
                  f"<bookmark mark='rise_start'/> Move vertically. <bookmark mark='rise_ready'/> Rise {r['dy']}. ")
        else:
            nar+=f"Run {r['dx']}, zero rise. "
        return nar+f"<bookmark mark='slope_ready'/> Rise divided by run gives {r['slope']}."
    if worked.capability_id == "statistics_mean_median":
        r=exact_statistics_mean_median(p["values"])
        middle="Average the middle pair." if len(p["values"])%2==0 else "Select the middle value."
        nar=(f"<bookmark mark='show_ratio'/> Check ascending order. <bookmark mark='sorted_ready'/> "
             f"<bookmark mark='median_start'/> {middle} <bookmark mark='median_ready'/> Median {r['median']}. "
             f"<bookmark mark='mean_start'/> Divide the total by the count. <bookmark mark='mean_ready'/> Mean {r['mean']}.")
        if worked.objective_variant=="range":
            nar+=f" <bookmark mark='range_start'/> Compare the extremes. <bookmark mark='range_ready'/> Range {r['range']}."
        return nar
    if worked.capability_id == "secant_to_tangent":
        x0 = float(p.get("x0", 1.0))
        calc = calculus_secant_to_tangent(str(p.get("expr", "x^2")), x0)
        last_sec = calc["secants"][-1]
        return (f"<bookmark mark='show_tan'/> Watch Q slide toward x equals {x0:g}. "
                f"<bookmark mark='secant_near'/> At h equals {last_sec['h']:g}, secant slope is "
                f"{last_sec['secant_slope']:g}; tangent limit is {calc['exact_slope']:g}.")
    return None


def _visual_worked_demo(hook: SceneV3, demo: SceneV3, scene_id: str, *, worked: WorkedExample | None = None, compact: bool = False) -> SceneV3:
    """Retain mathematical context rather than replacing it with a text card."""
    if any(obj.kind != "concept_card" for obj in demo.objects):
        return demo if scene_id == demo.scene_id else _namespace_example_scene(demo, scene_id)
    result = _namespace_example_scene(hook, scene_id)
    result.purpose = demo.purpose
    if any(event.end_anchor_mark for event in result.events):
        # Prefer a different, deliberately authored explanation with every
        # required bookmark. Otherwise preserve the original timing contract.
        required = ({mark for event in result.events for mark in (event.anchor_mark, event.end_anchor_mark) if mark}
                    | {mark for obj in result.objects for mark in obj.step_anchor_marks})
        candidate = _compact_replay(worked) if compact and worked is not None else None
        candidate = candidate or demo.narration
        mark_pattern = r"<bookmark\s+mark=[\x27\x22](\w+)[\x27\x22]\s*/>"
        present = re.findall(mark_pattern, candidate)
        original = re.findall(mark_pattern, hook.narration)
        if required <= set(present) and [m for m in present if m in required] == [m for m in original if m in required]:
            result.narration = candidate
        return result
    # Replay the relevant mathematical state while explaining the actual solution.
    result.narration = demo.narration
    if "<bookmark mark='steps'/>" not in result.narration:
        result.narration = "<bookmark mark='steps'/> " + result.narration
    for event in result.events:
        if event.anchor_mark or event.op in ("animate_param", "set_param", "iterate_states", "interpolate_values"):
            event.anchor_mark = "steps"
    return result


def _independent_practice(capability: str, req: LessonRequest, seed: int,
                          examples: list[WorkedExample], variant: str) -> PracticeQuestion:
    """Bounded deterministic retries; never repeat any guided problem verbatim."""
    seen = {example.problem for example in examples}
    for attempt in range(32):
        question = generate_practice_question(capability, grade=req.grade,
            difficulty=req.difficulty, seed=seed+attempt*1009, worked=examples[-1],
            objective_variant=variant or None)
        if question.question not in seen:
            return question
    raise ValueError("No independent practice example is available within the bounded search.")


def generate_k12_lesson_plan(
    req: LessonRequest,
    provider: LLMProvider | None = None,
    *,
    practice_seed: int = 42,
    worked_seed: int = 10,
    allow_out_of_band: bool = False,
    worked_inputs: dict[str, Any] | None = None,
    objective_variant: str | None = None,
) -> tuple[LessonSpec, VideoPlanV3, InstructionalPlan]:
    """V4.4 Instructional Director: capability resolution + seeded problem gen + Gemini planning + math check."""
    res = resolve_topic_capability(req.topic, req.grade, allow_out_of_band=allow_out_of_band)
    # The compiler executes one verified capability at a time. Optional provider
    # calls are reserved for narration polishing, not discarded planning proposals.
    if not res.supported or res.capability is None:
        raise UnsupportedTopicError(res)

    cap: MathCapability = res.capability

    spec = build_lesson_spec(req)
    # Only the primary capability is currently executed.
    spec.curriculum_ref.mapped_capabilities = [cap.capability_id]
    if not spec.curriculum_ref.prerequisites:
        spec.curriculum_ref.prerequisites = list(cap.prerequisites)
    if not spec.curriculum_ref.learning_objectives or spec.curriculum_ref.verification_status == "curriculum_neutral":
        spec.curriculum_ref.learning_objectives = list(cap.learning_objectives)

    prof = spec.grade_profile
    exact_inputs = validate_worked_inputs(cap.capability_id, worked_inputs) if worked_inputs is not None else {}
    variant=select_variant(cap.capability_id,req.topic,objective_variant)
    worked = generate_worked_example(cap.capability_id, grade=req.grade, difficulty=req.difficulty, seed=worked_seed, objective_variant=variant, **exact_inputs)
    if worked_inputs is not None and worked.params != exact_inputs:
        raise ValueError("The worked example did not preserve the exact teacher inputs.")
    question = _independent_practice(cap.capability_id,req,practice_seed,[worked],variant)

    aspect = "9:16" if req.format_name.startswith("shorts") else "16:9"
    comp_split = "stacked_comparison" if aspect == "9:16" else "side_by_side_comparison"
    s1, s2 = _build_hook_and_visual_scenes(cap.capability_id, spec, worked, aspect)
    compact_replays = req.duration_minutes <= 2.0
    s2 = _visual_worked_demo(s1, s2, s2.scene_id, worked=worked, compact=compact_replays)
    scenes: list[SceneV3] = [s1]
    actions_used = ["introduce_concrete", "construct_visual", "solve_worked", "independent_practice", "reveal_summarize"]

    if spec.production_mode in ("standard_lesson", "detailed_lesson"):
        prereqs = ", ".join(spec.curriculum_ref.prerequisites)
        q2_helper = _independent_practice(cap.capability_id,req,practice_seed+101,[worked],variant)
        ex2 = generate_worked_example(cap.capability_id, grade=req.grade, difficulty=req.difficulty, seed=worked_seed + 101, objective_variant=variant, **q2_helper.params)
        actions_used = ["establish_prerequisites", *actions_used, "contrast_misconception"]
        scenes.insert(
            0,
            SceneV3(
                scene_id="s0_objectives_prereqs",
                purpose="Introduce goal and verify prerequisite foundations",
                narration=(
                    f"Welcome to Class {req.grade} Mathematics! Today we are exploring {req.topic} visually with focus on {cap.title}. "
                    f"<bookmark mark='prereq'/> Before solving new problems, let us warm up with the building blocks you already know: {prereqs}. "
                    f"Keeping those ideas fresh makes every step clear and logical."
                ),
                composition="centered_focus",
                objects=[SceneObject(id="goal_card", kind="concept_card", persist=False, label=f"Class {req.grade}: {cap.title}", steps_list=[f"Goal: {spec.curriculum_ref.learning_objectives[0]}", f"Prerequisites: {prereqs}"], color_role="primary")],
                events=[AnimationEvent(op="reveal", target_id="goal_card"), AnimationEvent(op="scale", target_id="goal_card", anchor_mark="prereq", scale_factor=1.06)],
            ),
        )
        scenes.append(
            SceneV3(
                scene_id="s1b_why_it_works",
                purpose="Explain why the mathematical principle always holds",
                narration=(
                    f"Why does this method always hold across any valid numbers? <bookmark mark='principle'/> "
                    f"Remember the key principle: {' '.join(cap.assumptions)} Keeping quantities balanced and fairly scaled guarantees every step works reliably."
                ),
                composition="centered_focus",
                objects=[SceneObject(id="why_card", kind="concept_card", persist=False, label=f"Core Principle: {cap.title}", steps_list=list(cap.assumptions) + list(cap.learning_objectives)[:2], color_role="secondary")],
                events=[AnimationEvent(op="reveal", target_id="why_card"), AnimationEvent(op="scale", target_id="why_card", anchor_mark="principle", scale_factor=1.06)],
            )
        )
        scenes.append(s2)
        ex2_hook, ex2_demo = _build_hook_and_visual_scenes(cap.capability_id, spec, ex2, aspect)
        ex2_visual = _namespace_example_scene(ex2_hook, "s2b_guided_example_two")
        ex2_visual.narration = "Try the same idea with fresh numbers. " + ex2_visual.narration
        scenes.append(ex2_visual)
        ex2_solution = _visual_worked_demo(ex2_hook, ex2_demo, "s2b_guided_solution_two")
        scenes.append(ex2_solution)
        scenes.append(
            SceneV3(
                scene_id="s2c_misconception",
                purpose="Inspect and correct the common student misconception",
                narration=(
                    f"Before independent practice, watch out for one common trap: <bookmark mark='misc'/> "
                    f"{worked.common_mistake} That breaks our rule: {' '.join(cap.assumptions)} "
                    f"Checking against our visual picture prevents that slip every time."
                ),
                composition=comp_split,  # type: ignore[arg-type]
                objects=[
                    SceneObject(id="misc_card", kind="concept_card", persist=False, panel_slot="top" if aspect == "9:16" else "left", label="Common Trap", steps_list=[worked.common_mistake], color_role="danger"),
                    SceneObject(id="rule_card", kind="concept_card", persist=False, panel_slot="bottom" if aspect == "9:16" else "right", label="Verified Check", steps_list=[worked.problem, f"Exact Answer: {worked.final_answer}"], color_role="success"),
                ],
                events=[AnimationEvent(op="reveal", target_id="misc_card"), AnimationEvent(op="reveal", target_id="rule_card", anchor_mark="misc"), AnimationEvent(op="scale", target_id="rule_card", scale_factor=1.06)],
            )
        )
        question = _independent_practice(cap.capability_id,req,practice_seed+303,[worked,ex2],variant)
    else:
        scenes.append(s2)

    choices_spoken = ", ".join(f"Option {chr(65 + i)}: {ch}" for i, ch in enumerate(question.choices))
    think_s = 10.0 if req.grade <= 2 else 8.0 if req.grade <= 5 else 12.0 if req.grade <= 8 else 18.0
    if req.difficulty == "challenge":
        think_s += 5.0

    target_s = req.duration_minutes * 60.0
    ans_letter = chr(65 + question.correct_index)
    practice_example = generate_worked_example(
        cap.capability_id, grade=req.grade, difficulty=req.difficulty,
        seed=question.seed + 17, objective_variant=variant, **question.params,
    )
    if practice_example.problem != question.question or practice_example.final_answer != question.correct_answer:
        raise ValueError("Practice visual example does not match its verified question and answer.")
    practice_hook, practice_demo = _build_hook_and_visual_scenes(
        cap.capability_id, spec, practice_example, aspect,
    )
    answer_scene = _namespace_example_scene(practice_hook, "s4_answer_recap")
    solution_scene = _visual_worked_demo(practice_hook, practice_demo, "s5_practice_solution", worked=practice_example, compact=compact_replays)
    if cap.capability_id == "linear_equation":
        obj = answer_scene.objects[0]
        obj.lhs_text = "x"
        obj.rhs_text = str(linear_states(**question.params)[-1].solution)
        obj.label = "Verified answer"
        answer_scene.narration = "The solution is the value of x that makes both original sides equal."

    def _concise_answer_narration(raw_scene: SceneV3) -> str:
        if any(e.end_anchor_mark for e in raw_scene.events):
            # Preserve the exact bookmark and animation window while using
            # compact spoken phrasing when short target budgets require it.
            compact_body = _compact_replay(practice_example)
            if compact_body:
                mark_pattern = r"<bookmark\s+mark=[\x27\x22](\w+)[\x27\x22]\s*/>"
                required = (
                    {e.anchor_mark for e in raw_scene.events if e.anchor_mark}
                    | {e.end_anchor_mark for e in raw_scene.events if e.end_anchor_mark}
                    | {mk for obj in raw_scene.objects for mk in obj.step_anchor_marks}
                )
                present = re.findall(mark_pattern, compact_body)
                original = re.findall(mark_pattern, raw_scene.narration)
                if required <= set(present) and [m for m in present if m in required] == [m for m in original if m in required]:
                    return f"Time is up. Option {ans_letter}: {question.correct_answer}. {compact_body}"
            return f"Time is up. {raw_scene.narration} Option {ans_letter}: {question.correct_answer}."
        marks_ordered: list[str] = []
        for ev in raw_scene.events:
            if ev.anchor_mark and ev.anchor_mark not in marks_ordered:
                marks_ordered.append(ev.anchor_mark)
        mark_tags = " ".join(f"<bookmark mark='{m}'/>" for m in marks_ordered)
        if cap.capability_id == "secant_to_tangent":
            cue = "Watch the secant chord approach the exact tangent slope on screen."
        elif cap.capability_id in ("equivalent_fractions", "fraction_addition"):
            cue = "Watch the fraction bars subdivide into equal parts to confirm the value."
        else:
            cue = "Compare the verified visual result on screen."
        return f"Time is up. Option {ans_letter}, {question.correct_answer}, is correct! {mark_tags} {cue}".strip()

    s3_full_narration = (
        f"Your turn! {question.question} <bookmark mark='think_hint'/> "
        f"Choices: {choices_spoken}. Hint: {question.hint} "
        f"Pause here and work it out before the countdown finishes."
    )
    s3_compact_narration = (
        f"Your turn! {question.question} <bookmark mark='think_hint'/> "
        f"Check Options A to D on screen. Hint: {question.hint} Pause and solve."
    )
    s4_full_narration = (
        (f"Time is up. {answer_scene.narration} Option {ans_letter}: {question.correct_answer}."
         if any(e.end_anchor_mark for e in answer_scene.events)
         else f"Time is up. Option {ans_letter}, {question.correct_answer}, is correct! " + answer_scene.narration)
    )
    s4_compact_narration = _concise_answer_narration(answer_scene)

    # Estimate duration using normalized speech words and conservative empirical Kokoro rates.
    from studio.audio.pronounce import normalize_for_speech_with_map

    est_wps = 2.65 if req.grade <= 2 else (2.15 if req.grade <= 5 else 2.05)

    def _spoken_len(text: str) -> int:
        return len(str(normalize_for_speech_with_map(text)["spoken"]).split())

    base_s = sum(max(2.5, _spoken_len(sc.narration) / est_wps + max(0.3, sc.think_pause_s)) for sc in scenes)
    s3_full_est = max(2.5, _spoken_len(s3_full_narration) / est_wps + think_s)
    s4_full_est = max(2.5, _spoken_len(s4_full_narration) / est_wps + 0.3)
    s5_base_est = max(2.5, _spoken_len(solution_scene.narration) / est_wps + 0.3)
    full_est = base_s + s3_full_est + s4_full_est + s5_base_est

    if full_est > target_s * 1.02 and spec.production_mode in ("quick_explanation", "derived_short"):
        s3_nar = s3_compact_narration
        answer_scene.narration = s4_compact_narration
    else:
        s3_nar = s3_full_narration
        answer_scene.narration = s4_full_narration
        if (req.grade <= 2 and full_est < target_s * 0.90) or (req.grade > 2 and full_est < target_s * 0.84):
            if req.grade <= 2:
                answer_scene.narration += " Check the answer using the visual example."
                solution_scene.narration += f" Remember: {cap.learning_objectives[0]}."
            else:
                answer_scene.narration += " Trace the diagram step by step to verify why this answer holds."
                solution_scene.narration += f" Remember: {cap.learning_objectives[0]}."
        elif full_est + 5.0 < target_s * 1.06:
            solution_scene.narration += f" Remember: {cap.learning_objectives[0]}."

    scenes.append(
        SceneV3(
            scene_id="s3_practice_think",
            purpose="Independent practice prompt with explicit thinking pause",
            narration=s3_nar,
            composition="centered_focus",
            think_pause_s=think_s,
            countdown_timer=True,
            objects=[
                SceneObject(
                    id="prac_q_card",
                    kind="concept_card",
                    card_mode="practice",
                    persist=False,
                    label="Your Turn: Independent Practice",
                    steps_list=[question.question] + [f"{chr(65 + i)}. {ch}" for i, ch in enumerate(question.choices)],
                    color_role="secondary",
                )
            ],
            events=[AnimationEvent(op="reveal", target_id="prac_q_card"), AnimationEvent(op="scale", target_id="prac_q_card", anchor_mark="think_hint", scale_factor=1.06)],
        )
    )
    scenes.append(answer_scene)
    scenes.append(solution_scene)

    plan = VideoPlanV3(
        topic=req.topic,
        title=f"Class {req.grade}: {cap.title}",
        format=req.format_name,  # type: ignore[arg-type]
        target_duration_s=req.duration_minutes * 60.0,
        audience=f"Class {req.grade}",
        strategy="k12_capability_lesson",
        theme="editorial_light" if "light" in req.theme else "cinematic_dark",
        tone=prof.tone_guidance[:80],
        claims=[],
        scenes=scenes,
    )

    inst_plan = InstructionalPlan(
        requested_topic=req.topic,
        grade=req.grade,
        capability_id=cap.capability_id,
        secondary_capability_ids=[],
        instructional_actions=actions_used,
        learning_objectives=list(spec.curriculum_ref.learning_objectives),
        prerequisites=list(spec.curriculum_ref.prerequisites),
        explanation_strategy=req.teaching_style,
        visual_components=list(cap.compatible_visuals),
        worked_example=worked,
        practice_question=question,
        provider_used="deterministic_capability_engine",
        fallback_used=False,
        topic_verified=True,
        grade_fit_warning=res.grade_fit_warning,
    )

    # Provider decisions affect real instructional sequencing and practice
    # framing, but never supply the mathematical state or free-form narration.
    directive, trace = choose_directive(req=req, cap=cap, plan=plan, provider=provider, worked=worked)
    applied_actions = apply_directive(plan, directive)
    inst_plan.instructional_actions.extend(applied_actions)
    inst_plan.director_decision = directive.model_dump(mode="json")
    inst_plan.director_decision["support"] = next(a.split(":",1)[1] for a in applied_actions if a.startswith("support:"))
    if req.practice_support != "auto" and inst_plan.director_decision["support"] != req.practice_support:
        raise ValueError("Teacher-selected practice support could not be compiled.")
    if trace is not None:
        trace["applied_actions"] = applied_actions
        trace["effective_directive"] = inst_plan.director_decision
        inst_plan.provider_trace = [trace]
        plan.instructional_provenance = [trace]
        inst_plan.fallback_used = not bool(trace.get("applied"))
        if trace.get("applied"):
            inst_plan.provider_used = str(trace["provider"])

    plan, _ = repair_scene_deterministically(plan)
    plan = apply_visual_intelligence_and_fit(plan, aspect_label=aspect)
    if aspect == "9:16":
        for sc in plan.scenes:
            if sc.composition == "side_by_side_comparison":
                sc.composition = "stacked_comparison"
    return spec, plan, inst_plan

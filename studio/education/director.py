"""Bounded instructional direction over already verified teaching scenes.

A provider chooses actual pedagogical actions, not equations, keyframes,
unverified math prose or executable code. Every choice is compiled locally.
"""
from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

Opening = Literal["observe", "predict", "reason", "check"]
Sequence = Literal["baseline", "principle_first", "misconception_before_second"]
Practice = Literal["solve", "justify", "check"]


class TeachingDirective(BaseModel):
    model_config = ConfigDict(extra="forbid")
    opening: Opening = "observe"
    sequence: Sequence = "baseline"
    practice: Practice = "solve"
    support: Literal["standard", "hint_first", "retrieval"] = "standard"


_STYLE_DIRECTIVES = {
    "concrete_to_abstract": {},
    "story_based": {"opening": "predict"},
    "question_and_answer": {"opening": "predict", "practice": "justify"},
    "visual_proof": {"opening": "reason", "sequence": "principle_first", "practice": "justify"},
    "problem_and_solution": {"opening": "predict"},
    "comparison": {"opening": "check", "practice": "check"},
    "misconception_correction": {"opening": "check", "sequence": "misconception_before_second", "practice": "check"},
    "mathematical_discovery": {"opening": "predict", "practice": "justify"},
    "scientific_demonstration": {"opening": "reason", "practice": "justify"},
    "examination_revision": {"opening": "check", "practice": "check"},
}

_OPENING_TEXT = {
    "observe": "",
    "predict": "Can you predict the result before we work it out? ",
    "reason": "Focus on why each mathematical step works. ",
    "check": "As we go, check each step against the visual model. ",
}
_PRACTICE_TEXT = {
    "solve": "Your turn!",
    "justify": "Your turn! Work out the answer and explain why.",
    "check": "Your turn! Solve it and check your result.",
}


def allowed_sequences(plan: Any) -> list[str]:
    """Only reorder fully scene-local independent modules with all needed scenes."""
    ids = {s.scene_id for s in plan.scenes}
    if any(o.persist or o.model_id for s in plan.scenes for o in s.objects) or plan.math_models:
        return ["baseline"]
    if any(s.constructions or s.demo_audio or s.active_model_params for s in plan.scenes):
        return ["baseline"]
    if {"s1_hook_visual", "s1b_why_it_works", "s2_worked_demo",
        "s2b_guided_example_two", "s2c_misconception"} <= ids:
        return ["baseline", "principle_first", "misconception_before_second"]
    return ["baseline"]


def choose_directive(*, req: Any, cap: Any, plan: Any, provider: Any = None, worked: Any = None) -> tuple[TeachingDirective, dict[str, Any] | None]:
    options = allowed_sequences(plan)
    default = TeachingDirective(**_STYLE_DIRECTIVES.get(req.teaching_style, {}))
    requested_support = getattr(req, "practice_support", "auto")
    if requested_support == "retrieval" and req.grade < 6:
        raise ValueError("Retrieval without a hint is restricted to grades 6 and above")
    if requested_support != "auto":
        default = default.model_copy(update={"support": requested_support})
    elif getattr(req, "difficulty", "standard") == "foundational":
        default = default.model_copy(update={"support": "hint_first"})
    elif getattr(req, "difficulty", "standard") == "challenge" and req.grade >= 6:
        default = default.model_copy(update={"support": "retrieval", "practice": "justify"})
    if default.sequence not in options:
        default = default.model_copy(update={"sequence": "baseline"})
    if provider is None:
        return default, None
    trace: dict[str, Any] = {"stage": "k12_instructional_director", "topic": req.topic,
                            "provider": getattr(provider, "name", "unknown"), "applied": False,
                            "assessment_goal": getattr(worked, "objective_variant", "") or getattr(worked, "goal", "")}
    try:
        if getattr(provider, "free_only", True) is False:
            raise ValueError("A paid provider is not permitted for the reviewed lesson director")
        prompt = (
            "Choose an instructional directive for this verified mathematics lesson. "
            "Do not generate math, narration, equations, answers, or new scenes. "
            "Return only the typed opening, sequence, practice, and support choices. "
            "Respect the teacher's requested style and grade. The compiler applies the directive. "
            + json.dumps({"grade": req.grade, "duration_minutes": req.duration_minutes,
                          "requested_style": req.teaching_style, "topic": req.topic,
                          "capability": cap.capability_id, "objectives": cap.learning_objectives,
                          "assessment_goal": getattr(worked, "objective_variant", ""),
                          "verified_worked_goal": getattr(worked, "goal", ""),
                          "visual_kinds": sorted({o.kind for sc in plan.scenes for o in sc.objects}),
                          "prerequisites": cap.prerequisites, "allowed_sequences": options,
                          "opening_options": list(_OPENING_TEXT), "practice_options": list(_PRACTICE_TEXT),
                          "support_options": ([requested_support] if requested_support != "auto" else
                                              ["standard", "hint_first"] + (["retrieval"] if req.grade >= 6 else [])),
                          "difficulty": getattr(req, "difficulty", "standard"),
                          "default_directive": default.model_dump(mode="json"),
                          "support_meaning": "hint_first moves the verified hint before choices; retrieval omits the spoken hint for older students"},
                         ensure_ascii=False)
        )
        result, response = provider.generate_structured(prompt, TeachingDirective, temperature=0.2)
        directive = TeachingDirective.model_validate(result)
        trace.update({"provider": str(getattr(response, "provider", trace["provider"])),
                      "model": str(getattr(response, "model", "")),
                      "prompt_tokens": int(getattr(response, "prompt_tokens", 0)),
                      "completion_tokens": int(getattr(response, "completion_tokens", 0)),
                      "latency_s": float(getattr(response, "latency_s", 0.0))})
        if requested_support != "auto" and directive.support != requested_support:
            raise ValueError("Provider attempted to override the teacher-selected practice support")
        if directive.support == "retrieval" and req.grade < 6:
            raise ValueError("Retrieval without a hint is restricted to grades 6 and above")
        if directive.sequence not in options:
            raise ValueError("Provider chose an unavailable scene order")
        trace.update({"applied": True, "directive": directive.model_dump(mode="json")})
        return directive, trace
    except Exception as exc:
        trace.update({"fallback": True, "failure_type": type(exc).__name__,
                      "directive": default.model_dump(mode="json")})
        return default, trace


def apply_directive(plan: Any, directive: TeachingDirective) -> list[str]:
    """Apply the directive without changing mathematical objects or anchors."""
    if directive.sequence not in allowed_sequences(plan):
        raise ValueError("Directive is incompatible with this scene graph")
    by_id = {s.scene_id: s for s in plan.scenes}
    hook = by_id["s1_hook_visual"]
    hook.narration = _OPENING_TEXT[directive.opening] + hook.narration
    practice = by_id["s3_practice_think"]
    if practice.narration.startswith("Your turn!"):
        practice.narration = _PRACTICE_TEXT[directive.practice] + practice.narration[len("Your turn!"):]
    # The existing practice speech is compiler-authored. Reorder only its
    # known hint and choices segments; never accept free-form provider math.
    import re
    match = re.search(r"(<bookmark mark='think_hint'/>\s*)(.*?)(Hint: .*?)(\s+Pause(?: here)?\b.*)$", practice.narration)
    applied_support = "standard"
    if match and directive.support != "standard":
        marks, choices, hint, pause = match.groups()
        if directive.support == "hint_first":
            middle = hint.strip() + " " + choices.strip()
        else:
            middle = choices.strip()
        practice.narration = practice.narration[:match.start()] + marks + middle + pause
        applied_support = directive.support
    if directive.sequence == "principle_first":
        principle = by_id["s1b_why_it_works"]
        plan.scenes.remove(principle)
        plan.scenes.insert(plan.scenes.index(hook), principle)
    elif directive.sequence == "misconception_before_second":
        misconception = by_id["s2c_misconception"]
        plan.scenes.remove(misconception)
        plan.scenes.insert(plan.scenes.index(by_id["s2b_guided_example_two"]), misconception)
    return [f"opening:{directive.opening}", f"sequence:{directive.sequence}", f"practice:{directive.practice}", f"support:{applied_support}"]


# Concept families describe shared mathematical structure, rather than fixed
# lesson-pair scripts. A bridge is only claimed if both compiled capabilities
# share an explicitly declared concept. Otherwise the module is a fresh topic.
_CONCEPT_FAMILIES = {
    "addition_concrete": {"counting", "inverse_operations"},
    "subtraction_concrete": {"counting", "signed_arithmetic", "inverse_operations"},
    "place_value": {"counting", "place_value"},
    "multiplication_array": {"counting", "equal_groups", "area"},
    "division_sharing": {"equal_groups", "inverse_operations"},
    "factors_multiples": {"equal_groups", "area"},
    "equivalent_fractions": {"equal_parts", "fraction_value"},
    "fraction_addition": {"equal_parts", "fraction_value"},
    "decimal_arithmetic": {"equal_parts", "hundredths", "place_value"},
    "integer_number_line": {"signed_arithmetic", "inverse_operations"},
    "ratios_percentages": {"equal_parts", "hundredths", "fraction_value"},
    "area_perimeter": {"area", "equal_groups"},
    "exponents_powers": {"equal_groups"},
    "linear_equation": {"signed_arithmetic", "inverse_operations", "equations"},
    "coordinate_points": {"signed_arithmetic", "rate_of_change"},
    "statistics_mean_median": {"counting", "equal_groups"},
    "quadratic_equation": {"equations"},
    "right_triangle_trig": {"fraction_value"},
    "secant_to_tangent": {"rate_of_change"},
    "definite_integral_area": {"area"},
}
_BRIDGE_TEXT = {
    "hundredths": "Reuse the idea of a hundred equal parts.",
    "equal_parts": "Reuse the idea of equal-sized parts.",
    "fraction_value": "Keep checking how a fraction represents a value.",
    "signed_arithmetic": "Keep track of signs as quantities change.",
    "rate_of_change": "Keep the idea of rise over run in mind.",
    "area": "Reuse the idea of measuring covered area.",
    "equations": "Keep the equality of mathematical expressions in mind.",
    "inverse_operations": "Think about how operations undo one another.",
    "equal_groups": "Look again for equal groups.",
    "place_value": "Keep the place value of each digit in mind.",
    "counting": "Keep counting quantities carefully.",
}


def module_bridge(previous: str, current: str) -> dict[str, str]:
    shared = _CONCEPT_FAMILIES.get(previous, set()) & _CONCEPT_FAMILIES.get(current, set())
    family = next((name for name in _BRIDGE_TEXT if name in shared), "")
    return {"from_capability": previous, "to_capability": current,
            "relationship": family or "separate_objective",
            "narration": _BRIDGE_TEXT[family] if family else "Now study a separate learning objective."}

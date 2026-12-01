"""Explicit advanced capability registry and compiler into the existing VideoPlanV3."""
from __future__ import annotations

from collections.abc import Callable
import json
import math
from typing import Any

from studio.advanced.contracts import Lesson
from studio.ai.scene_schema import VideoPlanV3
from studio.ai.validate_scene import verify_scene_plan_detailed
from studio.ai_ml.lessons import gradient_descent, linear_regression, softmax_attention
from studio.ai_ml.optimization import logistic_loss
from studio.engineering_math.advanced_topics import fourier_square, symmetric_eigenvectors, taylor_exponential
from studio.engineering_math.lessons import euler_decay, newton_root
from studio.config import FORMATS, THEMES

CAPABILITIES: dict[str, dict[str, Callable[..., Lesson]]] = {
    "engineering_math": {"newton_root":newton_root,"euler_decay":euler_decay,
                         "taylor_exponential":taylor_exponential,"fourier_square":fourier_square,
                         "symmetric_eigenvectors":symmetric_eigenvectors},
    "ai_ml": {"gradient_descent":gradient_descent,"linear_regression":linear_regression,
              "softmax_attention":softmax_attention,"logistic_loss":logistic_loss},
}


def build_plan(track: str, topic: str, inputs: dict[str, Any], *,
               format_name: str = "widescreen_hd", theme: str = "dark",
               duration_s: float = 150) -> VideoPlanV3:
    if track not in CAPABILITIES or topic not in CAPABILITIES[track]:
        raise ValueError(f"Unsupported advanced capability: {track}/{topic}")
    if format_name not in FORMATS or theme not in THEMES:
        raise ValueError("Unknown format or theme")
    if isinstance(duration_s,bool) or not isinstance(duration_s,(int,float)) or not math.isfinite(duration_s) or not 90 <= duration_s <= 300:
        raise ValueError("Duration target must be 90 to 300 seconds")
    if not isinstance(inputs,dict) or any(not isinstance(k,str) for k in inputs):
        raise ValueError("Inputs must be a JSON object")
    try:
        lesson=CAPABILITIES[track][topic](**inputs)
    except TypeError as exc:
        raise ValueError(f"Invalid parameters for {track}/{topic}: {exc}") from exc
    provenance={"track":track,"capability_id":topic,"inputs":lesson.inputs,
                "objectives":list(lesson.objectives),"assumptions":list(lesson.assumptions),
                "computed_evidence":lesson.evidence,"scope":"deterministic_example_only",
                "verification":"calculation_and_scene_validation_not_media_acceptance"}
    # Reject non-JSON/non-finite evidence before it reaches persisted plans.
    json.dumps(provenance,allow_nan=False)
    plan=VideoPlanV3(topic=lesson.title,title=lesson.title,audience="undergraduate",
                     strategy="advanced_reviewed_lesson",format=format_name,theme=theme,
                     target_duration_s=duration_s,instructional_provenance=[provenance],
                     scenes=list(lesson.scenes))
    report=verify_scene_plan_detailed(plan,require_claims=True)
    if report["issues"] or report["failed"]:
        raise ValueError(f"Advanced scene validation failed: {report['issues']}; {report['failed']}")
    return plan


def verify_reproducible(plan: VideoPlanV3) -> None:
    """Recompute trusted plan from explicit inputs; reject any edited scene or evidence."""
    if plan.strategy!="advanced_reviewed_lesson" or len(plan.instructional_provenance)!=1:
        raise ValueError("Not a single advanced reviewed lesson")
    entry=plan.instructional_provenance[0]
    try:
        expected=build_plan(entry["track"],entry["capability_id"],entry["inputs"],
                            format_name=plan.format,theme=plan.theme,duration_s=plan.target_duration_s)
    except (KeyError,TypeError) as exc:
        raise ValueError("Invalid advanced lesson provenance") from exc
    if expected.model_dump(mode="json")!=plan.model_dump(mode="json"):
        raise ValueError("Plan differs from its deterministic teaching contract")

"""Studio-workspace integration for advanced lessons: frozen drafts that the job queue renders.

An advanced draft freezes a verified VideoPlanV3 together with the source revision. Before
rendering, the plan is recomputed from its provenance (``verify_plan``), so an edited or
stale draft can never be rendered.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from studio.advanced.capability import DOMAINS
from studio.advanced.director import AUDIENCES, STRATEGIES
from studio.advanced.planner import build_lesson, verify_plan
from studio.advanced.registry import all_capabilities, resolve
from studio.ai.scene_schema import VideoPlanV3
from studio.config import FORMATS, THEMES
from studio.provenance import current_git_commit, current_working_tree_state, sha256_json

ADVANCED_DRAFT_SCHEMA = "advanced-1"
_FIELDS = {"capability_id", "inputs", "format_name", "theme", "audience", "duration_s", "style"}


@dataclass(frozen=True)
class AdvancedRequest:
    capability_id: str
    format_name: str
    theme: str
    topic: str
    grade: None = None


def catalog(domain: str | None = None) -> list[dict[str, Any]]:
    if domain is not None and domain not in DOMAINS:
        raise ValueError(f"unknown domain {domain!r}")
    return [c.describe() for c in all_capabilities(domain)]


def build_advanced_draft(body: dict[str, Any], *, provider: Any = None) -> dict[str, Any]:
    if not isinstance(body, dict) or not set(body) <= _FIELDS or "capability_id" not in body:
        raise ValueError(f"advanced lesson requests accept only {sorted(_FIELDS)} and need capability_id")
    fmt_name = body.get("format_name", "widescreen_hd")
    theme = body.get("theme", "dark")
    audience = body.get("audience", "undergraduate_beginner")
    style = body.get("style")
    duration = body.get("duration_s", 150)
    if fmt_name not in FORMATS or theme not in THEMES or audience not in AUDIENCES or (style is not None and style not in STRATEGIES):
        raise ValueError("unsupported format, theme, audience or teaching style")
    if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(duration):
        raise ValueError("duration_s must be a number")
    inputs = body.get("inputs")
    if inputs is not None and not isinstance(inputs, dict):
        raise ValueError("inputs must be an object")
    cap = resolve(str(body["capability_id"]))
    plan = build_lesson(cap.id, inputs, format_name=fmt_name, theme=theme, audience=audience,
                        duration_s=float(duration), style=style, provider=provider)
    plan_json = plan.model_dump(mode="json")
    prov = plan.instructional_provenance[0]
    return {
        "draft_schema": ADVANCED_DRAFT_SCHEMA,
        "kind": "advanced",
        "request": {"capability_id": cap.id, "format_name": fmt_name, "theme": theme, "audience": audience,
                    "duration_s": float(duration), "style": style},
        "capability": {"id": cap.id, "domain": cap.domain, "category": cap.category, "title": cap.title},
        "plan": plan_json,
        "plan_sha256": sha256_json(plan_json),
        "source_commit": current_git_commit(),
        "source_tree": current_working_tree_state()[1],
        "seed": 0,
        "modules": [{"capability_id": cap.id, "scene_ids": [s.scene_id for s in plan.scenes]}],
        "verification": {"oracle_checks": prov["runs"][0]["checks"], "teaching_plan": prov["teaching_plan"],
                         "result_kind": prov["result_kind"], "scope": prov["verification"]},
        "scenes": [{"scene_id": s.scene_id, "purpose": s.purpose, "narration": s.narration} for s in plan.scenes],
    }


def read_advanced_draft(payload: dict[str, Any]) -> tuple[AdvancedRequest, VideoPlanV3]:
    if payload.get("draft_schema") != ADVANCED_DRAFT_SCHEMA:
        raise ValueError("not an advanced lesson draft")
    if payload.get("source_commit") != current_git_commit() or payload.get("source_tree") != current_working_tree_state()[1]:
        raise ValueError("The application revision changed since preview; create a new preview.")
    if sha256_json(payload["plan"]) != payload.get("plan_sha256"):
        raise ValueError("The preview plan hash does not match.")
    plan = VideoPlanV3.model_validate(payload["plan"])
    verify_plan(plan)  # recompute mathematics and lesson; rejects edits
    req = payload["request"]
    if plan.format != req["format_name"] or plan.theme != req["theme"]:
        raise ValueError("Draft format or theme differs from its request.")
    return AdvancedRequest(req["capability_id"], plan.format, plan.theme, plan.topic), plan


def is_advanced(payload: dict[str, Any]) -> bool:
    return payload.get("draft_schema") == ADVANCED_DRAFT_SCHEMA

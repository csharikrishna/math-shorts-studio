"""V4.4 Adaptable K-12 Instructional Director & Parameterized Visual Lesson Compiler."""

from __future__ import annotations

from studio.education.planner.claims import (
    InstructionalPlan,
    UnsupportedTopicError,
    _build_capability_claim,
    _namespace_example_scene,
    _segment_sweep,
    verify_narration_preserves_math,
)
from studio.education.planner.orchestrator import (
    _build_hook_and_visual_scenes,
    _compact_replay,
    _independent_practice,
    _visual_worked_demo,
    generate_k12_lesson_plan,
)

__all__ = [
    "InstructionalPlan",
    "UnsupportedTopicError",
    "_build_capability_claim",
    "_build_hook_and_visual_scenes",
    "_compact_replay",
    "_independent_practice",
    "_namespace_example_scene",
    "_segment_sweep",
    "_visual_worked_demo",
    "generate_k12_lesson_plan",
    "verify_narration_preserves_math",
]

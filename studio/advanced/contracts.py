"""Shared, bounded inputs and deterministic visual contracts for advanced lessons."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from studio.ai.scene_schema import AnimationEvent, SceneObject, SceneV3, StructuredClaim


def number(value: Any, name: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} must be within [{low}, {high}]")
    return float(value)


def count(value: Any, name: str, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer within [{low}, {high}]")
    return value


def numbers(value: Any, name: str, low: float, high: float, size_low: int = 3,
            size_high: int = 8) -> list[float]:
    if not isinstance(value, list) or not size_low <= len(value) <= size_high:
        raise ValueError(f"{name} must contain {size_low} to {size_high} numbers")
    return [number(v, name, low, high) for v in value]


def display(value: float) -> str:
    return f"{value:.5g}"


def literal(value: float) -> str:
    # Full precision for computational expressions, not rounded display labels.
    return repr(float(value))


def padded(values: list[float], fraction: float = .12) -> list[float]:
    lo, hi = min(values), max(values)
    margin = max((hi - lo) * fraction, .15)
    return [lo - margin, hi + margin]


@dataclass(frozen=True)
class Lesson:
    title: str
    objectives: tuple[str, ...]
    assumptions: tuple[str, ...]
    inputs: dict[str, Any]
    evidence: dict[str, Any]
    scenes: tuple[SceneV3, ...]


def card(scene_id: str, title: str, lines: list[str], narration: str) -> SceneV3:
    obj = SceneObject(id=f"{scene_id}_card", kind="concept_card", persist=False,
                      label=title, steps_list=lines)
    return SceneV3(scene_id=scene_id, purpose=title, narration=narration,
                   composition="centered_focus", objects=[obj],
                   events=[AnimationEvent(op="reveal", target_id=obj.id)])


def graph(*, title: str, narration: str, expression: str,
          x_range: list[float], y_range: list[float], points: list[list[float]],
          claim: StructuredClaim, x_label: str, y_label: str,
          curve_label: str, path: bool = False, residuals: list[float] | None = None,
          point_marks: bool = True) -> SceneV3:
    """Render actual computed coordinates, not an LLM-authored illustration."""
    objs = [
        SceneObject(id="graph_axes", kind="axes", persist=False, x_range=x_range,
                    y_range=y_range, x_label=x_label, y_label=y_label),
        SceneObject(id="graph_curve", kind="function_plot", persist=False,
                    axes_id="graph_axes", expr=expression, label=curve_label),
    ]
    events = [AnimationEvent(op="create", target_id="graph_axes"),
              AnimationEvent(op="draw", target_id="graph_curve")]
    if path and len(points) >= 2:
        objs.append(SceneObject(id="computed_path", kind="data_series", persist=False,
                                axes_id="graph_axes", points_list=points, color_role="secondary"))
        events.append(AnimationEvent(op="trace", target_id="computed_path"))
    for i, (x, y) in enumerate(points):
        pid = f"sample_{i}"
        objs.append(SceneObject(id=pid, kind="point", persist=False, axes_id="graph_axes",
                                coords=[x, y], color_role="secondary"))
        mark = f"sample_{i}" if point_marks else None
        events.append(AnimationEvent(op="create", target_id=pid, anchor_mark=mark))
        if residuals is not None and abs(residuals[i]) > 1e-10:
            rid = f"residual_{i}"
            objs.append(SceneObject(id=rid, kind="line", persist=False, axes_id="graph_axes",
                                    coords=[x, y], end_coords=[x, y-residuals[i]],
                                    line_style="dashed", color_role="tertiary"))
            events.append(AnimationEvent(op="create", target_id=rid, anchor_mark=mark))
    return SceneV3(scene_id="computed_visual", purpose=title, narration=narration,
                   composition="annotated_chart", objects=objs, events=events, claims=[claim])

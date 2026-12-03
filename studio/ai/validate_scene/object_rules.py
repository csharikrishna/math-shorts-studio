"""Object declaration and geometric invariant validation for VideoPlanV3 scenes."""

from __future__ import annotations

import math

import numpy as np

from studio.ai.expr import ExprError, compile_expr
from studio.ai.scene_schema import SceneObject, SceneV3
from studio.ai.world_model import (
    all_coords_finite,
    clean_polygon_vertices,
    has_self_intersection,
    is_square,
    polygon_area,
)


def finite_seq(vals: list[float] | None) -> bool:
    """Return True iff `vals` is None or all elements are finite numbers."""
    return vals is None or all(math.isfinite(float(v)) for v in vals)


def validate_scene_objects(
    where: str,
    sc: SceneV3,
    state: dict[str, str],
    live_objs: dict[str, SceneObject],
    live_polys: dict[str, list[list[float]]],
    computed_models: dict[str, dict[str, object]],
    issues: list[str],
) -> None:
    """Validate declared objects in one scene and update lifecycle state."""
    scene_declared: set[str] = set()
    for obj in sc.objects:
        if not obj.id or not obj.id.replace("_", "").isalnum():
            issues.append(f"{where}: invalid object id {obj.id!r}.")
        if obj.id in scene_declared:
            issues.append(f"{where}: duplicate object id {obj.id!r} in same scene.")
        if state.get(obj.id) in ("declared", "visible"):
            issues.append(f"{where}: object {obj.id!r} already exists as persistent; cannot redeclare without removing first.")
        scene_declared.add(obj.id)
        state[obj.id] = "declared"
        live_objs[obj.id] = obj.model_copy(deep=True)

        for seq_name, seq in (("coords", obj.coords), ("end_coords", obj.end_coords), ("x_range", obj.x_range), ("y_range", obj.y_range), ("t_range", obj.t_range)):
            if not finite_seq(seq):
                issues.append(f"{where} obj {obj.id}: {seq_name} contains non-finite values.")
        if obj.radius is not None and (not math.isfinite(obj.radius) or obj.radius <= 0):
            issues.append(f"{where} obj {obj.id}: circle/arc radius must be finite and positive.")

        if obj.axes_id and state.get(obj.axes_id) not in ("declared", "visible"):
            issues.append(f"{where} obj {obj.id}: axes_id {obj.axes_id!r} is not live.")
        if obj.model_id and obj.model_id not in computed_models:
            issues.append(f"{where} obj {obj.id}: references unknown math_model {obj.model_id!r}.")

        if obj.kind == "function_plot":
            if not obj.expr:
                if not (obj.model_id and obj.model_output) and not (obj.points_list and len(obj.points_list) >= 2):
                    issues.append(f"{where} obj {obj.id}: function_plot requires expr.")
            else:
                try:
                    compile_expr(obj.expr, ("x",))
                except ExprError as exc:
                    issues.append(f"{where} obj {obj.id}: {exc}")
        elif obj.kind == "parametric_curve":
            if not obj.expr or ";" not in obj.expr:
                if not (obj.model_id and obj.model_output) and not (obj.points_list and len(obj.points_list) >= 2):
                    issues.append(f"{where} obj {obj.id}: parametric_curve requires 'X(t); Y(t)'.")
            else:
                try:
                    p0, p1 = obj.expr.split(";", 1)
                    compile_expr(p0, ("t",))
                    compile_expr(p1, ("t",))
                except ExprError as exc:
                    issues.append(f"{where} obj {obj.id}: {exc}")
        elif obj.kind == "rectangle_set":
            _validate_rectangle_set(where, obj, issues)
        elif obj.kind == "bar_chart":
            if not obj.values or any(not np.isfinite(v) for v in obj.values):
                issues.append(f"{where} obj {obj.id}: bar_chart requires finite non-empty values.")
            for kf in obj.sweep_keyframes:
                if kf.bar_highlight_indices is not None and (len(set(kf.bar_highlight_indices)) != len(kf.bar_highlight_indices) or any(not 0 <= i < len(obj.values) for i in kf.bar_highlight_indices)):
                    issues.append(f"{where} obj {obj.id}: invalid bar highlights.")
                if kf.bar_reference_value is not None and (not math.isfinite(kf.bar_reference_value) or kf.bar_reference_value < 0 or not kf.bar_reference_label):
                    issues.append(f"{where} obj {obj.id}: invalid bar reference.")
            if obj.bar_labels and len(obj.bar_labels) != len(obj.values):
                issues.append(f"{where} obj {obj.id}: bar_labels length must match values.")
            if obj.log_scale and any(v <= 0 for v in obj.values):
                issues.append(f"{where} obj {obj.id}: log_scale requires strictly positive values.")
        elif obj.kind == "polygon":
            if not all_coords_finite(obj.vertices):
                issues.append(f"{where} obj {obj.id}: polygon vertices contain non-finite or malformed coordinates.")
                continue
            cleaned = clean_polygon_vertices(obj.vertices)
            if len(obj.vertices) != len(cleaned):
                issues.append(f"{where} obj {obj.id}: polygon has redundant closing duplicate vertex.")
            if len(cleaned) < 3 or polygon_area(cleaned) <= 1e-6:
                issues.append(f"{where} obj {obj.id}: polygon must have >= 3 distinct vertices and nonzero area.")
            if has_self_intersection(cleaned):
                issues.append(f"{where} obj {obj.id}: polygon has self-intersecting edges.")
            tag = f"{obj.id} {obj.label}".lower()
            if "square" in tag and not is_square(cleaned):
                issues.append(f"{where} obj {obj.id}: claimed square fails geometric square check (4 equal sides & 4 right angles).")
            if "triangle" in tag and len(cleaned) != 3:
                issues.append(f"{where} obj {obj.id}: claimed triangle must have 3 vertices (got {len(cleaned)}).")
            live_polys[obj.id] = cleaned
        elif obj.kind in ("data_series", "particle_system", "waveform"):
            if not all_coords_finite(obj.points_list):
                issues.append(f"{where} obj {obj.id}: points_list contains non-finite coordinates.")
        elif obj.kind == "graph_network":
            if not all_coords_finite(obj.points_list):
                issues.append(f"{where} obj {obj.id}: points_list contains non-finite coordinates.")
            elif len(obj.points_list) < 2 and len(obj.node_labels) < 2:
                issues.append(f"{where} obj {obj.id}: graph_network requires >= 2 nodes in points_list or node_labels.")
        elif obj.kind == "band":
            if len(obj.points_list) < 4 or not all_coords_finite(obj.points_list):
                issues.append(f"{where} obj {obj.id}: band needs at least 4 finite outline points.")
        elif obj.kind == "heatmap":
            cells = int(obj.rows or 0) * int(obj.cols or 0)
            if cells < 1 or len(obj.values) != cells or any(not math.isfinite(v) for v in obj.values):
                issues.append(f"{where} obj {obj.id}: heatmap requires rows*cols finite values.")
            elif len(obj.matrix_rows) != int(obj.rows) or any(len(r) != int(obj.cols) for r in obj.matrix_rows):
                issues.append(f"{where} obj {obj.id}: heatmap labels grid must match rows x cols.")
            for kf in obj.sweep_keyframes:
                if len(kf.bar_values) != cells or any(not math.isfinite(v) for v in kf.bar_values):
                    issues.append(f"{where} obj {obj.id}: heatmap keyframe must hold rows*cols finite values.")
                    break
                if kf.bar_highlight_indices and any(not 0 <= i < cells for i in kf.bar_highlight_indices):
                    issues.append(f"{where} obj {obj.id}: heatmap highlight index out of range.")
                    break
        elif obj.kind == "matrix":
            if not obj.matrix_rows:
                issues.append(f"{where} obj {obj.id}: matrix requires non-empty matrix_rows.")
        elif obj.kind == "table":
            if not (obj.table_headers or obj.table_rows):
                issues.append(f"{where} obj {obj.id}: table requires table_headers or table_rows.")


def _validate_rectangle_set(where: str, obj: SceneObject, issues: list[str]) -> None:
    if not obj.axes_id or not obj.sweep_keyframes or len(obj.sweep_keyframes) > 65:
        issues.append(f"{where} obj {obj.id}: rectangle_set requires axes and bounded keyframes.")
    for kf in obj.sweep_keyframes:
        if len(kf.rectangles) > 64 or kf.param != len(kf.rectangles) or any(
            len(r) != 4 or not all(math.isfinite(v) for v in r)
            or r[0] >= r[2] or r[1] > r[3] for r in kf.rectangles
        ):
            issues.append(f"{where} obj {obj.id}: malformed rectangle geometry.")
    if obj.expr:
        try:
            if not obj.x_range or len(obj.x_range) != 2 or obj.x_range[1] <= obj.x_range[0]:
                raise ValueError("midpoint rectangles need an increasing interval")
            a, b = obj.x_range
            fn_rect = compile_expr(obj.expr, ("x",))
            for kf in obj.sweep_keyframes:
                n = len(kf.rectangles)
                if not n:
                    continue
                dx = (b - a) / n
                for i, rect in enumerate(kf.rectangles):
                    left, right = a + i * dx, a + (i + 1) * dx
                    height = float(fn_rect(x=(left + right) / 2))
                    expected = [left, min(0.0, height), right, max(0.0, height)]
                    if len(rect) != 4 or not all(math.isclose(actual, wanted, rel_tol=1e-8, abs_tol=1e-8) for actual, wanted in zip(rect, expected)):
                        raise ValueError("rectangle does not represent the declared midpoint function")
        except (ValueError, TypeError, ArithmeticError, ExprError) as exc:
            issues.append(f"{where} obj {obj.id}: {exc}")

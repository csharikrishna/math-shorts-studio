"""Frame-addressable teaching contracts for the offline HyperFrames compiler.

Contracts bind a deterministic keyframe to a spoken bookmark. The schedule is
checked before capture; observed SVG geometry/text is compared during capture.
This does not establish phoneme-level alignment or correctness of every claim.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

SUPPORTED_KINDS = frozenset({"number_line", "counting_group", "fraction_bar",
                             "fraction_circle", "equation_balance", "point", "line", "vector", "array_grid", "bar_chart", "rectangle_set",
                             "heatmap", "graph_network"})


def deadline_window(marks: dict[str, float], start_mark: str, end_mark: str,
                    scene_start: float, scene_end: float) -> tuple[float, float, float]:
    if start_mark not in marks or end_mark not in marks:
        raise ValueError(f"Missing semantic bookmark: {start_mark} -> {end_mark}")
    start, deadline = float(marks[start_mark]), float(marks[end_mark])
    if not all(math.isfinite(v) for v in (start, deadline, scene_start, scene_end)):
        raise ValueError("Non-finite semantic animation timing")
    if not scene_start <= start < deadline < scene_end or deadline - start < 0.20:
        raise ValueError(f"Invalid semantic animation window: {start_mark} -> {end_mark}")
    # Complete slightly before the result is spoken, leaving at least several
    # frames for the result to be visible. Do not extend into the thinking pause.
    end = deadline - min(0.12, (deadline - start) / 4)
    return round(start, 4), round(end, 4), round(deadline, 4)


def select_keyframe(frames: list[dict[str, Any]], u: float) -> dict[str, Any]:
    if not frames or not 0 <= u <= 1 or not math.isfinite(u):
        raise ValueError("Invalid semantic sweep endpoint")
    us = [float(k["u"]) for k in frames]
    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in us) or any(a >= b for a,b in zip(us, us[1:])):
        raise ValueError("Semantic keyframe positions must be strictly increasing")
    return min(frames, key=lambda k: abs(float(k["u"]) - u))


def checkpoint(*, scene_id: str, element: dict[str, Any], u: float,
               expected_param: float, deadline: float, mark: str,
               completed_at: float) -> dict[str, Any]:
    kind = element["kind"]
    if kind not in SUPPORTED_KINDS:
        raise ValueError(f"No observable semantic contract for {kind}")
    k = select_keyframe(element.get("sweep_frames_px", []), u)
    if not math.isclose(float(k["param"]), expected_param, abs_tol=1e-4, rel_tol=0):
        raise ValueError(f"{scene_id}/{element['id']}: keyframe contradicts mathematical endpoint")
    if not element["show_at"] <= completed_at <= deadline < element["hide_at"]:
        raise ValueError("Semantic endpoint occurs outside visible lifetime")
    expected: dict[str, Any]
    if kind == "number_line":
        x0, x1 = element["number_line"]["xr"]
        bx, _, bw, _ = element["box"]
        if not x0 <= expected_param <= x1 or x1 <= x0:
            raise ValueError("Number-line endpoint outside axis")
        expected = {"cx": bx + 28 + (bw - 56) * (expected_param - x0) / (x1 - x0),
                    "label": k["label"]}
    elif kind == "counting_group":
        if not 0 <= expected_param <= element["counting_group"]["count"] or not float(expected_param).is_integer():
            raise ValueError("Count endpoint outside represented objects")
        expected = {"active": int(expected_param), "label": k["label"]}
    elif kind == "array_grid":
        grid = element["array_grid"]
        capacity = grid["rows"] * grid["cols"]
        if not float(expected_param).is_integer() or not 0 <= expected_param <= capacity:
            raise ValueError("Grid endpoint outside represented cells")
        expected = {"parts": capacity, "filled": int(expected_param), "label": k["label"]}
    elif kind in ("fraction_bar", "fraction_circle"):
        f = element["frac_bar" if kind == "fraction_bar" else "frac_circle"]
        if f.get("mode") == "fill_count":
            if not float(expected_param).is_integer() or not 0 <= expected_param <= f["num"]:
                raise ValueError("Fraction fill endpoint outside represented pieces")
            expected = {"parts": f["den"] * f.get("wholes", 1) * f["sub"],
                        "filled": int(expected_param), "label": k["label"]}
        else:
            if expected_param < 1 or not float(expected_param).is_integer():
                raise ValueError("Fraction subdivision must be a positive integer")
            expected = {"parts": f["den"] * f.get("wholes", 1) * int(expected_param),
                        "filled": f["num"] * int(expected_param), "label": k["label"]}
    elif kind == "rectangle_set":
        rects = k.get("rectangles_px", [])
        if not 1 <= len(rects) <= 64 or len(rects) != expected_param:
            raise ValueError("Rectangle checkpoint requires the declared number of rectangles (1..64)")
        expected = {"rectangle_count": len(rects)}
        for i, rect in enumerate(rects):
            if len(rect) != 4 or not all(map(math.isfinite, rect)) or rect[2] <= 0 or rect[3] < 0:
                raise ValueError("Invalid rectangle geometry")
            for name, value in zip(("x", "y", "width", "height"), rect):
                expected[f"rect_{i}_{name}"] = value
    elif kind == "bar_chart":
        values = k.get("bar_values", [])
        if len(values) != len(element["bars"]) or any(not math.isfinite(v) or v < 0 for v in values):
            raise ValueError("Semantic school chart requires finite nonnegative bars")
        scale = element["bars_max_val"]
        if scale <= 0 or any(v > scale for v in values):
            raise ValueError("Bar chart exceeds declared scale")
        expected = {"bar_count": len(values)}
        selected = k.get("bar_highlight_indices")
        if selected is not None:
            if len(set(selected)) != len(selected) or any(type(i) is not int or not 0 <= i < len(values) for i in selected):
                raise ValueError("Invalid bar highlight indices")
            expected["bar_highlight_indices"] = sorted(selected)
        reference = k.get("bar_reference_value")
        if selected is not None or reference is not None:
            expected["bar_reference_present"] = reference is not None
        if reference is not None:
            if not math.isfinite(reference) or not 0 <= reference <= scale or not k.get("bar_reference_label"):
                raise ValueError("Invalid bar reference")
            expected["bar_reference_y"] = element["box"][1] + element["box"][3] * (.84 - .62 * reference / scale)
            expected["bar_reference_y2"] = expected["bar_reference_y"]
            expected["bar_reference_label"] = k["bar_reference_label"]
        for i, v in enumerate(values):
            expected[f"bar_height_{i}"] = element["box"][3] * .62 * v / scale
            if len(values) <= 8:
                sig = element.get("value_sig")
                expected[f"bar_value_{i}"] = format(float(format(v, f".{sig}g")), ".12g") if sig else format(v, ".12g")
    elif kind == "equation_balance":
        expected = {name: k[name] for name in ("lhs", "rhs", "operation")}
        if not expected["lhs"] or not expected["rhs"]:
            raise ValueError("Equation checkpoint lacks both sides")
    elif kind == "heatmap":
        hm = element["heatmap"]
        values = k.get("bar_values", [])
        if len(values) != hm["rows"] * hm["cols"] or any(not math.isfinite(v) for v in values):
            raise ValueError("Heatmap checkpoint requires one finite value per cell")
        expected = {"cell_count": len(values),
                    "cell_highlight_indices": sorted(k.get("bar_highlight_indices") or [])}
        for i, v in enumerate(values):
            expected[f"cell_value_{i}"] = f"{v:.{hm['digits']}f}"
    elif kind == "graph_network":
        net = element["network"]
        expected = {
            "node_count": len(net.get("nodes", [])),
            "edge_highlight_indices": sorted(k.get("bar_highlight_indices") or []),
        }
    elif kind == "point":
        expected = {"cx": k["point_px"][0], "cy": k["point_px"][1]}
    else:
        expected = dict(zip(("x1", "y1", "x2", "y2"), k["vec_start_px"] + k["vec_end_px"]))
        if len(expected) != 4:
            raise ValueError("Line checkpoint lacks endpoints")
    return {"scene_id": scene_id, "object_id": element["id"], "kind": kind,
            "mark": mark, "expected_param": expected_param, "deadline_s": deadline,
            "completed_at_s": completed_at, "expected": expected}


def schedule_frames(checkpoints: list[dict[str, Any]], fps: int,
                    total_frames: int) -> dict[int, list[dict[str, Any]]]:
    if fps <= 0:
        raise ValueError("Invalid semantic capture frame rate")
    result: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for cp in checkpoints:
        # Inspect the last actual video frame at/before the spoken result, not
        # a separate seek after capture which could hide static-skipping defects.
        frame = math.floor(cp["deadline_s"] * fps + 1e-7)
        if not 0 <= frame < total_frames or frame / fps < cp["completed_at_s"] - 1e-5:
            raise ValueError("No captured frame can meet semantic deadline")
        result[frame].append(cp)
    return dict(result)


def compare_observation(expected: dict[str, Any], observed: Any) -> list[str]:
    if not isinstance(observed, dict) or observed.get("visible") is not True:
        return ["Expected mathematical object is absent or not visible"]
    issues = []
    for name, value in expected.items():
        actual = observed.get(name)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            # Pixel coordinates use a small tolerance; discrete counts are exact.
            tol = 0.5 if name in ("cx", "cy", "x1", "x2", "y1", "y2", "bar_reference_y", "bar_reference_y2") or name.startswith(("bar_height_", "rect_")) else 0.0
            ok = isinstance(actual, (int, float)) and not isinstance(actual, bool) and math.isclose(actual, value, abs_tol=tol, rel_tol=0)
        else:
            ok = actual == value
        if not ok:
            issues.append(f"{name}: expected {value!r}, observed {actual!r}")
    return issues


def verify_evidence(checkpoints: list[dict[str, Any]], evidence: dict[str, Any] | None) -> list[str]:
    """Reconcile every scheduled observation, including missing/duplicate records."""
    if not checkpoints:
        return []
    if not isinstance(evidence, dict):
        return ["Semantic capture evidence missing"]
    fps = evidence.get("fps")
    if isinstance(fps, bool) or not isinstance(fps, int) or fps <= 0:
        return ["Invalid semantic evidence frame rate"]
    records = evidence.get("observations")
    if not isinstance(records, list):
        return ["Semantic observations missing"]
    def identity(cp):
        return (cp["scene_id"], cp["object_id"], cp["mark"])
    try:
        expected = {identity(cp): cp for cp in checkpoints}
        actual = {identity(r): r for r in records}
    except (TypeError, KeyError):
        return ["Malformed semantic observations"]
    if len(expected) != len(checkpoints) or len(actual) != len(records) or expected.keys() != actual.keys():
        return ["Semantic checkpoint coverage mismatch"]
    issues = []
    for key, cp in expected.items():
        record = actual[key]
        t = record.get("time_s")
        frame = record.get("frame")
        expected_frame = math.floor(cp["deadline_s"] * fps + 1e-7)
        if type(frame) is not int or frame != expected_frame or not isinstance(t, (int, float)) or not math.isclose(t, frame/fps, abs_tol=1e-7, rel_tol=0) or not cp["completed_at_s"] - 1e-5 <= t <= cp["deadline_s"] + 1e-5:
            issues.append(f"{key}: observation outside deadline window")
        issues.extend(f"{key}: {msg}" for msg in compare_observation(cp["expected"], record.get("observed")))
    return issues


def verify_plan_schedule(plan: Any, schedule: list[dict[str, Any]], timeline: Any = None) -> list[str]:
    """Require the same object, result mark, value and spoken timestamp as the frozen plan."""
    expected = {}
    for scene in plan.scenes:
        for event in scene.events:
            if event.end_anchor_mark:
                key = (scene.scene_id, event.target_id, event.end_anchor_mark)
                if key in expected:
                    return ["Duplicate semantic endpoint in lesson plan"]
                expected[key] = event.expected_end_param
    try:
        actual = {(cp["scene_id"], cp["object_id"], cp["mark"]): cp for cp in schedule}
    except (KeyError, TypeError):
        return ["Malformed semantic schedule"]
    if len(actual) != len(schedule) or actual.keys() != expected.keys():
        return ["Semantic schedule does not cover the exact frozen-plan contracts"]
    issues = []
    for key, value in expected.items():
        cp = actual[key]
        if cp.get("expected_param") != value:
            issues.append(f"{key}: compiled endpoint differs from frozen mathematical expectation")
        if timeline is not None:
            try:
                beat = timeline.by_id(key[0])
                mark = float(beat.marks[key[2]])
                if not math.isclose(mark, float(cp["deadline_s"]), abs_tol=1e-4, rel_tol=0):
                    issues.append(f"{key}: compiled deadline differs from aligned speech bookmark")
            except (KeyError, AttributeError, TypeError, ValueError):
                issues.append(f"{key}: aligned speech bookmark unavailable")
    return issues


def summarize_semantic_scope(plan: Any, schedule: list[dict[str, Any]] | None = None,
                             evidence: dict[str, Any] | None = None,
                             *, alignment_status: str = "not_evaluated") -> dict[str, Any]:
    """Expose what has and has not been contracted, without implying pixel QA.

    A passed endpoint alignment only certifies the declared endpoints. Static
    visual claims, unsupported state changes and uncontracted scenes remain
    visible as separate categories. This function also works at preview time.
    """
    state_ops = {"animate_param", "set_param", "iterate_states", "interpolate_values"}
    visual_kinds = SUPPORTED_KINDS | {"function_plot", "parametric_curve", "polygon",
                                    "vector", "circle", "data_series", "angle_arc",
                                    "projection", "equation", "matrix", "table"}
    rows = []
    declared = uncontracted = unsupported = 0
    for sc in plan.scenes:
        kinds = {o.id: o.kind for o in sc.objects}
        contracts = [e for e in sc.events if e.end_anchor_mark]
        state_events = [e for e in sc.events if e.op in state_ops and not e.end_anchor_mark]
        missing = [e.target_id for e in state_events if kinds.get(e.target_id) in SUPPORTED_KINDS]
        other = [e.target_id for e in state_events if kinds.get(e.target_id) not in SUPPORTED_KINDS]
        has_visual = any(k in visual_kinds for k in kinds.values())
        declared += len(contracts)
        uncontracted += len(missing)
        unsupported += len(other)
        status = ("contracted" if contracts else "uncontracted_visual" if has_visual else "not_applicable")
        rows.append({"scene_id":sc.scene_id,"status":status,"declared_endpoints":len(contracts),
                     "uncontracted_state_targets":missing,"unsupported_state_targets":other})
    observed = evidence.get("observations", []) if isinstance(evidence,dict) else []
    return {"declared_endpoints":declared,"scheduled_endpoints":len(schedule or []),
            "observed_records":len(observed) if isinstance(observed,list) else 0,
            "verified_endpoints":declared if alignment_status=="passed" and declared else 0,
            "alignment_status":alignment_status,
            "contracted_scenes":sum(r["status"]=="contracted" for r in rows),
            "uncontracted_visual_scenes":sum(r["status"]=="uncontracted_visual" for r in rows),
            "not_applicable_scenes":sum(r["status"]=="not_applicable" for r in rows),
            "uncontracted_state_events":uncontracted,"unsupported_state_events":unsupported,
            "scenes":rows,
            "scope":"Declared DOM endpoints only; not independent pixel or exhaustive pedagogical verification."}

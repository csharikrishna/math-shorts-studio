"""K-12 instructional plan models, math-narration verification, and claim builders."""

from __future__ import annotations

import math
import re
from typing import Any
from pydantic import BaseModel, Field

from studio.ai.expr import compile_expr
from studio.ai.scene_schema import SceneObject, SceneV3, StructuredClaim, SweepKeyframe, VideoPlanV3
from studio.education.capabilities import MathCapability
from studio.education.math_engine import (
    PracticeQuestion,
    WorkedExample,
    exact_coordinate_slope,
    exact_decimal_add,
    exact_definite_integral,
    exact_factors_multiples,
    exact_fraction_add,
    exact_fraction_equivalent,
    place_value_decompose,
    ratio_and_percentage_steps,
    right_triangle_trig,
    safe_numeric_from_sympy_str,
    solve_linear_equation_steps,
    solve_quadratic_steps,
)


class UnsupportedTopicError(ValueError):
    """Raised explicitly when a requested topic lacks a verified teaching capability or fails grade appropriateness."""

    def __init__(self, resolution: CapabilityResolution) -> None:
        self.resolution = resolution
        super().__init__(resolution.reason)


class InstructionalPlan(BaseModel):
    """Verified pedagogical blueprint generated before visual scene compilation."""

    requested_topic: str
    grade: int
    capability_id: str
    secondary_capability_ids: list[str] = Field(default_factory=list)
    instructional_actions: list[str] = Field(default_factory=list)
    learning_objectives: list[str]
    prerequisites: list[str]
    explanation_strategy: str
    visual_components: list[str]
    worked_example: WorkedExample
    practice_question: PracticeQuestion
    provider_used: str = "deterministic_capability_engine"
    fallback_used: bool = False
    topic_verified: bool = True
    grade_fit_warning: str = ""
    director_decision: dict[str, Any] = Field(default_factory=dict)
    provider_trace: list[dict[str, Any]] = Field(default_factory=list)


def verify_narration_preserves_math(
    narration_map: dict[str, str],
    original_scenes: list[SceneV3],
    worked: WorkedExample,
    question: PracticeQuestion,
) -> tuple[bool, list[str]]:
    """Programmatically verify AI narration preserves bookmarks, answers, and avoids raw dicts."""
    errs: list[str] = []

    def signature(text: str) -> list[str]:
        clean = re.sub(r"<bookmark\b[^>]*>", "", text).replace("−", "-")
        return re.findall(
            r"\d+(?:\.\d+)?|[+\-*/^=×÷%<>≤≥]|"
            r"\b(?:add(?:s|ed|ing)?|subtract(?:s|ed|ing)?|multiply|multiplied|"
            r"divide|divided|negative|positive|numerator|denominator|"
            r"opposite|adjacent|hypotenuse|sine|cosine|tangent|sin|cos|tan|"
            r"not|never|only)\b",
            clean.lower(),
        )

    for sc in original_scenes:
        cand = (narration_map.get(sc.scene_id) or "").strip()
        if not cand:
            errs.append(f"{sc.scene_id}: empty narration")
            continue
        if re.search(r"\[\s*\{|\{\s*['\"][a-zA-Z0-9_]+['\"]\s*:|TODO|placeholder", cand, re.IGNORECASE):
            errs.append(f"{sc.scene_id}: raw programming/placeholder syntax")
        req_marks = re.findall(r"<bookmark\b[^>]*>", sc.narration)
        if re.findall(r"<bookmark\b[^>]*>", cand) != req_marks:
            errs.append(f"{sc.scene_id}: bookmark order or occurrence changed")
        if any(ev.end_anchor_mark for ev in sc.events) and cand != sc.narration.strip():
            errs.append(f"{sc.scene_id}: contracted teaching narration must remain exact")
        if signature(cand) != signature(sc.narration):
            errs.append(f"{sc.scene_id}: numerical or mathematical token sequence changed")
        if sc.scene_id.startswith("s4_answer") and question.correct_answer not in cand:
            errs.append(f"{sc.scene_id}: missing verified answer {question.correct_answer}")
    return len(errs) == 0, errs


def _build_capability_claim(cap_id: str, worked: WorkedExample) -> StructuredClaim:
    p = worked.params
    if cap_id == "addition_concrete":
        a, b = p["a"], p["b"]
        return StructuredClaim(kind="function_equivalence", statement=f"{a} + {b} = {a + b}", expr=f"{a} + {b}", expected_expr=str(a + b))
    if cap_id == "subtraction_concrete":
        t, k = p["total"], p["take_away"]
        return StructuredClaim(kind="function_equivalence", statement=f"{t} - {k} = {t - k}", expr=f"{t} - {k}", expected_expr=str(t - k))
    if cap_id == "place_value":
        n = p["n"]
        t, o = n // 10, n % 10
        return StructuredClaim(kind="function_equivalence", statement=f"{t}*10 + {o} = {n}", expr=f"{t}*10 + {o}", expected_expr=str(n))
    if cap_id == "multiplication_array":
        r, c = p["rows"], p["cols"]
        return StructuredClaim(kind="function_equivalence", statement=f"{r} * {c} = {r * c}", expr=f"{r}*{c}", expected_expr=str(r * c))
    if cap_id == "division_sharing":
        tot, grp = p["total"], p["groups"]
        q, rem = divmod(tot, grp)
        return StructuredClaim(kind="function_equivalence", statement=f"{grp}*{q} + {rem} = {tot}", expr=f"{grp}*{q} + {rem}", expected_expr=str(tot))
    if cap_id == "factors_multiples":
        n = p["n"]
        d = exact_factors_multiples(n)["pairs"][-1]
        return StructuredClaim(kind="function_equivalence", statement=f"{d[0]}*{d[1]} = {n}", expr=f"{d[0]}*{d[1]}", expected_expr=str(n))
    if cap_id == "equivalent_fractions":
        nm, dn, fc = p["num"], p["den"], p["factor"]
        return StructuredClaim(kind="function_equivalence", statement=f"{nm}/{dn} = {nm*fc}/{dn*fc}", expr=f"{nm}/{dn}", expected_expr=f"({nm}*{fc})/({dn}*{fc})")
    if cap_id == "fraction_addition":
        an, ad, bn, bd = p["a_num"], p["a_den"], p["b_num"], p["b_den"]
        r = exact_fraction_add(an, ad, bn, bd)
        return StructuredClaim(kind="function_equivalence", statement=f"{an}/{ad} + {bn}/{bd} = {r['sum_simplified']}", expr=f"{an}/{ad} + {bn}/{bd}", expected_expr=r["sum_simplified"])
    if cap_id == "decimal_arithmetic":
        ah, bh = p["a_hundredths"], p["b_hundredths"]
        return StructuredClaim(kind="function_equivalence", statement=f"{ah}/100 + {bh}/100 = {ah+bh}/100", expr=f"{ah}/100 + {bh}/100", expected_expr=f"({ah}+{bh})/100")
    if cap_id == "integer_number_line":
        st, dl = p["start"], p["delta"]
        return StructuredClaim(kind="function_equivalence", statement=f"{st} + ({dl}) = {st + dl}", expr=f"{st} + ({dl})", expected_expr=str(st + dl))
    if cap_id == "ratios_percentages":
        pt, wh = p["part"], p["whole"]
        return StructuredClaim(kind="function_equivalence", statement=f"({pt}/{wh})*100", expr=f"100*({pt}/{wh})", expected_expr=str(100 * pt // wh) if (100 * pt) % wh == 0 else f"100*{pt}/{wh}")
    if cap_id == "area_perimeter":
        w, h = p["width"], p["height"]
        expression = f"2*({w}+{h})" if worked.objective_variant == "perimeter" else f"{w}*{h}"
        return StructuredClaim(kind="function_equivalence", statement=f"{expression}={worked.final_answer}", expr=expression, expected_expr=worked.final_answer)
    if cap_id == "exponents_powers":
        bs, ex = p["base"], p["exp"]
        return StructuredClaim(kind="function_equivalence", statement=f"{bs}**{ex}={bs**ex}", expr=f"{bs}**{ex}", expected_expr=str(bs**ex))
    if cap_id == "linear_equation":
        a, b, c, d = p["a"], p["b"], p["c"], p["d"]
        sol = solve_linear_equation_steps(a, b, c, d)["solution"]
        return StructuredClaim(kind="function_equivalence", statement=f"x={sol} solves {a}x+{b}={c}x+{d}", expr=f"{a}*({sol}) + {b}", expected_expr=f"{c}*({sol}) + {d}")
    if cap_id == "coordinate_points":
        r = exact_coordinate_slope(**p)
        return StructuredClaim(kind="function_equivalence", statement=f"slope=({p['y2']}-{p['y1']})/({p['x2']}-{p['x1']})", expr=f"({p['y2']}-({p['y1']}))/({p['x2']}-({p['x1']}))", expected_expr=r["slope"])
    if cap_id == "statistics_mean_median":
        vals = p["values"]
        ordered=sorted(vals)
        n=len(ordered)
        variant=worked.objective_variant or "median"
        if variant=="mean":
            expr=f"({'+'.join(str(v) for v in vals)})/{n}"
        elif variant=="range":
            expr=f"{ordered[-1]}-({ordered[0]})"
        else:
            expr=str(ordered[n//2]) if n%2 else f"({ordered[n//2-1]}+{ordered[n//2]})/2"
        return StructuredClaim(kind="function_equivalence", statement=f"{variant}={worked.final_answer}", expr=expr, expected_expr=worked.final_answer)
    if cap_id == "quadratic_equation":
        a, b, c = p["a"], p["b"], p["c"]
        r = solve_quadratic_steps(a, b, c)
        r0 = r["roots"][0]
        return StructuredClaim(kind="function_equivalence", statement=f"root {r0} solves {a}x^2+{b}x+{c}=0", expr=f"{a}*({r0})**2 + {b}*({r0}) + {c}", expected_expr="0")
    if cap_id == "right_triangle_trig":
        opp, adj = p["opp"], p["adj"]
        tr=right_triangle_trig(opp,adj)
        variant=worked.objective_variant or "sin"
        numerator=adj if variant=="cos" else opp
        denominator=adj if variant=="tan" else tr["hypotenuse"]
        return StructuredClaim(kind="function_equivalence", statement=f"{variant}(theta)={worked.final_answer}", expr=f"{numerator:g}/{denominator:g}", expected_expr=worked.final_answer)
    if cap_id == "definite_integral_area":
        ex, a_b, b_b = p["expr"], p["a"], p["b"]
        r = exact_definite_integral(ex, a_b, b_b)
        return StructuredClaim(kind="definite_integral_value", expr=ex.replace("^", "**"), a_bound=a_b, b_bound=b_b, expected_value=r["integral_numeric"], statement=f"integral({ex})={r['integral_exact_text']}")
    expr_py = str(p.get("expr", "x^2")).replace("^", "**")
    import sympy as _sp
    xsym = _sp.Symbol("x", real=True)
    from studio.education.safe_math import parse_school_expression
    deriv_s = str(_sp.diff(parse_school_expression(expr_py, variable=xsym), xsym))
    return StructuredClaim(kind="derivative_equality", statement=f"d/dx ({expr_py}) = {deriv_s}", expr=expr_py, expected_expr=deriv_s)


def _segment_sweep(oid: str, axes: str, start: list[float], end: list[float], role: str) -> SceneObject:
    """Reusable world-space line construction, with bounded intermediate states."""
    return SceneObject(id=oid, kind="line", persist=False, axes_id=axes,
        coords=start, end_coords=end, color_role=role, sweep_keyframes=[
            SweepKeyframe(param=i/8, u=i/8, vector_start=start,
                vector_end=[a+(b-a)*i/8 for a,b in zip(start,end)]) for i in range(9)
        ])


def _namespace_example_scene(scene: SceneV3, scene_id: str) -> SceneV3:
    """Copy an independent example and rebind its local object references."""
    result = scene.model_copy(deep=True)
    result.scene_id = scene_id
    ids = {obj.id: f"{scene_id}__{obj.id}" for obj in result.objects}
    for obj in result.objects:
        obj.id = ids[obj.id]
        if obj.axes_id:
            obj.axes_id = ids.get(obj.axes_id, obj.axes_id)
    for event in result.events:
        event.target_id = ids.get(event.target_id, event.target_id)
        if event.source_id:
            event.source_id = ids.get(event.source_id, event.source_id)
    for claim in result.claims:
        claim.object_ids = [ids.get(oid, oid) for oid in claim.object_ids]
        if claim.container_id:
            claim.container_id = ids.get(claim.container_id, claim.container_id)
    for entry in result.claim_ledger:
        entry.object_ids = [ids.get(oid, oid) for oid in entry.object_ids]
    for construction in result.constructions:
        construction.output_ids = [ids.get(oid, oid) for oid in construction.output_ids]
        if construction.source_id:
            construction.source_id = ids.get(construction.source_id, construction.source_id)
        if construction.params.axes_id:
            construction.params.axes_id = ids.get(construction.params.axes_id, construction.params.axes_id)
    return result


"""V4.4 Adaptable K-12 Instructional Director & Parameterized Visual Lesson Compiler."""

from __future__ import annotations

import math
import re
from typing import Any
from pydantic import BaseModel, Field

from studio.ai.expr import compile_expr
from studio.education.teaching_steps import linear_states
from studio.education.visual_progressions import sharing_states, row_counts, percent_model, midpoint_rectangles, sorting_states, median_indices
from studio.education.director import choose_directive, apply_directive
from studio.education.worked_inputs import validate_worked_inputs
from studio.education.objective_variants import select_variant
from studio.ai.scene_schema import (
    AnimationEvent,
    SceneObject,
    SceneV3,
    StructuredClaim,
    SweepKeyframe,
    VideoPlanV3,
)
from studio.ai.visual_intelligence import apply_visual_intelligence_and_fit
from studio.education.capabilities import (
    CapabilityResolution,
    MathCapability,
    resolve_topic_capability,
)
from studio.education.math_engine import (
    PracticeQuestion,
    WorkedExample,
    calculus_secant_to_tangent,
    exact_coordinate_slope,
    exact_decimal_add,
    exact_definite_integral,
    exact_factors_multiples,
    exact_fraction_add,
    exact_fraction_equivalent,
    exact_statistics_mean_median,
    generate_practice_question,
    generate_worked_example,
    place_value_decompose,
    ratio_and_percentage_steps,
    right_triangle_trig,
    safe_numeric_from_sympy_str,
    solve_linear_equation_steps,
    solve_quadratic_steps,
)
from studio.education.profiles import LessonRequest, LessonSpec, build_lesson_spec
from studio.providers.base import LLMProvider
from studio.repair import repair_scene_deterministically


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


def _build_hook_and_visual_scenes(
    cap_id: str,
    spec: LessonSpec,
    worked: WorkedExample,
    aspect: str,
) -> tuple[SceneV3, SceneV3]:
    """Build keyframe-animated visual intuition and worked demonstration scenes from verified parameters."""
    p = worked.params
    claim = _build_capability_claim(cap_id, worked)
    comp_split = "stacked_comparison" if aspect == "9:16" else "side_by_side_comparison"

    if cap_id == "addition_concrete":
        a, b = p["a"], p["b"]
        tot = a + b
        count_kfs = [SweepKeyframe(param=float(k), u=round((k-a) / max(1, b), 4), label=f"Count: {k}") for k in range(a, tot + 1)]
        hop_kfs = [SweepKeyframe(param=float(a + step), u=round(step / max(1, b), 4), label=f"{a} + {step} = {a + step}") for step in range(b + 1)]
        s1 = SceneV3(
            scene_id="s1_hook_visual",
            purpose=f"Concrete block groups for {a} + {b}",
                narration=(
                    f"Let us count carefully together: first count {a} blue blocks in the first group, one by one. "
                    f"<bookmark mark='add_b'/> Now count the {b} green blocks in the second group. Notice each block stands for one unit. How many blocks will we have altogether when we put both groups together?"
                ),
            composition=comp_split,  # type: ignore[arg-type]
            objects=[
                SceneObject(id="grp_a", kind="counting_group", persist=False, count=a, group_size=5, text="icon=block", panel_slot="left", color_role="primary", label=f"{a} blue blocks"),
                SceneObject(id="grp_b", kind="counting_group", persist=False, count=b, group_size=5, text="icon=block", panel_slot="right", color_role="success", label=f"{b} green blocks"),
            ],
            events=[
                AnimationEvent(op="create", target_id="grp_a"),
                AnimationEvent(op="create", target_id="grp_b", anchor_mark="add_b"),
                AnimationEvent(op="scale", target_id="grp_b", scale_factor=1.08),
            ],
            claims=[claim],
        )
        s2 = SceneV3(
            scene_id="s2_worked_demo",
            purpose=f"Combine blocks and count to {tot}",
            narration=(
                f"Now let us join all the blocks into one big group and hop along our number line! "
                f"Begin at {a}. <bookmark mark='combine'/> Count forward {b} careful steps. <bookmark mark='combined'/> We land on {tot}: {a} + {b} = {tot}."
            ),
            composition=comp_split,  # type: ignore[arg-type]
            objects=[
                SceneObject(id="grp_sum", kind="counting_group", persist=False, count=tot, group_size=5, text="icon=block", panel_slot="left", color_role="success", label=f"{a} + {b} = {tot}", sweep_keyframes=count_kfs),
                SceneObject(id="nl_sum", kind="number_line", persist=False, x_range=[0.0, float(max(10, tot + 2))], panel_slot="right", color_role="primary", label=f"Jump +{b} to {tot}", sweep_keyframes=hop_kfs),
            ],
            events=[
                AnimationEvent(op="animate_param", target_id="grp_sum", param_range=[0.0, 1.0], anchor_mark="combine", end_anchor_mark="combined", expected_end_param=tot),
                AnimationEvent(op="animate_param", target_id="nl_sum", param_range=[0.0, 1.0], anchor_mark="combine", end_anchor_mark="combined", expected_end_param=tot),
            ],
        )
        return s1, s2

    if cap_id == "subtraction_concrete":
        tot, ta = p["total"], p["take_away"]
        rem = tot - ta
        sub_kfs = [SweepKeyframe(param=float(tot - step), u=round(step / max(1, ta), 4), label=f"Left: {tot - step}") for step in range(ta + 1)]
        hop_kfs = [SweepKeyframe(param=float(tot - step), u=round(step / max(1, ta), 4), label=f"{tot} - {step} = {tot - step}") for step in range(ta + 1)]
        s1 = SceneV3(
            scene_id="s1_hook_visual",
            purpose=f"Start with {tot} blocks and remove {ta}",
            narration=f"Start with {tot} blocks. <bookmark mark='sub_step'/> As we take away {ta} blocks one at a time, watch how many stay lit. <bookmark mark='sub_done'/> {rem} blocks remain.",
            composition=comp_split,  # type: ignore[arg-type]
            objects=[
                SceneObject(id="sub_grp", kind="counting_group", persist=False, count=tot, group_size=5, text="icon=block", panel_slot="left", color_role="primary", label=f"{tot} blocks", sweep_keyframes=sub_kfs),
                SceneObject(id="sub_nl", kind="number_line", persist=False, x_range=[0.0, float(max(12, tot + 2))], panel_slot="right", color_role="secondary", label=f"Step back {ta}", sweep_keyframes=hop_kfs),
            ],
            events=[
                AnimationEvent(op="animate_param", target_id="sub_grp", param_range=[0.0, 1.0], anchor_mark="sub_step", end_anchor_mark="sub_done", expected_end_param=rem),
                AnimationEvent(op="animate_param", target_id="sub_nl", param_range=[0.0, 1.0], anchor_mark="sub_step", end_anchor_mark="sub_done", expected_end_param=rem),
            ],
            claims=[claim],
        )
        s2 = SceneV3(
            scene_id="s2_worked_demo",
            purpose=f"Verify {tot} - {ta} = {rem}",
            narration=f"Count the initial {tot} objects. <bookmark mark='sub_step'/> Take away {ta} one by one. <bookmark mark='sub_done'/> We have {rem} left. Check: {rem} plus {ta} equals {tot}.",
            composition="centered_focus",
            objects=[SceneObject(id="sub_card", kind="concept_card", persist=False, label=worked.problem, steps_list=worked.steps, color_role="primary")],
            events=[AnimationEvent(op="reveal", target_id="sub_card"), AnimationEvent(op="scale", target_id="sub_card", anchor_mark="steps", scale_factor=1.06)],
        )
        return s1, s2

    if cap_id == "place_value":
        n = p["n"]
        pv = place_value_decompose(n)
        s1 = SceneV3(
            scene_id="s1_hook_visual",
            purpose=f"Bundle {n} into {pv['tens']} tens and {pv['ones']} ones",
            narration=f"To understand {n}, bundle every 10 blocks into full tens bars! <bookmark mark='show_pv'/> We have {pv['tens']} tens making {pv['tens']*10}, plus {pv['ones']} single ones.",
            composition=comp_split,  # type: ignore[arg-type]
            objects=[
                SceneObject(id="pv_tens", kind="array_grid", persist=False, rows=pv["tens"], cols=10, count=pv["tens"] * 10, panel_slot="left", color_role="primary", label=f"{pv['tens']} Tens = {pv['tens']*10}"),
                SceneObject(id="pv_ones", kind="counting_group", persist=False, count=pv["ones"], group_size=5, text="icon=block", panel_slot="right", color_role="secondary", label=f"{pv['ones']} Ones = {pv['ones']}"),
            ],
            events=[AnimationEvent(op="create", target_id="pv_tens"), AnimationEvent(op="create", target_id="pv_ones", anchor_mark="show_pv"), AnimationEvent(op="scale", target_id="pv_tens", scale_factor=1.06)],
            claims=[claim],
        )
        s2 = SceneV3(
            scene_id="s2_worked_demo",
            purpose=f"Expanded place value {pv['expanded']}",
            narration=f"<bookmark mark='steps'/> {' '.join(worked.steps)}",
            composition="centered_focus",
            objects=[SceneObject(id="pv_card", kind="concept_card", persist=False, label=f"Place Value of {n}", steps_list=worked.steps, color_role="primary")],
            events=[AnimationEvent(op="reveal", target_id="pv_card"), AnimationEvent(op="scale", target_id="pv_card", anchor_mark="steps", scale_factor=1.06)],
        )
        return s1, s2

    if cap_id == "division_sharing":
        total, groups = p["total"], p["groups"]
        states = sharing_states(total, groups)
        q, rem = divmod(total, groups)
        def sharing_scene(sid: str, narration: str) -> SceneV3:
            return SceneV3(
                scene_id=sid, purpose="Equal groups and leftover items",
                narration=narration, composition=comp_split,
                objects=[
                    SceneObject(id="sharing_grid", kind="array_grid", persist=False, rows=groups, cols=q,
                        count=groups*q, panel_slot="left", color_role="success", label="Distributed items",
                        sweep_keyframes=[SweepKeyframe(param=float(st.distributed),u=st.groups_filled/groups,
                            label=f"Shared: {st.distributed} of {total}") for st in states]),
                    SceneObject(id="sharing_pool", kind="counting_group", persist=False, count=total,
                        group_size=6, text="icon=block", panel_slot="right", color_role="primary", label="Unshared items",
                        sweep_keyframes=[SweepKeyframe(param=float(st.remaining),u=st.groups_filled/groups,
                            label=f"Unshared: {st.remaining}") for st in states]),
                ],
                events=[
                    AnimationEvent(op="animate_param",target_id="sharing_grid",param_range=[0,1],
                        anchor_mark="share",end_anchor_mark="shared",expected_end_param=groups*q),
                    AnimationEvent(op="animate_param",target_id="sharing_pool",param_range=[0,1],
                        anchor_mark="share",end_anchor_mark="shared",expected_end_param=rem),
                ], claims=[claim],
            )
        hook = sharing_scene("s1_hook_visual",
            f"We have {total} items to distribute into {groups} equal groups. <bookmark mark='share'/> Fill each group with {q} items, taking them from the unshared pool. <bookmark mark='shared'/> Each group has {q}, and {rem} items remain.")
        demo = sharing_scene("s2_worked_demo",
            f"Check that no items disappear. <bookmark mark='share'/> Fill {groups} groups with {q} items each. <bookmark mark='shared'/> We distributed {groups*q} items and have {rem} left. {groups} times {q} plus {rem} equals {total}.")
        return hook, _namespace_example_scene(demo, "s2_worked_demo")

    if cap_id in ("multiplication_array", "factors_multiples", "area_perimeter"):
        if cap_id == "multiplication_array":
            rows, cols = p["rows"], p["cols"]
            lbl_arr = f"{rows} rows x {cols} = {rows * cols}"
        elif cap_id == "area_perimeter":
            cols, rows = p["width"], p["height"]
            lbl_arr = f"{cols} x {rows}: Area = {cols * rows}, Perim = {2*(cols+rows)}"
        elif cap_id == "factors_multiples":
            pair = exact_factors_multiples(p["n"])["pairs"][-1]
            rows, cols = pair[0], pair[1]
            lbl_arr = f"{rows} x {cols} = {p['n']}"
        else:
            raise ValueError("Unexpected rectangular array capability")
        counts = row_counts(rows, cols)
        grid_kfs = [SweepKeyframe(param=float(n), u=i/rows, label=f"{i} rows: {n} squares") for i,n in enumerate(counts)]
        s1 = SceneV3(
            scene_id="s1_hook_visual",
            purpose=f"Construct rectangular array {rows}x{cols}",
            narration=f"Look at a rectangle with {rows} rows and {cols} columns. <bookmark mark='show_arr'/> Fill one row at a time, adding {cols} unit squares with each row. <bookmark mark='arr_ready'/> There are {rows*cols} unit squares in all.",
            composition="centered_focus",
            objects=[SceneObject(id="arr_main", kind="array_grid", persist=False, rows=rows, cols=cols, count=rows * cols, color_role="primary", label=lbl_arr, sweep_keyframes=grid_kfs)],
            events=[AnimationEvent(op="create", target_id="arr_main"), AnimationEvent(op="animate_param", target_id="arr_main", anchor_mark="show_arr", end_anchor_mark="arr_ready", expected_end_param=rows*cols, param_range=[0,1])],
            claims=[claim],
        )
        if cap_id == "area_perimeter" and worked.objective_variant == "perimeter":
            corners = [[0.,0.],[float(cols),0.],[float(cols),float(rows)],[0.,float(rows)],[0.,0.]]
            boundary = [_segment_sweep(f"perim_side_{i}","perim_ax",corners[i],corners[i+1],
                                       "primary" if i%2==0 else "highlight") for i in range(4)]
            nar = ["Perimeter measures the distance around the rectangle, not the area inside."]
            evs = [AnimationEvent(op="create",target_id="perim_ax")] + [AnimationEvent(op="create",target_id=o.id) for o in boundary]
            running=0
            for i,o in enumerate(boundary):
                side=cols if i%2==0 else rows
                running+=side
                nar.append(f"<bookmark mark='side_{i}_start'/> Trace side {i+1}, with length {side} units. <bookmark mark='side_{i}_ready'/> The total so far is {running} units.")
                evs.append(AnimationEvent(op="animate_param",target_id=o.id,anchor_mark=f"side_{i}_start",
                    end_anchor_mark=f"side_{i}_ready",expected_end_param=1,param_range=[0,1]))
            nar.append(f"The complete boundary measures {running} units.")
            s1=SceneV3(scene_id="s1_hook_visual",purpose="Construct the perimeter from its four sides",
                narration=" ".join(nar),composition="centered_focus",objects=[
                    SceneObject(id="perim_ax",kind="axes",persist=False,equal_aspect=True,
                        x_range=[-.8,cols+.8],y_range=[-.8,rows+.8],x_label=f"Width = {cols}",y_label=f"Height = {rows}"),
                    *boundary],events=evs,claims=[claim])
        s2_claims: list[StructuredClaim] = []
        if cap_id == "area_perimeter":
            s2_claims = [StructuredClaim(kind="area_equality", object_ids=["arr_poly_chk"], container_id="arr_poly_chk", statement=f"Rectangle {cols}x{rows} has area {cols*rows}")]
        s2 = SceneV3(
            scene_id="s2_worked_demo",
            purpose=worked.problem,
            narration=f"<bookmark mark='steps'/> {' '.join(worked.steps)} Total answer: {worked.final_answer}.",
            composition=comp_split,  # type: ignore[arg-type]
            objects=[
                SceneObject(id="arr_side", kind="array_grid", persist=False, rows=rows, cols=cols, count=rows * cols, panel_slot="left", color_role="secondary", label=lbl_arr),
                SceneObject(id="arr_card", kind="concept_card", persist=False, panel_slot="right", label=worked.problem, steps_list=worked.steps + [f"Answer: {worked.final_answer}"], color_role="primary"),
            ],
            events=[AnimationEvent(op="create", target_id="arr_side"), AnimationEvent(op="reveal", target_id="arr_card", anchor_mark="steps")],
            claims=s2_claims,
        )
        if cap_id == "area_perimeter":
            # Keep polygon bound in hidden/axesless coordinates or use safe wording unless poly is on axes; here put arr_poly_chk inside an axes or avoid hidden card-only mismatch
            s2.objects = [
                SceneObject(id="arr_ax_chk", kind="axes", persist=False, equal_aspect=True, x_range=[-0.5, float(cols) + 0.8], y_range=[-0.5, float(rows) + 0.8], x_label="Width", y_label="Height", panel_slot="left", color_role="secondary"),
                SceneObject(id="arr_poly_chk", kind="polygon", persist=False, vertices=[[0.0, 0.0], [float(cols), 0.0], [float(cols), float(rows)], [0.0, float(rows)]], axes_id="arr_ax_chk", color_role="primary", label=lbl_arr),
                SceneObject(id="arr_card", kind="concept_card", persist=False, panel_slot="right", label=worked.problem, steps_list=worked.steps + [f"Answer: {worked.final_answer}"], color_role="primary"),
            ]
            s2.events = [AnimationEvent(op="create", target_id="arr_ax_chk"), AnimationEvent(op="draw", target_id="arr_poly_chk"), AnimationEvent(op="reveal", target_id="arr_card", anchor_mark="steps")]
        if cap_id == "factors_multiples":
            pairs = exact_factors_multiples(p["n"])["pairs"]
            r2,c2 = pairs[0]
            s2.objects[0].rows = r2
            s2.objects[0].cols = c2
            s2.objects[0].count = r2*c2
            s2.objects[0].label = f"{r2} x {c2} = {p['n']}"
        return s1, s2

    if cap_id == "equivalent_fractions":
        nm, dn, fc = p["num"], p["den"], p["factor"]
        eq = exact_fraction_equivalent(nm, dn, fc)
        sub_kfs = [
            SweepKeyframe(param=1.0, u=0.0, label=f"Start: {nm}/{dn}"),
            SweepKeyframe(param=float(fc), u=0.6, label=f"Subdivide x{fc}: {nm}/{dn} = {eq['equivalent']}"),
            SweepKeyframe(param=float(fc), u=1.0, label=f"{nm}/{dn} = {eq['equivalent']}"),
        ]
        s1 = SceneV3(
            scene_id="s1_hook_visual",
            purpose=f"Continuous subdivision from {nm}/{dn} to {eq['equivalent']}",
            narration=f"Watch the fraction bar and circle for {nm}/{dn}. <bookmark mark='subdivide'/> As we subdivide each piece into {fc} smaller equal pieces, the shaded amount stays identical. <bookmark mark='subdivided'/> Now we have {eq['equivalent']}!",
            composition=comp_split,  # type: ignore[arg-type]
            objects=[
                SceneObject(id="ef_bar", kind="fraction_bar", persist=False, numerator=nm, denominator=dn, subdivisions=1, panel_slot="left", color_role="primary", label=f"{nm}/{dn}", sweep_keyframes=sub_kfs),
                SceneObject(id="ef_circ", kind="fraction_circle", persist=False, numerator=nm, denominator=dn, subdivisions=1, panel_slot="right", color_role="secondary", label=f"{nm}/{dn}", sweep_keyframes=sub_kfs),
            ],
            events=[
                AnimationEvent(op="animate_param", target_id="ef_bar", param_range=[0.0, 1.0], anchor_mark="subdivide", end_anchor_mark="subdivided", expected_end_param=fc),
                AnimationEvent(op="animate_param", target_id="ef_circ", param_range=[0.0, 1.0], anchor_mark="subdivide", end_anchor_mark="subdivided", expected_end_param=fc),
            ],
            claims=[claim],
        )
        s2 = SceneV3(
            scene_id="s2_worked_demo",
            purpose="Verify equivalent fraction rule",
            narration=f"The value stays fixed when we split equal parts. <bookmark mark='subdivide'/> Multiply numerator and denominator by {fc}. <bookmark mark='subdivided'/> {nm}/{dn} equals {eq['equivalent']}.",
            composition="centered_focus",
            objects=[SceneObject(id="ef_card", kind="concept_card", persist=False, label=f"Equivalent Rule: {nm}/{dn} = {eq['equivalent']}", steps_list=worked.steps, color_role="highlight")],
            events=[AnimationEvent(op="reveal", target_id="ef_card"), AnimationEvent(op="scale", target_id="ef_card", anchor_mark="steps", scale_factor=1.06)],
        )
        return s1, s2

    if cap_id == "fraction_addition":
        an, ad, bn, bd = p["a_num"], p["a_den"], p["b_num"], p["b_den"]
        fa = exact_fraction_add(an, ad, bn, bd)
        sub_a = [SweepKeyframe(param=1.0, u=0.0, label=f"{an}/{ad}"), SweepKeyframe(param=float(fa["lcd"] // ad), u=0.65, label=f"{an}/{ad} = {fa['eq_a']}"), SweepKeyframe(param=float(fa["lcd"] // ad), u=1.0, label=f"{fa['eq_a']}")]
        sub_b = [SweepKeyframe(param=1.0, u=0.0, label=f"{bn}/{bd}"), SweepKeyframe(param=float(fa["lcd"] // bd), u=0.65, label=f"{bn}/{bd} = {fa['eq_b']}"), SweepKeyframe(param=float(fa["lcd"] // bd), u=1.0, label=f"{fa['eq_b']}")]
        sum_n = int(fa["sum_unsimplified"].split("/")[0])
        first_n = int(fa["eq_a"].split("/")[0])
        add_n = sum_n - first_n
        sum_kfs = [SweepKeyframe(param=float(n), u=(n-first_n)/max(1, add_n), label=f"Filled: {n}/{fa['lcd']}") for n in range(first_n, sum_n+1)]
        s1 = SceneV3(
            scene_id="s1_hook_visual",
            purpose=f"Subdivide {an}/{ad} and {bn}/{bd} to common denominator {fa['lcd']}",
            narration=f"We want to add {an}/{ad} and {bn}/{bd}. <bookmark mark='subdivide'/> Watch both bars subdivide into matching {fa['lcd']}-part units. <bookmark mark='subdivided'/> The fractions are {fa['eq_a']} and {fa['eq_b']}.",
            composition=comp_split,  # type: ignore[arg-type]
            objects=[
                SceneObject(id="fa_1", kind="fraction_bar", persist=False, numerator=an, denominator=ad, subdivisions=1, panel_slot="left", color_role="primary", label=f"{an}/{ad}", sweep_keyframes=sub_a),
                SceneObject(id="fa_2", kind="fraction_bar", persist=False, numerator=bn, denominator=bd, subdivisions=1, panel_slot="right", color_role="secondary", label=f"{bn}/{bd}", sweep_keyframes=sub_b),
            ],
            events=[
                AnimationEvent(op="animate_param", target_id="fa_1", param_range=[0.0, 1.0], anchor_mark="subdivide", end_anchor_mark="subdivided", expected_end_param=fa["lcd"] // ad),
                AnimationEvent(op="animate_param", target_id="fa_2", param_range=[0.0, 1.0], anchor_mark="subdivide", end_anchor_mark="subdivided", expected_end_param=fa["lcd"] // bd),
            ],
            claims=[claim],
        )
        s2 = SceneV3(
            scene_id="s2_worked_demo",
            purpose=f"Combine pieces to {fa['sum_simplified']}",
            narration=f"Start with {fa['eq_a']}. Each piece is one of {fa['lcd']} equal parts. <bookmark mark='combine_parts'/> Add {add_n} more equal pieces. <bookmark mark='sum_ready'/> The filled amount is {fa['sum_unsimplified']}, which simplifies to {fa['sum_simplified']}.",
            composition="stacked_comparison",
            objects=[
                SceneObject(id="fa_sum_bar", kind="fraction_bar", persist=False, numerator=sum_n, denominator=fa["lcd"], sweep_mode="fill_count", sweep_keyframes=sum_kfs, panel_slot="top", color_role="success", label=f"Combined: {fa['sum_unsimplified']} = {fa['sum_simplified']}"),
                SceneObject(id="fa_card", kind="concept_card", persist=False, panel_slot="bottom", label=f"{an}/{ad} + {bn}/{bd} = {fa['sum_simplified']}", steps_list=worked.steps, color_role="primary"),
            ],
            events=[AnimationEvent(op="create", target_id="fa_sum_bar"), AnimationEvent(op="animate_param", target_id="fa_sum_bar", param_range=[0.0, 1.0], anchor_mark="combine_parts", end_anchor_mark="sum_ready", expected_end_param=sum_n), AnimationEvent(op="reveal", target_id="fa_card", anchor_mark="sum_ready")],
        )
        return s1, s2

    if cap_id == "decimal_arithmetic":
        ah, bh = p["a_hundredths"], p["b_hundredths"]
        dc = exact_decimal_add(ah, bh)
        if not 0 <= ah <= ah + bh <= 100:
            raise ValueError("Hundredths grid addition currently represents at most one whole.")
        counts = [ah] + list(range(ah+10, ah+bh, 10)) + ([ah+bh] if bh else [])
        kfs = [SweepKeyframe(param=float(n), u=i/max(1,len(counts)-1),
                             label=f"{n}/100 = {n/100:g}") for i,n in enumerate(counts)]
        s1 = SceneV3(
            scene_id="s1_hook_visual",
            purpose=f"Hundredths grid addition: {dc['a_dec']} + {dc['b_dec']}",
            narration=f"One whole has 100 hundredths. Begin with {ah} shaded cells. <bookmark mark='dec_grid'/> Add {bh} hundredths to the same grid. <bookmark mark='dec_total'/> Now {ah+bh} cells are shaded, or {dc['sum_dec']}.",
            composition="centered_focus",
            objects=[SceneObject(id="dec_g1", kind="array_grid", persist=False, rows=10, cols=10,
                                 count=ah+bh, sweep_keyframes=kfs, color_role="primary", label="Hundredths grid")],
            events=[AnimationEvent(op="create", target_id="dec_g1"),
                    AnimationEvent(op="animate_param", target_id="dec_g1", param_range=[0.0, 1.0],
                                   anchor_mark="dec_grid", end_anchor_mark="dec_total", expected_end_param=ah+bh)],
            claims=[claim],
        )
        s2 = SceneV3(
            scene_id="s2_worked_demo",
            purpose="Decimal addition steps",
            narration=f"Both decimals use hundredths. Start with {dc['a_dec']}. <bookmark mark='dec_grid'/> Add {dc['b_dec']} as {bh} more hundredths. <bookmark mark='dec_total'/> The total is {dc['sum_dec']}; the decimal point stays in the same place.",
            composition="centered_focus",
            objects=[SceneObject(id="dec_card", kind="concept_card", persist=False, label=worked.problem, steps_list=worked.steps, color_role="primary")],
            events=[AnimationEvent(op="reveal", target_id="dec_card")],
        )
        return s1, s2

    if cap_id == "integer_number_line":
        st, dl = p["start"], p["delta"]
        res = st + dl
        sgn = 1 if dl >= 0 else -1
        hop_kfs = [SweepKeyframe(param=float(st + sgn * step), u=round(step / max(1, abs(dl)), 4), label=f"Pos: {st + sgn * step}") for step in range(abs(dl) + 1)]
        s1 = SceneV3(
            scene_id="s1_hook_visual",
            purpose="Animated number-line integer jump",
            narration=f"Locate {st} relative to zero. Positive additions move right and negative additions move left. <bookmark mark='show_nl'/> Move {abs(dl)} units {'right' if dl >= 0 else 'left'}. <bookmark mark='reach_nl'/> Land on {res}.",
            composition="centered_focus",
            objects=[SceneObject(id="int_nl", kind="number_line", persist=False, x_range=[float(min(-10, st-1, res-1)), float(max(10, st+1, res+1))], color_role="secondary", label=f"Start {st}, move {dl:+d} -> {res}", sweep_keyframes=hop_kfs)],
            events=[AnimationEvent(op="animate_param", target_id="int_nl", param_range=[0.0, 1.0], anchor_mark="show_nl", end_anchor_mark="reach_nl", expected_end_param=res)],
            claims=[claim],
        )
        s2 = SceneV3(
            scene_id="s2_worked_demo",
            purpose=f"Directed jump ({st}) + ({dl}) = {res}",
            narration=f"Start at {st}. <bookmark mark='show_nl'/> Move {abs(dl)} units {'right' if dl >= 0 else 'left'}. <bookmark mark='reach_nl'/> Land on {res}. The direction tells us which way to add.",
            composition="centered_focus",
            objects=[SceneObject(id="int_card", kind="concept_card", persist=False, label=worked.problem, steps_list=worked.steps, color_role="primary")],
            events=[AnimationEvent(op="reveal", target_id="int_card"), AnimationEvent(op="scale", target_id="int_card", anchor_mark="steps", scale_factor=1.06)],
        )
        return s1, s2

    if cap_id in ("ratios_percentages", "statistics_mean_median", "exponents_powers"):
        if cap_id == "ratios_percentages":
            pt, wh = p["part"], p["whole"]
            rp = ratio_and_percentage_steps(pt, wh)
            pct, cells = percent_model(pt, wh)
            obj_l = SceneObject(id="rp_fraction", kind="fraction_bar", persist=False, numerator=pt, denominator=wh, panel_slot="left", color_role="primary", label=f"{pt}/{wh} of the whole", sweep_mode="fill_count", sweep_keyframes=[SweepKeyframe(param=0,u=0,label=f"0/{wh}"),SweepKeyframe(param=float(pt),u=1,label=f"{pt}/{wh} of the whole")])
            if cells is not None:
                obj_r = SceneObject(id="rp_grid", kind="array_grid", persist=False, rows=10, cols=10, count=cells, panel_slot="right", color_role="secondary", label=f"{cells} out of 100 = {rp['percent']}", sweep_keyframes=[SweepKeyframe(param=0,u=0,label="0 of 100"),SweepKeyframe(param=float(cells),u=1,label=f"{cells} out of 100 = {rp['percent']}")])
                nar1 = f"Compare two representations of the same whole. <bookmark mark='show_ratio'/> Shade {pt} of {wh} parts and the corresponding hundred squares. <bookmark mark='ratio_ready'/> Exactly {cells} out of 100 are shaded, or {rp['percent']}."
            else:
                obj_r = SceneObject(id="rp_exact", kind="concept_card", persist=False, panel_slot="right", color_role="secondary", label="Convert to percent", steps_list=rp["steps"])
                nar1 = f"Start with an empty fraction bar. <bookmark mark='show_ratio'/> Shade {pt} of its {wh} equal parts. <bookmark mark='ratio_ready'/> Multiply the shaded fraction by 100 to get {rp['percent']}. A whole-cell hundred grid cannot show this value exactly."
        elif cap_id == "statistics_mean_median":
            vals = p["values"]
            st_r = exact_statistics_mean_median(vals)
            states = sorting_states(vals)
            if len(states) == 1:
                states.append(list(states[0]))
            last = len(states)-1
            mids = median_indices(len(vals))
            avg = sum(vals) / len(vals)
            range_goal = worked.objective_variant == "range"
            sort_u, median_u, mean_u = (.4,.6,.8) if range_goal else (.5,.75,1.)
            keys = [SweepKeyframe(param=i, u=sort_u*i/last, bar_values=state, bar_highlight_indices=[])
                    for i, state in enumerate(states)]
            keys.extend([
                SweepKeyframe(param=last+1, u=median_u, bar_values=states[-1], bar_highlight_indices=mids),
                SweepKeyframe(param=last+2, u=mean_u, bar_values=states[-1], bar_highlight_indices=mids,
                              bar_reference_value=avg, bar_reference_label=f"Mean = {st_r['mean']}"),
            ])
            if range_goal:
                keys.append(SweepKeyframe(param=last+3,u=1,bar_values=states[-1],bar_highlight_indices=[0,len(vals)-1]))
            obj_l = SceneObject(id="st_bars", kind="bar_chart", persist=False, values=vals,
                bar_labels=[str(i+1) for i in range(len(vals))], panel_slot="left",
                color_role="primary", label="Data positions", sweep_keyframes=keys)
            obj_r = SceneObject(id="st_info", kind="concept_card", persist=False, panel_slot="right",
                label="Data summaries", steps_list=[f"Sorted: {st_r['sorted']}",
                f"Median = {st_r['median']}", f"Mean = {st_r['mean']}"] + ([f"Range = {st_r['range']}"] if range_goal else []),
                step_anchor_marks=["sorted_ready","median_ready","mean_ready"] + (["range_ready"] if range_goal else []), color_role="secondary")
            sort_instruction = ("The data is already sorted; check the ordering." if vals == sorted(vals)
                                else "Swap out-of-order neighboring values until they are in ascending order.")
            nar1 = (f"Look at the original data in order. <bookmark mark='show_ratio'/> {sort_instruction} "
                    f"<bookmark mark='sorted_ready'/> The values are now sorted. "
                    f"<bookmark mark='median_start'/> Highlight the middle position or positions. "
                    f"<bookmark mark='median_ready'/> The median is {st_r['median']}. "
                    f"<bookmark mark='mean_start'/> Divide the sum by the number of measurements to locate the average level. "
                    f"<bookmark mark='mean_ready'/> The dashed line represents mean {st_r['mean']}.")
            if len(vals)%2==0:
                nar1=nar1.replace(f"The median is {st_r['median']}.", f"Average the two middle values {states[-1][mids[0]]} and {states[-1][mids[1]]}; the median is {st_r['median']}.")
            if range_goal:
                nar1 += f" <bookmark mark='range_start'/> Highlight the minimum and maximum values. <bookmark mark='range_ready'/> The range is {max(vals)} minus {min(vals)}, or {st_r['range']}."
        else:
            bs, ex = p["base"], p["exp"]
            bars = [float(bs**k) for k in range(1, ex + 1)]
            obj_l = SceneObject(id="ex_bars", kind="bar_chart", persist=False, values=bars, bar_labels=[f"{bs}^{k}" for k in range(1, ex + 1)], panel_slot="left", color_role="primary", label=f"Powers of {bs}", sweep_keyframes=[SweepKeyframe(param=float(i),u=i/ex,bar_values=bars[:i]+[0.0]*(ex-i)) for i in range(ex+1)])
            obj_r = SceneObject(id="ex_info", kind="concept_card", persist=False, panel_slot="right", label=f"Evaluating {bs}^{ex}", steps_list=worked.steps, color_role="highlight")
            nar1 = f"Each step multiplies by {bs} again. <bookmark mark='show_ratio'/> Build the powers in order, multiplying the previous value by {bs} each time. <bookmark mark='powers_ready'/> The final power is {bs**ex}."
        s1 = SceneV3(
            scene_id="s1_hook_visual",
            purpose=worked.problem,
            narration=nar1,
            composition=comp_split,  # type: ignore[arg-type]
            objects=[obj_l, obj_r],
            events=[AnimationEvent(op="create", target_id=obj_l.id), AnimationEvent(op="reveal", target_id=obj_r.id, anchor_mark="show_ratio"), AnimationEvent(op="scale", target_id=obj_l.id, scale_factor=1.06)],
            claims=[claim],
        )
        if cap_id == "ratios_percentages":
            s1.events = [AnimationEvent(op="animate_param",target_id=obj_l.id,param_range=[0,1],anchor_mark="show_ratio",end_anchor_mark="ratio_ready",expected_end_param=pt)]
            if cells is not None:
                s1.events.append(AnimationEvent(op="animate_param",target_id=obj_r.id,param_range=[0,1],anchor_mark="show_ratio",end_anchor_mark="ratio_ready",expected_end_param=cells))
            else:
                s1.events.append(AnimationEvent(op="reveal",target_id=obj_r.id,anchor_mark="ratio_ready"))
        if cap_id == "statistics_mean_median":
            s1.events = [
                AnimationEvent(op="create", target_id=obj_l.id),
                AnimationEvent(op="animate_param", target_id=obj_l.id, anchor_mark="show_ratio",
                    end_anchor_mark="sorted_ready", expected_end_param=last, param_range=[0,sort_u]),
                AnimationEvent(op="reveal", target_id=obj_r.id, anchor_mark="sorted_ready"),
                AnimationEvent(op="animate_param", target_id=obj_l.id, anchor_mark="median_start",
                    end_anchor_mark="median_ready", expected_end_param=last+1, param_range=[sort_u,median_u]),
                AnimationEvent(op="animate_param", target_id=obj_l.id, anchor_mark="mean_start",
                    end_anchor_mark="mean_ready", expected_end_param=last+2, param_range=[median_u,mean_u]),
            ]
            if range_goal:
                s1.events.append(AnimationEvent(op="animate_param",target_id=obj_l.id,anchor_mark="range_start",
                    end_anchor_mark="range_ready",expected_end_param=last+3,param_range=[mean_u,1]))
        if cap_id == "exponents_powers":
            s1.events = [AnimationEvent(op="animate_param",target_id=obj_l.id,param_range=[0,1],anchor_mark="show_ratio",end_anchor_mark="powers_ready",expected_end_param=ex), AnimationEvent(op="reveal",target_id=obj_r.id,anchor_mark="powers_ready")]
        s2 = SceneV3(
            scene_id="s2_worked_demo",
            purpose=f"Step-by-step check: {worked.final_answer}",
            narration=f"<bookmark mark='steps'/> {' '.join(worked.steps)} Verified result: {worked.final_answer}.",
            composition="centered_focus",
            objects=[SceneObject(id="rp_card", kind="concept_card", persist=False, label=worked.problem, steps_list=worked.steps + [f"Answer: {worked.final_answer}"], color_role="primary")],
            events=[AnimationEvent(op="reveal", target_id="rp_card"), AnimationEvent(op="scale", target_id="rp_card", anchor_mark="steps", scale_factor=1.06)],
        )
        return s1, s2

    if cap_id == "linear_equation":
        a, b, c, d = p["a"], p["b"], p["c"], p["d"]
        states = linear_states(a, b, c, d)
        first = states[0]
        final = states[-1]
        s1 = SceneV3(
            scene_id="s1_hook_visual",
            purpose="Understand equation balance",
            narration=f"Both sides of {first.lhs} = {first.rhs} have the same value. Think of a balanced scale. Whatever operation we apply to one side, we must also apply to the other.",
            composition="centered_focus",
            objects=[SceneObject(id="eq_bal_before", kind="equation_balance", persist=False,
                                 lhs_text=first.lhs, rhs_text=first.rhs, label="Starting equation", color_role="primary")],
            events=[AnimationEvent(op="create", target_id="eq_bal_before")],
            claims=[claim],
        )
        count = max(1, len(states) - 1)
        kfs = [SweepKeyframe(param=float(i), u=i/count, lhs=state.lhs, rhs=state.rhs,
                              operation=state.operation) for i, state in enumerate(states)]
        events = [AnimationEvent(op="create", target_id="eq_balance_steps")]
        narration = [f"Start with {first.lhs} = {first.rhs}."]
        for i, state in enumerate(states[1:], 1):
            narration.append(f"<bookmark mark='operation_{i}'/> {state.instruction} <bookmark mark='result_{i}'/> This gives {state.lhs} = {state.rhs}.")
            events.append(AnimationEvent(op="animate_param", target_id="eq_balance_steps",
                                         anchor_mark=f"operation_{i}", end_anchor_mark=f"result_{i}",
                                         expected_end_param=float(i), param_range=[(i-1)/count, i/count]))
        narration.append(f"Substitute {final.rhs} into the original equation to check both sides.")
        s2 = SceneV3(
            scene_id="s2_worked_demo",
            purpose=f"Isolate x through equal operations: x = {final.rhs}",
            narration=" ".join(narration),
            composition="centered_focus",
            objects=[SceneObject(id="eq_balance_steps", kind="equation_balance", persist=False,
                                 lhs_text=first.lhs, rhs_text=first.rhs, label="Solve both sides together",
                                 sweep_keyframes=kfs, color_role="primary")],
            events=events,
            claims=[claim],
        )
        return s1, s2

    if cap_id == "coordinate_points":
        x1, y1, x2, y2 = p["x1"], p["y1"], p["x2"], p["y2"]
        sl_r = exact_coordinate_slope(x1, y1, x2, y2)
        # Construct orthogonal displacement legs in the same coordinate space.
        # A horizontal line has zero rise, so do not render a degenerate segment.
        a = [float(x1), float(y1)]
        corner = [float(x2), float(y1)]
        b = [float(x2), float(y2)]
        def leg(oid: str, start: list[float], end: list[float], role: str) -> SceneObject:
            return _segment_sweep(oid,"co_ax",start,end,role)
        objects = [
            SceneObject(id="co_ax", kind="axes", persist=False, x_range=[min(-2, x1-1, x2-1), max(2, x1+1, x2+1)],
                y_range=[min(-2, y1-1, y2-1), max(2, y1+1, y2+1)], x_label="x", y_label="y",
                panel_slot="left", color_role="secondary"),
            SceneObject(id="co_a", kind="point", persist=False, axes_id="co_ax", coords=a, color_role="primary", point_label=True, label=f"A ({x1}, {y1})"),
            SceneObject(id="co_b", kind="point", persist=False, axes_id="co_ax", coords=b, color_role="primary", point_label=True, label=f"B ({x2}, {y2})"),
            leg("co_line", a, b, "primary"),
        ]
        events = [
            AnimationEvent(op="create", target_id="co_ax"),
            AnimationEvent(op="create", target_id="co_a"),
            AnimationEvent(op="create", target_id="co_b"),
            AnimationEvent(op="create", target_id="co_line"),
            AnimationEvent(op="animate_param", target_id="co_line", anchor_mark="draw_sl",
                end_anchor_mark="line_ready", expected_end_param=1, param_range=[0,1]),
        ]
        narration = [f"Plot ({x1}, {y1}) and ({x2}, {y2}). <bookmark mark='draw_sl'/> Join these points with a straight line. <bookmark mark='line_ready'/>"]
        if sl_r["dy"] != 0:
            run_leg=leg("co_run", a, corner, "secondary")
            run_leg.line_style="dashed"
            run_leg.line_arrow=True
            rise_leg=leg("co_rise", corner, b, "highlight")
            rise_leg.line_arrow=True
            objects.extend([run_leg, rise_leg])
            # Creation precedes all anchored events; keyframes start collapsed.
            events[4:4] = [AnimationEvent(op="create", target_id="co_run"),
                           AnimationEvent(op="create", target_id="co_rise")]
            events.extend([
                AnimationEvent(op="animate_param", target_id="co_run", anchor_mark="run_start",
                    end_anchor_mark="run_ready", expected_end_param=1, param_range=[0,1]),
                AnimationEvent(op="animate_param", target_id="co_rise", anchor_mark="rise_start",
                    end_anchor_mark="rise_ready", expected_end_param=1, param_range=[0,1]),
            ])
            narration.extend([
                f"<bookmark mark='run_start'/> Move horizontally from x equals {x1} to x equals {x2}. <bookmark mark='run_ready'/> The run is {sl_r['dx']}.",
                f"<bookmark mark='rise_start'/> Move vertically from y equals {y1} to y equals {y2}. <bookmark mark='rise_ready'/> The rise is {sl_r['dy']}.",
            ])
        else:
            narration.append(f"The line is horizontal, with run {sl_r['dx']} and zero rise.")
        narration.append(f"<bookmark mark='slope_ready'/> Divide rise by run to obtain slope {sl_r['slope']}.")
        objects.append(SceneObject(id="co_info", kind="concept_card", persist=False, panel_slot="right",
            label="Rise over Run", steps_list=sl_r["steps"], color_role="highlight"))
        events.append(AnimationEvent(op="reveal", target_id="co_info", anchor_mark="slope_ready"))
        s1 = SceneV3(
            scene_id="s1_hook_visual", purpose=f"Line through ({x1},{y1}) and ({x2},{y2})",
            narration=" ".join(narration), composition=comp_split, objects=objects,
            events=events, claims=[claim],
        )
        s2 = SceneV3(
            scene_id="s2_worked_demo",
            purpose="Slope calculation check",
            narration=f"<bookmark mark='steps'/> {' '.join(worked.steps)}",
            composition="centered_focus",
            objects=[SceneObject(id="co_card", kind="concept_card", persist=False, label=worked.problem, steps_list=worked.steps, color_role="primary")],
            events=[AnimationEvent(op="reveal", target_id="co_card"), AnimationEvent(op="scale", target_id="co_card", anchor_mark="steps", scale_factor=1.06)],
        )
        return s1, s2

    if cap_id == "quadratic_equation":
        a, b, c = p["a"], p["b"], p["c"]
        q = solve_quadratic_steps(a, b, c)
        vx, vy = q["vertex"]
        # Safe numeric evaluation via SymPy (zero Python eval())
        r0 = safe_numeric_from_sympy_str(q["roots"][0]) if q["roots"] else 0.0
        s1 = SceneV3(
            scene_id="s1_hook_visual",
            purpose="Parabola graph and x-intercepts as roots",
            narration=f"Look at the parabola y = {a}x squared + ({b})x + {c}. <bookmark mark='show_roots'/> Its roots lie right where the curve meets the horizontal x-axis!",
            composition=comp_split,  # type: ignore[arg-type]
            objects=[
                SceneObject(id="q_ax", kind="axes", persist=False, x_range=[-1.0, max(6.0, vx + 3.5)], y_range=[min(-3.0, vy - 1.5), 8.0], x_label="x", y_label="y", panel_slot="left", color_role="secondary"),
                SceneObject(id="q_curve", kind="function_plot", persist=False, expr=f"{a}*x**2 + ({b})*x + ({c})", axes_id="q_ax", color_role="primary", label=q["equation"]),
                SceneObject(id="q_pt", kind="point", persist=False, coords=[r0, 0.0], axes_id="q_ax", color_role="highlight", label=f"Root x = {q['roots'][0]}"),
                SceneObject(id="q_info", kind="concept_card", persist=False, panel_slot="right", label="Parabola Features", steps_list=[f"Vertex: ({vx:g}, {vy:g})", f"Discriminant: {q['discriminant']}", f"Roots: {', '.join(q['roots'])}"], color_role="primary"),
            ],
            events=[AnimationEvent(op="create", target_id="q_ax"), AnimationEvent(op="draw", target_id="q_curve"), AnimationEvent(op="reveal", target_id="q_info", anchor_mark="show_roots"), AnimationEvent(op="scale", target_id="q_curve", scale_factor=1.06)],
            claims=[claim],
        )
        s2 = SceneV3(
            scene_id="s2_worked_demo",
            purpose="Quadratic step-by-step solution",
            narration=f"<bookmark mark='steps'/> {' '.join(worked.steps)}",
            composition="centered_focus",
            objects=[SceneObject(id="q_card", kind="concept_card", persist=False, label=worked.problem, steps_list=worked.steps + [f"Answer: {worked.final_answer}"], color_role="primary")],
            events=[AnimationEvent(op="reveal", target_id="q_card"), AnimationEvent(op="scale", target_id="q_card", anchor_mark="steps", scale_factor=1.06)],
        )
        return s1, s2

    if cap_id == "right_triangle_trig":
        opp, adj = float(p["opp"]), float(p["adj"])
        tr = right_triangle_trig(opp, adj)
        sq = min(opp, adj) * 0.14
        arc_rad = min(opp, adj) * 0.25
        s1 = SceneV3(
            scene_id="s1_hook_visual",
            purpose=f"Right triangle opp={opp:g}, adj={adj:g}, hyp={tr['hyp_display']}",
            narration=f"Draw a right triangle: base {adj:g}, height {opp:g}, hypotenuse {tr['hyp_display']}. <bookmark mark='show_tri'/> The inner half-size triangle shares angle theta, keeping sine, cosine, and tangent identical.",
            composition=comp_split,  # type: ignore[arg-type]
            objects=[
                SceneObject(id="tr_ax", kind="axes", persist=False, equal_aspect=True, x_range=[-0.8, adj + 1.8], y_range=[-0.8, opp + 1.8], x_label=f"Adjacent = {adj:g}", y_label=f"Opposite = {opp:g}", panel_slot="left", color_role="secondary"),
                SceneObject(id="tr_poly", kind="polygon", persist=False, vertices=[[0.0, 0.0], [adj, 0.0], [adj, opp]], axes_id="tr_ax", color_role="primary", label=f"Right Triangle ({opp:g}-{adj:g}-{tr['hyp_display']})"),
                SceneObject(id="tr_right_sq", kind="polygon", persist=False, vertices=[[adj - sq, 0.0], [adj, 0.0], [adj, sq], [adj - sq, sq]], axes_id="tr_ax", color_role="secondary", label="90 deg"),
                SceneObject(id="tr_theta_arc", kind="parametric_curve", persist=False, expr=f"{arc_rad}*cos(t);{arc_rad}*sin(t)", t_range=[0.0, math.atan2(opp, adj)], axes_id="tr_ax", color_role="highlight", label="theta"),
                SceneObject(id="tr_similar_leg", kind="line", persist=False, coords=[adj / 2.0, 0.0], end_coords=[adj / 2.0, opp / 2.0], axes_id="tr_ax", color_role="secondary", label="Half-size similar triangle"),
                SceneObject(id="tr_hyp_line", kind="line", persist=False, coords=[0.0, 0.0], end_coords=[adj, opp], axes_id="tr_ax", color_role="highlight", label=f"Hypotenuse = {tr['hyp_display']}"),
                SceneObject(id="tr_ratios", kind="concept_card", persist=False, panel_slot="right", label=f"Ratios ({opp:g}, {adj:g}, {tr['hyp_display']})", steps_list=[f"sin(theta) = {tr['sin_frac']}", f"cos(theta) = {tr['cos_frac']}", f"tan(theta) = {tr['tan_frac']}", "Same ratios for the half-size triangle."], color_role="highlight"),
            ],
            events=[AnimationEvent(op="create", target_id="tr_ax"), AnimationEvent(op="draw", target_id="tr_poly"), AnimationEvent(op="draw", target_id="tr_hyp_line"), AnimationEvent(op="draw", target_id="tr_similar_leg", anchor_mark="show_tri"), AnimationEvent(op="reveal", target_id="tr_ratios"), AnimationEvent(op="scale", target_id="tr_ratios", scale_factor=1.05)],
            claims=[claim],
        )
        s2 = SceneV3(
            scene_id="s2_worked_demo",
            purpose="Worked trigonometry calculation",
            narration=f"<bookmark mark='steps'/> With opposite {opp:g} and adjacent {adj:g}, Pythagoras gives hypotenuse {tr['hyp_display']}. So {worked.objective_variant or 'sin'}(theta) = {worked.final_answer}.",
            composition="centered_focus",
            objects=[SceneObject(id="tr_card", kind="concept_card", persist=False, label=worked.problem, steps_list=worked.steps + [f"{worked.objective_variant or 'sin'}(theta) = {worked.final_answer}"], color_role="primary")],
            events=[AnimationEvent(op="reveal", target_id="tr_card"), AnimationEvent(op="scale", target_id="tr_card", anchor_mark="steps", scale_factor=1.06)],
        )
        return s1, s2

    if cap_id == "definite_integral_area":
        ex_s = str(p["expr"])
        ex_py = ex_s.replace("^", "**")
        a_b, b_b = float(p["a"]), float(p["b"])
        integ = exact_definite_integral(ex_s, a_b, b_b)
        fn = compile_expr(ex_s, ("x",))
        rectangles = {n: midpoint_rectangles(lambda x: fn(x=x), a_b, b_b, n) for n in (4, 8)}
        ys = [0.0] + [float(fn(x=a_b + (b_b-a_b)*i/64)) for i in range(65)]
        ymin, ymax = min(ys), max(ys)
        margin = max(.4, (ymax-ymin)*.15)
        exact_midpoint=integ["midpoint_exact"]
        exact_label="exact for linear" if integ["midpoint_linear"] else "exact on this interval"
        narration_result=(f"The four-slice midpoint sum is already exact at {integ['riemann_n4_text']}." if exact_midpoint else f"The first approximation is {integ['riemann_n4_text']}.")
        refined_result=(f"The exact value remains {integ['riemann_n8_text']}." if exact_midpoint else f"The refined approximation is {integ['riemann_n8_text']}.")
        steps=[f"4 slices ({exact_label if exact_midpoint else 'approx.'}) -> {integ['riemann_n4_text']}",
               f"8 slices ({'exact' if exact_midpoint else 'approx.'}) -> {integ['riemann_n8_text']}",
               f"Exact integral -> {integ['integral_exact_text']}"]
        s1 = SceneV3(
            scene_id="s1_hook_visual",
            purpose=f"Area under {ex_s} on [{a_b:g}, {b_b:g}]",
            narration=f"Consider f(x) = {ex_s} from {a_b:g} to {b_b:g}. <bookmark mark='show_int'/> Divide the interval into four equal slices and use the height at each midpoint. <bookmark mark='four_ready'/> {narration_result} <bookmark mark='refine_int'/> Double the number of slices to eight, using narrower rectangles. <bookmark mark='eight_ready'/> {refined_result} <bookmark mark='exact_ready'/> The exact definite integral is {integ['integral_exact_text']}.",
            composition=comp_split,  # type: ignore[arg-type]
            objects=[
                SceneObject(id="int_ax", kind="axes", persist=False, x_range=[min(0.0, a_b)-.4, max(0.0, b_b)+.8], y_range=[ymin-margin, ymax+margin], x_label="x", y_label="f(x)", panel_slot="left", color_role="secondary"),
                SceneObject(id="int_rects", kind="rectangle_set", persist=False, axes_id="int_ax",
                    expr=ex_py, x_range=[a_b,b_b], color_role="secondary", sweep_keyframes=[
                        SweepKeyframe(param=0, u=0),
                        SweepKeyframe(param=4, u=.5, rectangles=rectangles[4]),
                        SweepKeyframe(param=8, u=1, rectangles=rectangles[8]),
                    ]),
                SceneObject(id="int_curve", kind="function_plot", persist=False, expr=ex_py, axes_id="int_ax", color_role="primary", label=f"y = {ex_s}", area_fill_interval=[a_b,b_b]),
                SceneObject(id="int_info", kind="concept_card", persist=False, panel_slot="right", label="Riemann Sums -> Integral", steps_list=steps, step_anchor_marks=["four_ready","eight_ready","exact_ready"], color_role="highlight"),
            ],
            events=[
                AnimationEvent(op="create", target_id="int_ax"),
                AnimationEvent(op="create", target_id="int_rects"),
                AnimationEvent(op="draw", target_id="int_curve", anchor_mark="show_int"),
                AnimationEvent(op="animate_param", target_id="int_rects", anchor_mark="show_int",
                    end_anchor_mark="four_ready", expected_end_param=4, param_range=[0,.5]),
                AnimationEvent(op="reveal", target_id="int_info", anchor_mark="four_ready"),
                AnimationEvent(op="animate_param", target_id="int_rects", anchor_mark="refine_int",
                    end_anchor_mark="eight_ready", expected_end_param=8, param_range=[.5,1]),
            ],
            claims=[claim],
        )
        s2 = SceneV3(
            scene_id="s2_worked_demo",
            purpose="Definite integral evaluation",
            narration=f"<bookmark mark='steps'/> {' '.join(worked.steps)}",
            composition="centered_focus",
            objects=[SceneObject(id="int_card", kind="concept_card", persist=False, label=worked.problem, steps_list=worked.steps, color_role="primary")],
            events=[AnimationEvent(op="reveal", target_id="int_card"), AnimationEvent(op="scale", target_id="int_card", anchor_mark="steps", scale_factor=1.06)],
        )
        return s1, s2

    # secant_to_tangent: TRUE parameter-driven secant convergence computed from expr, x0, h!
    expr_raw = str(p.get("expr", "x^2"))
    expr_s = expr_raw.replace("^", "**")
    x0 = float(p.get("x0", 1.0))
    calc = calculus_secant_to_tangent(expr_raw, x0)
    y0 = calc["y0"]
    tan_m = calc["exact_slope"]
    secs = calc["secants"]

    sec_line_kfs: list[SweepKeyframe] = []
    sec_pt_kfs: list[SweepKeyframe] = []
    max_x = x0 + 2.0
    min_x = max(-1.5, x0 - 1.2)
    max_y = max(4.0, compile_expr(expr_raw, ("x",))(x=max_x) * 1.15)
    for ki, s_item in enumerate(secs):
        u_v = round(ki / max(1, len(secs) - 1), 4)
        sl = float(s_item["secant_slope"])
        x1, y1 = float(s_item["x1"]), float(s_item["y1"])
        xa = x0 - 0.55
        xb = x0 + 1.65
        ya = y0 + sl * (xa - x0)
        yb = y0 + sl * (xb - x0)
        sec_line_kfs.append(SweepKeyframe(param=float(s_item["h"]), u=u_v, vector_start=[round(xa, 3), round(ya, 3)], vector_end=[round(xb, 3), round(yb, 3)], label=f"h={s_item['h']:g} | m_sec={sl:g}"))
        sec_pt_kfs.append(SweepKeyframe(param=float(s_item["h"]), u=u_v, point=[round(x1, 3), round(y1, 3)], label=f"Q({x1:g}, {y1:g})"))

    tan_xa, tan_xb = x0 - 0.55, x0 + 1.45
    tan_ya, tan_yb = y0 + tan_m * (tan_xa - x0), y0 + tan_m * (tan_xb - x0)
    s1 = SceneV3(
        scene_id="s1_hook_visual",
        purpose=f"Animated secant convergence for {expr_raw} at x={x0:g}",
        narration=f"On y = {expr_raw}, <bookmark mark='show_tan'/> watch the moving dot Q slide toward x = {x0:g}. As step h shrinks, the secant chord approaches the tangent. <bookmark mark='secant_near'/> At h = {secs[-1]['h']:g}, the secant slope is {secs[-1]['secant_slope']:g}. The limit is {tan_m:g}.",
        composition=comp_split,  # type: ignore[arg-type]
        objects=[
            SceneObject(id="c_ax", kind="axes", persist=False, x_range=[round(min_x, 2), round(max_x, 2)], y_range=[round(min(-1.0, tan_ya - 0.5), 2), round(max_y, 2)], x_label="x", y_label="f(x)", panel_slot="left", color_role="secondary"),
            SceneObject(id="c_curve", kind="function_plot", persist=False, expr=expr_s, axes_id="c_ax", color_role="primary", label=f"f(x) = {expr_raw}"),
            SceneObject(id="c_tan", kind="line", persist=False, coords=[round(tan_xa, 3), round(tan_ya, 3)], end_coords=[round(tan_xb, 3), round(tan_yb, 3)], axes_id="c_ax", color_role="highlight", label=f"Tangent at x={x0:g} (m={tan_m:g})"),
            SceneObject(id="c_secant", kind="line", persist=False, coords=sec_line_kfs[0].vector_start, end_coords=sec_line_kfs[0].vector_end, axes_id="c_ax", model_output="secant_chord", sweep_keyframes=sec_line_kfs, color_role="secondary", label=f"Secant chord at x={x0:g}"),
            SceneObject(id="c_secant_pt", kind="point", persist=False, coords=sec_pt_kfs[0].point, axes_id="c_ax", model_output="secant_point", sweep_keyframes=sec_pt_kfs, color_role="success", label="Moving point Q"),
            SceneObject(id="c_info", kind="concept_card", persist=False, panel_slot="right", label=f"Convergence at x = {x0:g}", steps_list=[f"h={it['h']:g} -> slope {it['secant_slope']:g}" for it in secs[:3]] + [f"Limit h -> 0: f'({x0:g}) = {tan_m:g}"], color_role="highlight"),
        ],
        events=[
            AnimationEvent(op="create", target_id="c_ax"),
            AnimationEvent(op="draw", target_id="c_curve"),
            AnimationEvent(op="animate_param", target_id="c_secant", param_range=[0.0, 1.0], anchor_mark="show_tan", end_anchor_mark="secant_near", expected_end_param=float(secs[-1]["h"])),
            AnimationEvent(op="animate_param", target_id="c_secant_pt", param_range=[0.0, 1.0], anchor_mark="show_tan", end_anchor_mark="secant_near", expected_end_param=float(secs[-1]["h"])),
            AnimationEvent(op="draw", target_id="c_tan", anchor_mark="show_tan"),
            AnimationEvent(op="reveal", target_id="c_info"),
        ],
        claims=[claim],
    )
    s2 = SceneV3(
        scene_id="s2_worked_demo",
        purpose="Instantaneous slope evaluation",
        narration=f"The secant slope measures change in y divided by change in x. <bookmark mark='show_tan'/> Shrink h so Q gets closer to our fixed point. <bookmark mark='secant_near'/> The secant approaches the tangent. Its limit is {worked.final_answer}.",
        composition="centered_focus",
        objects=[SceneObject(id="c_card", kind="concept_card", persist=False, label=worked.problem, steps_list=worked.steps + [f"Tangent slope = {worked.final_answer}"], color_role="primary")],
        events=[AnimationEvent(op="reveal", target_id="c_card"), AnimationEvent(op="scale", target_id="c_card", anchor_mark="steps", scale_factor=1.06)],
    )
    return s1, s2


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

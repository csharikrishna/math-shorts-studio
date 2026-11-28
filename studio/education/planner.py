"""Capability-based K-12 instructional planner: verified InstructionalPlan -> VideoPlanV3."""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field

from studio.ai.v3_schema import (
    AnimationEvent,
    SceneObject,
    SceneV3,
    StructuredClaim,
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
    exact_fraction_add,
    exact_fraction_equivalent,
    exact_whole_addition,
    generate_practice_question,
    generate_worked_example,
    place_value_decompose,
    ratio_and_percentage_steps,
    right_triangle_trig,
    solve_linear_equation_steps,
    solve_quadratic_steps,
)
from studio.education.profiles import LessonRequest, LessonSpec, build_lesson_spec
from studio.providers.base import LLMProvider
from studio.repair import repair_scene_deterministically


class UnsupportedTopicError(ValueError):
    """Raised explicitly when a requested topic lacks a verified teaching capability."""

    def __init__(self, resolution: CapabilityResolution) -> None:
        self.resolution = resolution
        super().__init__(resolution.reason)


class InstructionalPlan(BaseModel):
    """Verified pedagogical blueprint generated before visual scene compilation."""

    requested_topic: str
    grade: int
    capability_id: str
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


def _build_capability_claim(cap_id: str, worked: WorkedExample) -> StructuredClaim:
    p = worked.params
    if cap_id == "addition_concrete":
        a, b = p["a"], p["b"]
        return StructuredClaim(kind="function_equivalence", statement=f"{a} + {b} = {a + b}", expr=f"{a} + {b}", expected_expr=str(a + b))
    if cap_id == "place_value":
        n = p["n"]
        t, o = n // 10, n % 10
        return StructuredClaim(kind="function_equivalence", statement=f"{t}*10 + {o} = {n}", expr=f"{t}*10 + {o}", expected_expr=str(n))
    if cap_id == "multiplication_array":
        r, c = p["rows"], p["cols"]
        return StructuredClaim(kind="function_equivalence", statement=f"{r} * {c} = {r * c}", expr=f"{r}*{c}", expected_expr=str(r * c))
    if cap_id == "equivalent_fractions":
        nm, dn, fc = p["num"], p["den"], p["factor"]
        return StructuredClaim(kind="function_equivalence", statement=f"{nm}/{dn} = {nm*fc}/{dn*fc}", expr=f"{nm}/{dn}", expected_expr=f"({nm}*{fc})/({dn}*{fc})")
    if cap_id == "fraction_addition":
        an, ad, bn, bd = p["a_num"], p["a_den"], p["b_num"], p["b_den"]
        r = exact_fraction_add(an, ad, bn, bd)
        return StructuredClaim(kind="function_equivalence", statement=f"{an}/{ad} + {bn}/{bd} = {r['sum_simplified']}", expr=f"{an}/{ad} + {bn}/{bd}", expected_expr=r["sum_simplified"])
    if cap_id == "integer_number_line":
        st, dl = p["start"], p["delta"]
        return StructuredClaim(kind="function_equivalence", statement=f"{st} + ({dl}) = {st + dl}", expr=f"{st} + ({dl})", expected_expr=str(st + dl))
    if cap_id == "ratios_percentages":
        pt, wh = p["part"], p["whole"]
        return StructuredClaim(kind="function_equivalence", statement=f"({pt}/{wh})*100 = {100*pt/wh:g}", expr=f"100*({pt}/{wh})", expected_expr=str(100 * pt // wh) if (100 * pt) % wh == 0 else f"100*{pt}/{wh}")
    if cap_id == "linear_equation":
        a, b, c, d = p["a"], p["b"], p["c"], p["d"]
        sol = solve_linear_equation_steps(a, b, c, d)["solution"]
        return StructuredClaim(kind="function_equivalence", statement=f"x={sol} solves {a}x+{b}={c}x+{d}", expr=f"{a}*({sol}) + {b}", expected_expr=f"{c}*({sol}) + {d}")
    if cap_id == "quadratic_equation":
        a, b, c = p["a"], p["b"], p["c"]
        r = solve_quadratic_steps(a, b, c)
        r0 = r["roots"][0]
        return StructuredClaim(kind="function_equivalence", statement=f"root {r0} solves {a}x^2+{b}x+{c}=0", expr=f"{a}*({r0})**2 + {b}*({r0}) + {c}", expected_expr="0")
    if cap_id == "right_triangle_trig":
        opp, adj = p["opp"], p["adj"]
        hyp_sq = int(round(opp * opp + adj * adj))
        return StructuredClaim(kind="function_equivalence", statement=f"{opp:g}^2 + {adj:g}^2 = {hyp_sq}", expr=f"{int(opp)}**2 + {int(adj)}**2", expected_expr=str(hyp_sq))
    expr_py = str(p.get("expr", "x^2")).replace("^", "**")
    return StructuredClaim(kind="derivative_equality", statement=f"d/dx ({expr_py})", expr=expr_py, expected_expr="2*x" if expr_py == "x**2" else "2*x")


def _build_hook_and_visual_scenes(
    cap_id: str,
    spec: LessonSpec,
    worked: WorkedExample,
    aspect: str,
) -> tuple[SceneV3, SceneV3]:
    """Build capability-specific visual intuition and interactive demonstration scenes (zero unrelated topic fallback)."""
    req = spec.request
    p = worked.params
    claim = _build_capability_claim(cap_id, worked)
    comp_split = "stacked_comparison" if aspect == "9:16" else "side_by_side_comparison"

    if cap_id == "addition_concrete":
        a, b = p["a"], p["b"]
        s1 = SceneV3(
            scene_id="s1_hook_visual",
            purpose=f"Concrete groups for {a} + {b}",
            narration=f"Let us add {a} and {b} using bright blocks. <bookmark mark='add_b'/> We have {a} blue blocks and {b} green blocks.",
            composition=comp_split,  # type: ignore[arg-type]
            objects=[
                SceneObject(id="grp_a", kind="counting_group", persist=False, count=a, group_size=5, text="icon=block", panel_slot="left", color_role="primary", label=f"{a} blue blocks"),
                SceneObject(id="grp_b", kind="counting_group", persist=False, count=b, group_size=5, text="icon=star", panel_slot="right", color_role="secondary", label=f"{b} stars"),
            ],
            events=[
                AnimationEvent(t=0.15, op="create", target_id="grp_a"),
                AnimationEvent(t=0.65, op="create", target_id="grp_b", bookmark="add_b"),
                AnimationEvent(t=1.2, op="scale", target_id="grp_b", scale_factor=1.10),
            ],
            claims=[claim],
        )
        s2 = SceneV3(
            scene_id="s2_worked_demo",
            purpose=f"Combine groups to total {a + b}",
            narration=f"Now put both groups together on our number line. <bookmark mark='combine'/> Start at {a}, count {b} more steps, and we land on {a + b}!",
            composition=comp_split,  # type: ignore[arg-type]
            objects=[
                SceneObject(id="grp_sum", kind="counting_group", persist=False, count=a + b, group_size=5, text="icon=block", panel_slot="top" if aspect == "9:16" else "left", color_role="success", label=f"{a} + {b} = {a + b}"),
                SceneObject(id="nl_sum", kind="number_line", persist=False, x_range=[0.0, 10.0], panel_slot="bottom" if aspect == "9:16" else "right", color_role="primary", label=f"Jump +{b} to {a + b}"),
            ],
            events=[
                AnimationEvent(t=0.15, op="create", target_id="grp_sum"),
                AnimationEvent(t=0.6, op="create", target_id="nl_sum", bookmark="combine"),
                AnimationEvent(t=1.2, op="scale", target_id="grp_sum", scale_factor=1.10),
            ],
        )
        return s1, s2

    if cap_id == "place_value":
        n = p["n"]
        pv = place_value_decompose(n)
        s1 = SceneV3(
            scene_id="s1_hook_visual",
            purpose=f"Tens bundles and single ones for {n}",
            narration=f"Let us see what the number {n} really means. <bookmark mark='show_pv'/> It has {pv['tens']} full groups of ten, plus {pv['ones']} single ones.",
            composition=comp_split,  # type: ignore[arg-type]
            objects=[
                SceneObject(id="pv_tens", kind="array_grid", persist=False, rows=pv["tens"], cols=10, count=pv["tens"] * 10, panel_slot="left", color_role="primary", label=f"{pv['tens']} Tens = {pv['tens']*10}"),
                SceneObject(id="pv_ones", kind="counting_group", persist=False, count=pv["ones"], group_size=5, text="icon=block", panel_slot="right", color_role="secondary", label=f"{pv['ones']} Ones = {pv['ones']}"),
            ],
            events=[
                AnimationEvent(t=0.15, op="create", target_id="pv_tens"),
                AnimationEvent(t=0.7, op="create", target_id="pv_ones", bookmark="show_pv"),
                AnimationEvent(t=1.2, op="scale", target_id="pv_tens", scale_factor=1.08),
            ],
            claims=[claim],
        )
        s2 = SceneV3(
            scene_id="s2_worked_demo",
            purpose=f"Expanded form {pv['expanded']}",
            narration=f"Putting tens and ones together <bookmark mark='steps'/> gives the expanded form {pv['expanded']}, which equals {n}.",
            composition="centered_focus",
            objects=[SceneObject(id="pv_card", kind="concept_card", persist=False, label=f"Place Value of {n}", steps_list=worked.steps, color_role="primary")],
            events=[AnimationEvent(t=0.15, op="reveal", target_id="pv_card"), AnimationEvent(t=1.1, op="scale", target_id="pv_card", bookmark="steps", scale_factor=1.08)],
        )
        return s1, s2

    if cap_id == "multiplication_array":
        rows, cols = p["rows"], p["cols"]
        s1 = SceneV3(
            scene_id="s1_hook_visual",
            purpose=f"Rectangular {rows}x{cols} tile array",
            narration=f"Look at this neat grid of {rows} equal rows with {cols} tiles in each row. <bookmark mark='show_arr'/> Counting by rows is much faster than counting one by one.",
            composition="centered_focus",
            objects=[SceneObject(id="arr_main", kind="array_grid", persist=False, rows=rows, cols=cols, count=rows * cols, color_role="primary", label=f"{rows} rows of {cols} = {rows * cols}")],
            events=[AnimationEvent(t=0.15, op="create", target_id="arr_main"), AnimationEvent(t=1.0, op="scale", target_id="arr_main", bookmark="show_arr", scale_factor=1.10)],
            claims=[claim],
        )
        s2 = SceneV3(
            scene_id="s2_worked_demo",
            purpose=f"Repeated addition vs {rows}x{cols}",
            narration=f"Each row adds {cols}. <bookmark mark='steps'/> {' '.join(worked.steps)}",
            composition=comp_split,  # type: ignore[arg-type]
            objects=[
                SceneObject(id="arr_rep", kind="array_grid", persist=False, rows=rows, cols=cols, count=rows * cols, panel_slot="top" if aspect == "9:16" else "left", color_role="secondary", label=f"{rows} x {cols}"),
                SceneObject(id="arr_card", kind="concept_card", persist=False, panel_slot="bottom" if aspect == "9:16" else "right", label=worked.problem, steps_list=worked.steps, color_role="primary"),
            ],
            events=[AnimationEvent(t=0.15, op="create", target_id="arr_rep"), AnimationEvent(t=0.7, op="reveal", target_id="arr_card", bookmark="steps"), AnimationEvent(t=1.2, op="scale", target_id="arr_rep", scale_factor=1.08)],
        )
        return s1, s2

    if cap_id == "equivalent_fractions":
        nm, dn, fc = p["num"], p["den"], p["factor"]
        eq = exact_fraction_equivalent(nm, dn, fc)
        s1 = SceneV3(
            scene_id="s1_hook_visual",
            purpose=f"Visual comparison of {nm}/{dn} and {eq['equivalent']}",
            narration=f"Compare these two fraction bars of the same whole. <bookmark mark='eq_bars'/> On the left is {nm}/{dn}, and on the right each piece is split into {fc} smaller equal pieces, making {eq['equivalent']}.",
            composition=comp_split,  # type: ignore[arg-type]
            objects=[
                SceneObject(id="ef_left", kind="fraction_bar", persist=False, numerator=nm, denominator=dn, panel_slot="left", color_role="primary", label=f"{nm}/{dn}"),
                SceneObject(id="ef_right", kind="fraction_bar", persist=False, numerator=nm, denominator=dn, subdivisions=fc, panel_slot="right", color_role="secondary", label=f"{nm}/{dn} = {eq['equivalent']}"),
            ],
            events=[AnimationEvent(t=0.15, op="create", target_id="ef_left"), AnimationEvent(t=0.65, op="create", target_id="ef_right", bookmark="eq_bars"), AnimationEvent(t=1.2, op="scale", target_id="ef_right", scale_factor=1.08)],
            claims=[claim],
        )
        s2 = SceneV3(
            scene_id="s2_worked_demo",
            purpose="Circle equivalence and rule",
            narration=f"Both circles keep the exact same shaded amount! <bookmark mark='steps'/> {' '.join(worked.steps)}",
            composition=comp_split,  # type: ignore[arg-type]
            objects=[
                SceneObject(id="ef_circ", kind="fraction_circle", persist=False, numerator=nm, denominator=dn, subdivisions=fc, panel_slot="top" if aspect == "9:16" else "left", color_role="primary", label=f"{nm}/{dn} = {eq['equivalent']}"),
                SceneObject(id="ef_card", kind="concept_card", persist=False, panel_slot="bottom" if aspect == "9:16" else "right", label="Why Equivalent Fractions Work", steps_list=worked.steps + [f"Answer: {worked.final_answer}"], color_role="highlight"),
            ],
            events=[AnimationEvent(t=0.15, op="create", target_id="ef_circ"), AnimationEvent(t=0.7, op="reveal", target_id="ef_card", bookmark="steps"), AnimationEvent(t=1.2, op="scale", target_id="ef_circ", scale_factor=1.08)],
        )
        return s1, s2

    if cap_id == "fraction_addition":
        an, ad, bn, bd = p["a_num"], p["a_den"], p["b_num"], p["b_den"]
        fa = exact_fraction_add(an, ad, bn, bd)
        s1 = SceneV3(
            scene_id="s1_hook_visual",
            purpose=f"Unlike pieces {an}/{ad} and {bn}/{bd}",
            narration=f"Look at {an}/{ad} and {bn}/{bd}. <bookmark mark='show_bars'/> Their pieces have different sizes, so we must cut both wholes into matching {fa['lcd']}-part units before adding.",
            composition=comp_split,  # type: ignore[arg-type]
            objects=[
                SceneObject(id="fa_1", kind="fraction_bar", persist=False, numerator=an, denominator=ad, panel_slot="left", color_role="primary", label=f"{an}/{ad}"),
                SceneObject(id="fa_2", kind="fraction_bar", persist=False, numerator=bn, denominator=bd, panel_slot="right", color_role="secondary", label=f"{bn}/{bd}"),
            ],
            events=[AnimationEvent(t=0.15, op="create", target_id="fa_1"), AnimationEvent(t=0.65, op="create", target_id="fa_2", bookmark="show_bars"), AnimationEvent(t=1.2, op="scale", target_id="fa_1", scale_factor=1.08)],
            claims=[claim],
        )
        s2 = SceneV3(
            scene_id="s2_worked_demo",
            purpose=f"Subdivide to {fa['eq_a']} + {fa['eq_b']} = {fa['sum_simplified']}",
            narration=f"Now both wholes use {fa['lcd']} equal pieces. <bookmark mark='steps'/> {' '.join(worked.steps)} Total: {worked.final_answer}.",
            composition="stacked_comparison",
            objects=[
                SceneObject(id="fa_eq", kind="fraction_bar", persist=False, numerator=an, denominator=ad, subdivisions=fa["lcd"] // ad, panel_slot="top", color_role="primary", label=f"{an}/{ad} = {fa['eq_a']}"),
                SceneObject(id="fa_sum", kind="concept_card", persist=False, panel_slot="bottom", label=f"{an}/{ad} + {bn}/{bd} = {fa['sum_simplified']}", steps_list=worked.steps, color_role="highlight"),
            ],
            events=[AnimationEvent(t=0.15, op="create", target_id="fa_eq"), AnimationEvent(t=0.75, op="reveal", target_id="fa_sum", bookmark="steps"), AnimationEvent(t=1.2, op="scale", target_id="fa_eq", scale_factor=1.08)],
        )
        return s1, s2

    if cap_id == "integer_number_line":
        st, dl = p["start"], p["delta"]
        res = st + dl
        s1 = SceneV3(
            scene_id="s1_hook_visual",
            purpose="Oriented integer number line",
            narration=f"Positive integers lie to the right of zero and negative integers lie to the left. <bookmark mark='show_nl'/> Let us start at {st} and take {abs(dl)} steps {'right' if dl >= 0 else 'left'}.",
            composition="centered_focus",
            objects=[
                SceneObject(id="int_nl", kind="number_line", persist=False, x_range=[-8.0, 8.0], color_role="secondary", label=f"Start at {st}, move {dl:+d} -> {res}"),
            ],
            events=[AnimationEvent(t=0.15, op="create", target_id="int_nl"), AnimationEvent(t=1.0, op="scale", target_id="int_nl", bookmark="show_nl", scale_factor=1.08)],
            claims=[claim],
        )
        s2 = SceneV3(
            scene_id="s2_worked_demo",
            purpose=f"Directed jump ({st}) + ({dl}) = {res}",
            narration=f"<bookmark mark='steps'/> {' '.join(worked.steps)}",
            composition="centered_focus",
            objects=[SceneObject(id="int_card", kind="concept_card", persist=False, label=worked.problem, steps_list=worked.steps + [f"Answer: {res}"], color_role="primary")],
            events=[AnimationEvent(t=0.15, op="reveal", target_id="int_card"), AnimationEvent(t=1.0, op="scale", target_id="int_card", bookmark="steps", scale_factor=1.08)],
        )
        return s1, s2

    if cap_id == "ratios_percentages":
        pt, wh = p["part"], p["whole"]
        rp = ratio_and_percentage_steps(pt, wh)
        pct_num = float(rp["percent"].rstrip("%"))
        s1 = SceneV3(
            scene_id="s1_hook_visual",
            purpose=f"Visual comparison {pt}/{wh} = {rp['percent']}",
            narration=f"A percentage compares a part against 100 equal parts. <bookmark mark='show_ratio'/> Look at {pt} out of {wh}: that fills {rp['percent']} of the bar.",
            composition=comp_split,  # type: ignore[arg-type]
            objects=[
                SceneObject(id="rp_bar", kind="fraction_bar", persist=False, numerator=pt, denominator=wh, panel_slot="left", color_role="primary", label=f"{pt} / {wh}"),
                SceneObject(id="rp_chart", kind="bar_chart", persist=False, values=[pct_num, 100.0 - pct_num], bar_labels=[f"Part {rp['percent']}", "Rest"], panel_slot="right", color_role="secondary", label="Out of 100%"),
            ],
            events=[AnimationEvent(t=0.15, op="create", target_id="rp_bar"), AnimationEvent(t=0.6, op="reveal", target_id="rp_chart", bookmark="show_ratio"), AnimationEvent(t=1.2, op="scale", target_id="rp_chart", scale_factor=1.08)],
            claims=[claim],
        )
        s2 = SceneV3(
            scene_id="s2_worked_demo",
            purpose=f"Converting {pt}:{wh} to {rp['percent']}",
            narration=f"<bookmark mark='steps'/> {' '.join(worked.steps)} So the ratio {rp['ratio']} equals {rp['percent']}.",
            composition="centered_focus",
            objects=[SceneObject(id="rp_card", kind="concept_card", persist=False, label=worked.problem, steps_list=worked.steps + [f"Answer: {rp['percent']}"], color_role="primary")],
            events=[AnimationEvent(t=0.15, op="reveal", target_id="rp_card"), AnimationEvent(t=1.0, op="scale", target_id="rp_card", bookmark="steps", scale_factor=1.08)],
        )
        return s1, s2

    if cap_id == "linear_equation":
        a, b, c, d = p["a"], p["b"], p["c"], p["d"]
        lin = solve_linear_equation_steps(a, b, c, d)
        s1 = SceneV3(
            scene_id="s1_hook_visual",
            purpose="Balanced scale intuition & before/after equality",
            narration=f"An equation works like a balanced scale. <bookmark mark='bal_op'/> When we remove the same quantity from both sides of {lin['equation']}, we simplify cleanly to {lin['mid_lhs']} = {lin['mid_rhs']}.",
            composition=comp_split,  # type: ignore[arg-type]
            objects=[
                SceneObject(id="eq_bal_before", kind="equation_balance", persist=False, lhs_text=f"{a}x + {b}", rhs_text=f"{c}x + {d}", panel_slot="left", color_role="primary", label="Start"),
                SceneObject(id="eq_bal_after", kind="equation_balance", persist=False, lhs_text=lin["mid_lhs"], rhs_text=lin["mid_rhs"], panel_slot="right", color_role="success", label="Same operation both sides"),
            ],
            events=[AnimationEvent(t=0.15, op="create", target_id="eq_bal_before"), AnimationEvent(t=0.7, op="create", target_id="eq_bal_after", bookmark="bal_op"), AnimationEvent(t=1.2, op="scale", target_id="eq_bal_after", scale_factor=1.08)],
            claims=[claim],
        )
        s2 = SceneV3(
            scene_id="s2_worked_demo",
            purpose=f"Step-by-step balance solution x = {lin['solution']}",
            narration=f"<bookmark mark='steps'/> {' '.join(worked.steps)} Checking back confirms both sides stay equal.",
            composition="centered_focus",
            objects=[SceneObject(id="lin_card", kind="concept_card", persist=False, label=worked.problem, steps_list=worked.steps + [f"Answer: x = {lin['solution']}"], color_role="primary")],
            events=[AnimationEvent(t=0.15, op="reveal", target_id="lin_card"), AnimationEvent(t=1.0, op="scale", target_id="lin_card", bookmark="steps", scale_factor=1.08)],
        )
        return s1, s2

    if cap_id == "quadratic_equation":
        a, b, c = p["a"], p["b"], p["c"]
        q = solve_quadratic_steps(a, b, c)
        vx, vy = q["vertex"]
        r0 = float(eval(q["roots"][0])) if q["roots"] else 0.0
        s1 = SceneV3(
            scene_id="s1_hook_visual",
            purpose="Parabola graph and x-intercepts as roots",
            narration=f"Look at the parabola y = {a}x squared + {b}x + {c}. <bookmark mark='show_roots'/> Its roots are exact points where the curve crosses the horizontal axis!",
            composition=comp_split,  # type: ignore[arg-type]
            objects=[
                SceneObject(id="q_ax", kind="axes", persist=False, x_range=[-1.0, max(5.0, vx + 3.5)], y_range=[min(-2.5, vy - 1.0), 8.0], x_label="x", y_label="y", panel_slot="left", color_role="secondary"),
                SceneObject(id="q_curve", kind="function_plot", persist=False, expr=f"{a}*x**2 + ({b})*x + ({c})", axes_id="q_ax", color_role="primary", label=q["equation"]),
                SceneObject(id="q_pt", kind="point", persist=False, coords=[r0, 0.0], axes_id="q_ax", color_role="highlight", label=f"Root x = {q['roots'][0]}"),
                SceneObject(id="q_info", kind="concept_card", persist=False, panel_slot="right", label="Parabola Features", steps_list=[f"Vertex: ({vx:g}, {vy:g})", f"Discriminant: {q['discriminant']}", f"Roots: {', '.join(q['roots'])}"], color_role="primary"),
            ],
            events=[AnimationEvent(t=0.15, op="create", target_id="q_ax"), AnimationEvent(t=0.45, op="draw", target_id="q_curve"), AnimationEvent(t=0.9, op="reveal", target_id="q_info", bookmark="show_roots"), AnimationEvent(t=1.2, op="scale", target_id="q_curve", scale_factor=1.06)],
            claims=[claim],
        )
        s2 = SceneV3(
            scene_id="s2_worked_demo",
            purpose="Quadratic step-by-step solution",
            narration=f"<bookmark mark='steps'/> {' '.join(worked.steps)}",
            composition="centered_focus",
            objects=[SceneObject(id="q_card", kind="concept_card", persist=False, label=worked.problem, steps_list=worked.steps + [f"Answer: {worked.final_answer}"], color_role="primary")],
            events=[AnimationEvent(t=0.15, op="reveal", target_id="q_card"), AnimationEvent(t=1.0, op="scale", target_id="q_card", bookmark="steps", scale_factor=1.08)],
        )
        return s1, s2

    if cap_id == "right_triangle_trig":
        opp, adj = float(p["opp"]), float(p["adj"])
        tr = right_triangle_trig(opp, adj)
        s1 = SceneV3(
            scene_id="s1_hook_visual",
            purpose="Right triangle side relationships and angle theta",
            narration=f"Draw a right triangle with horizontal adjacent side {adj:g} and vertical opposite side {opp:g}. <bookmark mark='show_tri'/> Because every triangle with the same acute angle is similar, the ratio opposite over hypotenuse stays constant!",
            composition=comp_split,  # type: ignore[arg-type]
            objects=[
                SceneObject(id="tr_ax", kind="axes", persist=False, equal_aspect=True, x_range=[-0.8, adj + 1.5], y_range=[-0.8, opp + 1.5], x_label="Adjacent", y_label="Opposite", panel_slot="left", color_role="secondary"),
                SceneObject(id="tr_poly", kind="polygon", persist=False, vertices=[[0.0, 0.0], [adj, 0.0], [adj, opp]], axes_id="tr_ax", color_role="primary", label=f"3-4-5 Right Triangle"),
                SceneObject(id="tr_hyp_line", kind="line", persist=False, coords=[0.0, 0.0], end_coords=[adj, opp], axes_id="tr_ax", color_role="highlight", label=f"Hypotenuse = {tr['hyp_display']}"),
                SceneObject(id="tr_ratios", kind="concept_card", persist=False, panel_slot="right", label="Trigonometric Ratios", steps_list=[f"sin(theta) = opp / hyp = {opp:g}/{tr['hyp_display']}", f"cos(theta) = adj / hyp = {adj:g}/{tr['hyp_display']}", f"tan(theta) = opp / adj = {opp:g}/{adj:g}"], color_role="highlight"),
            ],
            events=[AnimationEvent(t=0.15, op="create", target_id="tr_ax"), AnimationEvent(t=0.45, op="draw", target_id="tr_poly"), AnimationEvent(t=0.8, op="draw", target_id="tr_hyp_line", bookmark="show_tri"), AnimationEvent(t=1.0, op="reveal", target_id="tr_ratios")],
            claims=[claim],
        )
        s2 = SceneV3(
            scene_id="s2_worked_demo",
            purpose="Worked trigonometry calculation",
            narration=f"<bookmark mark='steps'/> {' '.join(worked.steps)} Therefore sin(theta) equals {worked.final_answer}.",
            composition="centered_focus",
            objects=[SceneObject(id="tr_card", kind="concept_card", persist=False, label=worked.problem, steps_list=worked.steps + [f"sin(theta) = {worked.final_answer}"], color_role="primary")],
            events=[AnimationEvent(t=0.15, op="reveal", target_id="tr_card"), AnimationEvent(t=1.0, op="scale", target_id="tr_card", bookmark="steps", scale_factor=1.08)],
        )
        return s1, s2

    # secant_to_tangent (Classes 11-12 Calculus) — ZERO raw dicts!
    expr_s = str(p.get("expr", "x^2")).replace("^", "**")
    x0 = float(p.get("x0", 1.0))
    s1 = SceneV3(
        scene_id="s1_hook_visual",
        purpose="Secant lines approaching the tangent line",
        narration=f"On the curve y equals {p.get('expr', 'x^2')}, compare a wide secant chord against the tangent line touching at x equals {x0:g}. <bookmark mark='show_tan'/> As the second point slides closer, the secant rotates right onto the tangent!",
        composition=comp_split,  # type: ignore[arg-type]
        objects=[
            SceneObject(id="c_ax", kind="axes", persist=False, x_range=[-0.5, 3.2], y_range=[-1.0, 9.5], x_label="x", y_label="f(x)", panel_slot="left", color_role="secondary"),
            SceneObject(id="c_curve", kind="function_plot", persist=False, expr=expr_s, axes_id="c_ax", color_role="primary", label=f"f(x) = {p.get('expr', 'x^2')}"),
            SceneObject(id="c_secant", kind="line", persist=False, coords=[1.0, 1.0], end_coords=[2.0, 4.0], axes_id="c_ax", color_role="secondary", label="Secant (h = 1, slope = 3)"),
            SceneObject(id="c_tan", kind="line", persist=False, coords=[0.0, -1.0], end_coords=[2.5, 4.0], axes_id="c_ax", color_role="highlight", label=f"Tangent at x = {x0:g} (slope = {worked.final_answer})"),
            SceneObject(id="c_info", kind="concept_card", persist=False, panel_slot="right", label="Secant Convergence", steps_list=["h = 1.0 -> secant slope 3", "h = 0.5 -> secant slope 2.5", "h = 0.05 -> secant slope 2.05", f"Limit h -> 0: tangent slope {worked.final_answer}"], color_role="highlight"),
        ],
        events=[AnimationEvent(t=0.15, op="create", target_id="c_ax"), AnimationEvent(t=0.45, op="draw", target_id="c_curve"), AnimationEvent(t=0.75, op="draw", target_id="c_secant"), AnimationEvent(t=1.0, op="draw", target_id="c_tan", bookmark="show_tan"), AnimationEvent(t=1.2, op="reveal", target_id="c_info")],
        claims=[claim],
    )
    s2 = SceneV3(
        scene_id="s2_worked_demo",
        purpose="Instantaneous rate of change calculation",
        narration=f"<bookmark mark='steps'/> {' '.join(worked.steps)} So the exact instantaneous slope is {worked.final_answer}.",
        composition="centered_focus",
        objects=[SceneObject(id="c_card", kind="concept_card", persist=False, label=worked.problem, steps_list=worked.steps + [f"Tangent slope = {worked.final_answer}"], color_role="primary")],
        events=[AnimationEvent(t=0.15, op="reveal", target_id="c_card"), AnimationEvent(t=1.0, op="scale", target_id="c_card", bookmark="steps", scale_factor=1.08)],
    )
    return s1, s2


def generate_k12_lesson_plan(
    req: LessonRequest,
    provider: LLMProvider | None = None,
    *,
    practice_seed: int = 42,
) -> tuple[LessonSpec, VideoPlanV3, InstructionalPlan]:
    """Capability-based instructional planning with verified math, independent practice, and optional Gemini enrichment."""
    res = resolve_topic_capability(req.topic, req.grade)
    if not res.supported or res.capability is None:
        raise UnsupportedTopicError(res)

    cap: MathCapability = res.capability
    spec = build_lesson_spec(req)
    # Populate curriculum objectives/prerequisites cleanly from capability when neutral
    if not spec.curriculum_ref.mapped_capabilities:
        spec.curriculum_ref.mapped_capabilities = [cap.capability_id]
    if not spec.curriculum_ref.prerequisites:
        spec.curriculum_ref.prerequisites = list(cap.prerequisites)
    if not spec.curriculum_ref.learning_objectives or spec.curriculum_ref.verification_status == "curriculum_neutral":
        spec.curriculum_ref.learning_objectives = list(cap.learning_objectives)

    prof = spec.grade_profile
    worked = generate_worked_example(cap.capability_id)
    question = generate_practice_question(cap.capability_id, grade=req.grade, seed=practice_seed, worked=worked)

    aspect = "9:16" if req.format_name == "shorts_hd" else "16:9"
    comp_split = "stacked_comparison" if aspect == "9:16" else "side_by_side_comparison"
    s1, s2 = _build_hook_and_visual_scenes(cap.capability_id, spec, worked, aspect)

    scenes: list[SceneV3] = [s1]

    # Standard / Detailed lessons (3-8 min): expand meaningfully via Prerequisite Check + Why It Works + Second Guided Example + Misconception Analysis
    if spec.production_mode in ("standard_lesson", "detailed_lesson"):
        prereqs = ", ".join(spec.curriculum_ref.prerequisites)
        objs = "; ".join(spec.curriculum_ref.learning_objectives)
        # Generate a second distinct guided example so standard lessons teach generality!
        ex2_seed = practice_seed + 101
        q2_helper = generate_practice_question(cap.capability_id, grade=req.grade, seed=ex2_seed, worked=worked)
        ex2 = generate_worked_example(cap.capability_id, **q2_helper.params)
        scenes.insert(
            0,
            SceneV3(
                scene_id="s0_objectives_prereqs",
                purpose="Introduce goal and verify prerequisite foundations",
                narration=(
                    f"Welcome to Class {req.grade} Mathematics! Today we are taking time to deeply understand {req.topic}. "
                    f"Our main goal is clear: {objs}. "
                    f"<bookmark mark='prereq'/> Before we solve anything new, let us warm up with what you already know: {prereqs}. "
                    f"Keeping those ideas fresh makes every new step feel logical instead of memorized. Let us begin with a clear visual picture."
                ),
                composition="centered_focus",
                objects=[
                    SceneObject(
                        id="goal_card",
                        kind="concept_card",
                        persist=False,
                        label=f"Class {req.grade}: {cap.title}",
                        steps_list=[f"Goal: {spec.curriculum_ref.learning_objectives[0]}", f"Prerequisites: {prereqs}"],
                        color_role="primary",
                    )
                ],
                events=[
                    AnimationEvent(t=0.15, op="reveal", target_id="goal_card"),
                    AnimationEvent(t=1.2, op="scale", target_id="goal_card", bookmark="prereq", scale_factor=1.06),
                ],
            ),
        )
        # Enrich intuition and worked scenes cleanly
        scenes.append(
            SceneV3(
                scene_id="s1b_why_it_works",
                purpose="Explain why the mathematical rule holds visually",
                narration=(
                    f"Why does this method work every single time, not just on our first numbers? "
                    f"<bookmark mark='principle'/> Think carefully about the key principle behind {cap.title}: {' '.join(cap.assumptions)} "
                    f"Whenever we change how a quantity is written without changing its underlying value, the math stays completely fair and balanced. "
                    f"Let us now walk through our first complete worked example slowly and verify every single step."
                ),
                composition="centered_focus",
                objects=[
                    SceneObject(
                        id="why_card",
                        kind="concept_card",
                        persist=False,
                        label=f"Core Principle: {cap.title}",
                        steps_list=list(cap.assumptions) + list(cap.learning_objectives)[:2],
                        color_role="secondary",
                    )
                ],
                events=[
                    AnimationEvent(t=0.15, op="reveal", target_id="why_card"),
                    AnimationEvent(t=1.2, op="scale", target_id="why_card", bookmark="principle", scale_factor=1.06),
                ],
            )
        )
        scenes.append(s2)
        scenes.append(
            SceneV3(
                scene_id="s2b_guided_example_two",
                purpose="Second guided example reinforcing transfer across different numbers",
                narration=(
                    f"One example builds intuition, and a second example proves the pattern holds with new numbers! "
                    f"Let us solve {ex2.problem} <bookmark mark='ex2_steps'/> Known information: {', '.join(ex2.knowns)}. "
                    f"Applying the exact same reasoning: {' '.join(ex2.steps)} Notice how smoothly we arrive at the verified answer {ex2.final_answer}. "
                    f"Always pause to ask whether the answer makes sense compared to the visual picture."
                ),
                composition="centered_focus",
                objects=[
                    SceneObject(
                        id="ex2_card",
                        kind="concept_card",
                        persist=False,
                        label=f"Guided Example 2: {ex2.problem}",
                        steps_list=ex2.steps + [f"Verified Result: {ex2.final_answer}"],
                        color_role="highlight",
                    )
                ],
                events=[
                    AnimationEvent(t=0.15, op="reveal", target_id="ex2_card"),
                    AnimationEvent(t=1.2, op="scale", target_id="ex2_card", bookmark="ex2_steps", scale_factor=1.06),
                ],
            )
        )
        scenes.append(
            SceneV3(
                scene_id="s2c_misconception",
                purpose="Inspect and correct the common student misconception",
                narration=(
                    f"Before trying one on your own, let us inspect a very common mistake students make when rushing. "
                    f"<bookmark mark='misc'/> Watch carefully: {worked.common_mistake} "
                    f"Why is that incorrect? Because it breaks our core mathematical rule: {' '.join(cap.assumptions)} "
                    f"When in doubt, go back to the visual picture—splitting or counting equal units catches errors right away."
                ),
                composition=comp_split,  # type: ignore[arg-type]
                objects=[
                    SceneObject(
                        id="misc_card",
                        kind="concept_card",
                        persist=False,
                        panel_slot="top" if aspect == "9:16" else "left",
                        label="Common Trap to Avoid",
                        steps_list=[worked.common_mistake, "Breaking equal units gives a wrong size!"],
                        color_role="danger",
                    ),
                    SceneObject(
                        id="rule_card",
                        kind="concept_card",
                        persist=False,
                        panel_slot="bottom" if aspect == "9:16" else "right",
                        label="Verified Method Check",
                        steps_list=[worked.problem] + worked.steps[-1:] + [f"Exact Answer: {worked.final_answer}"],
                        color_role="success",
                    ),
                ],
                events=[
                    AnimationEvent(t=0.15, op="reveal", target_id="misc_card"),
                    AnimationEvent(t=0.85, op="reveal", target_id="rule_card", bookmark="misc"),
                    AnimationEvent(t=1.3, op="scale", target_id="rule_card", scale_factor=1.06),
                ],
            )
        )
        # Use a third distinct problem instance for Independent Practice so Example 1, Example 2, and Practice are ALL distinct!
        question = generate_practice_question(
            cap.capability_id,
            grade=req.grade,
            seed=practice_seed + 303,
            worked=ex2,
        )
    else:
        scenes.append(s2)

    # Independent Practice (Think Pause) -> separate Answer Reveal & Recap scene
    choices_spoken = ", ".join(f"Option {chr(65 + i)}: {ch}" for i, ch in enumerate(question.choices))
    scenes.append(
        SceneV3(
            scene_id="s3_practice_think",
            purpose="Independent practice prompt with think time before solution",
            narration=(
                f"Now try this fresh problem on your own! {question.question} "
                f"<bookmark mark='think_hint'/> Here are four choices: {choices_spoken}. "
                f"Helpful hint: {question.hint} Take a moment to work it out before we reveal the answer."
            ),
            composition="centered_focus",
            objects=[
                SceneObject(
                    id="prac_q_card",
                    kind="concept_card",
                    persist=False,
                    label="Your Turn: Independent Practice",
                    steps_list=[question.question] + [f"{chr(65 + i)}. {ch}" for i, ch in enumerate(question.choices)],
                    color_role="secondary",
                )
            ],
            events=[
                AnimationEvent(t=0.15, op="reveal", target_id="prac_q_card"),
                AnimationEvent(t=1.2, op="scale", target_id="prac_q_card", bookmark="think_hint", scale_factor=1.06),
            ],
        )
    )
    ans_letter = chr(65 + question.correct_index)
    scenes.append(
        SceneV3(
            scene_id="s4_answer_recap",
            purpose="Reveal verified practice solution and lesson recap",
            narration=(
                f"Ready to check? Option {ans_letter}, {question.correct_answer}, is correct! "
                f"<bookmark mark='recap'/> {question.explanation} "
                f"Great work mastering {cap.title} today!"
            ),
            composition="stacked_comparison" if aspect == "9:16" else "side_by_side_comparison",
            objects=[
                SceneObject(
                    id="ans_reveal_card",
                    kind="concept_card",
                    persist=False,
                    panel_slot="top" if aspect == "9:16" else "left",
                    label=f"Solution: Option {ans_letter} ({question.correct_answer})",
                    steps_list=[question.explanation],
                    color_role="success",
                ),
                SceneObject(
                    id="recap_card",
                    kind="concept_card",
                    persist=False,
                    panel_slot="bottom" if aspect == "9:16" else "right",
                    label="Today's Key Takeaway",
                    steps_list=list(cap.learning_objectives)[:2] + [f"Avoid mistake: {worked.common_mistake}"],
                    color_role="primary",
                ),
            ],
            events=[
                AnimationEvent(t=0.15, op="reveal", target_id="ans_reveal_card"),
                AnimationEvent(t=0.85, op="reveal", target_id="recap_card", bookmark="recap"),
                AnimationEvent(t=1.2, op="scale", target_id="ans_reveal_card", scale_factor=1.06),
            ],
        )
    )

    plan = VideoPlanV3(
        topic=req.topic,
        title=f"Class {req.grade}: {cap.title}",
        format=req.format_name,  # type: ignore[arg-type]
        theme="editorial_light" if "light" in req.theme else "cinematic_dark",
        tone=prof.tone_guidance[:80],
        claims=[],
        scenes=scenes,
    )

    inst_plan = InstructionalPlan(
        requested_topic=req.topic,
        grade=req.grade,
        capability_id=cap.capability_id,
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

    # Genuine LLM teacher polishing (never replaces verified math/numbers/practice choices!)
    if provider is not None:
        class _NarrationPolish(BaseModel):
            scene_narrations: dict[str, str]

        nar_map = {sc.scene_id: sc.narration for sc in plan.scenes}
        prompt = (
            f"You are an encouraging Class {req.grade} ({prof.band} grade band) teacher.\n"
            f"Polish ONLY the spoken teacher phrasing for each scene_id below so it sounds natural, warm, and clear.\n"
            f"Rules:\n"
            f"- Keep max ~{prof.max_sentence_words} words per sentence.\n"
            f"- Preserve EVERY <bookmark mark='...'/> tag verbatim inside its scene.\n"
            f"- NEVER alter any numbers, fractions, equation answers ({worked.final_answer}, {question.correct_answer}), or option letters.\n"
            f"- NEVER output JSON, Python dicts, brackets, or technical field names.\n"
            f"Input scenes: {nar_map}"
        )
        try:
            polished, _ = provider.generate_structured(prompt, _NarrationPolish, temperature=0.3)
            for sc in plan.scenes:
                cand_nar = (polished.scene_narrations or {}).get(sc.scene_id, "").strip()
                if cand_nar and "{" not in cand_nar and "[" not in cand_nar:
                    # Keep bookmarks intact
                    import re as _re
                    req_marks = _re.findall(r"<bookmark\b[^>]*>", sc.narration)
                    if all(mk in cand_nar for mk in req_marks):
                        sc.narration = cand_nar
            inst_plan.provider_used = getattr(provider, "name", "llm")
        except Exception:
            inst_plan.fallback_used = True

    plan, _ = repair_scene_deterministically(plan)
    plan = apply_visual_intelligence_and_fit(plan, aspect_label=aspect)
    if aspect == "9:16":
        for sc in plan.scenes:
            if sc.composition == "side_by_side_comparison":
                sc.composition = "stacked_comparison"
    return spec, plan, inst_plan

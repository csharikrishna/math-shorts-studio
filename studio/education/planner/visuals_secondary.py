"""Middle and high school (6-12) visual hook and worked scene builders."""

from __future__ import annotations

import math

from studio.ai.expr import compile_expr
from studio.ai.scene_schema import (
    AnimationEvent,
    SceneObject,
    SceneV3,
    StructuredClaim,
    SweepKeyframe,
)
from studio.education.math_engine import (
    WorkedExample,
    calculus_secant_to_tangent,
    exact_coordinate_slope,
    exact_definite_integral,
    exact_statistics_mean_median,
    ratio_and_percentage_steps,
    right_triangle_trig,
    safe_numeric_from_sympy_str,
    solve_linear_equation_steps,
    solve_quadratic_steps,
)
from studio.education.planner.claims import _segment_sweep
from studio.education.profiles import LessonSpec
from studio.education.teaching_steps import linear_states
from studio.education.visual_progressions import (
    median_indices,
    midpoint_rectangles,
    percent_model,
    sorting_states,
)


def build_secondary_visual_scenes(
    cap_id: str,
    spec: LessonSpec,
    worked: WorkedExample,
    aspect: str,
    claim: StructuredClaim,
    comp_split: str,
) -> tuple[SceneV3, SceneV3]:
    """Build animated visual scenes for middle and high school capabilities."""
    p = worked.params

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


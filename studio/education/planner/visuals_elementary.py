"""Elementary K-5 visual hook and worked scene builders."""

from __future__ import annotations

from studio.ai.scene_schema import (
    AnimationEvent,
    SceneObject,
    SceneV3,
    StructuredClaim,
    SweepKeyframe,
)
from studio.education.math_engine import (
    WorkedExample,
    exact_decimal_add,
    exact_factors_multiples,
    exact_fraction_add,
    exact_fraction_equivalent,
    place_value_decompose,
)
from studio.education.planner.claims import _namespace_example_scene, _segment_sweep
from studio.education.profiles import LessonSpec
from studio.education.visual_progressions import row_counts, sharing_states


def build_elementary_visual_scenes(
    cap_id: str,
    spec: LessonSpec,
    worked: WorkedExample,
    aspect: str,
    claim: StructuredClaim,
    comp_split: str,
) -> tuple[SceneV3, SceneV3] | None:
    """Build animated visual scenes for elementary K-5 capabilities, or None."""
    p = worked.params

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


    return None

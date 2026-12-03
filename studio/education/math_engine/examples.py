"""Seeded parameter sampling and worked example generation for K-12 capabilities."""

from __future__ import annotations

import math
import random
from typing import Any

from studio.education.objective_variants import select_variant
from studio.education.math_engine.models import WorkedExample
from studio.education.math_engine.solvers import (
    array_multiplication_facts,
    calculus_secant_to_tangent,
    exact_area_perimeter,
    exact_coordinate_slope,
    exact_decimal_add,
    exact_definite_integral,
    exact_division_sharing,
    exact_exponents_powers,
    exact_factors_multiples,
    exact_fraction_add,
    exact_fraction_equivalent,
    exact_statistics_mean_median,
    exact_whole_addition,
    exact_whole_subtraction,
    integer_number_line_op,
    place_value_decompose,
    ratio_and_percentage_steps,
    right_triangle_trig,
    solve_linear_equation_steps,
    solve_quadratic_steps,
)


def sample_capability_params(
    cap_id: str,
    *,
    grade: int = 5,
    difficulty: str = "standard",
    seed: int = 0,
    exclude_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate genuine seed-, grade-, and difficulty-dependent problem parameters."""
    rng = random.Random(seed)
    excl = exclude_params or {}
    for _ in range(25):
        cand: dict[str, Any] = {}
        if cap_id == "addition_concrete":
            hi = 5 if difficulty == "foundational" else (9 if grade <= 2 else 12)
            cand = {"a": rng.randint(2, hi), "b": rng.randint(2, hi)}
        elif cap_id == "subtraction_concrete":
            hi = 9 if difficulty == "foundational" else 16
            tot = rng.randint(5, hi)
            cand = {"total": tot, "take_away": rng.randint(2, tot - 1)}
        elif cap_id == "place_value":
            hi = 59 if difficulty == "foundational" else 98
            cand = {"n": rng.randint(14, hi) // 10 * 10 + rng.randint(2, 9)}
        elif cap_id == "multiplication_array":
            hi = 5 if difficulty == "foundational" else (8 if difficulty == "standard" else 10)
            cand = {"rows": rng.randint(2, min(6, hi)), "cols": rng.randint(3, hi)}
        elif cap_id == "division_sharing":
            grp = rng.randint(2, 5 if difficulty == "foundational" else 7)
            q = rng.randint(2, 6)
            rem = 0 if difficulty == "foundational" else rng.choice([0, 1, 2])
            cand = {"total": grp * q + min(rem, grp - 1), "groups": grp}
        elif cap_id == "factors_multiples":
            cand = {"n": rng.choice([12, 16, 18, 20, 24, 28, 30, 36])}
        elif cap_id == "equivalent_fractions":
            bases = [(1, 2), (1, 3), (2, 3), (3, 4), (2, 5)] if difficulty != "challenge" else [(3, 5), (4, 7), (5, 6)]
            nm, dn = rng.choice(bases)
            cand = {"num": nm, "den": dn, "factor": rng.randint(2, 3 if grade <= 4 else 4)}
        elif cap_id in ("fraction_addition", "adding_fractions"):
            pairs = [
                (1, 2, 1, 3), (1, 3, 1, 4), (1, 2, 1, 5), (2, 3, 1, 4),
                (1, 4, 2, 5), (3, 4, 1, 6), (2, 5, 1, 2),
            ]
            an, ad, bn, bd = rng.choice(pairs)
            cand = {"a_num": an, "a_den": ad, "b_num": bn, "b_den": bd}
        elif cap_id == "decimal_arithmetic":
            a_h = rng.choice([15, 25, 32, 45, 54])
            b_h = rng.choice([12, 23, 35, 41])
            cand = {"a_hundredths": a_h, "b_hundredths": b_h}
        elif cap_id in ("integer_number_line", "integers"):
            st = rng.choice([-5, -4, -3, -2, 2, 3, 4])
            dl = rng.choice([-6, -4, -3, 3, 5, 6, 7])
            if abs(st + dl) > 8:
                dl = -abs(dl) if st > 0 else abs(dl)
            cand = {"start": st, "delta": dl}
        elif cap_id == "ratios_percentages":
            wh = rng.choice([4, 5, 10, 20, 25, 50] if difficulty != "challenge" else [8, 20, 40])
            pt = rng.randint(1, wh - 1)
            cand = {"part": pt, "whole": wh}
        elif cap_id == "area_perimeter":
            cand = {"width": rng.randint(3, 9), "height": rng.randint(2, 7)}
        elif cap_id == "exponents_powers":
            cand = {"base": rng.randint(2, 5), "exp": rng.randint(2, 4)}
        elif cap_id == "linear_equation":
            sol = rng.randint(2, 7)
            c = 0 if (difficulty == "foundational" or grade <= 6) else rng.randint(1, 3)
            a = c + rng.randint(2, 4)
            b = rng.randint(2, 9)
            d = (a - c) * sol + b
            cand = {"a": a, "b": b, "c": c, "d": d}
        elif cap_id == "coordinate_points":
            x1, y1 = rng.randint(-3, 2), rng.randint(-2, 3)
            dx = rng.randint(2, 4)
            dy = rng.randint(-3, 5) or 2
            cand = {"x1": x1, "y1": y1, "x2": x1 + dx, "y2": y1 + dy}
        elif cap_id == "statistics_mean_median":
            m = rng.randint(4, 9)
            vals = sorted([max(1, m - 2), m, m + rng.choice([0, 1]), m + 2, m + rng.choice([3, 4])])
            rng.shuffle(vals)
            cand = {"values": vals}
        elif cap_id == "quadratic_equation":
            r1 = rng.randint(1, 4)
            r2 = rng.randint(r1 + 1, 6)
            cand = {"a": 1, "b": -(r1 + r2), "c": r1 * r2}
        elif cap_id == "right_triangle_trig":
            triples = [(3.0, 4.0), (5.0, 12.0), (8.0, 15.0), (6.0, 8.0), (9.0, 12.0)]
            opp, adj = rng.choice(triples)
            cand = {"opp": opp, "adj": adj}
        elif cap_id in ("secant_to_tangent", "calculus"):
            expr_s = rng.choice(["x^2", "x^2 + 2*x", "0.5*x^2"])
            x0 = float(rng.choice([1, 2, 3]))
            cand = {"expr": expr_s, "x0": x0}
        elif cap_id == "definite_integral_area":
            expr_s = rng.choice(["x", "x^2", "x + 1"])
            cand = {"expr": expr_s, "a": 0.0, "b": float(rng.choice([2, 3, 4]))}
        else:
            raise ValueError(f"Unknown capability_id: {cap_id!r}")

        if cand != excl:
            return cand
    return cand


def generate_worked_example(
    kind: str,
    *,
    grade: int = 5,
    difficulty: str = "standard",
    seed: int = 10,
    objective_variant: str | None = None,
    **kwargs: Any,
) -> WorkedExample:
    variant = select_variant(kind, explicit=objective_variant or None)
    p = {**sample_capability_params(kind, grade=grade, difficulty=difficulty, seed=seed), **kwargs}
    if kind == "addition_concrete":
        a, b = int(p["a"]), int(p["b"])
        r = exact_whole_addition(a, b)
        return WorkedExample(
            capability_id="addition_concrete",
            problem=f"Add {a} + {b} using counting groups.",
            knowns=[f"First group has {a} objects", f"Second group has {b} objects"],
            goal="Combine both groups to find the total.",
            steps=r["steps"],
            final_answer=str(r["sum"]),
            common_mistake="Recounting one item twice or stopping after the first group.",
            params={"a": a, "b": b},
            seed=seed,
        )
    if kind == "subtraction_concrete":
        tot, ta = int(p["total"]), int(p["take_away"])
        r = exact_whole_subtraction(tot, ta)
        return WorkedExample(
            capability_id="subtraction_concrete",
            problem=f"Subtract {tot} - {ta}.",
            knowns=[f"Start with {tot} objects", f"Take away {ta} objects"],
            goal="Count how many objects remain.",
            steps=r["steps"],
            final_answer=str(r["remaining"]),
            common_mistake=f"Adding {tot} + {ta} instead of taking away {ta}.",
            params={"total": tot, "take_away": ta},
            seed=seed,
        )
    if kind == "place_value":
        n = int(p["n"])
        r = place_value_decompose(n)
        return WorkedExample(
            capability_id="place_value",
            problem=f"Break apart {n} into tens and ones.",
            knowns=[f"Number {n}"],
            goal="Express as tens plus ones.",
            steps=r["steps"],
            final_answer=r["expanded"],
            common_mistake=f"Reading the tens digit {r['tens']} as {r['tens']} ones instead of {r['tens'] * 10}.",
            params={"n": n},
            seed=seed,
        )
    if kind == "multiplication_array":
        rows, cols = int(p["rows"]), int(p["cols"])
        r = array_multiplication_facts(rows, cols)
        return WorkedExample(
            capability_id="multiplication_array",
            problem=f"Find {rows} times {cols} using a rectangular array.",
            knowns=[f"{rows} equal rows", f"{cols} tiles per row"],
            goal="Compute total tiles.",
            steps=r["steps"],
            final_answer=str(r["product"]),
            common_mistake=f"Adding {rows} + {cols} = {rows + cols} instead of multiplying.",
            params={"rows": rows, "cols": cols},
            seed=seed,
        )
    if kind == "division_sharing":
        tot, grps = int(p["total"]), int(p["groups"])
        r = exact_division_sharing(tot, grps)
        ans = f"{r['per_group']}" if r["remainder"] == 0 else f"{r['per_group']} remainder {r['remainder']}"
        return WorkedExample(
            capability_id="division_sharing",
            problem=f"Share {tot} items equally among {grps} groups.",
            knowns=[f"{tot} total items", f"{grps} equal groups"],
            goal="Find how many items each group receives.",
            steps=r["steps"],
            final_answer=ans,
            common_mistake="Giving unequal amounts to different groups.",
            params={"total": tot, "groups": grps},
            seed=seed,
        )
    if kind == "factors_multiples":
        n = int(p["n"])
        r = exact_factors_multiples(n)
        return WorkedExample(
            capability_id="factors_multiples",
            problem=f"Find all factors of {n}.",
            knowns=[f"Target product {n}"],
            goal="List all positive divisors of n.",
            steps=r["steps"],
            final_answer=", ".join(str(v) for v in r["factors"]),
            common_mistake="Forgetting 1 and the number itself as factors.",
            params={"n": n},
            seed=seed,
        )
    if kind == "equivalent_fractions":
        nm, dn, fc = int(p["num"]), int(p["den"]), int(p["factor"])
        r = exact_fraction_equivalent(nm, dn, fc)
        return WorkedExample(
            capability_id="equivalent_fractions",
            problem=f"Find an equivalent fraction to {nm}/{dn} by subdividing each part into {fc} pieces.",
            knowns=[f"Base fraction {nm}/{dn}", f"Subdivision factor {fc}"],
            goal="Scale both numerator and denominator cleanly.",
            steps=r["steps"],
            final_answer=r["equivalent"],
            common_mistake="Multiplying only the top or only the bottom.",
            params={"num": nm, "den": dn, "factor": fc},
            seed=seed,
        )
    if kind in ("fraction_addition", "adding_fractions"):
        an, ad, bn, bd = int(p["a_num"]), int(p["a_den"]), int(p["b_num"]), int(p["b_den"])
        r = exact_fraction_add(an, ad, bn, bd)
        return WorkedExample(
            capability_id="fraction_addition",
            problem=f"Add {r['a']} + {r['b']}.",
            knowns=[f"First fraction {r['a']}", f"Second fraction {r['b']}"],
            goal="Add using a common denominator and simplify.",
            steps=r["steps"],
            final_answer=r["sum_simplified"],
            common_mistake=f"Adding numerators and denominators directly to get {an + bn}/{ad + bd}.",
            params={"a_num": an, "a_den": ad, "b_num": bn, "b_den": bd},
            seed=seed,
        )
    if kind == "decimal_arithmetic":
        ah, bh = int(p["a_hundredths"]), int(p["b_hundredths"])
        r = exact_decimal_add(ah, bh)
        return WorkedExample(
            capability_id="decimal_arithmetic",
            problem=f"Add {r['a_dec']} + {r['b_dec']}.",
            knowns=[f"{ah} hundredths", f"{bh} hundredths"],
            goal="Combine aligned hundredths accurately.",
            steps=r["steps"],
            final_answer=r["sum_dec"],
            common_mistake="Misaligning tenths and hundredths digits.",
            params={"a_hundredths": ah, "b_hundredths": bh},
            seed=seed,
        )
    if kind in ("integer_number_line", "integers"):
        st, dl = int(p["start"]), int(p["delta"])
        r = integer_number_line_op(st, dl)
        return WorkedExample(
            capability_id="integer_number_line",
            problem=f"Compute ({st}) + ({dl}) on a number line.",
            knowns=[f"Start {st}", f"Step {dl:+d}"],
            goal="Locate the final integer.",
            steps=r["steps"],
            final_answer=str(r["result"]),
            common_mistake="Moving in the wrong direction for negative steps.",
            params={"start": st, "delta": dl},
            seed=seed,
        )
    if kind == "ratios_percentages":
        pt, wh = int(p["part"]), int(p["whole"])
        r = ratio_and_percentage_steps(pt, wh)
        return WorkedExample(
            capability_id="ratios_percentages",
            problem=f"Express {pt} out of {wh} as a percentage.",
            knowns=[f"Part {pt}", f"Whole {wh}"],
            goal="Convert part/whole into parts per hundred.",
            steps=r["steps"],
            final_answer=r["percent"],
            common_mistake=f"Writing {pt}/{wh} directly as {pt}{wh}% without scaling to 100.",
            params={"part": pt, "whole": wh},
            seed=seed,
        )
    if kind == "area_perimeter":
        w, h = int(p["width"]), int(p["height"])
        r = exact_area_perimeter(w, h)
        return WorkedExample(
            capability_id="area_perimeter",
            objective_variant=variant,
            problem=f"Find the {variant} of a {w} by {h} rectangle.",
            knowns=[f"Width {w}", f"Height {h}"],
            goal="Measure the total boundary length." if variant == "perimeter" else "Count total unit squares inside.",
            steps=r["steps"],
            final_answer=str(r[variant]),
            common_mistake=(f"Multiplying width and height gives area {r['area']}, not perimeter." if variant == "perimeter"
                            else f"Adding all four sides (perimeter = {r['perimeter']}) instead of multiplying width and height."),
            params={"width": w, "height": h},
            seed=seed,
        )
    if kind == "exponents_powers":
        bs, ex = int(p["base"]), int(p["exp"])
        r = exact_exponents_powers(bs, ex)
        return WorkedExample(
            capability_id="exponents_powers",
            problem=f"Evaluate {bs}^{ex}.",
            knowns=[f"Base {bs}", f"Exponent {ex}"],
            goal="Multiply base by itself exp times.",
            steps=r["steps"],
            final_answer=str(r["value"]),
            common_mistake=f"Computing {bs} times {ex} = {bs * ex} instead of repeated multiplication.",
            params={"base": bs, "exp": ex},
            seed=seed,
        )
    if kind == "linear_equation":
        a, b, c, d = int(p["a"]), int(p["b"]), int(p["c"]), int(p["d"])
        r = solve_linear_equation_steps(a, b, c, d)
        return WorkedExample(
            capability_id="linear_equation",
            problem=f"Solve {r['equation']} for x.",
            knowns=[r["equation"]],
            goal="Keep both sides balanced and isolate x.",
            steps=r["steps"],
            final_answer=f"x = {r['solution']}",
            common_mistake="Operating on only one side of the balance.",
            params={"a": a, "b": b, "c": c, "d": d},
            seed=seed,
        )
    if kind == "coordinate_points":
        x1, y1, x2, y2 = int(p["x1"]), int(p["y1"]), int(p["x2"]), int(p["y2"])
        r = exact_coordinate_slope(x1, y1, x2, y2)
        return WorkedExample(
            capability_id="coordinate_points",
            problem=f"Find the slope between ({x1}, {y1}) and ({x2}, {y2}).",
            knowns=[f"Point A ({x1}, {y1})", f"Point B ({x2}, {y2})"],
            goal="Compute rise over run.",
            steps=r["steps"],
            final_answer=r["slope"],
            common_mistake="Dividing run over rise instead of rise over run.",
            params={"x1": x1, "y1": y1, "x2": x2, "y2": y2},
            seed=seed,
        )
    if kind == "statistics_mean_median":
        vals = list(p["values"])
        r = exact_statistics_mean_median(vals)
        return WorkedExample(
            capability_id="statistics_mean_median",
            objective_variant=variant,
            problem=f"Find the {variant} of {', '.join(str(v) for v in vals)}.",
            knowns=[f"Sorted values {r['sorted']}"],
            goal={"median":"Find the exact middle value after sorting.", "mean":"Divide the total by the number of values.", "range":"Subtract the smallest value from the largest."}[variant],
            steps=r["steps"] + ([f"Subtract the minimum {min(vals)} from the maximum {max(vals)} to obtain range {r['range']}."] if variant=="range" else []),
            final_answer=str(r[variant]),
            common_mistake={"median":"Picking the middle element before sorting the list.", "mean":"Dividing by the wrong count or selecting the middle value instead.", "range":"Using the largest value alone instead of subtracting the smallest."}[variant],
            params={"values": vals},
            seed=seed,
        )
    if kind == "quadratic_equation":
        a, b, c = int(p["a"]), int(p["b"]), int(p["c"])
        r = solve_quadratic_steps(a, b, c)
        ans = ", ".join(f"x = {rt}" for rt in r["roots"])
        return WorkedExample(
            capability_id="quadratic_equation",
            problem=f"Find the roots of {r['equation']}.",
            knowns=[r["equation"]],
            goal="Solve for the x-intercepts.",
            steps=r["steps"],
            final_answer=ans,
            common_mistake="Flipping the signs of the roots after factoring.",
            params={"a": a, "b": b, "c": c},
            seed=seed,
        )
    if kind == "right_triangle_trig":
        opp, adj = float(p["opp"]), float(p["adj"])
        r = right_triangle_trig(opp, adj)
        return WorkedExample(
            capability_id="right_triangle_trig",
            objective_variant=variant,
            problem=f"In a right triangle with opposite side {opp:g} and adjacent side {adj:g}, find {variant}(theta).",
            knowns=[f"Opposite = {opp:g}", f"Adjacent = {adj:g}", f"Hypotenuse = {r['hyp_display']}"],
            goal={"sin":"Compute opposite / hypotenuse.", "cos":"Compute adjacent / hypotenuse.", "tan":"Compute opposite / adjacent."}[variant],
            steps=r["steps"],
            final_answer=str(r[variant+"_frac"]),
            common_mistake="Choosing a ratio that uses the wrong pair of sides relative to theta.",
            params={"opp": opp, "adj": adj},
            seed=seed,
        )
    if kind in ("secant_to_tangent", "calculus"):
        expr_s = str(p["expr"])
        x0 = float(p["x0"])
        r = calculus_secant_to_tangent(expr_s, x0)
        return WorkedExample(
            capability_id="secant_to_tangent",
            problem=f"Find the instantaneous slope of f(x) = {r['expr']} at x = {x0:g}.",
            knowns=[f"f(x) = {r['expr']}", f"f'(x) = {r['derivative_expr']}"],
            goal=f"Find the tangent slope at x = {x0:g}.",
            steps=[r["secant_summary"], f"Evaluating f'({x0:g}) confirms exact slope {r['exact_slope']:g}."],
            final_answer=f"{r['exact_slope']:g}",
            common_mistake="Evaluating f(x0) instead of f'(x0).",
            params={"expr": expr_s, "x0": x0},
            seed=seed,
        )
    if kind == "definite_integral_area":
        expr_s, a, b = str(p["expr"]), float(p["a"]), float(p["b"])
        r = exact_definite_integral(expr_s, a, b)
        return WorkedExample(
            capability_id="definite_integral_area",
            problem=f"Find the area under f(x) = {expr_s} from x = {a:g} to x = {b:g}.",
            knowns=[f"Curve y = {expr_s}", f"Interval [{a:g}, {b:g}]"],
            goal="Compute the definite integral.",
            steps=r["steps"],
            final_answer=r["integral_exact_text"],
            common_mistake=("Assuming midpoint sums are always exact for every curve." if r["midpoint_exact"] else "Stopping at a rectangle approximation instead of the exact integral."),
            params={"expr": expr_s, "a": a, "b": b},
            seed=seed,
        )
    raise ValueError(f"Unsupported worked-example capability: {kind!r}")


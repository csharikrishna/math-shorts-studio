"""Deterministic MCQ practice question generation with verified distractors."""

from __future__ import annotations

from fractions import Fraction
import math
import random
from typing import Any
import sympy as sp

from studio.ai.expr import compile_expr
from studio.education.math_engine.examples import (
    generate_worked_example,
    sample_capability_params,
)
from studio.education.math_engine.models import (
    PracticeQuestion,
    _distinct_randomized_choices,
    safe_numeric_from_sympy_str,
)
from studio.education.math_engine.solvers import (
    exact_decimal_add,
    exact_factors_multiples,
    exact_fraction_add,
    exact_fraction_equivalent,
    exact_statistics_mean_median,
    right_triangle_trig,
    solve_linear_equation_steps,
)
from studio.education.objective_variants import select_variant
from studio.education.safe_math import parse_school_expression


def generate_practice_question(
    kind: str,
    grade: int = 5,
    *,
    difficulty: str = "standard",
    seed: int = 42,
    worked: WorkedExample | None = None,
    objective_variant: str | None = None,
    **kwargs: Any,
) -> PracticeQuestion:
    """Generate a mathematically distinct, verified independent practice exercise via seeded sampling."""
    excl = worked.params if worked else None
    p_kwargs = {
        **sample_capability_params(kind, grade=grade, difficulty=difficulty, seed=seed + 17, exclude_params=excl),
        **kwargs,
    }
    variant = select_variant(kind, explicit=objective_variant or (worked.objective_variant if worked else None) or None)
    we_p = generate_worked_example(kind, grade=grade, difficulty=difficulty, seed=seed + 17, objective_variant=variant, **p_kwargs)
    ans = we_p.final_answer
    strict_choices = False

    if kind == "addition_concrete":
        a, b = p_kwargs["a"], p_kwargs["b"]
        dists = [str(a + b + 1), str(max(1, a + b - 1)), str(abs(a - b) + 1)]
        hint = f"Start at {a} and count on {b} more objects."
    elif kind == "subtraction_concrete":
        tot, ta = p_kwargs["total"], p_kwargs["take_away"]
        dists = [str(tot + ta), str(max(0, tot - ta - 1)), str(tot - ta + 1)]
        hint = f"Count backward {ta} steps from {tot}."
    elif kind == "place_value":
        n = p_kwargs["n"]
        t, o = n // 10, n % 10
        dists = [f"{t} + {o}", f"{o * 10} + {t}", f"{t * 100} + {o}"]
        hint = "Count how many groups of 10 fit inside the number."
    elif kind == "multiplication_array":
        r, c = p_kwargs["rows"], p_kwargs["cols"]
        dists = [str(r + c), str(r * c + c), str(max(1, r * c - r))]
        hint = f"Add {c} together {r} times."
    elif kind == "division_sharing":
        total, groups = p_kwargs["total"], p_kwargs["groups"]
        q, rem = divmod(total, groups)
        def answer(quotient: int, remainder: int) -> str:
            return str(quotient) if remainder == 0 else f"{quotient} remainder {remainder}"
        dists = [answer(q+1, rem), answer(max(0,q-1),rem), answer(q,(rem+1)%groups)]
        hint = "Check that quotient times groups plus remainder equals the total."
    elif kind == "factors_multiples":
        n = p_kwargs["n"]
        factors = exact_factors_multiples(n)["factors"]
        def listed(values: list[int]) -> str:
            return ", ".join(str(v) for v in sorted(set(values)))
        nonfactor = next(k for k in range(2,n+2) if n%k)
        dists = [listed(factors[1:]), listed(factors[:-1]), listed(factors+[nonfactor])]
        hint = "List every positive integer that divides the number without a remainder."
    elif kind == "equivalent_fractions":
        nm, dn, fc = p_kwargs["num"], p_kwargs["den"], p_kwargs["factor"]
        dists = [f"{nm}/{dn * fc}", f"{nm * fc}/{dn}", f"{nm + fc}/{dn + fc}"]
        hint = f"Multiply BOTH numerator and denominator by {fc}."
    elif kind in ("fraction_addition", "adding_fractions"):
        an, ad, bn, bd = p_kwargs["a_num"], p_kwargs["a_den"], p_kwargs["b_num"], p_kwargs["b_den"]
        dists = [f"{an + bn}/{ad + bd}", f"{an + bn}/{max(ad, bd)}", f"{an * bn}/{ad * bd}"]
        hint = f"Rewrite both fractions using denominator {math.lcm(ad, bd)} first."
    elif kind == "decimal_arithmetic":
        ah, bh = p_kwargs["a_hundredths"], p_kwargs["b_hundredths"]
        dists = [f"{(ah + bh + 10) / 100:.2f}", f"{abs(ah - bh) / 100:.2f}", f"{(ah + bh) / 1000:.3f}"]
        hint = f"Add {ah} hundredths and {bh} hundredths on a 100-square grid."
    elif kind in ("integer_number_line", "integers"):
        st, dl = p_kwargs["start"], p_kwargs["delta"]
        dists = [str(st - dl), str(abs(st + dl) + 2), str(-st - dl)]
        hint = f"Start at {st} and step {abs(dl)} units to the {'right' if dl >= 0 else 'left'}."
    elif kind == "ratios_percentages":
        pt, wh = p_kwargs["part"], p_kwargs["whole"]
        pct = Fraction(100 * pt, wh)
        # Confuse raw counts with percentages, forget the scaling, or
        # confuse the complement. Keep exact values even for repeating ratios.
        candidates = [Fraction(pt), Fraction(wh), Fraction(pt, wh),
                      100 - pct, pct / 10, pct * 10, pct + 1, pct + 2, pct + 3]
        dists = [f"{v}%" for v in candidates]
        strict_choices = True
        hint = f"Multiply {pt}/{wh} by 100 to find the percentage."
    elif kind == "area_perimeter":
        w, h = p_kwargs["width"], p_kwargs["height"]
        area = w * h
        if variant == "perimeter":
            perim=2*(w+h)
            dists=[str(v) for v in (area,w+h,2*w+h,w+2*h,2*w,2*h,perim+1,perim-1,perim+2)]
            hint="Add all four sides: width + height + width + height."
        else:
            dists = [str(v) for v in (2*(w+h), w+h, w*w, h*h,
                                      (w-1)*h, w*(h-1), area+w, area+h, area+w+h)]
            hint = "Multiply width by height; perimeter measures the boundary instead."
        strict_choices = True
    elif kind == "exponents_powers":
        b, e = p_kwargs["base"], p_kwargs["exp"]
        dists = [str(v) for v in (b*e, b+e, b**(e-1), e**b,
                                  b**(e+1), b**e+b, b**e-b)]
        strict_choices = True
        hint = f"Multiply {e} copies of {b}, not the base by the exponent."
    elif kind == "coordinate_points":
        dx = p_kwargs["x2"] - p_kwargs["x1"]
        dy = p_kwargs["y2"] - p_kwargs["y1"]
        slope = Fraction(dy, dx)
        values = [Fraction(dx, dy)] if dy else []
        values += [-slope, Fraction(dy), Fraction(dx), slope+1, slope-1, slope+2]
        dists = [str(v) for v in values]
        strict_choices = True
        hint = "Divide the change in y by the change in x, keeping the signs."
    elif kind == "statistics_mean_median":
        vals = p_kwargs["values"]
        ordered = sorted(vals)
        n = len(vals)
        target = Fraction(ans)
        # Wrongly use a different summary, unsorted midpoint, extremes,
        # range, or a neighboring position in the sorted sequence.
        middle = Fraction(vals[n//2]) if n % 2 else Fraction(vals[n//2-1]+vals[n//2], 2)
        values = [Fraction(sum(vals), n), middle, Fraction(ordered[0]),
                  Fraction(ordered[-1]), Fraction(ordered[-1]-ordered[0]),
                  Fraction(ordered[max(0,n//2-1)]), Fraction(ordered[min(n-1,n//2+1)]),
                  Fraction(exact_statistics_mean_median(vals)["median"]), target-1, target+1, target+2]
        dists = [str(v) for v in values]
        strict_choices = True
        hint = {"median":"Sort the numbers first, then locate the middle (average the two middle values if needed).",
                "mean":"Add all values and divide by the number of values.",
                "range":"Subtract the smallest value from the largest."}[variant]
    elif kind == "linear_equation":
        sol_i = solve_linear_equation_steps(**p_kwargs)["solution_float"]
        dists = [f"x = {int(sol_i) + 1}", f"x = {max(0, int(sol_i) - 1)}", f"x = {int(sol_i) + 3}"]
        hint = "Isolate x by doing the exact same operation to both sides."
    elif kind == "quadratic_equation":
        dists = ["x = 0, x = 1", "x = -1, x = -2", "x = 3, x = 8"]
        hint = "Check which pair of x-values makes the quadratic equal 0."
    elif kind == "right_triangle_trig":
        opp, adj = p_kwargs["opp"], p_kwargs["adj"]
        hyp_i = int(round(math.hypot(opp, adj)))
        tr = right_triangle_trig(opp,adj)
        dists = [tr["sin_frac"],tr["cos_frac"],tr["tan_frac"],f"{hyp_i}/{int(opp)}",f"{hyp_i}/{int(adj)}",f"{int(adj)}/{int(opp)}","0","1"]
        strict_choices = True
        hint = {"sin":"Divide opposite by hypotenuse.", "cos":"Divide adjacent by hypotenuse.", "tan":"Divide opposite by adjacent."}[variant]
    elif kind in ("secant_to_tangent", "calculus"):
        ex, x0 = p_kwargs["expr"], p_kwargs["x0"]
        y_val = compile_expr(ex, ("x",))(x=x0)
        sl_val = safe_numeric_from_sympy_str(ans)
        dists = [f"{y_val:g}", f"{sl_val + 1.5:g}", f"{max(0.5, sl_val - 1.5):g}"]
        hint = f"Use the derivative f'({x0:g}), not f({x0:g})."
    elif kind == "definite_integral_area":
        a, b = p_kwargs["a"], p_kwargs["b"]
        exact = parse_school_expression(ans)
        x = sp.Symbol("x", real=True)
        expression = parse_school_expression(p_kwargs["expr"], variable=x)
        lower, upper = sp.Rational(str(a)), sp.Rational(str(b))
        span = upper - lower
        left, right = expression.subs(x, lower), expression.subs(x, upper)
        values = [right-left, span*right, span*left, exact/2, exact*2,
                  exact+span, exact-span, exact+1, exact-1, exact+2]
        dists = [str(v) for v in values]
        strict_choices = True
        hint = "Find an antiderivative and subtract its value at the lower limit from its value at the upper limit."
    else:
        val_n = safe_numeric_from_sympy_str(ans) if "/" not in ans and "," not in ans and "remainder" not in ans else 9
        dists = [f"{val_n + 2:g}", f"{max(1, val_n - 2):g}", f"{val_n * 2:g}"]
        hint = "Check each step with a concrete picture or calculation."

    choices, c_idx = _distinct_randomized_choices(ans, dists, seed=seed, strict=strict_choices)
    return PracticeQuestion(
        capability_id=we_p.capability_id,
        objective_variant=variant,
        question=we_p.problem,
        choices=choices,
        correct_index=c_idx,
        correct_answer=ans,
        hint=hint,
        explanation=" ".join(we_p.steps) + f" Therefore, {ans}.",
        grade=grade,
        seed=seed,
        params=p_kwargs,
    )

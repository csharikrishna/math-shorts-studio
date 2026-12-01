"""Seeded, grade- and difficulty-aware deterministic K-12 mathematics engine (no eval())."""

from __future__ import annotations

from fractions import Fraction
from decimal import Decimal
from studio.education.visual_progressions import percent_model
import math
import random
from typing import Any
from pydantic import BaseModel, Field
import sympy as sp

from studio.ai.expr import compile_expr
from studio.education.safe_math import choice_key, numeric_value, parse_school_expression
from studio.education.teaching_steps import linear_states
from studio.education.objective_variants import select_variant


class WorkedExample(BaseModel):
    capability_id: str = ""
    objective_variant: str = ""
    problem: str
    knowns: list[str] = Field(default_factory=list)
    goal: str
    steps: list[str] = Field(default_factory=list)
    final_answer: str
    common_mistake: str = ""
    params: dict[str, Any] = Field(default_factory=dict)
    seed: int = 0
    verified: bool = True


class PracticeQuestion(BaseModel):
    capability_id: str = ""
    objective_variant: str = ""
    question: str
    choices: list[str] = Field(default_factory=list)
    correct_index: int = 0
    correct_answer: str
    hint: str = ""
    explanation: str
    grade: int = 5
    seed: int = 42
    params: dict[str, Any] = Field(default_factory=dict)
    verified: bool = True


def safe_numeric_from_sympy_str(expr_str: str) -> float:
    """Evaluate a bounded real arithmetic expression without string evaluation."""
    return numeric_value(expr_str)


def _canonical_choice_key(raw: str) -> str:
    """Compare exact numeric answers and unordered root sets."""
    return choice_key(raw)


def _distinct_randomized_choices(ans: str, distractors: list[str], *, seed: int = 42, strict: bool = False) -> tuple[list[str], int]:
    """Build 4 mathematically distinct answer choices and place correct_answer at a seeded index."""
    seen_keys = {_canonical_choice_key(ans)}
    cleaned_dist: list[str] = []
    for d in distractors:
        dk = _canonical_choice_key(d)
        if dk not in seen_keys and d not in cleaned_dist:
            seen_keys.add(dk)
            cleaned_dist.append(d)
        if len(cleaned_dist) == 3:
            break
    if strict and len(cleaned_dist) < 3:
        raise ValueError("Insufficient mathematically distinct topic-specific distractors")
    pad_n = 11
    while len(cleaned_dist) < 3:
        cand = str(pad_n)
        ck = _canonical_choice_key(cand)
        if ck not in seen_keys:
            seen_keys.add(ck)
            cleaned_dist.append(cand)
        pad_n += 1
    choices = [ans, *cleaned_dist[:3]]
    rng = random.Random(seed)
    rng.shuffle(choices)
    return choices, choices.index(ans)


def exact_whole_addition(a: int, b: int) -> dict[str, Any]:
    if a < 0 or b < 0:
        raise ValueError("Concrete elementary addition requires non-negative numbers (a >= 0, b >= 0).")
    total = a + b
    return {
        "a": a,
        "b": b,
        "sum": total,
        "steps": [
            f"Count {a} objects in the first group.",
            f"Count on {b} more objects from the second group.",
            f"Together, {a} plus {b} equals {total} objects.",
        ],
    }


def exact_whole_subtraction(total: int, take_away: int) -> dict[str, Any]:
    if total < 1 or take_away < 0 or take_away > total:
        raise ValueError("Concrete subtraction requires 0 <= take_away <= total.")
    rem = total - take_away
    return {
        "total": total,
        "take_away": take_away,
        "remaining": rem,
        "steps": [
            f"Start with {total} objects altogether.",
            f"Take away {take_away} objects from the group.",
            f"Count the objects left: {total} minus {take_away} equals {rem}.",
        ],
    }


def exact_division_sharing(total: int, groups: int) -> dict[str, Any]:
    if total < 1 or groups < 1:
        raise ValueError("Division requires positive total and groups.")
    q, rem = divmod(total, groups)
    return {
        "total": total,
        "groups": groups,
        "per_group": q,
        "remainder": rem,
        "steps": [
            f"Share {total} objects equally among {groups} groups.",
            f"Each group receives {q} full objects" + (f" with {rem} left over." if rem else " with zero left over."),
        ],
    }


def exact_factors_multiples(n: int) -> dict[str, Any]:
    if n < 2 or n > 100:
        raise ValueError("Supported factor range is 2..100.")
    factors = [d for d in range(1, n + 1) if n % d == 0]
    pairs = [[d, n // d] for d in factors if d * d <= n]
    return {
        "n": n,
        "factors": factors,
        "pairs": pairs,
        "steps": [
            f"Find whole numbers that divide {n} with zero remainder.",
            f"Factor pairs giving rectangles of area {n}: {', '.join(f'{a}x{b}' for a, b in pairs)}.",
        ],
    }


def exact_fraction_add(a_num: int, a_den: int, b_num: int, b_den: int) -> dict[str, Any]:
    if a_den == 0 or b_den == 0:
        raise ValueError("Denominator cannot be zero.")
    fa = Fraction(a_num, a_den)
    fb = Fraction(b_num, b_den)
    lcd = math.lcm(fa.denominator, fb.denominator)
    eq_a_num = fa.numerator * (lcd // fa.denominator)
    eq_b_num = fb.numerator * (lcd // fb.denominator)
    sum_raw_num = eq_a_num + eq_b_num
    exact_sum = fa + fb
    return {
        "a": f"{fa.numerator}/{fa.denominator}",
        "b": f"{fb.numerator}/{fb.denominator}",
        "lcd": lcd,
        "eq_a": f"{eq_a_num}/{lcd}",
        "eq_b": f"{eq_b_num}/{lcd}",
        "sum_unsimplified": f"{sum_raw_num}/{lcd}",
        "sum_simplified": f"{exact_sum.numerator}/{exact_sum.denominator}" if exact_sum.denominator != 1 else str(exact_sum.numerator),
        "steps": [
            f"Find the least common denominator of {fa.denominator} and {fb.denominator}, which is {lcd}.",
            f"Subdivide {fa.numerator}/{fa.denominator} into {eq_a_num}/{lcd} and {fb.numerator}/{fb.denominator} into {eq_b_num}/{lcd}.",
            f"Combine equal-sized pieces: {eq_a_num}/{lcd} + {eq_b_num}/{lcd} = {sum_raw_num}/{lcd}.",
        ]
        + ([f"Simplify {sum_raw_num}/{lcd} = {exact_sum.numerator}/{exact_sum.denominator}."] if exact_sum.denominator != lcd else []),
    }


def exact_fraction_equivalent(num: int, den: int, factor: int) -> dict[str, Any]:
    if den == 0 or factor <= 0:
        raise ValueError("Denominator must be nonzero and scale factor positive.")
    f = Fraction(num, den)
    eq_n, eq_d = num * factor, den * factor
    return {
        "num": num,
        "den": den,
        "base": f"{num}/{den}",
        "factor": factor,
        "eq_num": eq_n,
        "eq_den": eq_d,
        "equivalent": f"{eq_n}/{eq_d}",
        "reduced": f"{f.numerator}/{f.denominator}",
        "steps": [
            f"Start with {num} shaded parts out of {den} equal parts.",
            f"Subdivide each part into {factor} smaller equal pieces.",
            f"Multiplying numerator and denominator by {factor} gives {eq_n}/{eq_d} while keeping the shaded size identical.",
        ],
    }


def exact_decimal_add(a_hundredths: int, b_hundredths: int) -> dict[str, Any]:
    a_d = Fraction(a_hundredths, 100)
    b_d = Fraction(b_hundredths, 100)
    s_d = a_d + b_d
    return {
        "a_dec": f"{float(a_d):.2f}".rstrip("0").rstrip("."),
        "b_dec": f"{float(b_d):.2f}".rstrip("0").rstrip("."),
        "sum_dec": f"{float(s_d):.2f}".rstrip("0").rstrip("."),
        "a_hundredths": a_hundredths,
        "b_hundredths": b_hundredths,
        "sum_hundredths": a_hundredths + b_hundredths,
        "steps": [
            f"Shade {a_hundredths} hundredths ({float(a_d):.2f}) and {b_hundredths} hundredths ({float(b_d):.2f}) on the 100-square grid.",
            f"Combine {a_hundredths} + {b_hundredths} = {a_hundredths + b_hundredths} hundredths, which equals {float(s_d):.2f}.",
        ],
    }


def solve_linear_equation_steps(a: int, b: int, c: int, d: int) -> dict[str, Any]:
    states = linear_states(a, b, c, d)
    first, final = states[0], states[-1]
    solution = final.solution
    steps = [f"Start with the balanced equation: {first.lhs} = {first.rhs}."]
    steps.extend(f"{state.instruction} This gives {state.lhs} = {state.rhs}." for state in states[1:])
    return {"equation": f"{first.lhs} = {first.rhs}", "mid_lhs": f"{a-c}x", "mid_rhs": str(d-b),
            "solution": str(solution), "solution_float": float(solution), "steps": steps}


def solve_quadratic_steps(a: int, b: int, c: int) -> dict[str, Any]:
    if a == 0:
        raise ValueError("Quadratic leading coefficient a must be nonzero.")
    x = sp.Symbol("x", real=True)
    disc = int(b * b - 4 * a * c)
    roots = sp.solve(sp.Eq(a * x**2 + b * x + c, 0), x)
    root_strs = [str(r) for r in roots]
    return {
        "a": a,
        "b": b,
        "c": c,
        "equation": f"{a}x^2 + ({b})x + ({c}) = 0",
        "discriminant": disc,
        "roots": root_strs,
        "vertex": [round(float(-b / (2 * a)), 4), round(float(c - b * b / (4 * a)), 4)],
        "steps": [
            f"Identify coefficients a = {a}, b = {b}, c = {c}.",
            f"Compute the discriminant: b squared minus 4ac equals {disc}.",
            f"Find the parabola x-intercepts: x = {' and '.join(root_strs)}.",
        ],
    }


def array_multiplication_facts(rows: int, cols: int) -> dict[str, Any]:
    if rows <= 0 or cols <= 0:
        raise ValueError("Array dimensions must be positive.")
    prod = rows * cols
    return {
        "rows": rows,
        "cols": cols,
        "product": prod,
        "repeated_addition": " + ".join([str(cols)] * rows) + f" = {prod}",
        "commutative_form": f"{rows} x {cols} = {cols} x {rows} = {prod}",
        "steps": [
            f"Build {rows} equal rows with {cols} tiles in each row.",
            f"Add across rows: {' + '.join([str(cols)] * rows)} equals {prod}.",
            f"Write the multiplication fact: {rows} times {cols} equals {prod}.",
        ],
    }


def place_value_decompose(n: int) -> dict[str, Any]:
    if n < 0 or n > 9999:
        raise ValueError("Supported range is 0..9999.")
    thousands = n // 1000
    hundreds = (n % 1000) // 100
    tens = (n % 100) // 10
    ones = n % 10
    parts = [str(v) for v in (thousands * 1000, hundreds * 100, tens * 10) if v > 0]
    if ones or not parts:
        parts.append(str(ones))
    steps = [
        f"Bundle {n} into groups of 10 with single leftover ones.",
        f"There are {tens} tens making {tens * 10}, plus {ones} ones.",
        f"In expanded form: {' + '.join(parts)} = {n}.",
    ]
    return {"number": n, "thousands": thousands, "hundreds": hundreds, "tens": tens, "ones": ones, "expanded": " + ".join(parts), "steps": steps}


def integer_number_line_op(start: int, delta: int) -> dict[str, Any]:
    result = start + delta
    direction = "right" if delta >= 0 else "left"
    return {
        "start": start,
        "delta": delta,
        "result": result,
        "direction": direction,
        "steps": [
            f"Start at {start} on the number line.",
            f"Move {abs(delta)} units to the {direction}.",
            f"Land on {result}.",
        ],
    }


def ratio_and_percentage_steps(part: int, whole: int) -> dict[str, Any]:
    pct, _ = percent_model(part, whole)
    f = Fraction(part, whole)
    den = pct.denominator
    while den % 2 == 0:
        den //= 2
    while den % 5 == 0:
        den //= 5
    if den == 1:
        pct_str = format(Decimal(pct.numerator) / Decimal(pct.denominator), "f") + "%"
    else:
        pct_str = f"{pct.numerator}/{pct.denominator}%"
    return {
        "part": part,
        "whole": whole,
        "ratio": f"{f.numerator}:{f.denominator}",
        "fraction": f"{part}/{whole}",
        "reduced_fraction": f"{f.numerator}/{f.denominator}",
        "decimal": round(float(f), 4),
        "percent": pct_str,
        "steps": [
            f"Write the comparison as a part-to-whole fraction: {part}/{whole}.",
            f"Multiply the part-to-whole fraction by 100 to get the percentage: ({part}/{whole}) times 100 = {pct_str}.",
        ],
    }


def exact_area_perimeter(width: int, height: int) -> dict[str, Any]:
    area = width * height
    perim = 2 * (width + height)
    return {
        "width": width,
        "height": height,
        "area": area,
        "perimeter": perim,
        "steps": [
            f"Count unit squares inside the {width} by {height} rectangle: area equals {width} times {height} = {area} square units.",
            f"Walk all four outer sides: perimeter equals 2 times ({width} + {height}) = {perim} units.",
        ],
    }


def exact_exponents_powers(base: int, exp: int) -> dict[str, Any]:
    val = base**exp
    expanded = " * ".join([str(base)] * exp)
    return {
        "base": base,
        "exp": exp,
        "value": val,
        "expanded_product": expanded,
        "steps": [
            f"Multiply base {base} by itself {exp} times: {expanded}.",
            f"Evaluate step by step to obtain {val}.",
        ],
    }


def exact_coordinate_slope(x1: int, y1: int, x2: int, y2: int) -> dict[str, Any]:
    if x1 == x2:
        raise ValueError("x1 and x2 must be distinct for finite slope.")
    sl = Fraction(y2 - y1, x2 - x1)
    return {
        "x1": x1, "y1": y1, "x2": x2, "y2": y2,
        "dx": x2 - x1, "dy": y2 - y1,
        "slope": f"{sl.numerator}/{sl.denominator}" if sl.denominator != 1 else str(sl.numerator),
        "steps": [
            f"Find vertical rise: {y2} minus {y1} equals {y2 - y1}.",
            f"Find horizontal run: {x2} minus {x1} equals {x2 - x1}.",
            f"Slope equals rise over run: {y2 - y1}/{x2 - x1} = {sl}.",
        ],
    }


def exact_statistics_mean_median(values: list[int]) -> dict[str, Any]:
    s_vals = sorted(int(v) for v in values)
    n = len(s_vals)
    mean_f = Fraction(sum(s_vals), n)
    # Preserve the exact mean; use a decimal only when it terminates.
    den = mean_f.denominator
    for factor in (2, 5):
        while den % factor == 0:
            den //= factor
    mean_text = format(Decimal(mean_f.numerator) / Decimal(mean_f.denominator), "f") if den == 1 else str(mean_f)
    med = s_vals[n // 2] if n % 2 == 1 else Fraction(s_vals[n // 2 - 1] + s_vals[n // 2], 2)
    return {
        "values": values,
        "sorted": s_vals,
        "mean": mean_text,
        "median": str(med),
        "range": s_vals[-1] - s_vals[0],
        "steps": [
            f"Sort the data in order: {s_vals}.",
            f"Sum all {n} values ({sum(s_vals)}) and divide by {n} to get mean {mean_text}; median is {med}.",
        ],
    }


def right_triangle_trig(opp: float, adj: float) -> dict[str, Any]:
    if opp <= 0 or adj <= 0:
        raise ValueError("Triangle legs must be positive.")
    hyp = math.hypot(opp, adj)
    sin_v = round(opp / hyp, 4)
    cos_v = round(adj / hyp, 4)
    tan_v = round(opp / adj, 4)
    hyp_r = round(hyp, 4)
    hyp_disp = str(int(round(hyp))) if abs(hyp - round(hyp)) < 1e-6 else f"{hyp_r:g}"
    return {
        "opposite": opp,
        "adjacent": adj,
        "hypotenuse": hyp_r,
        "hyp_display": hyp_disp,
        "sin": sin_v,
        "cos": cos_v,
        "tan": tan_v,
        "sin_frac": f"{int(opp)}/{hyp_disp}" if float(opp).is_integer() and hyp_disp.isdigit() else str(sin_v),
        "cos_frac": f"{int(adj)}/{hyp_disp}" if float(adj).is_integer() and hyp_disp.isdigit() else str(cos_v),
        "tan_frac": f"{int(opp)}/{int(adj)}" if float(opp).is_integer() and float(adj).is_integer() else str(tan_v),
        "steps": [
            f"Label the triangle relative to acute angle theta: opposite = {opp:g}, adjacent = {adj:g}.",
            f"Find the hypotenuse using Pythagoras' theorem: square root of ({opp:g} squared + {adj:g} squared) = {hyp_disp}.",
            f"Evaluate sine = opposite / hypotenuse = {opp:g}/{hyp_disp}, cosine = {adj:g}/{hyp_disp}, tangent = {opp:g}/{adj:g}.",
        ],
    }


def calculus_secant_to_tangent(expr_str: str, x0: float, h_values: list[float] | None = None) -> dict[str, Any]:
    """Compute exact derivative at x0 and secant chords/slopes for shrinking h without raw dict strings."""
    hs = h_values or [1.5, 0.8, 0.35, 0.05]
    x = sp.Symbol("x", real=True)
    sym_expr = parse_school_expression(expr_str, variable=x)
    deriv_expr = sp.diff(sym_expr, x)
    exact_slope = float(deriv_expr.subs(x, x0))
    fn = compile_expr(expr_str, ("x",))
    y0 = float(fn(x=x0))
    secants: list[dict[str, float]] = []
    for h in hs:
        if abs(h) < 1e-12:
            continue
        x1 = x0 + h
        y1 = float(fn(x=x1))
        sl = round((y1 - y0) / h, 4)
        secants.append({"h": float(h), "x1": round(x1, 4), "y1": round(y1, 4), "secant_slope": sl})
    sec_summary = (
        f"As step h shrinks from {secants[0]['h']:g} to {secants[-1]['h']:g}, "
        f"the secant slope rotates from {secants[0]['secant_slope']:g} to {secants[-1]['secant_slope']:g}, "
        f"converging on tangent slope {exact_slope:g}."
        if secants
        else f"The limiting slope is {exact_slope:g}."
    )
    return {
        "expr": expr_str,
        "derivative_expr": str(deriv_expr),
        "x0": x0,
        "y0": round(y0, 4),
        "exact_slope": round(exact_slope, 6),
        "secants": secants,
        "secant_summary": sec_summary,
    }


def exact_definite_integral(expr_str: str, a: float, b: float) -> dict[str, Any]:
    x = sp.Symbol("x", real=True)
    sym_expr = parse_school_expression(expr_str, variable=x)
    exact_expr = sp.integrate(sym_expr, (x, sp.Rational(str(a)), sp.Rational(str(b))))
    exact_area = float(exact_expr)
    exact_text = str(exact_expr)
    lower, upper = sp.Rational(str(a)), sp.Rational(str(b))
    def _riemann_exact(n: int):
        dx = (upper-lower)/n
        return sp.simplify(sum(sym_expr.subs(x, lower+(i+sp.Rational(1,2))*dx)*dx for i in range(n)))
    q4,q8=_riemann_exact(4),_riemann_exact(8)
    r4,r8=round(float(q4),6),round(float(q8),6)
    midpoint_exact=bool(sp.simplify(q4-exact_expr)==0 and sp.simplify(q8-exact_expr)==0)
    linear=sp.Poly(sym_expr,x).degree()<=1
    exact_kind="for this linear function" if linear else "for this interval"
    t4,t8=(str(q4),str(q8)) if midpoint_exact else (format(r4,".10g"),format(r8,".10g"))
    steps=(
        [f"Midpoint rectangles already give the exact area {t4} {exact_kind}.",
         f"Doubling to eight rectangles preserves the exact value {t8}.",
         f"The exact definite integral is {exact_text}."]
        if midpoint_exact else
        [f"Slice the interval [{a:g}, {b:g}] into 4 midpoint rectangles giving an approximation of {r4:g}.",
         f"Refine to 8 rectangles giving an approximation of {r8:g}.",
         f"The exact definite integral is {exact_text}."]
    )
    return {
        "expr": expr_str,
        "a": a,
        "b": b,
        # Preserve the legacy numeric field for rendering and consumers; use
        # the symbolic value for all exact mathematical statements.
        "area_exact": round(exact_area, 4),
        "integral_exact_text": exact_text,
        "integral_numeric": exact_area,
        "midpoint_exact": midpoint_exact,
        "midpoint_linear": bool(linear),
        "riemann_n4": r4,
        "riemann_n8": r8,
        "riemann_n4_text": t4,
        "riemann_n8_text": t8,
        "steps": steps,
    }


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

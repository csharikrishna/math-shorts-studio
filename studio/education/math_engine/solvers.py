"""Deterministic exact rational and symbolic solvers for K-12 capabilities."""

from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
import math
from typing import Any
import sympy as sp

from studio.ai.expr import compile_expr
from studio.education.safe_math import parse_school_expression
from studio.education.teaching_steps import linear_states
from studio.education.visual_progressions import percent_model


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


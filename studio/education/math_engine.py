"""Deterministic school-level mathematics engine using exact rational arithmetic and SymPy."""

from __future__ import annotations

from fractions import Fraction
import math
import random
from typing import Any
from pydantic import BaseModel, Field
import sympy as sp

from studio.ai.expr import compile_expr


class WorkedExample(BaseModel):
    capability_id: str = ""
    problem: str
    knowns: list[str] = Field(default_factory=list)
    goal: str
    steps: list[str] = Field(default_factory=list)
    final_answer: str
    common_mistake: str = ""
    params: dict[str, Any] = Field(default_factory=dict)
    verified: bool = True


class PracticeQuestion(BaseModel):
    capability_id: str = ""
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


def _canonical_choice_key(raw: str) -> str:
    """Canonicalize mathematical strings so equivalent choices like '1/2', '2/4', '0.5' collide cleanly."""
    s = str(raw or "").strip()
    m_x = s.replace("x =", "").replace("=", "").strip()
    try:
        if "/" in m_x and all(part.lstrip("+-").isdigit() for part in m_x.split("/", 1)):
            f = Fraction(m_x)
            return f"num:{float(f):.8g}"
        return f"num:{float(Fraction(m_x)):.8g}"
    except Exception:
        try:
            expr = sp.sympify(m_x.replace("^", "**"))
            return f"sym:{sp.simplify(expr)}"
        except Exception:
            return f"str:{s.lower()}"


def _distinct_randomized_choices(ans: str, distractors: list[str], *, seed: int = 42) -> tuple[list[str], int]:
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
    pad_n = 7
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
    correct_idx = choices.index(ans)
    return choices, correct_idx


def exact_whole_addition(a: int, b: int) -> dict[str, Any]:
    """Concrete non-negative whole-number addition for elementary learners."""
    if a < 0 or b < 0:
        raise ValueError("Concrete elementary addition requires non-negative numbers (a >= 0, b >= 0).")
    total = a + b
    return {
        "a": a,
        "b": b,
        "sum": total,
        "steps": [
            f"Start with {a} items in the first group.",
            f"Count on {b} more items from the second group.",
            f"Together there are {a} plus {b} equals {total} items.",
        ],
    }


def exact_fraction_add(a_num: int, a_den: int, b_num: int, b_den: int) -> dict[str, Any]:
    """Add two fractions using exact rational arithmetic with LCD and verified equivalence."""
    if a_den == 0 or b_den == 0:
        raise ValueError("Denominator cannot be zero.")
    fa = Fraction(a_num, a_den)
    fb = Fraction(b_num, b_den)
    lcd = math.lcm(fa.denominator, fb.denominator)
    eq_a_num = fa.numerator * (lcd // fa.denominator)
    eq_b_num = fb.numerator * (lcd // fb.denominator)
    sum_raw_num = eq_a_num + eq_b_num
    exact_sum = fa + fb
    assert Fraction(eq_a_num, lcd) == fa
    assert Fraction(eq_b_num, lcd) == fb
    assert Fraction(sum_raw_num, lcd) == exact_sum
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
            f"Convert {fa.numerator}/{fa.denominator} to {eq_a_num}/{lcd} and {fb.numerator}/{fb.denominator} to {eq_b_num}/{lcd}.",
            f"Add the numerators: {eq_a_num}/{lcd} + {eq_b_num}/{lcd} = {sum_raw_num}/{lcd}.",
        ]
        + ([f"Simplify {sum_raw_num}/{lcd} = {exact_sum.numerator}/{exact_sum.denominator}."] if exact_sum.denominator != lcd else []),
    }


def exact_fraction_equivalent(num: int, den: int, factor: int) -> dict[str, Any]:
    if den == 0 or factor <= 0:
        raise ValueError("Denominator must be nonzero and scale factor positive.")
    f = Fraction(num, den)
    eq_n, eq_d = num * factor, den * factor
    assert Fraction(eq_n, eq_d) == f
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
            f"Begin with {num} shaded parts out of {den} equal parts.",
            f"Subdivide each part into {factor} smaller equal pieces.",
            f"Multiply numerator and denominator by {factor} to get {eq_n}/{eq_d}, which covers the exact same amount.",
        ],
    }


def solve_linear_equation_steps(a: int, b: int, c: int, d: int) -> dict[str, Any]:
    """Solve a*x + b = c*x + d exactly using Fraction arithmetic and verified balance steps."""
    if a == c:
        raise ValueError("Linear coefficient (a - c) must be nonzero for a unique solution.")
    x_exact = Fraction(d - b, a - c)
    assert a * x_exact + b == c * x_exact + d
    rhs_const = d - b
    lhs_coeff = a - c
    mid_eq = f"{lhs_coeff}x + {b} = {d}" if c != 0 else f"{a}x + {b} = {d}"
    steps = [
        f"Start with the balanced equation: {a}x + {b} = {c}x + {d}.",
    ]
    if c != 0:
        steps.append(f"Subtract {c}x from both sides: {mid_eq}.")
    steps.append(f"Subtract {b} from both sides: {lhs_coeff}x = {rhs_const}.")
    steps.append(f"Divide both sides by {lhs_coeff}: x = {x_exact}.")
    return {"equation": f"{a}x + {b} = {c}x + {d}", "mid_lhs": f"{lhs_coeff}x", "mid_rhs": f"{rhs_const}", "solution": str(x_exact), "solution_float": float(x_exact), "steps": steps}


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
        "equation": f"{a}x^2 + {b}x + {c} = 0",
        "discriminant": disc,
        "roots": root_strs,
        "vertex": [round(float(-b / (2 * a)), 4), round(float(c - b * b / (4 * a)), 4)],
        "steps": [
            f"Identify coefficients a = {a}, b = {b}, c = {c}.",
            f"Compute the discriminant: b squared minus 4ac equals {disc}.",
            f"Solve for where the parabola crosses the x-axis: x = {' and '.join(root_strs)}.",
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
            f"Arrange {rows} equal rows with {cols} tiles in every row.",
            f"Add across rows: {' + '.join([str(cols)] * rows)} equals {prod}.",
            f"Multiply directly: {rows} times {cols} equals {prod}.",
        ],
    }


def place_value_decompose(n: int) -> dict[str, Any]:
    if n < 0 or n > 9999:
        raise ValueError("Supported range is 0..9999.")
    thousands = n // 1000
    hundreds = (n % 1000) // 100
    tens = (n % 100) // 10
    ones = n % 10
    parts = []
    if thousands:
        parts.append(f"{thousands * 1000}")
    if hundreds:
        parts.append(f"{hundreds * 100}")
    if tens:
        parts.append(f"{tens * 10}")
    if ones or not parts:
        parts.append(f"{ones}")
    steps = [
        f"Look at each digit's position in {n}.",
        f"There are {tens} tens making {tens * 10}, plus {ones} single ones.",
    ]
    if hundreds:
        steps.insert(1, f"The hundreds place holds {hundreds} hundred, worth {hundreds * 100}.")
    steps.append(f"Put them together in expanded form: {' + '.join(parts)} = {n}.")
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
    if whole <= 0 or part < 0:
        raise ValueError("Whole must be positive and part non-negative.")
    f = Fraction(part, whole)
    pct = Fraction(part * 100, whole)
    pct_str = f"{float(pct):g}%"
    return {
        "part": part,
        "whole": whole,
        "ratio": f"{f.numerator}:{f.denominator}",
        "fraction": f"{part}/{whole}",
        "reduced_fraction": f"{f.numerator}/{f.denominator}",
        "decimal": round(float(f), 4),
        "percent": pct_str,
        "steps": [
            f"Write the comparison as a fraction out of the whole: {part}/{whole}.",
            f"Scale to 100 equal parts: ({part}/{whole}) times 100 equals {pct_str}.",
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
        "steps": [
            f"Label the legs relative to the chosen acute angle: opposite equals {opp:g}, adjacent equals {adj:g}.",
            f"By Pythagoras' theorem, hypotenuse equals square root of ({opp:g} squared + {adj:g} squared), which is {hyp_disp}.",
            f"Compute sine = opposite / hypotenuse = {sin_v:g}, cosine = adjacent / hypotenuse = {cos_v:g}, tangent = opposite / adjacent = {tan_v:g}.",
        ],
    }


def calculus_secant_to_tangent(expr_str: str, x0: float, h_values: list[float] | None = None) -> dict[str, Any]:
    """Compute exact derivative at x0 and secant slopes for shrinking h using human-readable prose."""
    hs = h_values or [1.0, 0.5, 0.2, 0.05]
    x = sp.Symbol("x", real=True)
    sym_expr = sp.sympify(expr_str.replace("^", "**"), locals={"x": x})
    deriv_expr = sp.diff(sym_expr, x)
    exact_slope = float(deriv_expr.subs(x, x0))
    fn = compile_expr(expr_str, ("x",))
    y0 = float(fn(x=x0))
    secants: list[dict[str, float]] = []
    prose_pairs: list[str] = []
    for h in hs:
        if abs(h) < 1e-12:
            continue
        y1 = float(fn(x=x0 + h))
        sl = round((y1 - y0) / h, 4)
        secants.append({"h": float(h), "secant_slope": sl})
        prose_pairs.append(f"at step {h:g}, slope {sl:g}")
    sec_summary = (
        f"As the step shrinks from {secants[0]['h']:g} to {secants[-1]['h']:g}, "
        f"the secant slope moves from {secants[0]['secant_slope']:g} to {secants[-1]['secant_slope']:g}, "
        f"closing in on {exact_slope:g}."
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
        "prose_pairs": prose_pairs,
    }


def generate_worked_example(kind: str, **kwargs: Any) -> WorkedExample:
    if kind == "addition_concrete":
        a, b = int(kwargs.get("a", 3)), int(kwargs.get("b", 4))
        r = exact_whole_addition(a, b)
        return WorkedExample(
            capability_id="addition_concrete",
            problem=f"Add {a} + {b} using counting groups.",
            knowns=[f"First group has {a} objects", f"Second group has {b} objects"],
            goal="Count all objects together to find the total.",
            steps=r["steps"],
            final_answer=str(r["sum"]),
            common_mistake="Recounting one item twice or stopping after the first group.",
            params={"a": a, "b": b},
        )
    if kind == "place_value":
        n = int(kwargs.get("n", 34))
        r = place_value_decompose(n)
        return WorkedExample(
            capability_id="place_value",
            problem=f"Break apart {n} into tens and ones.",
            knowns=[f"Two-digit number {n}"],
            goal="Write how many tens and ones make the number.",
            steps=r["steps"],
            final_answer=r["expanded"],
            common_mistake=f"Thinking the {r['tens']} in {n} means {r['tens']} ones instead of {r['tens'] * 10}.",
            params={"n": n},
        )
    if kind == "multiplication_array":
        rows, cols = int(kwargs.get("rows", 3)), int(kwargs.get("cols", 4))
        r = array_multiplication_facts(rows, cols)
        return WorkedExample(
            capability_id="multiplication_array",
            problem=f"Find {rows} times {cols} using an array.",
            knowns=[f"{rows} equal rows", f"{cols} tiles per row"],
            goal="Find the total number of tiles.",
            steps=r["steps"],
            final_answer=str(r["product"]),
            common_mistake=f"Adding {rows} + {cols} = {rows + cols} instead of multiplying.",
            params={"rows": rows, "cols": cols},
        )
    if kind == "equivalent_fractions":
        num, den, fac = int(kwargs.get("num", 1)), int(kwargs.get("den", 2)), int(kwargs.get("factor", 2))
        r = exact_fraction_equivalent(num, den, fac)
        return WorkedExample(
            capability_id="equivalent_fractions",
            problem=f"Find an equivalent fraction to {num}/{den} by splitting each part into {fac} smaller pieces.",
            knowns=[f"Original fraction {num}/{den}", f"Subdivision factor {fac}"],
            goal="Write the new numerator and denominator showing the same shaded amount.",
            steps=r["steps"],
            final_answer=r["equivalent"],
            common_mistake="Multiplying only the numerator or denominator instead of both.",
            params={"num": num, "den": den, "factor": fac},
        )
    if kind in ("fraction_addition", "adding_fractions"):
        an, ad = int(kwargs.get("a_num", 1)), int(kwargs.get("a_den", 2))
        bn, bd = int(kwargs.get("b_num", 1)), int(kwargs.get("b_den", 3))
        r = exact_fraction_add(an, ad, bn, bd)
        return WorkedExample(
            capability_id="fraction_addition",
            problem=f"Add {r['a']} + {r['b']}.",
            knowns=[f"First fraction {r['a']}", f"Second fraction {r['b']}"],
            goal="Find the exact sum as a simplified fraction.",
            steps=r["steps"],
            final_answer=r["sum_simplified"],
            common_mistake=f"Adding numerators and denominators straight across to get {an + bn}/{ad + bd}.",
            params={"a_num": an, "a_den": ad, "b_num": bn, "b_den": bd},
        )
    if kind in ("integer_number_line", "integers"):
        st, dl = int(kwargs.get("start", -3)), int(kwargs.get("delta", 5))
        r = integer_number_line_op(st, dl)
        return WorkedExample(
            capability_id="integer_number_line",
            problem=f"Compute ({st}) + ({dl}) on a number line.",
            knowns=[f"Starting point {st}", f"Directed step {dl:+d}"],
            goal="Find the ending integer position.",
            steps=r["steps"],
            final_answer=str(r["result"]),
            common_mistake="Stepping in the wrong direction for negative or positive integers.",
            params={"start": st, "delta": dl},
        )
    if kind == "ratios_percentages":
        part, whole = int(kwargs.get("part", 3)), int(kwargs.get("whole", 4))
        r = ratio_and_percentage_steps(part, whole)
        return WorkedExample(
            capability_id="ratios_percentages",
            problem=f"Express the ratio {part} out of {whole} as a percentage.",
            knowns=[f"Part {part}", f"Whole {whole}"],
            goal="Convert the ratio into parts per hundred.",
            steps=r["steps"],
            final_answer=r["percent"],
            common_mistake="Writing 3/4 directly as 34% instead of scaling the whole to 100.",
            params={"part": part, "whole": whole},
        )
    if kind == "linear_equation":
        a, b, c, d = int(kwargs.get("a", 3)), int(kwargs.get("b", 4)), int(kwargs.get("c", 1)), int(kwargs.get("d", 10))
        r = solve_linear_equation_steps(a, b, c, d)
        return WorkedExample(
            capability_id="linear_equation",
            problem=f"Solve {r['equation']} for x.",
            knowns=[r["equation"]],
            goal="Keep both sides balanced and isolate x.",
            steps=r["steps"],
            final_answer=f"x = {r['solution']}",
            common_mistake="Changing only one side of the equation or forgetting to invert the sign.",
            params={"a": a, "b": b, "c": c, "d": d},
        )
    if kind == "quadratic_equation":
        a, b, c = int(kwargs.get("a", 1)), int(kwargs.get("b", -5)), int(kwargs.get("c", 6))
        r = solve_quadratic_steps(a, b, c)
        ans = ", ".join(f"x = {rt}" for rt in r["roots"])
        return WorkedExample(
            capability_id="quadratic_equation",
            problem=f"Find the roots of {r['equation']}.",
            knowns=[r["equation"]],
            goal="Find the x-values where the quadratic equals zero.",
            steps=r["steps"],
            final_answer=ans,
            common_mistake="Forgetting the minus sign in negative b or missing the second root.",
            params={"a": a, "b": b, "c": c},
        )
    if kind == "right_triangle_trig":
        opp, adj = float(kwargs.get("opp", 3.0)), float(kwargs.get("adj", 4.0))
        r = right_triangle_trig(opp, adj)
        return WorkedExample(
            capability_id="right_triangle_trig",
            problem=f"In a right triangle with opposite side {opp:g} and adjacent side {adj:g}, find sin(theta).",
            knowns=[f"Opposite = {opp:g}", f"Adjacent = {adj:g}"],
            goal="Find hypotenuse and the sine ratio opposite over hypotenuse.",
            steps=r["steps"],
            final_answer=str(r["sin_frac"]),
            common_mistake="Dividing opposite by adjacent (tangent) instead of by hypotenuse (sine).",
            params={"opp": opp, "adj": adj},
        )
    if kind in ("secant_to_tangent", "calculus"):
        expr_s = str(kwargs.get("expr", "x^2"))
        x0 = float(kwargs.get("x0", 1.0))
        r = calculus_secant_to_tangent(expr_s, x0)
        return WorkedExample(
            capability_id="secant_to_tangent",
            problem=f"Find the instantaneous slope of f(x) = {r['expr']} at x = {x0:g}.",
            knowns=[f"Curve y = {r['expr']}", f"Derivative f'(x) = {r['derivative_expr']}"],
            goal=f"Evaluate the tangent slope at x = {x0:g}.",
            steps=[r["secant_summary"], f"Taking the limit as step h approaches zero gives exact slope {r['exact_slope']:g}."],
            final_answer=f"{r['exact_slope']:g}",
            common_mistake="Evaluating the height f(x0) instead of the derivative slope f'(x0).",
            params={"expr": expr_s, "x0": x0},
        )
    raise ValueError(f"Unsupported worked-example capability: {kind!r}")


def generate_practice_question(
    kind: str,
    grade: int = 5,
    *,
    seed: int = 42,
    worked: WorkedExample | None = None,
    **kwargs: Any,
) -> PracticeQuestion:
    """Generate a mathematically verified independent practice question distinct from the worked example."""
    w_p = worked.params if worked else {}
    alt_defaults: dict[str, dict[str, Any]] = {
        "addition_concrete": {"a": 5, "b": 3} if (w_p.get("a"), w_p.get("b")) != (5, 3) else {"a": 4, "b": 2},
        "place_value": {"n": 47} if w_p.get("n") != 47 else {"n": 62},
        "multiplication_array": {"rows": 4, "cols": 5} if (w_p.get("rows"), w_p.get("cols")) != (4, 5) else {"rows": 2, "cols": 6},
        "equivalent_fractions": {"num": 2, "den": 3, "factor": 2} if (w_p.get("num"), w_p.get("den")) != (2, 3) else {"num": 1, "den": 4, "factor": 3},
        "fraction_addition": {"a_num": 1, "a_den": 4, "b_num": 1, "b_den": 3} if (w_p.get("a_den"), w_p.get("b_den")) != (4, 3) else {"a_num": 1, "a_den": 2, "b_num": 1, "b_den": 5},
        "adding_fractions": {"a_num": 1, "a_den": 4, "b_num": 1, "b_den": 3} if (w_p.get("a_den"), w_p.get("b_den")) != (4, 3) else {"a_num": 1, "a_den": 2, "b_num": 1, "b_den": 5},
        "integer_number_line": {"start": -2, "delta": 6} if (w_p.get("start"), w_p.get("delta")) != (-2, 6) else {"start": 3, "delta": -7},
        "integers": {"start": -2, "delta": 6} if (w_p.get("start"), w_p.get("delta")) != (-2, 6) else {"start": 3, "delta": -7},
        "ratios_percentages": {"part": 2, "whole": 5} if (w_p.get("part"), w_p.get("whole")) != (2, 5) else {"part": 1, "whole": 4},
        "linear_equation": {"a": 4, "b": 3, "c": 2, "d": 11} if (w_p.get("a"), w_p.get("b")) != (4, 3) else {"a": 5, "b": 1, "c": 2, "d": 13},
        "quadratic_equation": {"a": 1, "b": -7, "c": 12} if (w_p.get("b"), w_p.get("c")) != (-7, 12) else {"a": 1, "b": -3, "c": 2},
        "right_triangle_trig": {"opp": 5.0, "adj": 12.0} if (w_p.get("opp"), w_p.get("adj")) != (5.0, 12.0) else {"opp": 8.0, "adj": 15.0},
        "secant_to_tangent": {"expr": "x^2", "x0": 3.0} if w_p.get("x0") != 3.0 else {"expr": "x^2", "x0": 2.0},
        "calculus": {"expr": "x^2", "x0": 3.0} if w_p.get("x0") != 3.0 else {"expr": "x^2", "x0": 2.0},
    }
    p_kwargs = {**alt_defaults.get(kind, {}), **kwargs}
    we_p = generate_worked_example(kind, **p_kwargs)
    ans = we_p.final_answer

    if kind == "addition_concrete":
        a, b = p_kwargs["a"], p_kwargs["b"]
        dists = [str(a + b + 1), str(max(1, a + b - 1)), str(abs(a - b) + 1)]
        hint = f"Count all {a} items first, then count on {b} more."
    elif kind == "place_value":
        n = p_kwargs["n"]
        t, o = n // 10, n % 10
        dists = [f"{t} + {o}", f"{o * 10} + {t}", f"{t * 100} + {o}"]
        hint = "Count how many full groups of 10 fit inside the number."
    elif kind == "multiplication_array":
        r, c = p_kwargs["rows"], p_kwargs["cols"]
        dists = [str(r + c), str(r * c + c), str(max(1, r * c - r))]
        hint = f"Add {c} together {r} times."
    elif kind == "equivalent_fractions":
        nm, dn, fc = p_kwargs["num"], p_kwargs["den"], p_kwargs["factor"]
        dists = [f"{nm}/{dn * fc}", f"{nm * fc}/{dn}", f"{nm + fc}/{dn + fc}"]
        hint = f"Multiply BOTH top and bottom by {fc}."
    elif kind in ("fraction_addition", "adding_fractions"):
        an, ad, bn, bd = p_kwargs["a_num"], p_kwargs["a_den"], p_kwargs["b_num"], p_kwargs["b_den"]
        dists = [f"{an + bn}/{ad + bd}", f"{an + bn}/{max(ad, bd)}", f"{an * bn}/{ad * bd}"]
        hint = f"Convert both fractions to denominator {math.lcm(ad, bd)} first."
    elif kind in ("integer_number_line", "integers"):
        st, dl = p_kwargs["start"], p_kwargs["delta"]
        dists = [str(st - dl), str(abs(st + dl) + 2), str(-st - dl)]
        hint = f"Start at {st} and step {abs(dl)} units to the {'right' if dl >= 0 else 'left'}."
    elif kind == "ratios_percentages":
        pt, wh = p_kwargs["part"], p_kwargs["whole"]
        dists = [f"{pt * 10 + wh}%", f"{wh * 10}%", f"{max(1, (pt * 100) // wh + 10)}%"]
        hint = f"Scale the fraction {pt}/{wh} so the denominator becomes 100."
    elif kind == "linear_equation":
        dists = ["x = 1", "x = 2", "x = 5", "x = 0"]
        hint = "Move x-terms to one side and constants to the other, keeping balance."
    elif kind == "quadratic_equation":
        dists = ["x = 0, x = 1", "x = -3, x = -4", "x = 2, x = 6"]
        hint = "Check which pair multiplies to c and adds to -b."
    elif kind == "right_triangle_trig":
        opp, adj = p_kwargs["opp"], p_kwargs["adj"]
        hyp_i = int(round(math.hypot(opp, adj)))
        dists = [f"{int(adj)}/{hyp_i}", f"{int(opp)}/{int(adj)}", f"{hyp_i}/{int(opp)}"]
        hint = "Find hypotenuse with Pythagoras first, then divide opposite by hypotenuse."
    else:
        x0 = p_kwargs["x0"]
        dists = [f"{x0 * x0:g}", f"{x0 + 1:g}", f"{2 * x0 + 2:g}"]
        hint = "Use the derivative slope f'(x0), not the y-height f(x0)."

    choices, c_idx = _distinct_randomized_choices(ans, dists, seed=seed)
    return PracticeQuestion(
        capability_id=we_p.capability_id,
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

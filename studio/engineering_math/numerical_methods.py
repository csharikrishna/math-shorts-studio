"""Numerical methods capabilities: thin teaching layers over ``studio.mathcore`` engines.

Root finding and interpolation call ``studio.mathcore.roots_interp``; differentiation,
quadrature and Taylor polynomials call ``studio.mathcore.calculus``; Euler, Runge-Kutta and
stability analysis call ``studio.mathcore.ode``. No algorithm is implemented here. Oracles use
``studio.mathcore.reference`` (mpmath solvers, exact SymPy sums/integrals, Butcher tableaux,
SymPy dsolve) or a direct invariant, never the engine call that produced the evidence.
"""

from __future__ import annotations

import math

import mpmath
import numpy as np

from studio.advanced.capability import (
    Capability, Practice, Step, Teaching, all_close, close, fmt, holds, p_choice, p_float, p_int, p_vector,
)
from studio.advanced.visuals import (
    BarsView, Beat, Curve, Marker, Mover, PlotView, Region, Segment, TableView, padded_range,
)
from studio.ai.expr import compile_expr
from studio.mathcore import calculus as calc
from studio.mathcore import ode
from studio.mathcore import roots_interp as ri
from studio.mathcore.reference import calculus_ref as cref
from studio.mathcore.reference import ode_ref
from studio.mathcore.reference import roots_interp_ref as rref

CAT = "numerical_methods"

# Preset equations f(x) = 0 with one parameter a: (safe expression, readable form).
ROOT_FUNCS = {
    "square_root": (lambda a: f"x**2 - ({a!r})", lambda a: f"x² − {fmt(a)}"),
    "cubic": (lambda a: f"x**3 - x - ({a!r})", lambda a: f"x³ − x − {fmt(a)}"),
    "cosine": (lambda a: f"cos(x) - ({a!r})*x", lambda a: f"cos x − {fmt(a)}·x"),
    "exponential": (lambda a: f"exp(x) - ({a!r})", lambda a: f"eˣ − {fmt(a)}"),
}
ROOT_CHOICES = tuple(ROOT_FUNCS)

# Smooth functions of x used by differentiation, quadrature and Taylor lessons.
FUNCS = {"sin": ("sin(x)", "sin x"), "exp": ("exp(x)", "eˣ"), "log": ("log(x)", "ln x"),
         "cube": ("x**3", "x³"), "bell": ("1/(1 + x**2)", "1/(1 + x²)"), "cos": ("cos(x)", "cos x"),
         "log1p": ("log(1 + x)", "ln(1 + x)")}


def _expr(kind: str, a: float) -> str:
    return ROOT_FUNCS[kind][0](a)


def _text(kind: str, a: float) -> str:
    return ROOT_FUNCS[kind][1](a)


def _sample(expr: str, xr: tuple[float, float], n: int = 121) -> list[float]:
    """Plain evaluation of f on the plot window (safe compiled expression), for axis bounds only."""
    xs = np.linspace(xr[0], xr[1], n)
    with np.errstate(all="ignore"):
        ys = np.asarray(compile_expr(expr, ("x",))(x=xs), dtype=float)
    return [float(v) for v in ys if math.isfinite(v)]


def _poly_expr(coeffs) -> str:
    return " + ".join(f"({float(c)!r})*x**{k}" for k, c in enumerate(coeffs))


def _check_root_inputs(p):
    if p["f"] in ("square_root", "exponential", "cosine") and p["a"] <= 0:
        raise ValueError("a must be positive for this equation")


def _small(v: float) -> str:
    """Narration-friendly size of a tiny residual (no number for values below 1e-9)."""
    return "below one in a billion" if abs(v) < 1e-9 else f"about {fmt(abs(v), 3)}"


# ============================================================================ bisection


def _bis_compute(p):
    expr = _expr(p["f"], p["a"])
    r = ri.bisection(expr, p["lo"], p["hi"], tol=10.0 ** -p["digits"], max_iter=60)
    if r["status"] == "max_iter":
        raise ValueError("bisection did not reach the tolerance within the iteration cap")
    return {"expr": expr, "root": r["root"], "f_root": r["f_root"], "iterations": r["iterations"],
            "predicted": r["predicted_iterations"], "error_bound": r["error_bound"], "status": r["status"],
            "f_lo": r["f_a0"], "f_hi": r["f_b0"], "tol": 10.0 ** -p["digits"], "width": p["hi"] - p["lo"],
            "steps": [{k: s[k] for k in ("k", "a", "b", "m", "f_m", "error_bound")} for s in r["steps"][:12]]}


def _bis_oracle(p, e):
    out = [holds("certified_bracket", e["f_lo"] * e["f_hi"] <= 0,
                 f"f(a)·f(b) = {e['f_lo'] * e['f_hi']:.3g} ≤ 0", "sign of mpmath-free endpoint values")]
    if e["status"] == "converged":
        last = e["steps"][-1] if e["iterations"] <= 12 else None
        out.append(holds("iteration_count_formula", e["iterations"] == math.ceil(math.log2(e["width"] / e["tol"])),
                         f"{e['iterations']} halvings vs ceil(log2(W/tol))", "closed-form halving count"))
        want = rref.root_in_bracket(e["expr"], p["lo"], p["hi"]) if last is None else \
            rref.root_in_bracket(e["expr"], last["a"], last["b"])
        out.append(holds("within_error_bound", abs(e["root"] - want) <= e["error_bound"] * (1 + 1e-9),
                         f"|m − r| = {abs(e['root'] - want):.3g} ≤ {e['error_bound']:.3g}",
                         "mpmath Anderson-Björck root at 30 digits"))
    else:
        out.append(close("exact_zero", rref.mp_value(e["expr"], e["root"]), 0.0, tol=1e-12, method="mpmath f(m)"))
    return out


def _bis_teach(p, e):
    steps = e["steps"]
    fx = e["expr"]
    xr = padded_range([p["lo"], p["hi"]], 0.1)
    ys = _sample(fx, xr)
    yr = padded_range(ys + [0.0])
    lo_frames = [(0.0, (p["lo"], 0.0))] + [(float(s["k"]), (s["a"], 0.0)) for s in steps]
    hi_frames = [(0.0, (p["hi"], 0.0))] + [(float(s["k"]), (s["b"], 0.0)) for s in steps]
    n = len(lo_frames) - 1
    first = steps[0]
    beats = [Beat(f"We want a root of f(x) = {_text(p['f'], p['a'])} between {fmt(p['lo'])} and {fmt(p['hi'])}.",
                  show=("f",)),
             Beat(f"f at the left end is {fmt(e['f_lo'])} and at the right end {fmt(e['f_hi'])}: opposite signs, "
                  "so the continuous curve must cross zero in between.", show=("lo", "hi"),
                  step=f"f(a) = {fmt(e['f_lo'])}, f(b) = {fmt(e['f_hi'])}"),
             Beat(f"Test the midpoint {fmt(first['m'], 6)}, where f is {fmt(first['f_m'], 4)}. Keep the half whose "
                  "ends still disagree in sign.", show=("mid",), step=f"m₁ = {fmt(first['m'], 6)}",
                  animate=("lo", 0, 1) if steps[0]["m"] != p["lo"] and n >= 1 and lo_frames[1] != lo_frames[0]
                  else ("hi", 0, 1))]
    if n >= 3:
        beats.append(Beat(f"Repeat: each halving cuts the bracket width in half, down to {fmt(steps[min(n, 12) - 1]['error_bound'], 3)}.",
                          animate=("hi", 1, n)))
        beats.append(Beat("The left end moves only when the midpoint has the same sign as the left value.",
                          animate=("lo", 1, n)))
    beats.append(Beat(f"After {e['iterations']} halvings the midpoint is {fmt(e['root'], 8)}, guaranteed within "
                      f"{fmt(e['error_bound'], 3)} of the root.",
                      step=f"x ≈ {fmt(e['root'], 8)} after {e['iterations']} steps"))
    view = PlotView(
        title="Bisection: trap the root, then halve", x_range=xr, y_range=yr, y_label="f(x)",
        curves=(Curve("f", expr=fx, label="f(x)"),),
        markers=(Marker("mid", (first["m"], first["f_m"]), role="highlight", on_curve=fx),),
        movers=(Mover("lo", tuple(lo_frames), role="primary", label="a"),
                Mover("hi", tuple(hi_frames), role="secondary", label="b")),
        beats=tuple(beats), panel_title="Halving the bracket", evidence=("steps", "root"))
    table = TableView(
        title="Bisection steps", headers=("k", "a", "b", "midpoint", "f(mid)"),
        rows=tuple((str(s["k"]), fmt(s["a"], 6), fmt(s["b"], 6), fmt(s["m"], 6), fmt(s["f_m"], 3)) for s in steps[:6]),
        beats=(Beat("Each row halves the bracket; the sign of f at the midpoint decides which half survives."),
               Beat(f"The error bound after k steps is the width {fmt(e['width'])} divided by two to the k.")),
        evidence=("steps",))
    return Teaching(
        hook="Can you find a root with nothing but a sign test? Bisection can, and it never fails.",
        intuition="If a path starts below sea level and ends above it, it crosses sea level somewhere. "
                  "Check the middle and keep the half that still crosses.",
        steps=(Step("f(a)·f(b) < 0 ⇒ a root lies in [a, b]", "Continuity plus a sign change guarantees a root."),
               Step("m = (a + b)/2; keep the half where the sign changes", "Halve the bracket each step."),
               Step("|m_k − r| ≤ (b − a)/2^k", "The error bound halves every step: linear convergence."),
               Step("k ≥ log₂((b − a)/tol)", "So the number of steps is known in advance.")),
        visuals=(view, table),
        takeaway="Bisection is slow but certain: each step halves a guaranteed error bound.",
        misconception=("bisection finds every root in the bracket",
                       "it finds one root where the sign changes; double roots never change sign"),
        result_lines=(f"root ≈ {fmt(e['root'], 8)}", f"{e['iterations']} halvings for tolerance {fmt(e['tol'])}"),
        practice=(Practice(f"How many halvings shrink a width-{fmt(e['width'])} bracket below {fmt(e['tol'])}?",
                           str(e["predicted"]), "Solve width/2^k ≤ tol for the smallest integer k."),),
        formal_note="Requires only continuity (intermediate value theorem); convergence is linear with ratio 1/2.",
        application="Robust fallback inside hybrid solvers (Brent's method) and for monotone engineering equations.")


BISECTION = Capability(
    id="em.numerical_methods.bisection", domain="engineering_math", category=CAT,
    title="Bisection method", summary="Halve a sign-change bracket and bound the error exactly.",
    objectives=("Certify a root with a sign change", "Halve the bracket", "Predict the iteration count"),
    topics=("Bisection method",),
    params=(p_choice("f", "cubic", ROOT_CHOICES, "Equation f(x) = 0"), p_float("a", 2.0, 0.25, 20, "Parameter a"),
            p_float("lo", 1.0, -10, 10, "Left bracket end"), p_float("hi", 2.0, -10, 10, "Right bracket end"),
            p_int("digits", 6, 2, 10, "Tolerance 10^-digits")),
    examples=({"f": "cubic", "a": 2.0, "lo": 1.0, "hi": 2.0, "digits": 6},
              {"f": "cosine", "a": 1.0, "lo": 0.0, "hi": 1.0, "digits": 8},
              {"f": "square_root", "a": 5.0, "lo": 1.0, "hi": 4.0, "digits": 5},
              {"f": "exponential", "a": 3.0, "lo": -1.0, "hi": 3.0, "digits": 4}),
    invalid_examples=({"f": "square_root", "a": 2.0, "lo": 2.0, "hi": 4.0}, {"lo": 3.0, "hi": 1.0}, {"digits": 14}),
    assumptions=("f is continuous on [a, b]", "f(a) and f(b) have opposite signs"),
    limitations=("Preset one-parameter equations", "Finds one root per bracket"),
    compute=_bis_compute, oracle=_bis_oracle, teach=_bis_teach,
    oracle_method="mpmath Anderson-Björck root inside the final bracket; closed-form halving count",
    result_kind="numerical", difficulty="introductory",
    cross_check=lambda p: (_check_root_inputs(p), _increasing(p["lo"], p["hi"], 0.25)), visual_family="plot")


def _increasing(lo, hi, gap):
    if hi - lo < gap:
        raise ValueError(f"need hi − lo ≥ {gap}")


# ============================================================================ Newton-Raphson


def _newton_compute(p):
    expr = _expr(p["f"], p["a"])
    r = ri.newton_raphson(expr, p["x0"], tol=1e-12, max_iter=p["iterations"])
    if r["status"] in ("zero_derivative", "diverged"):
        raise ValueError(f"Newton's method failed from this start ({r['status'].replace('_', ' ')})")
    return {"expr": expr, "derivative": r["derivative"], "iterates": r["iterates"], "root": r["root"],
            "f_root": r["f_root"], "status": r["status"], "iterations": r["iterations"],
            "steps": [{k: s[k] for k in ("x", "f", "df", "x_next")} for s in r["steps"]],
            "babylonian": [0.5 * (x + p["a"] / x) for x in r["iterates"][:-1]] if p["f"] == "square_root" else []}


def _newton_oracle(p, e):
    fx = e["expr"]
    out = []
    for i, s in enumerate(e["steps"][:4]):
        fv, dv = rref.mp_value(fx, s["x"]), rref.mp_derivative(fx, s["x"])
        out.append(close(f"tangent_step_{i}", s["x_next"], s["x"] - fv / dv, tol=1e-10,
                         method="x − f/f′ with mpmath value and numerical derivative"))
    if e["status"] == "converged":
        out.append(close("root_matches_mpmath", e["root"], rref.root_near(fx, e["root"]), tol=1e-10,
                         method="mpmath Muller root"))
    if p["f"] == "square_root" and e["steps"]:
        out.append(all_close("babylonian_form", e["babylonian"], [s["x_next"] for s in e["steps"]], tol=1e-12,
                             method="(x + a/x)/2 identity for f = x² − a"))
    return out


def _newton_teach(p, e):
    fx, it, st = e["expr"], e["iterates"], e["steps"]
    show_n = min(len(st), 4)
    shown = it[: show_n + 1]
    xr = padded_range(shown + ([e["root"]] if e["status"] == "converged" else []), 0.15)
    ys = _sample(fx, xr)
    yr = padded_range(ys + [0.0])
    pts = [(x, s["f"]) for x, s in zip(shown, st)] + ([(shown[-1], st[show_n]["f"])] if show_n < len(st) else [])
    frames = tuple((float(k), xy) for k, xy in enumerate(pts))
    tangents = tuple(Segment(f"tan{k}", (s["x"], s["f"]), (s["x_next"], 0.0), role="tertiary", arrow=False, dashed=True)
                     for k, s in enumerate(st[:show_n]))
    beats = [Beat(f"Solve f(x) = {_text(p['f'], p['a'])} = 0 using tangent lines.", show=("f",)),
             Beat(f"Start at x0 = {fmt(it[0], 6)}, where f is {fmt(st[0]['f'], 4)}.", show=("m0",),
                  step=f"x0 = {fmt(it[0], 6)}")]
    for k, s in enumerate(st[:show_n]):
        anim = ("newton", k, k + 1) if k + 1 < len(frames) else None
        beats.append(Beat(f"The tangent there has slope {fmt(s['df'], 4)}; it meets the axis at {fmt(s['x_next'], 8)}.",
                          show=(f"tan{k}",), animate=anim,
                          step=f"x{k + 1} = x{k} − f/f′ = {fmt(s['x_next'], 8)}"))
    if e["status"] == "converged":
        beats.append(Beat(f"After {e['iterations']} steps the iterate settles at {fmt(e['root'], 10)}; "
                          f"the residual is {_small(e['f_root'])}. Correct digits roughly double each step.",
                          step=f"root ≈ {fmt(e['root'], 10)}"))
    else:
        beats.append(Beat(f"After the allowed {e['iterations']} steps the estimate is {fmt(e['root'], 8)}; "
                          "more steps would refine it further.", step=f"x ≈ {fmt(e['root'], 8)}"))
    view = PlotView(
        title="Newton's method: ride the tangent to the axis", x_range=xr, y_range=yr, y_label="f(x)",
        curves=(Curve("f", expr=fx, label="f(x)"),),
        markers=(Marker("m0", (it[0], st[0]["f"]), role="primary", on_curve=fx),),
        segments=tangents, movers=(Mover("newton", frames, role="highlight", label="x_k"),),
        beats=tuple(beats), panel_title="Newton iterates", evidence=("iterates", "steps"))
    table = TableView(
        title="Newton iterates", headers=("k", "x_k", "f(x_k)", "f′(x_k)"),
        rows=tuple((str(k), fmt(s["x"], 10), fmt(s["f"], 3), fmt(s["df"], 4)) for k, s in enumerate(st[:6])),
        beats=(Beat("Watch the digits of x settle: once close, each step roughly doubles the correct digits."),),
        evidence=("steps",))
    sq = p["f"] == "square_root"
    return Teaching(
        hook=("How did Babylonian scribes compute square roots by hand? With Newton's method, three thousand years early."
              if sq else "A tangent line is the best straight guess for a curve. Where does it hit zero?"),
        intuition="Near a root the curve looks like its tangent line, so solve the line instead of the curve, "
                  "then repeat from the new point.",
        steps=(Step("tangent: y = f(x_k) + f′(x_k)(x − x_k)", "Replace the curve by its tangent line."),
               Step("x_{k+1} = x_k − f(x_k)/f′(x_k)", "Set the tangent to zero and solve for x."),
               Step("x² − a: x_{k+1} = (x_k + a/x_k)/2" if sq else "e_{k+1} ≈ (f″/2f′)·e_k²",
                    "For square roots the update averages x and a over x." if sq else
                    "Near a simple root the error is squared each step: quadratic convergence.")),
        visuals=(view, table),
        takeaway="Newton's method follows tangents; near a simple root it converges quadratically, "
                 "but it needs a derivative and a good start.",
        misconception=("Newton's method always converges", "a flat tangent or a poor start can send iterates far away"),
        result_lines=(f"root ≈ {fmt(e['root'], 10)}", f"x1 = {fmt(it[1], 8)} from x0 = {fmt(it[0], 6)}"),
        practice=(Practice(f"Take one Newton step for f = {_text(p['f'], p['a'])} from x0 = {fmt(it[0], 6)}.",
                           fmt(it[1], 8), "x1 = x0 − f(x0)/f′(x0)."),),
        formal_note="If f is C² near a simple root r and x0 is close enough, |e_{k+1}| ≤ C|e_k|² with C ≈ |f″(r)/(2f′(r))|.",
        application="Square roots in hardware, load-flow in power grids, implicit ODE steps and optimizer line searches.")


NEWTON = Capability(
    id="em.numerical_methods.newton_raphson", domain="engineering_math", category=CAT,
    title="Newton-Raphson method", summary="Follow tangent lines to a root, including Newton square roots.",
    objectives=("Derive the Newton update from the tangent line", "Compute square roots by Newton's method",
                "Recognize quadratic convergence and failure modes"),
    topics=("Newton-Raphson method",),
    params=(p_choice("f", "square_root", ROOT_CHOICES, "Equation f(x) = 0"), p_float("a", 2.0, 0.25, 20, "Parameter a"),
            p_float("x0", 1.0, -10, 10, "Starting guess"), p_int("iterations", 6, 2, 12, "Maximum Newton steps")),
    examples=({"f": "square_root", "a": 2.0, "x0": 1.0, "iterations": 6},
              {"f": "square_root", "a": 10.0, "x0": 5.0, "iterations": 6},
              {"f": "cubic", "a": 2.0, "x0": 2.0, "iterations": 8},
              {"f": "cosine", "a": 1.0, "x0": 1.0, "iterations": 6}),
    invalid_examples=({"f": "square_root", "a": 2.0, "x0": 0.0}, {"iterations": 40}),
    assumptions=("f is differentiable near the root", "Starting guess with nonzero slope"),
    limitations=("Preset one-parameter equations", "Starts that hit a flat tangent or diverge are rejected"),
    compute=_newton_compute, oracle=_newton_oracle, teach=_newton_teach,
    oracle_method="Each tangent step rechecked with mpmath f and numerical f′; final root vs mpmath Muller solver",
    result_kind="numerical", difficulty="introductory", prerequisites=("em.numerical_methods.bisection",),
    cross_check=_check_root_inputs, visual_family="plot")


# ============================================================================ secant


def _secant_compute(p):
    expr = _expr(p["f"], p["a"])
    r = ri.secant(expr, p["x0"], p["x1"], tol=1e-12, max_iter=p["iterations"])
    if r["status"] in ("flat_secant", "diverged"):
        raise ValueError(f"secant method failed from these starts ({r['status'].replace('_', ' ')})")
    return {"expr": expr, "iterates": r["iterates"], "root": r["root"], "f_root": r["f_root"], "status": r["status"],
            "iterations": r["iterations"],
            "steps": [{k: s[k] for k in ("x_prev", "x", "f_prev", "f", "slope", "x_next")} for s in r["steps"]]}


def _secant_oracle(p, e):
    fx = e["expr"]
    out = []
    for i, s in enumerate(e["steps"][:4]):
        f0, f1 = rref.mp_value(fx, s["x_prev"]), rref.mp_value(fx, s["x"])
        out.append(close(f"chord_step_{i}", s["x_next"], s["x"] - f1 * (s["x"] - s["x_prev"]) / (f1 - f0), tol=1e-9,
                         method="chord root with mpmath values"))
    if e["status"] == "converged":
        out.append(close("root_matches_mpmath", e["root"], rref.root_near(fx, e["root"]), tol=1e-10,
                         method="mpmath Muller root"))
    return out


def _secant_teach(p, e):
    fx, it, st = e["expr"], e["iterates"], e["steps"]
    show_n = min(len(st), 4)
    xr = padded_range(it[: show_n + 2] + [e["root"]], 0.15)
    yr = padded_range(_sample(fx, xr) + [0.0])
    fvals = [st[0]["f_prev"]] + [s["f"] for s in st]
    pts = list(zip(it, fvals))[: show_n + 2]
    frames = tuple((float(k), xy) for k, xy in enumerate(pts[1:]))
    chords = tuple(Segment(f"ch{k}", (s["x_prev"], s["f_prev"]), (s["x_next"], 0.0), role="tertiary", arrow=False,
                           dashed=True) for k, s in enumerate(st[:show_n]))
    beats = [Beat(f"Solve f(x) = {_text(p['f'], p['a'])} = 0 without any derivative.", show=("f",)),
             Beat(f"Start from two guesses, {fmt(it[0], 6)} and {fmt(it[1], 6)}.", show=("p0", "p1"),
                  step=f"x0 = {fmt(it[0], 6)}, x1 = {fmt(it[1], 6)}")]
    for k, s in enumerate(st[:show_n]):
        anim = ("sec", k, k + 1) if k + 1 < len(frames) else None
        beats.append(Beat(f"The chord through the last two points has slope {fmt(s['slope'], 4)} and crosses zero at "
                          f"{fmt(s['x_next'], 8)}.", show=(f"ch{k}",), animate=anim,
                          step=f"x{k + 2} = {fmt(s['x_next'], 8)}"))
    beats.append(Beat(f"After {e['iterations']} chord steps the estimate is {fmt(e['root'], 10)}, residual "
                      f"{_small(e['f_root'])}.", step=f"root ≈ {fmt(e['root'], 10)}"))
    view = PlotView(
        title="Secant method: chords instead of tangents", x_range=xr, y_range=yr, y_label="f(x)",
        curves=(Curve("f", expr=fx, label="f(x)"),),
        markers=(Marker("p0", pts[0], role="primary", on_curve=fx), Marker("p1", pts[1], role="secondary", on_curve=fx)),
        segments=chords, movers=(Mover("sec", frames, role="highlight", label="x_k"),),
        beats=tuple(beats), panel_title="Secant iterates", evidence=("iterates", "steps"))
    return Teaching(
        hook="What if you cannot differentiate f? Two points already give you a slope.",
        intuition="Draw the straight line through your two latest points and see where it crosses zero; "
                  "it is Newton's tangent with the slope estimated from data.",
        steps=(Step("slope ≈ (f(x_k) − f(x_{k−1}))/(x_k − x_{k−1})", "Estimate the derivative from two points."),
               Step("x_{k+1} = x_k − f(x_k)·(x_k − x_{k−1})/(f(x_k) − f(x_{k−1}))", "Use it in Newton's update."),
               Step("order ≈ 1.618 (golden ratio)", "Convergence is superlinear, between bisection and Newton.")),
        visuals=(view,),
        takeaway="The secant method needs only function values and converges superlinearly near a simple root.",
        misconception=("the two starting points must bracket the root",
                       "secant only needs distinct points; it is not guaranteed like bisection"),
        result_lines=(f"root ≈ {fmt(e['root'], 10)} after {e['iterations']} steps",),
        practice=(Practice(f"From x0 = {fmt(it[0], 6)} and x1 = {fmt(it[1], 6)}, what is x2?", fmt(it[2], 8),
                           "Intersect the chord with the x-axis."),),
        application="Root finding for black-box simulations where derivatives are unavailable or expensive.")


SECANT = Capability(
    id="em.numerical_methods.secant", domain="engineering_math", category=CAT,
    title="Secant method", summary="Replace Newton's tangent with a chord through two recent points.",
    objectives=("Approximate the derivative by a difference quotient", "Iterate the secant update",
                "Compare convergence with Newton and bisection"),
    topics=("Secant method",),
    params=(p_choice("f", "cubic", ROOT_CHOICES, "Equation f(x) = 0"), p_float("a", 2.0, 0.25, 20, "Parameter a"),
            p_float("x0", 1.0, -10, 10, "First guess"), p_float("x1", 2.0, -10, 10, "Second guess"),
            p_int("iterations", 8, 2, 15, "Maximum secant steps")),
    examples=({"f": "cubic", "a": 2.0, "x0": 1.0, "x1": 2.0, "iterations": 8},
              {"f": "square_root", "a": 7.0, "x0": 2.0, "x1": 3.0, "iterations": 8},
              {"f": "exponential", "a": 5.0, "x0": 0.0, "x1": 1.0, "iterations": 10}),
    invalid_examples=({"x0": 1.0, "x1": 1.0}, {"f": "square_root", "a": 4.0, "x0": -1.0, "x1": 1.0}),
    assumptions=("f is continuous near the root", "Two distinct starting points"),
    limitations=("Preset one-parameter equations", "Starts producing a flat chord are rejected"),
    compute=_secant_compute, oracle=_secant_oracle, teach=_secant_teach,
    oracle_method="Each chord step rechecked with mpmath values; final root vs mpmath Muller solver",
    result_kind="numerical", difficulty="intermediate", prerequisites=("em.numerical_methods.newton_raphson",),
    cross_check=lambda p: (_check_root_inputs(p), _distinct(p["x0"], p["x1"])), visual_family="plot")


def _distinct(a, b):
    if abs(a - b) < 1e-6:
        raise ValueError("the two starting points must differ")


# ============================================================================ fixed-point iteration

FIXED_FUNCS = {
    "cosine": (lambda a: f"({a!r})*cos(x)", lambda a: f"{fmt(a)}·cos x"),
    "babylonian": (lambda a: f"(x + ({a!r})/x)/2", lambda a: f"(x + {fmt(a)}/x)/2"),
    "root_shift": (lambda a: f"sqrt(x + ({a!r}))", lambda a: f"√(x + {fmt(a)})"),
}


def _fp_check(p):
    if p["g"] == "babylonian" and p["x0"] <= 0:
        raise ValueError("the Babylonian map needs x0 > 0")
    if p["g"] == "root_shift" and p["x0"] + p["a"] < 0:
        raise ValueError("√(x + a) needs x0 + a ≥ 0")


def _fp_compute(p):
    g = FIXED_FUNCS[p["g"]][0](p["a"])
    r = ri.fixed_point(g, p["x0"], tol=1e-10, max_iter=p["iterations"])
    if r["status"] in ("diverged", "left_domain"):
        raise ValueError(f"fixed-point iteration {r['status'].replace('_', ' ')} from this start")
    it = r["iterates"]
    return {"g": g, "iterates": it, "status": r["status"], "limit": r["limit"], "g_prime": r["g_prime_at_limit"],
            "derivative": r["derivative"], "ratios": r["increment_ratios"][:12], "last": it[-1],
            "spread": max(it[-4:]) - min(it[-4:]) if len(it) >= 4 else abs(it[-1] - it[0])}


def _fp_oracle(p, e):
    g = e["g"]
    out = [close(f"map_step_{k}", e["iterates"][k + 1], rref.mp_value(g, e["iterates"][k]), tol=1e-9,
                 method="mpmath g(x_k)") for k in range(min(4, len(e["iterates"]) - 1))]
    if e["status"] == "converged":
        star = rref.root_near(f"{g} - x", e["limit"])
        out.append(close("fixed_point_mpmath", e["limit"], star, tol=1e-8, method="mpmath root of g(x) − x"))
        out.append(close("contraction_factor", e["g_prime"], rref.mp_derivative(g, star), tol=1e-6,
                         method="mpmath numerical derivative of g"))
        out.append(holds("contraction_below_one", abs(e["g_prime"]) < 1 + 1e-9, f"|g′(x*)| = {abs(e['g_prime']):.4g}",
                         "convergence requires |g′(x*)| ≤ 1"))
    return out


def _fp_teach(p, e):
    g, it = e["g"], e["iterates"]
    show = it[:9]
    cob = [(show[0], 0.0)]
    for a, b in zip(show, show[1:]):
        cob += [(a, b), (b, b)]
    xr = padded_range([c for xy in cob for c in xy], 0.12)
    yr = xr
    frames = tuple((float(k), xy) for k, xy in enumerate(cob))
    gt = FIXED_FUNCS[p["g"]][1](p["a"])
    conv = e["status"] == "converged"
    beats = [Beat(f"Iterate x_next = g(x) with g(x) = {gt}. A fixed point is where the curve meets the line y = x.",
                  show=("g", "diag")),
             Beat(f"Start at x0 = {fmt(it[0], 6)}. Go up to the curve to read g(x0) = {fmt(it[1], 6)}.",
                  animate=("cobweb", 0, 1), step=f"x1 = g(x0) = {fmt(it[1], 6)}"),
             Beat("Then across to the diagonal, which turns that output into the next input.",
                  animate=("cobweb", 1, 2))]
    if len(frames) > 3:
        beats.append(Beat("Repeat up-and-across: the path traces a cobweb.", animate=("cobweb", 2, len(frames) - 1),
                          step=f"x{len(show) - 1} = {fmt(show[-1], 6)}"))
    if conv:
        beats.append(Beat(f"The iterates settle at {fmt(e['limit'], 8)}, where the slope of g is {fmt(e['g_prime'], 3)}. "
                          "Because its size is below one, each step shrinks the error by about that factor.",
                          step=f"x* ≈ {fmt(e['limit'], 8)}, g′(x*) ≈ {fmt(e['g_prime'], 3)}"))
    else:
        beats.append(Beat(f"After {len(it) - 1} steps the iterates have not settled: the last ones still spread over "
                          f"{fmt(e['spread'], 3)}. The slope of g at the crossing is too steep to contract.",
                          step=f"no convergence in {len(it) - 1} steps"))
    view = PlotView(
        title="Fixed-point iteration as a cobweb", x_range=xr, y_range=yr, equal_aspect=True, y_label="y",
        curves=(Curve("g", expr=g, label="y = g(x)"), Curve("diag", expr="x", role="tertiary", label="y = x")),
        movers=(Mover("cobweb", frames, role="highlight", label="x_k"),),
        beats=tuple(beats), panel_title="x_{k+1} = g(x_k)", evidence=("iterates",))
    practice = [Practice(f"With g(x) = {gt} and x0 = {fmt(it[0], 6)}, what is x2?", fmt(it[2], 6), "Apply g twice.")]
    if conv:
        practice.append(Practice("Does the iteration converge, and how fast?",
                                 f"yes, linearly with factor about {fmt(abs(e['g_prime']), 3)}",
                                 "The error shrinks by |g′(x*)| per step."))
    return Teaching(
        hook="Press cos on a calculator over and over. Why does it always land on the same number?",
        intuition="Feeding the output back as input moves you along a cobweb between the curve and the diagonal; "
                  "if the curve is flatter than the diagonal there, the cobweb spirals in.",
        steps=(Step("solve f(x) = 0 by rewriting as x = g(x)", "Turn a root problem into a fixed-point problem."),
               Step("x_{k+1} = g(x_k)", "Iterate the map."),
               Step("|g′(x*)| < 1 ⇒ local convergence, e_{k+1} ≈ g′(x*)·e_k", "The slope at the fixed point sets the rate.")),
        visuals=(view,),
        takeaway="Fixed-point iteration converges when g contracts near the fixed point, at a rate set by |g′(x*)|.",
        misconception=("any rearrangement x = g(x) of an equation works",
                       "different rearrangements have different slopes; some diverge"),
        result_lines=((f"x* ≈ {fmt(e['limit'], 8)}, |g′(x*)| ≈ {fmt(abs(e['g_prime']), 3)}",) if conv else
                      (f"not converged after {len(it) - 1} steps",)),
        practice=tuple(practice),
        formal_note="Banach's fixed-point theorem: a contraction on a closed interval mapping into itself has a unique "
                    "fixed point and the iteration converges from any start in it. Newton's method is the fixed-point "
                    "map with g′(x*) = 0.",
        application="Iterative solvers, equilibrium computations in economics and the convergence theory behind Newton.")


FIXED_POINT = Capability(
    id="em.numerical_methods.fixed_point_iteration", domain="engineering_math", category=CAT,
    title="Fixed-point iteration", summary="Iterate x = g(x), draw the cobweb and read the contraction factor.",
    objectives=("Rewrite an equation as x = g(x)", "Draw and interpret a cobweb diagram",
                "Use |g′(x*)| to predict convergence"),
    topics=("Fixed-point iteration",),
    params=(p_choice("g", "cosine", tuple(FIXED_FUNCS), "Iteration map g"), p_float("a", 1.0, 0.25, 10, "Parameter a"),
            p_float("x0", 1.0, -5, 10, "Starting value"), p_int("iterations", 30, 4, 80, "Maximum iterations")),
    examples=({"g": "cosine", "a": 1.0, "x0": 1.0, "iterations": 60},
              {"g": "babylonian", "a": 3.0, "x0": 1.0, "iterations": 20},
              {"g": "root_shift", "a": 2.0, "x0": 0.0, "iterations": 40},
              {"g": "cosine", "a": 2.0, "x0": 0.5, "iterations": 30}),
    invalid_examples=({"g": "babylonian", "a": 2.0, "x0": -1.0}, {"g": "root_shift", "a": 1.0, "x0": -3.0}),
    assumptions=("g is continuous near the fixed point",),
    limitations=("Preset one-parameter maps", "The cobweb shows at most eight steps"),
    compute=_fp_compute, oracle=_fp_oracle, teach=_fp_teach,
    oracle_method="mpmath re-evaluation of each map step; fixed point by mpmath Muller; mpmath derivative for |g′(x*)|",
    result_kind="numerical", difficulty="intermediate", cross_check=_fp_check, visual_family="plot")


# ============================================================================ interpolation


def _interp_check(p):
    xs, ys = p["xs"], p["ys"]
    if len(xs) != len(ys):
        raise ValueError("xs and ys must have the same length")
    gaps = [abs(a - b) for i, a in enumerate(xs) for b in xs[i + 1:]]
    if min(gaps) < 0.1:
        raise ValueError("nodes must be distinct (at least 0.1 apart)")
    if not min(xs) <= p["x_eval"] <= max(xs):
        raise ValueError("x_eval must lie between the smallest and largest node (interpolation, not extrapolation)")


def _interp_window(xs):
    lo, hi = min(xs), max(xs)
    pad = 0.08 * (hi - lo)
    return (lo - pad, hi + pad)


def _lag_compute(p):
    r = ri.lagrange_interpolation(p["xs"], p["ys"], x_eval=p["x_eval"], samples=81, x_range=_interp_window(p["xs"]))
    return {"coefficients": r["coefficients"], "x": r["x"], "p": r["p"], "basis": r["basis"],
            "p_eval": r["p_eval"], "basis_at_eval": r["basis_at_eval"], "terms_at_eval": r["terms_at_eval"],
            "node_residual": r["node_residual"], "degree": len(p["xs"]) - 1}


def _lag_oracle(p, e):
    return [all_close("coefficients_exact", e["coefficients"], rref.exact_interpolant(p["xs"], p["ys"]), tol=1e-9,
                      method="exact rational SymPy interpolate"),
            close("value_exact", e["p_eval"], rref.exact_interpolant_value(p["xs"], p["ys"], p["x_eval"]), tol=1e-9,
                  method="exact rational SymPy interpolate"),
            close("partition_of_unity", sum(e["basis_at_eval"]), 1.0, tol=1e-10, method="Σ L_j(x) = 1"),
            holds("passes_through_nodes", e["node_residual"] < 1e-9, f"max node residual {e['node_residual']:.2e}")]


def _lag_teach(p, e):
    xs, ys = p["xs"], p["ys"]
    n = len(xs)
    xr = _interp_window(xs)
    terms = [[y * b for b in row] for y, row in zip(ys, e["basis"])]
    allv = [v for row in terms for v in row] + list(e["p"]) + list(ys)
    yr = padded_range(allv)
    poly = _poly_expr(e["coefficients"])
    curves = [Curve(f"t{j}", points=tuple(zip(e["x"], terms[j])), role="tertiary", label=f"y{j}·L{j}")
              for j in range(min(n, 4))]
    curves.append(Curve("p", expr=poly, role="highlight", label="p(x)"))
    markers = [Marker(f"n{j}", (xs[j], ys[j]), role="primary", on_curve=poly) for j in range(n)]
    markers.append(Marker("ev", (p["x_eval"], e["p_eval"]), role="highlight", label="p(x*)", on_curve=poly))
    beats = [Beat(f"We have {n} data points. Exactly one polynomial of degree at most {n - 1} passes through all of them.",
                  show=tuple(f"n{j}" for j in range(n)))]
    for j in range(min(n, 4)):
        beats.append(Beat(f"Basis piece {j}: it equals y{j} = {fmt(ys[j])} at its own node and zero at every other node.",
                          show=(f"t{j}",), step=f"y{j}·L{j}(x)"))
    beats.append(Beat("Add the pieces: the sum hits every data point at once. That is the interpolating polynomial.",
                      show=("p",), step="p(x) = Σ y_j L_j(x)"))
    beats.append(Beat(f"At x equal to {fmt(p['x_eval'])}, the polynomial gives {fmt(e['p_eval'], 6)}.", show=("ev",),
                      step=f"p({fmt(p['x_eval'])}) = {fmt(e['p_eval'], 6)}"))
    view = PlotView(title="Lagrange interpolation: one bump per data point", x_range=xr, y_range=yr,
                    curves=tuple(curves), markers=tuple(markers), beats=tuple(beats),
                    panel_title="Building p(x)", evidence=("coefficients", "p_eval"))
    table = TableView(
        title=f"Evaluating p at x = {fmt(p['x_eval'])}", headers=("j", "x_j", "y_j", "L_j(x)", "y_j·L_j(x)"),
        rows=tuple((str(j), fmt(xs[j]), fmt(ys[j]), fmt(e["basis_at_eval"][j], 4), fmt(e["terms_at_eval"][j], 4))
                   for j in range(n)),
        beats=(Beat("Each basis value is a weight; the weights always add up to one."),
               Beat(f"The weighted sum of the data is {fmt(e['p_eval'], 6)}.")),
        evidence=("basis_at_eval", "terms_at_eval"))
    return Teaching(
        hook="Through any two points there is one line. Through four points, which curve?",
        intuition="Build one bump per data point that is one at its own node and zero at all the others, "
                  "then scale each bump by its data value and add.",
        steps=(Step("L_j(x) = Π_{m≠j} (x − x_m)/(x_j − x_m)", "Each basis polynomial vanishes at the other nodes."),
               Step("L_j(x_i) = 1 if i = j, else 0", "So it switches on only at its own node."),
               Step("p(x) = Σ y_j L_j(x), degree ≤ n − 1", "The weighted sum interpolates all data and is unique.")),
        visuals=(view, table),
        takeaway="The interpolating polynomial is unique; Lagrange's form writes it directly as a weighted sum of data.",
        misconception=("more nodes always give a better fit between them",
                       "high-degree interpolation on equal spacing can oscillate wildly (Runge)"),
        result_lines=(f"p({fmt(p['x_eval'])}) = {fmt(e['p_eval'], 6)}", f"degree ≤ {n - 1} through {n} points"),
        practice=(Practice(f"What is L0 at x = {fmt(p['x_eval'])}?", fmt(e["basis_at_eval"][0], 4),
                           "Multiply (x − x_m)/(x0 − x_m) over the other nodes."),),
        formal_note="Uniqueness: two interpolants of degree ≤ n − 1 differ by a polynomial with n roots, hence zero.",
        application="Table look-up, finite-element shape functions and the derivation of quadrature rules.")


LAGRANGE = Capability(
    id="em.numerical_methods.lagrange_interpolation", domain="engineering_math", category=CAT,
    title="Polynomial interpolation in Lagrange form",
    summary="Build the unique interpolating polynomial from Lagrange basis polynomials.",
    objectives=("State existence and uniqueness of the interpolant", "Construct Lagrange basis polynomials",
                "Evaluate the interpolant as a weighted sum"),
    topics=("Polynomial interpolation", "Lagrange interpolation"),
    params=(p_vector("xs", [-1.0, 0.0, 1.0, 2.0], -5, 5, 3, 6, "Distinct nodes"),
            p_vector("ys", [2.0, 1.0, 2.0, -1.0], -10, 10, 3, 6, "Data values"),
            p_float("x_eval", 0.5, -5, 5, "Evaluation point")),
    examples=({"xs": [-1.0, 0.0, 1.0, 2.0], "ys": [2.0, 1.0, 2.0, -1.0], "x_eval": 0.5},
              {"xs": [0.0, 1.0, 3.0], "ys": [1.0, 3.0, 2.0], "x_eval": 2.0},
              {"xs": [-2.0, -1.0, 0.5, 1.5, 3.0], "ys": [0.0, 1.5, -1.0, 2.0, 1.0], "x_eval": 1.0}),
    invalid_examples=({"xs": [0.0, 1.0, 1.0], "ys": [1.0, 2.0, 3.0], "x_eval": 0.5},
                      {"xs": [0.0, 1.0, 2.0], "ys": [1.0, 2.0], "x_eval": 0.5}),
    assumptions=("Distinct real nodes",), limitations=("3 to 6 nodes", "Evaluation inside the node range"),
    compute=_lag_compute, oracle=_lag_oracle, teach=_lag_teach,
    oracle_method="Exact rational SymPy interpolation; partition of unity of the basis", result_kind="exact",
    difficulty="introductory", cross_check=_interp_check, visual_family="plot")


def _newton_interp_compute(p):
    r = ri.newton_interpolation(p["xs"], p["ys"], x_eval=p["x_eval"], samples=81, x_range=_interp_window(p["xs"]))
    return {"columns": r["columns"], "coefficients": r["coefficients"], "x": r["x"], "partial": r["partial"],
            "p_eval": r["p_eval"], "nested": r["nested_steps"]}


def _newton_interp_oracle(p, e):
    return [all_close("newton_coefficients", e["coefficients"], rref.newton_coefficients(p["xs"], p["ys"]), tol=1e-9,
                      method="leading coefficients of exact interpolants through node prefixes"),
            close("value_exact", e["p_eval"], rref.exact_interpolant_value(p["xs"], p["ys"], p["x_eval"]), tol=1e-9,
                  method="exact rational SymPy interpolate"),
            close("first_difference", e["columns"][1][0], (p["ys"][1] - p["ys"][0]) / (p["xs"][1] - p["xs"][0]),
                  tol=1e-12, method="slope of the first two points")]


def _newton_interp_teach(p, e):
    xs, ys, c = p["xs"], p["ys"], e["coefficients"]
    n = len(xs)
    xr = _interp_window(xs)
    yr = padded_range([v for row in e["partial"] for v in row] + list(ys))
    curves = tuple(Curve(f"p{k}", points=tuple(zip(e["x"], e["partial"][k])),
                         role="highlight" if k == n - 1 else "tertiary", label=f"p{k}") for k in range(n))
    markers = tuple(Marker(f"n{j}", (xs[j], ys[j]), role="primary") for j in range(n))
    beats = [Beat(f"Start with the first point: the constant {fmt(c[0])} already matches it.", show=("n0", "p0"),
                  step=f"c0 = f[x0] = {fmt(c[0])}")]
    for k in range(1, n):
        beats.append(Beat(f"Add node {k}: one new term with coefficient {fmt(c[k], 4)} fixes the new point "
                          "without disturbing the earlier ones.", show=(f"n{k}", f"p{k}"),
                          step=f"c{k} = {fmt(c[k], 4)}"))
    beats.append(Beat(f"Evaluating in nested form at {fmt(p['x_eval'])} gives {fmt(e['p_eval'], 6)}.",
                      step=f"p({fmt(p['x_eval'])}) = {fmt(e['p_eval'], 6)}"))
    view = PlotView(title="Newton form: add one node, add one term", x_range=xr, y_range=yr, curves=curves,
                    markers=markers, beats=tuple(beats), panel_title="Newton coefficients",
                    evidence=("coefficients", "partial"))
    ncol = n
    heads = ("x", "f[·]") + tuple(f"order {k}" for k in range(1, ncol))
    rows = tuple((fmt(xs[i]),) + tuple(fmt(e["columns"][k][i], 4) if i < n - k else "" for k in range(ncol))
                 for i in range(n))
    table = TableView(
        title="Divided-difference table", headers=heads, rows=rows,
        beats=(Beat("Each entry is the difference of its two neighbours on the left, divided by the spread of their nodes."),
               Beat(f"The top diagonal gives the Newton coefficients, starting {fmt(c[0])} and {fmt(c[1], 4)}.")),
        evidence=("columns",))
    return Teaching(
        hook="You fitted a polynomial to five points and then got a sixth. Must you start over?",
        intuition="Newton's form grows the polynomial one node at a time: each new term vanishes at all old nodes, "
                  "so earlier fits are kept.",
        steps=(Step("f[x_i, x_{i+1}] = (f[x_{i+1}] − f[x_i])/(x_{i+1} − x_i)", "Divided differences are slopes of slopes."),
               Step("p(x) = c0 + c1(x − x0) + c2(x − x0)(x − x1) + …", "The coefficients are the table's top diagonal."),
               Step("evaluate nested: c0 + (x − x0)(c1 + (x − x1)(c2 + …))", "Nested evaluation needs few multiplications.")),
        visuals=(view, table),
        takeaway="Newton's divided differences give the same unique interpolant, built incrementally and evaluated cheaply.",
        misconception=("Lagrange and Newton interpolation give different polynomials",
                       "they are two forms of the same unique interpolant"),
        result_lines=(f"Newton coefficients: {', '.join(fmt(v, 4) for v in c[:4])}",
                      f"p({fmt(p['x_eval'])}) = {fmt(e['p_eval'], 6)}"),
        practice=(Practice("What is the first divided difference f[x0, x1]?", fmt(c[1], 4),
                           "Slope between the first two data points."),),
        formal_note="f[x0,…,xk] = f^(k)(ξ)/k! for some ξ in the node hull, which links the table to Taylor coefficients.",
        application="Incremental curve fitting, interpolation error estimates and the derivation of multistep ODE methods.")


NEWTON_INTERP = Capability(
    id="em.numerical_methods.newton_interpolation", domain="engineering_math", category=CAT,
    title="Newton divided-difference interpolation",
    summary="Build the interpolant one node at a time from a divided-difference table.",
    objectives=("Fill a divided-difference table", "Write the Newton form of the interpolant",
                "Evaluate it in nested form"),
    topics=("Newton interpolation",),
    params=(p_vector("xs", [0.0, 1.0, 2.0, 4.0], -5, 5, 3, 6, "Distinct nodes"),
            p_vector("ys", [1.0, 3.0, 2.0, 5.0], -10, 10, 3, 6, "Data values"),
            p_float("x_eval", 3.0, -5, 5, "Evaluation point")),
    examples=({"xs": [0.0, 1.0, 2.0, 4.0], "ys": [1.0, 3.0, 2.0, 5.0], "x_eval": 3.0},
              {"xs": [-1.0, 0.0, 2.0], "ys": [4.0, 1.0, 3.0], "x_eval": 1.0},
              {"xs": [1.0, 1.5, 2.5, 3.0, 4.0], "ys": [0.0, 0.4, 0.9, 1.1, 1.4], "x_eval": 2.0}),
    invalid_examples=({"xs": [0.0, 0.0, 1.0], "ys": [1.0, 2.0, 3.0], "x_eval": 0.5},
                      {"xs": [0.0, 1.0, 2.0], "ys": [1.0, 2.0, 3.0], "x_eval": 7.0}),
    assumptions=("Distinct real nodes",), limitations=("3 to 6 nodes", "Evaluation inside the node range"),
    compute=_newton_interp_compute, oracle=_newton_interp_oracle, teach=_newton_interp_teach,
    oracle_method="Leading coefficients of exact SymPy interpolants through growing node prefixes", result_kind="exact",
    difficulty="intermediate", prerequisites=("em.numerical_methods.lagrange_interpolation",),
    cross_check=_interp_check, visual_family="plot")


# ============================================================================ numerical differentiation

DIFF_FUNCS = ("sin", "exp", "log", "cube")
HS = [10.0 ** -k for k in range(1, 11)]


def _diff_check(p):
    if p["f"] == "log" and p["x0"] < 0.2:
        raise ValueError("ln x needs x0 ≥ 0.2")


def _diff_compute(p):
    fx = FUNCS[p["f"]][0]
    tab = calc.derivative_error_table(fx, p["x0"], HS, p["scheme"])
    errs = [max(float(v), 1e-17) for v in tab["errors"]]
    best = int(np.argmin(errs))
    return {"expr": fx, "h": tab["h"], "approx": tab["approximations"], "exact": tab["exact"], "errors": tab["errors"],
            "log_h": [-float(k) for k in range(1, 11)], "log_err": np.log10(errs), "best_index": best,
            "best_h": HS[best], "best_error": tab["errors"][best], "orders": tab["observed_orders"]}


def _diff_oracle(p, e):
    fx, x0 = e["expr"], p["x0"]
    order = 1 if p["scheme"] == "forward" else 2
    out = [close("exact_derivative", e["exact"], cref.exact_derivative(fx, x0), tol=1e-9,
                 method="mpmath numerical differentiation at 30 digits")]
    h = 1e-3
    i = 2
    pred = (h / 2) * abs(cref.exact_derivative(fx, x0, 2)) if order == 1 else (h * h / 6) * abs(cref.exact_derivative(fx, x0, 3))
    nxt = abs(cref.exact_derivative(fx, x0, order + 2))
    out.append(holds("truncation_leading_term", abs(e["errors"][i] - pred) <= 0.1 * pred + h ** (order + 1) * (1 + nxt),
                     f"error {e['errors'][i]:.3e} vs Taylor leading term {pred:.3e} at h = 1e-3",
                     "Taylor remainder with mpmath derivatives"))
    with mpmath.workdps(30):
        f = lambda v: mpmath.mpf(cref.mp_value(fx, ("x",), (v,)))  # noqa: E731
        for k in (0, 1):
            hh = HS[k]
            q = (f(x0 + hh) - f(x0)) / hh if order == 1 else (f(x0 + hh) - f(x0 - hh)) / (2 * hh)
            out.append(close(f"stencil_h{k}", e["approx"][k], float(q), tol=1e-9, method="high-precision difference quotient"))
    out.append(holds("roundoff_floor", 0 < e["best_index"] < len(HS) - 1,
                     f"smallest error at h = {e['best_h']:.0e}, not at the smallest h", "truncation/round-off trade-off"))
    return out


def _diff_teach(p, e):
    name = FUNCS[p["f"]][1]
    fwd = p["scheme"] == "forward"
    pts = tuple(zip(e["log_h"], e["log_err"]))
    frames = tuple((float(k), xy) for k, xy in enumerate(pts))
    b = e["best_index"]
    xr = padded_range(list(e["log_h"]), 0.05)
    yr = padded_range(list(e["log_err"]), 0.1)
    view = PlotView(
        title="Error versus step size (log–log)", x_range=xr, y_range=yr, x_label="log10 h", y_label="log10 error",
        curves=(Curve("err", points=pts, role="tertiary", label="error"),),
        movers=(Mover("probe", frames, role="highlight", label="h"),),
        beats=(Beat(f"Estimate the derivative of {name} at x = {fmt(p['x0'])} with a "
                    f"{'forward' if fwd else 'central'} difference, shrinking h by ten each time."),
               Beat(f"At h = 0.1 the estimate is {fmt(e['approx'][0], 8)} against the true {fmt(e['exact'], 8)}.",
                    step=f"f′ ≈ {fmt(e['approx'][0], 8)}"),
               Beat(f"Shrinking h first helps: the error falls along a line of slope {1 if fwd else 2}, "
                    "the truncation error of the formula.", animate=("probe", 0, b)),
               Beat(f"The best result here is error {fmt(e['best_error'], 3)} at h = {fmt(e['best_h'])}.",
                    step=f"best h ≈ {fmt(e['best_h'])}"),
               Beat("Smaller still and the error grows again: subtracting nearly equal numbers amplifies round-off.",
                    animate=("probe", b, len(frames) - 1), step="round-off ∝ ε/h")),
        panel_title="Truncation versus round-off", evidence=("errors", "best_h"))
    rows = tuple((fmt(e["h"][k]), fmt(e["approx"][k], 10), fmt(e["errors"][k], 3)) for k in (0, 1, 2, 4, 7, 9))
    table = TableView(title="Difference quotients", headers=("h", "estimate", "error"), rows=rows,
                      beats=(Beat("Read down the table: the error shrinks, bottoms out, then grows."),),
                      evidence=("approx", "errors"))
    return Teaching(
        hook="Make h smaller to get a better derivative. Right? Only up to a point.",
        intuition="A difference quotient is a secant slope: too wide and it misses the curvature, too narrow and "
                  "you divide tiny rounding noise by a tiny h.",
        steps=((Step("f′(x) ≈ (f(x + h) − f(x))/h, error ≈ (h/2)|f″(x)|", "Forward difference: first order in h."),)
               if fwd else
               (Step("f′(x) ≈ (f(x + h) − f(x − h))/(2h), error ≈ (h²/6)|f‴(x)|", "Central difference: second order."),)) +
              (Step("round-off error ≈ ε|f|/h with ε ≈ 2.2×10⁻¹⁶", "Floating-point noise is divided by h."),
               Step("total error is smallest when both terms balance", "That sets an optimal step size.")),
        visuals=(view, table),
        takeaway="Numerical derivatives trade truncation error against round-off; the best h is moderate, not tiny.",
        misconception=("a smaller step always gives a more accurate derivative",
                       "below the optimal h, round-off error dominates and grows like 1/h"),
        result_lines=(f"exact f′ = {fmt(e['exact'], 8)}", f"best h ≈ {fmt(e['best_h'])}, error {fmt(e['best_error'], 3)}"),
        practice=(Practice(f"Estimate f′({fmt(p['x0'])}) for f = {name} with h = 0.1.", fmt(e["approx"][0], 6),
                           "Apply the difference formula."),),
        formal_note="Balancing C·h^p against ε/h gives h* ∝ ε^{1/(p+1)}: about 1e-8 forward, 1e-5 central.",
        application="Gradient checks in machine learning, sensitivity analysis and Jacobians for implicit solvers.")


NUM_DIFF = Capability(
    id="em.numerical_methods.numerical_differentiation", domain="engineering_math", category=CAT,
    title="Numerical differentiation and error analysis",
    summary="Finite-difference derivatives and the truncation/round-off trade-off.",
    objectives=("Derive forward and central differences", "Measure truncation order",
                "Explain the round-off floor and the optimal step"),
    topics=("Numerical differentiation", "Approximation and error analysis"),
    params=(p_choice("f", "sin", DIFF_FUNCS, "Function"), p_float("x0", 1.0, -2, 2, "Point x0"),
            p_choice("scheme", "central", ("forward", "central"), "Difference scheme")),
    examples=({"f": "sin", "x0": 1.0, "scheme": "central"}, {"f": "exp", "x0": 0.5, "scheme": "forward"},
              {"f": "log", "x0": 1.5, "scheme": "central"}, {"f": "cube", "x0": -1.0, "scheme": "forward"}),
    invalid_examples=({"f": "log", "x0": -1.0}, {"scheme": "backward"}),
    assumptions=("Double-precision arithmetic", "f smooth near x0"),
    limitations=("Step sizes 10^-1 to 10^-10", "Preset smooth functions"),
    compute=_diff_compute, oracle=_diff_oracle, teach=_diff_teach,
    oracle_method="mpmath derivatives, 30-digit difference quotients and the Taylor leading error term",
    result_kind="numerical", difficulty="intermediate", cross_check=_diff_check, visual_family="plot")


# ============================================================================ quadrature

QUAD_FUNCS = ("sin", "exp", "bell", "cube")


def _quad_check(p):
    if p["b"] - p["a"] < 0.5:
        raise ValueError("need b − a ≥ 0.5")


def _quad_common(p, rule):
    fx = FUNCS[p["f"]][0]
    n = p["n"]
    one = calc.trapezoid(fx, p["a"], p["b"], n) if rule == "trapezoid" else calc.simpson(fx, p["a"], p["b"], n)
    tab = calc.quadrature_error_table(fx, p["a"], p["b"], [n, 2 * n, 4 * n, 8 * n], rule)
    fine = calc.trapezoid(fx, p["a"], p["b"], 120)
    return fx, one, tab, fine


def _trap_compute(p):
    fx, t, tab, fine = _quad_common(p, "trapezoid")
    errs = tab["errors"]
    ratios = [float(errs[i - 1] / errs[i]) if errs[i] > 1e-14 else None for i in range(1, len(errs))]
    return {"expr": fx, "value": t["value"], "h": t["h"], "nodes": t["nodes"], "values": t["values"],
            "panel_areas": t["panel_areas"], "exact": tab["exact"], "table_n": tab["n"], "table_values": tab["values"],
            "table_errors": errs, "table_ratios": ratios, "orders": tab["observed_orders"],
            "curve_y": [min(fine["values"]), max(fine["values"])]}


def _quad_oracle(p, e, rule):
    fx = e["expr"]
    exact = cref.exact_integral(fx, [("x", p["a"], p["b"])], ("x",))
    out = [close("rule_exact_rational", e["value"], cref.exact_riemann_sum(fx, p["a"], p["b"], p["n"], rule), tol=1e-9,
                 method=f"{rule} sum with exact rational nodes (SymPy)"),
           close("integral_exact", e["exact"], exact, tol=1e-9, method="SymPy exact integral"),
           close("panels_add_up", sum(e["panel_areas"]), e["value"], tol=1e-9, method="sum of panel areas")]
    return out, exact


def _trap_oracle(p, e):
    out, exact = _quad_oracle(p, e, "trapezoid")
    fx = e["expr"]
    h = (p["b"] - p["a"]) / (8 * p["n"])
    em = (h * h / 12) * (cref.exact_derivative(fx, p["b"]) - cref.exact_derivative(fx, p["a"]))
    err = e["table_values"][-1] - exact
    out.append(holds("euler_maclaurin_leading_term", abs(err - em) <= 0.05 * abs(em) + 1e-3 * h ** 3,
                     f"error {err:.3e} vs (h^2/12)(f'(b) - f'(a)) = {em:.3e}", "Euler-Maclaurin with mpmath derivatives"))
    return out


def _quad_rows(e, rule_order):
    rows = []
    errs = e["table_errors"]
    ratios = e["table_ratios"]
    for i, n in enumerate(e["table_n"]):
        ratio = fmt(ratios[i - 1], 3) if i and ratios[i - 1] is not None else "—"
        rows.append((str(n), fmt(e["table_values"][i], 10), fmt(errs[i], 3), ratio))
    return tuple(rows)


def _poly_clean(pts):
    """Deduplicate consecutive and closing identical vertices for Region polygons."""
    out = []
    for pt in pts:
        if not out or math.hypot(pt[0] - out[-1][0], pt[1] - out[-1][1]) > 1e-12:
            out.append(pt)
    if len(out) > 1 and math.hypot(out[0][0] - out[-1][0], out[0][1] - out[-1][1]) <= 1e-12:
        out.pop()
    return tuple(out)


def _trap_teach(p, e):
    fx, nodes, vals = e["expr"], e["nodes"], e["values"]
    xr = padded_range([p["a"], p["b"]], 0.06)
    yr = padded_range([0.0] + e["curve_y"] + list(vals))
    raw_polys = (_poly_clean(((nodes[i], 0.0), (nodes[i + 1], 0.0), (nodes[i + 1], vals[i + 1]), (nodes[i], vals[i])))
                 for i in range(len(nodes) - 1))
    regions = tuple(Region(f"tz{i}", verts, role="tertiary") for i, verts in enumerate(raw_polys) if len(verts) >= 3)
    name = FUNCS[p["f"]][1]
    errs = e["table_errors"]
    r0 = e["table_ratios"][0]
    view = PlotView(
        title="Trapezoids under the curve", x_range=xr, y_range=yr, curves=(Curve("f", expr=fx, label="f(x)"),),
        regions=regions, markers=tuple(Marker(f"v{i}", (nodes[i], vals[i]), role="primary", on_curve=fx)
                                       for i in range(len(nodes))),
        beats=(Beat(f"Integrate {name} from {fmt(p['a'])} to {fmt(p['b'])}.", show=("f",)),
               Beat(f"Sample it at {p['n'] + 1} equally spaced nodes, spacing h = {fmt(e['h'], 4)}.",
                    show=tuple(f"v{i}" for i in range(len(nodes)))),
               Beat("Join neighbouring samples with straight lines and add up the trapezoid areas.",
                    show=tuple(r.id for r in regions), step=f"T = {fmt(e['value'], 8)}"),
               Beat(f"The exact integral is {fmt(e['exact'], 8)}, so the error is {fmt(errs[0], 3)}.",
                    step=f"error = {fmt(errs[0], 3)}")),
        panel_title="Trapezoidal rule", evidence=("value", "panel_areas"))
    table = TableView(
        title="Doubling the panels", headers=("n", "T_n", "error", "ratio"), rows=_quad_rows(e, 2),
        beats=(Beat("Double the number of panels and the error drops by about four: halving h quarters the error."),
               Beat(f"The observed order is about {fmt(e['orders'][-1], 3)}, matching the h-squared error law.")),
        evidence=("table_errors", "table_ratios"))
    return Teaching(
        hook="How do you integrate a function you can only sample? Connect the dots.",
        intuition="Replace the curve between neighbouring samples with a straight line; each strip becomes a trapezoid.",
        steps=(Step("one panel: (h/2)(f(x_i) + f(x_{i+1}))", "Area of one trapezoid."),
               Step("T = h[f0/2 + f1 + … + f_{n−1} + f_n/2]", "Interior nodes are shared by two panels."),
               Step("T − I ≈ (h²/12)(f′(b) − f′(a))", "Second-order accuracy: halve h, quarter the error.")),
        visuals=(view, table),
        takeaway="The trapezoidal rule is second-order accurate; its error follows the endpoint slopes.",
        misconception=("the trapezoidal rule is exact for smooth curves",
                       "it is exact only for straight lines; curvature leaves an h² error"),
        result_lines=(f"T_{p['n']} = {fmt(e['value'], 8)}", f"exact = {fmt(e['exact'], 8)}"),
        practice=(Practice(f"Using {2 * p['n']} panels, roughly how much smaller is the error?",
                           (fmt(r0, 3) + " times") if r0 is not None else "exact", "Second order: about four."),),
        formal_note="Euler–Maclaurin: T_n − I = (h²/12)(f′(b) − f′(a)) + O(h⁴); periodic integrands converge much faster.",
        application="Integrating sampled sensor data, energy from power curves and building block of Romberg integration.")


TRAPEZOID = Capability(
    id="em.numerical_methods.trapezoidal_rule", domain="engineering_math", category=CAT,
    title="Trapezoidal integration", summary="Integrate by trapezoids and measure the h² error law.",
    objectives=("Derive the composite trapezoidal rule", "Measure second-order convergence",
                "Relate the error to endpoint slopes"),
    topics=("Trapezoidal integration",),
    params=(p_choice("f", "exp", QUAD_FUNCS, "Integrand"), p_float("a", 0.0, -3, 3, "Lower limit"),
            p_float("b", 2.0, -3, 3, "Upper limit"), p_int("n", 4, 2, 12, "Number of panels")),
    examples=({"f": "exp", "a": 0.0, "b": 2.0, "n": 4}, {"f": "sin", "a": 0.0, "b": 3.0, "n": 6},
              {"f": "bell", "a": -1.0, "b": 2.0, "n": 5}),
    invalid_examples=({"a": 2.0, "b": 1.0}, {"n": 1}),
    assumptions=("f smooth on [a, b]",), limitations=("At most 12 panels drawn",),
    compute=_trap_compute, oracle=_trap_oracle, teach=_trap_teach,
    oracle_method="Exact rational trapezoid sum and exact integral (SymPy); Euler–Maclaurin error term",
    result_kind="numerical", difficulty="introductory", cross_check=_quad_check, visual_family="plot")


def _simp_compute(p):
    fx, s, tab, fine = _quad_common(p, "simpson")
    nodes = list(s["nodes"])
    arcs = []
    for i in range(0, p["n"], 2):
        r = ri.lagrange_interpolation(nodes[i:i + 3], list(s["values"][i:i + 3]), samples=13)
        arcs.append({"x": r["x"], "y": r["p"]})
    errs = tab["errors"]
    ratios = [float(errs[i - 1] / errs[i]) if errs[i] > 1e-14 else None for i in range(1, len(errs))]
    return {"expr": fx, "value": s["value"], "h": s["h"], "nodes": s["nodes"], "values": s["values"],
            "panel_areas": s["panel_areas"], "exact": tab["exact"], "table_n": tab["n"], "table_values": tab["values"],
            "table_errors": errs, "table_ratios": ratios, "arcs": arcs,
            "curve_y": [min(fine["values"]), max(fine["values"])]}


def _simp_oracle(p, e):
    out, exact = _quad_oracle(p, e, "simpson")
    if p["f"] == "cube":
        out.append(close("exact_for_cubics", e["value"], exact, tol=1e-9, method="Simpson integrates cubics exactly"))
    else:
        fx = e["expr"]
        h = (p["b"] - p["a"]) / (8 * p["n"])
        em = (h ** 4 / 180) * (cref.exact_derivative(fx, p["b"], 3) - cref.exact_derivative(fx, p["a"], 3))
        err = e["table_values"][-1] - exact
        out.append(holds("leading_error_term", abs(err - em) <= 0.1 * abs(em) + 1e-9 + h ** 5,
                         f"error {err:.3e} vs (h^4/180)(f'''(b) - f'''(a)) = {em:.3e}", "Euler-Maclaurin-type expansion"))
    return out


def _simp_teach(p, e):
    fx = e["expr"]
    xr = padded_range([p["a"], p["b"]], 0.06)
    arc_y = [v for a in e["arcs"] for v in a["y"]]
    yr = padded_range([0.0] + e["curve_y"] + arc_y)
    arcs = tuple(Curve(f"arc{i}", points=tuple(zip(a["x"], a["y"])), role="secondary") for i, a in enumerate(e["arcs"]))
    regions = tuple(Region(f"pa{i}", verts, role="tertiary")
                    for i, a in enumerate(e["arcs"])
                    for verts in (_poly_clean(((a["x"][0], 0.0),) + tuple(zip(a["x"], a["y"])) + ((a["x"][-1], 0.0),)),)
                    if len(verts) >= 3)
    name = FUNCS[p["f"]][1]
    errs = e["table_errors"]
    r0 = e["table_ratios"][0]
    view = PlotView(
        title="Simpson's rule: parabolas through triples", x_range=xr, y_range=yr,
        curves=(Curve("f", expr=fx, label="f(x)"),) + arcs, regions=regions,
        beats=(Beat(f"Integrate {name} from {fmt(p['a'])} to {fmt(p['b'])} with {p['n']} subintervals.", show=("f",)),
               Beat("Group the nodes in threes and pass a parabola through each triple.",
                    show=tuple(c.id for c in arcs)),
               Beat("Integrate each parabola exactly: weights one, four, one, times h over three.",
                    show=tuple(r.id for r in regions), step=f"S = {fmt(e['value'], 10)}"),
               Beat(f"The exact value is {fmt(e['exact'], 10)}; the error is only {fmt(errs[0], 3)}.",
                    step=f"error = {fmt(errs[0], 3)}")),
        panel_title="Simpson's rule", evidence=("value", "arcs"))
    table = TableView(
        title="Doubling the panels", headers=("n", "S_n", "error", "ratio"), rows=_quad_rows(e, 4),
        beats=(Beat("Each doubling divides the error by about sixteen: fourth-order accuracy."),),
        evidence=("table_errors", "table_ratios"))
    return Teaching(
        hook="Straight lines miss curvature. What if each strip used a parabola instead?",
        intuition="Three points determine a parabola, and parabolas can be integrated exactly; "
                  "curved functions are hugged far better than by chords.",
        steps=(Step("∫ over [x0, x2] ≈ (h/3)(f0 + 4f1 + f2)", "Integrate the parabola through three points."),
               Step("S = (h/3)[f0 + 4f1 + 2f2 + 4f3 + … + f_n], n even", "Chain the panels: weights 1, 4, 2, 4, …, 1."),
               Step("error = O(h⁴); exact for cubics", "Symmetry cancels the cubic term too.")),
        visuals=(view, table),
        takeaway="Simpson's rule is fourth-order accurate and exact for cubics, for the same number of samples.",
        misconception=("Simpson's rule only fits quadratics, so it is second order",
                       "symmetry makes it exact for cubics: the error is fourth order"),
        result_lines=(f"S_{p['n']} = {fmt(e['value'], 10)}", f"error = {fmt(errs[0], 3)}"),
        practice=(Practice(f"With {2 * p['n']} subintervals, by what factor does the error shrink?",
                           (fmt(r0, 3) + " times") if r0 is not None else "exact", "Fourth order: about sixteen."),),
        formal_note="The composite error is −((b − a)h⁴/180) f⁗(ξ) for some ξ in [a, b].",
        application="Standard rule for tabulated engineering data, naval architecture (ship hull areas) and survey volumes.")


SIMPSON = Capability(
    id="em.numerical_methods.simpsons_rule", domain="engineering_math", category=CAT,
    title="Simpson's rule", summary="Integrate with parabolic panels and observe fourth-order accuracy.",
    objectives=("Derive Simpson's weights from a parabola", "Observe fourth-order convergence",
                "Explain exactness for cubics"),
    topics=("Simpson's rule",),
    params=(p_choice("f", "sin", QUAD_FUNCS, "Integrand"), p_float("a", 0.0, -3, 3, "Lower limit"),
            p_float("b", 3.0, -3, 3, "Upper limit"), p_int("n", 4, 2, 12, "Number of subintervals (even)")),
    examples=({"f": "sin", "a": 0.0, "b": 3.0, "n": 4}, {"f": "exp", "a": -1.0, "b": 2.0, "n": 6},
              {"f": "cube", "a": -1.0, "b": 2.0, "n": 2}, {"f": "bell", "a": 0.0, "b": 2.0, "n": 4}),
    invalid_examples=({"n": 3}, {"a": 1.0, "b": 1.2}),
    assumptions=("f smooth on [a, b]", "Even number of subintervals"), limitations=("At most 12 subintervals drawn",),
    compute=_simp_compute, oracle=_simp_oracle, teach=_simp_teach,
    oracle_method="Exact rational Simpson sum and exact integral (SymPy); leading error term with mpmath derivatives",
    result_kind="numerical", difficulty="intermediate", prerequisites=("em.numerical_methods.trapezoidal_rule",),
    cross_check=lambda p: (_quad_check(p), _even(p["n"])), visual_family="plot")


def _even(n):
    if n % 2:
        raise ValueError("Simpson's rule needs an even number of subintervals")


# ============================================================================ Taylor series

TAYLOR_FUNCS = ("exp", "sin", "cos", "log1p")


def _taylor_window(p):
    r = 0.9 * (1 + p["x0"]) if p["f"] == "log1p" else 1.5
    return (p["x0"] - r, p["x0"] + r)


def _taylor_check(p):
    lo, hi = _taylor_window(p)
    if not lo <= p["probe"] <= hi:
        raise ValueError(f"probe must lie within the window [{lo:.3g}, {hi:.3g}] around x0")


def _taylor_degrees(deg):
    ds = sorted({1, 2, max(1, deg // 2), deg})
    return ds[-4:]


def _taylor_compute(p):
    fx = FUNCS[p["f"]][0]
    win = _taylor_window(p)
    tp = calc.taylor_polynomial(fx, p["x0"], p["degree"], x_range=win, samples=81)
    at = calc.taylor_polynomial(fx, p["x0"], p["degree"], x_range=(p["probe"], p["probe"] + 1e-6), samples=2)
    shown = _taylor_degrees(p["degree"])
    probe_vals = [row[0] for row in at["partial_sums"]]
    f_probe = float(at["f"][0])
    return {"expr": fx, "coefficients": tp["coefficients"], "x": tp["x"], "f": tp["f"], "shown_degrees": shown,
            "curves": [tp["partial_sums"][d] for d in shown], "probe_values": probe_vals, "f_probe": f_probe,
            "probe_errors": [abs(f_probe - v) for v in probe_vals], "max_error": tp["max_error"],
            "polynomial": tp["polynomial"]}


def _taylor_oracle(p, e):
    fx = e["expr"]
    ref_c = cref.mp_taylor_coefficients(fx, p["x0"], p["degree"])
    dx = p["probe"] - p["x0"]
    return [all_close("coefficients_mpmath", e["coefficients"], ref_c, tol=1e-9, method="mpmath.taylor at 50 digits"),
            close("f_at_probe", e["f_probe"], cref.mp_value(fx, ("x",), (p["probe"],)), tol=1e-12, method="mpmath value"),
            close("partial_sum_at_probe", e["probe_values"][-1], sum(c * dx ** k for k, c in enumerate(ref_c)), tol=1e-9,
                  method="polynomial from reference coefficients")]


def _taylor_teach(p, e):
    fx, name = e["expr"], FUNCS[p["f"]][1]
    xs = e["x"]
    xr = (xs[0], xs[-1])
    yr = padded_range(list(e["f"]) + [v for c in e["curves"] for v in c])
    mac = p["x0"] == 0
    curves = [Curve("f", expr=fx, role="primary", label=name)]
    curves += [Curve(f"p{d}", points=tuple(zip(xs, c)), role="highlight" if d == p["degree"] else "tertiary",
                     label=f"P{d}") for d, c in zip(e["shown_degrees"], e["curves"])]
    beats = [Beat(f"Approximate {name} near x0 = {fmt(p['x0'])} by polynomials that match more and more derivatives.",
                  show=("f",))]
    for d in e["shown_degrees"]:
        beats.append(Beat(f"Degree {d}: at the probe point the polynomial gives {fmt(e['probe_values'][d], 8)}.",
                          show=(f"p{d}",), step=f"P{d}({fmt(p['probe'])}) = {fmt(e['probe_values'][d], 8)}"))
    beats.append(Beat(f"The true value is {fmt(e['f_probe'], 8)}: the error at the probe is "
                      f"{fmt(e['probe_errors'][-1], 3)} with degree {p['degree']}.", show=("probe",),
                      step=f"f({fmt(p['probe'])}) = {fmt(e['f_probe'], 8)}"))
    view = PlotView(title=f"{'Maclaurin' if mac else 'Taylor'} polynomials hugging the curve", x_range=xr, y_range=yr,
                    curves=tuple(curves),
                    markers=(Marker("probe", (p["probe"], e["f_probe"]), role="highlight", on_curve=fx),),
                    beats=tuple(beats), panel_title="Partial sums", evidence=("coefficients", "probe_values"))
    errs = e["probe_errors"]
    bars = BarsView(
        title="Error at the probe versus degree", values=tuple(errs), labels=tuple(f"n={k}" for k in range(len(errs))),
        frames=tuple((float(k), tuple(errs[: k + 1]) + (0.0,) * (len(errs) - k - 1), (k,)) for k in range(len(errs))),
        beats=(Beat("Each added term shrinks the error at the probe.", animate=("bars", 0, len(errs) - 1)),
               Beat(f"With degree {p['degree']} the error is {fmt(errs[-1], 3)}.")),
        evidence=("probe_errors",))
    c = e["coefficients"]
    return Teaching(
        hook="Your calculator only adds and multiplies. So how does it know sin, exp and log?",
        intuition="Match the function's value, slope, curvature and higher derivatives at one point; "
                  "the matching polynomial hugs the curve nearby.",
        steps=(Step("P_n(x) = Σ f^(k)(x0)/k! · (x − x0)^k", "Each coefficient is a derivative divided by a factorial."),
               Step("x0 = 0: Maclaurin series, e.g. eˣ = 1 + x + x²/2! + …", "Expanding at zero gives a Maclaurin series."),
               Step("R_n(x) = f^(n+1)(ξ)/(n+1)! · (x − x0)^(n+1)", "The remainder shrinks with degree near x0.")),
        visuals=(view, bars),
        takeaway="Taylor polynomials match derivatives at a point; accuracy improves with degree near that point.",
        misconception=("a Taylor series converges everywhere",
                       "it converges only within the radius set by the nearest singularity"),
        result_lines=(f"P{p['degree']}({fmt(p['probe'])}) = {fmt(e['probe_values'][-1], 8)}",
                      f"error = {fmt(errs[-1], 3)}"),
        practice=(Practice(f"What is the coefficient of (x − x0)² for {name} at x0 = {fmt(p['x0'])}?", fmt(c[2], 6),
                           "f″(x0)/2."),),
        formal_note="Lagrange remainder: |R_n(x)| ≤ max|f^(n+1)| · |x − x0|^(n+1)/(n+1)! on the interval between x0 and x.",
        application="Library implementations of elementary functions, small-angle approximations and error analysis of solvers.")


TAYLOR = Capability(
    id="em.numerical_methods.taylor_series", domain="engineering_math", category=CAT,
    title="Taylor and Maclaurin series", summary="Build Taylor polynomials and watch the error fall with degree.",
    objectives=("Compute Taylor coefficients from derivatives", "Build a Maclaurin approximation",
                "Interpret the remainder near and far from the centre"),
    topics=("Taylor and Maclaurin series",),
    params=(p_choice("f", "exp", TAYLOR_FUNCS, "Function"), p_float("x0", 0.0, -0.5, 1.0, "Expansion point"),
            p_int("degree", 5, 2, 10, "Degree"), p_float("probe", 1.0, -1.5, 2.5, "Probe point")),
    examples=({"f": "exp", "x0": 0.0, "degree": 5, "probe": 1.0}, {"f": "sin", "x0": 0.0, "degree": 7, "probe": 1.2},
              {"f": "log1p", "x0": 0.0, "degree": 6, "probe": 0.5}, {"f": "cos", "x0": 0.5, "degree": 4, "probe": 1.5}),
    invalid_examples=({"f": "log1p", "x0": 0.0, "probe": 2.0}, {"degree": 30}),
    assumptions=("f analytic near x0",), limitations=("Window of ±1.5 (inside the radius for ln(1 + x))",),
    compute=_taylor_compute, oracle=_taylor_oracle, teach=_taylor_teach,
    oracle_method="mpmath high-precision Taylor coefficients and function values", result_kind="numerical",
    difficulty="introductory", cross_check=_taylor_check, visual_family="plot")


# ============================================================================ ODE one-step methods


def _euler_compute(p):
    lam, y0, T, n = p["lam"], p["y0"], p["t_end"], p["steps"]
    sys_ = ode.make_system(["y"], ["lam*y"], {"lam": lam})
    tr = ode.solve_fixed(sys_, [y0], (0.0, T), n, "euler", record_stages=min(n, 3), on_divergence="raise")
    ex = ode.exponential_model(lam, y0, t_span=(0.0, T), samples=81)
    conv = ode.convergence_study(sys_, [y0], (0.0, T), exact=[f"({y0!r})*exp(lam*t)"], methods=("euler",),
                                 step_counts=(n, 2 * n, 4 * n, 8 * n))
    exact_end = float(ex["y"][-1])
    ce = conv["methods"]["euler"]["error"]
    ratios = [float(ce[i - 1] / ce[i]) for i in range(1, len(ce))]
    return {"t": tr.t, "y": tr.x[:, 0], "h": tr.h, "exact_t": ex["t"], "exact_y": ex["y"], "exact_end": exact_end,
            "error_end": abs(float(tr.x[-1, 0]) - exact_end), "growth_factor": ode.amplification_factor("euler", tr.h * lam).real,
            "slopes": [float(s["slopes"][0][0]) for s in tr.stages], "conv_errors": ce,
            "conv_h": conv["methods"]["euler"]["h"], "conv_ratios": ratios}


def _euler_oracle(p, e):
    lam, y0, h = p["lam"], p["y0"], e["h"]
    ks = range(len(e["y"]))
    return [all_close("iterates_closed_form", e["y"], [y0 * (1 + h * lam) ** k for k in ks], tol=1e-9,
                      method="y_k = y0(1 + h*lam)^k"),
            all_close("exact_solution_dsolve", e["exact_y"][::10], ode_ref.exponential_values(lam, y0, e["exact_t"][::10]),
                      tol=1e-9, method="SymPy dsolve"),
            holds("first_order_halving", 1.6 < e["conv_ratios"][-1] < 2.6,
                  f"error ratio {e['conv_ratios'][-1]:.3f} when h halves", "first-order error law")]


def _euler_teach(p, e):
    t, y = e["t"], e["y"]
    pts = tuple(zip(t, y))
    xr = (0.0, p["t_end"])
    yr = padded_range(list(y) + list(e["exact_y"]) + [0.0])
    frames = tuple((tk, xy) for tk, xy in zip(t, pts))
    tans = tuple(Segment(f"s{k}", pts[k], pts[k + 1], role="tertiary", arrow=True) for k in range(len(e["slopes"])))
    n = len(pts) - 1
    gf = e["growth_factor"]
    beats = [Beat(f"Solve y′ = λy with λ = {fmt(p['lam'])} and y(0) = {fmt(p['y0'])}. The smooth curve is the exact solution.",
                  show=("exact",)),
             Beat(f"Euler's idea: at the current point, follow the slope for one step of size h = {fmt(e['h'], 4)}.",
                  show=("s0",), animate=("euler", 0, 1),
                  step=f"y1 = y0 + h·λ·y0 = {fmt(y[1], 6)}")]
    if n >= 2 and len(tans) >= 2:
        beats.append(Beat(f"Recompute the slope at the new point, {fmt(e['slopes'][1], 4)}, and step again.",
                          show=("s1",), animate=("euler", 1, 2), step=f"y2 = {fmt(y[2], 6)}"))
    if n >= 3:
        beats.append(Beat(f"Each step multiplies y by 1 + hλ = {fmt(gf, 4)}. Continue to the final time.",
                          animate=("euler", 2, n), step=f"y_k = y0(1 + hλ)^k"))
    beats.append(Beat(f"At t = {fmt(p['t_end'])} Euler gives {fmt(y[-1], 6)}; the exact value is {fmt(e['exact_end'], 6)}.",
                      step=f"error = {fmt(e['error_end'], 3)}"))
    if gf < 0:
        beats.append(Beat("Because 1 + hλ is negative here, the numerical solution flips sign every step even though "
                          "the true solution never does: the step is too large."))
    view = PlotView(
        title="Forward Euler: follow the slope, step by step", x_range=xr, y_range=yr, x_label="t", y_label="y",
        curves=(Curve("exact", points=tuple(zip(e["exact_t"], e["exact_y"])), role="primary", label="exact"),),
        segments=tans, movers=(Mover("euler", frames, role="highlight", label="Euler"),),
        beats=tuple(beats), panel_title="Euler steps", evidence=("y", "exact_y"))
    ce = e["conv_errors"]
    cr = e["conv_ratios"]
    table = TableView(
        title="Halving the step size", headers=("h", "error at T", "ratio"),
        rows=tuple((fmt(h, 4), fmt(er, 4), fmt(cr[i - 1], 3) if i else "—") for i, (h, er) in enumerate(zip(e["conv_h"], ce))),
        beats=(Beat("Halving h roughly halves the error at the final time: Euler is first-order accurate."),),
        evidence=("conv_errors", "conv_ratios"))
    return Teaching(
        hook="If you know the slope everywhere, can you walk along a curve you have never seen?",
        intuition="Stand at a point, look at the direction the equation tells you to go, take a short straight step, repeat.",
        steps=(Step("y′ = f(t, y), y(t0) = y0", "An initial value problem gives the slope at every point."),
               Step("y_{k+1} = y_k + h·f(t_k, y_k)", "Forward Euler steps along the tangent."),
               Step("global error = O(h)", "Halving h halves the error: first order.")),
        visuals=(view, table),
        takeaway="Forward Euler is the simplest ODE solver: cheap, first-order accurate, and unstable if h is too large.",
        misconception=("the Euler points lie on the true solution curve",
                       "each step starts from an already-wrong point; errors accumulate"),
        result_lines=(f"Euler y({fmt(p['t_end'])}) = {fmt(y[-1], 6)}", f"exact = {fmt(e['exact_end'], 6)}"),
        practice=(Practice(f"With h = {fmt(e['h'], 4)}, λ = {fmt(p['lam'])}, y0 = {fmt(p['y0'])}: what is y1?",
                           fmt(y[1], 6), "y1 = y0(1 + hλ)."),),
        formal_note="Local truncation error is (h²/2)y″; summed over T/h steps it gives a global O(h) error.",
        application="Game physics, quick simulations and the conceptual basis of every time-stepping solver.")


EULER = Capability(
    id="em.numerical_methods.forward_euler", domain="engineering_math", category=CAT,
    title="Forward Euler method", summary="Step along tangent lines to solve y′ = λy and measure first-order error.",
    objectives=("Apply the forward Euler update", "Compare with the exact solution", "Observe first-order convergence"),
    topics=("Forward Euler",),
    params=(p_float("lam", -1.0, -4, 2, "Rate λ in y′ = λy"), p_float("y0", 2.0, 0.5, 10, "Initial value"),
            p_float("t_end", 2.0, 0.5, 5, "Final time"), p_int("steps", 8, 2, 40, "Number of steps")),
    examples=({"lam": -1.0, "y0": 2.0, "t_end": 2.0, "steps": 8}, {"lam": 0.8, "y0": 1.0, "t_end": 2.0, "steps": 10},
              {"lam": -3.0, "y0": 5.0, "t_end": 2.0, "steps": 5}),
    invalid_examples=({"steps": 0}, {"lam": 9.0}),
    assumptions=("Linear test equation y′ = λy",), limitations=("Scalar equation", "At most 40 steps"),
    compute=_euler_compute, oracle=_euler_oracle, teach=_euler_teach,
    oracle_method="Closed-form Euler iterates y0(1 + hλ)^k and SymPy dsolve exact solution", result_kind="numerical",
    difficulty="introductory", visual_family="plot")


RK_MODELS = {
    "decay": (("-lam*y",), lambda lam, y0: f"({y0!r})*exp(-({lam!r})*t)", "y′ = −λy"),
    "forced": (("cos(t) - lam*y",), None, "y′ = cos t − λy"),
}


def _rk_exact(model, lam, y0):
    if model == "decay":
        return RK_MODELS["decay"][1](lam, y0)
    d = 1 + lam * lam
    c = y0 - lam / d
    return f"({lam / d!r})*cos(t) + ({1 / d!r})*sin(t) + ({c!r})*exp(-({lam!r})*t)"


def _rk_compute(p):
    sys_ = ode.make_system(["y"], list(RK_MODELS[p["model"]][0]), {"lam": p["lam"]})
    T, n = p["t_end"], p["steps"]
    runs = {m: ode.solve_fixed(sys_, [p["y0"]], (0.0, T), n, m, record_stages=1) for m in ("euler", "heun", "rk4")}
    exact = [_rk_exact(p["model"], p["lam"], p["y0"])]
    conv = ode.convergence_study(sys_, [p["y0"]], (0.0, T), exact=exact, step_counts=(n, 2 * n, 4 * n, 8 * n))
    fine = ode.solve_fixed(sys_, [p["y0"]], (0.0, T), 160, "rk4")
    st = runs["rk4"].stages[0]
    errs = {m: conv["methods"][m]["error"] for m in ("euler", "heun", "rk4")}
    ratios = {m: float(errs[m][-2] / errs[m][-1]) for m in ("euler", "heun", "rk4")}
    return {"t": runs["rk4"].t, "y": {m: r.x[:, 0] for m, r in runs.items()}, "h": runs["rk4"].h,
            "final": {m: float(r.x[-1, 0]) for m, r in runs.items()}, "x_reference": float(conv["x_reference"][0]),
            "errors": errs, "ratios": ratios, "conv_n": [n, 2 * n, 4 * n, 8 * n],
            "orders": {m: conv["methods"][m]["observed_order"] for m in ("euler", "heun", "rk4")},
            "rk4_slopes": [float(k[0]) for k in st["slopes"]], "heun_slopes": [float(k[0]) for k in runs["heun"].stages[0]["slopes"]],
            "fine_t": fine.t[::4], "fine_y": fine.x[::4, 0]}


def _rk_oracle(p, e):
    lam = p["lam"]
    if p["model"] == "decay":
        rhs = lambda t, x: [-lam * x[0]]  # noqa: E731
    else:
        rhs = lambda t, x: [mpmath.cos(t) - lam * x[0]]  # noqa: E731
    ref = ode_ref.taylor_reference(rhs, 0.0, [p["y0"]], p["t_end"])[0]
    out = [close("reference_mpmath_taylor", e["x_reference"], ref, tol=1e-9, method="mpmath odefun Taylor integrator")]
    for m in ("euler", "heun", "rk4"):
        out.append(close(f"{m}_error_consistent", e["errors"][m][0], abs(e["final"][m] - ref), tol=1e-9,
                         method="|final - mpmath reference|"))
    for m, order in (("euler", 1), ("heun", 2), ("rk4", 4)):
        r = math.log2(e["errors"][m][-2] / e["errors"][m][-1])
        out.append(holds(f"{m}_order", abs(r - order) < 0.4, f"observed {r:.2f} vs {order}", "error ratio on halving h"))
    k = e["rk4_slopes"]
    y0, h = p["y0"], e["h"]
    out.append(close("rk4_combination", e["y"]["rk4"][1], y0 + h / 6 * (k[0] + 2 * k[1] + 2 * k[2] + k[3]), tol=1e-9,
                     method="Butcher weights 1/6, 1/3, 1/3, 1/6"))
    return out


def _rk_check(p):
    h = p["t_end"] / p["steps"]
    if h * p["lam"] > 2.0:
        raise ValueError("step too large for a meaningful accuracy comparison (need h·λ ≤ 2)")


def _rk_teach(p, e):
    t = e["t"]
    allv = [v for m in ("euler", "heun", "rk4") for v in e["y"][m]] + list(e["fine_y"])
    yr = padded_range(allv)
    labels = {"euler": "Euler", "heun": "Heun", "rk4": "RK4"}
    curves = [Curve("ref", points=tuple(zip(e["fine_t"], e["fine_y"])), role="primary", label="accurate")]
    curves += [Curve(m, points=tuple(zip(t, e["y"][m])), role=r, label=labels[m])
               for m, r in (("euler", "tertiary"), ("heun", "secondary"), ("rk4", "highlight"))]
    k = e["rk4_slopes"]
    view = PlotView(
        title="Same step size, three methods", x_range=(0.0, p["t_end"]), y_range=yr, x_label="t", y_label="y",
        curves=tuple(curves),
        beats=(Beat(f"Solve {RK_MODELS[p['model']][2]} with λ = {fmt(p['lam'])}, using {p['steps']} steps of size "
                    f"{fmt(e['h'], 4)}.", show=("ref",)),
               Beat(f"Forward Euler uses one slope per step and ends at {fmt(e['final']['euler'], 6)}.", show=("euler",),
                    step=f"Euler: {fmt(e['final']['euler'], 6)}"),
               Beat("Improved Euler predicts with Euler, then averages the slopes at both ends of the step.",
                    show=("heun",), step=f"Heun: {fmt(e['final']['heun'], 6)}"),
               Beat(f"Runge–Kutta 4 blends four slopes, here {', '.join(fmt(v, 4) for v in k)} on the first step.",
                    show=("rk4",), step=f"RK4: {fmt(e['final']['rk4'], 8)}"),
               Beat(f"The accurate value is {fmt(e['x_reference'], 8)}. Same work per step budget, very different accuracy.")),
        panel_title="Final values", evidence=("final", "y"))
    er = e["errors"]
    rt = e["ratios"]
    rows = tuple((labels[m], str(o), fmt(er[m][0], 3), fmt(er[m][-1], 3), fmt(rt[m], 3))
                 for m, o in (("euler", 1), ("heun", 2), ("rk4", 4)))
    table = TableView(
        title=f"Errors at t = {fmt(p['t_end'])}", headers=("method", "order", f"n={e['conv_n'][0]}",
                                                           f"n={e['conv_n'][-1]}", "last ratio"), rows=rows,
        beats=(Beat("Halving h divides the error by two for Euler, four for Heun and sixteen for RK4."),
               Beat("Higher order costs a few more slope evaluations per step but buys far more accuracy.")),
        evidence=("errors", "ratios"))
    return Teaching(
        hook="Euler is too crude. Can a few extra slope evaluations per step buy a thousand times more accuracy?",
        intuition="Instead of trusting the slope at the start of the step, sample the slope inside the step "
                  "and take a weighted average.",
        steps=(Step("Heun: k1 = f(t, y), k2 = f(t + h, y + h·k1), y⁺ = y + (h/2)(k1 + k2)",
                    "Improved Euler: predict, then correct with the average slope."),
               Step("RK4: y⁺ = y + (h/6)(k1 + 2k2 + 2k3 + k4)", "Four slopes, at the start, twice the middle and the end."),
               Step("global error: Euler O(h), Heun O(h²), RK4 O(h⁴)", "Order is what the error-halving test measures.")),
        visuals=(view, table),
        takeaway="Runge–Kutta methods average interior slopes; RK4 gives fourth-order accuracy for four evaluations per step.",
        misconception=("RK4 is four Euler steps of size h/4", "it combines four slopes within one step with special weights"),
        result_lines=(f"RK4 error {fmt(er['rk4'][0], 3)} vs Euler {fmt(er['euler'][0], 3)} at n = {e['conv_n'][0]}",),
        practice=(Practice("By what factor does the RK4 error fall when h is halved?", fmt(rt["rk4"], 3),
                           "Fourth order: about sixteen."),
                  Practice("What is the Heun result at the final time?", fmt(e["final"]["heun"], 6), "Read the computed run.")),
        formal_note="Order conditions on the Butcher tableau make the local error O(h^{p+1}); RK4 satisfies them for p = 4.",
        application="RK4 and its adaptive cousins (RK45) are the default solvers in simulation libraries and orbit propagation.")


RUNGE_KUTTA = Capability(
    id="em.numerical_methods.runge_kutta", domain="engineering_math", category=CAT,
    title="Improved Euler and Runge–Kutta methods",
    summary="Compare Euler, Heun and RK4 at equal step size and measure their orders.",
    objectives=("Apply the improved Euler (Heun) predictor–corrector", "Apply classical RK4",
                "Measure convergence order by halving h"),
    topics=("Improved Euler", "Runge-Kutta methods"),
    params=(p_choice("model", "forced", tuple(RK_MODELS), "Test equation"), p_float("lam", 1.0, 0.2, 3, "Rate λ"),
            p_float("y0", 1.0, -3, 3, "Initial value"), p_float("t_end", 4.0, 1, 6, "Final time"),
            p_int("steps", 8, 4, 40, "Coarse number of steps")),
    examples=({"model": "forced", "lam": 1.0, "y0": 1.0, "t_end": 4.0, "steps": 8},
              {"model": "decay", "lam": 1.5, "y0": 2.0, "t_end": 3.0, "steps": 6},
              {"model": "forced", "lam": 0.5, "y0": -1.0, "t_end": 5.0, "steps": 10}),
    invalid_examples=({"model": "forced", "lam": 3.0, "t_end": 6.0, "steps": 4}, {"steps": 2}),
    assumptions=("Scalar linear test equations with known solutions",), limitations=("Fixed step sizes only",),
    compute=_rk_compute, oracle=_rk_oracle, teach=_rk_teach,
    oracle_method="mpmath Taylor-series ODE integrator for the reference; observed orders from error ratios; Butcher weights",
    result_kind="numerical", difficulty="intermediate", prerequisites=("em.numerical_methods.forward_euler",),
    cross_check=_rk_check, visual_family="plot")


def _stab_compute(p):
    m, lam, h = p["method"], p["lam"], p["h"]
    d = ode.dahlquist_test(m, lam, h, steps=14)
    lims = {k: ode.real_axis_stability_limit(k) for k in ("euler", "heun", "rk4")}
    it = [float(z.real) for z in d["iterates"]]
    h_max_all = {k: lims[k] / abs(lam) for k in ("euler", "heun", "rk4")}
    return {"z": h * lam, "R": float(d["R"].real), "abs_R": d["abs_R"], "stable": d["stable"], "iterates": it,
            "exact": [float(z.real) for z in d["exact"]], "limits": lims, "h_max": h_max_all[m], "h_max_all": h_max_all}


def _stab_oracle(p, e):
    m = p["method"]
    out = [close("R_from_butcher", e["R"], ode_ref.butcher_stability(m, e["z"]).real, tol=1e-9,
                 method="R(z) = 1 + z b^T(I - zA)^(-1)1 from the Butcher tableau"),
           all_close("iterates_are_powers", e["iterates"], [e["R"] ** k for k in range(len(e["iterates"]))], tol=1e-9,
                     method="y_k = R^k")]
    for k, s in e["limits"].items():
        out.append(close(f"{k}_boundary", abs(ode_ref.butcher_stability(k, -s)), 1.0, tol=1e-9,
                         method="|R(-s)| = 1 at the real stability limit"))
    return out


def _stab_teach(p, e):
    it = e["iterates"]
    cut = next((i for i, v in enumerate(it) if abs(v) > 50), len(it))
    shown = it[:max(cut, 3)]
    pts = tuple((float(k), v) for k, v in enumerate(shown))
    ex = tuple((float(k), v) for k, v in enumerate(e["exact"][: len(shown)]))
    yr = padded_range([v for _, v in pts] + [v for _, v in ex] + [0.0])
    names = {"euler": "forward Euler", "heun": "improved Euler", "rk4": "RK4"}
    stable = e["stable"]
    view = PlotView(
        title="Test equation y′ = λy: decay or blow-up?", x_range=(0.0, float(len(shown) - 1)), y_range=yr,
        x_label="step k", y_label="y_k",
        curves=(Curve("exact", points=ex, role="primary", label="exact"),),
        movers=(Mover("num", tuple((float(k), xy) for k, xy in enumerate(pts)), role="highlight", label=names[p["method"]]),),
        beats=(Beat(f"The true solution of y′ = λy with λ = {fmt(p['lam'])} decays quickly to zero.", show=("exact",)),
               Beat(f"With step h = {fmt(p['h'], 4)}, hλ = {fmt(e['z'], 4)}, and {names[p['method']]} multiplies y by "
                    f"R = {fmt(e['R'], 4)} every step.", step=f"R(hλ) = {fmt(e['R'], 4)}"),
               Beat("Watch the numerical values step by step.", animate=("num", 0, len(pts) - 1)),
               Beat(f"Since the size of R is {fmt(e['abs_R'], 4)}, "
                    + ("at most one, the numbers decay like the truth." if stable else
                       "greater than one, the numbers grow without bound: the method is unstable."),
                    step="stable" if stable else "unstable"),
               Beat(f"For this λ the step must satisfy h ≤ {fmt(e['h_max'], 4)} to be stable.",
                    step=f"h_max = {fmt(e['h_max'], 4)}")),
        panel_title="Amplification factor", evidence=("iterates", "R"))
    lim = e["limits"]
    h_all = e["h_max_all"]
    table = TableView(
        title="Real stability limits", headers=("method", "limit on h|λ|", "largest stable h"),
        rows=tuple((names[k], fmt(lim[k], 4), fmt(h_all[k], 4)) for k in ("euler", "heun", "rk4")),
        beats=(Beat("Every explicit method has a limit on h times the size of λ; higher order widens it only a little."),
               Beat("Stiff problems with very negative λ force tiny steps on explicit methods; implicit methods avoid this.")),
        evidence=("limits", "h_max_all"))
    return Teaching(
        hook="The exact solution decays to zero, yet the computer's answer explodes. Who is wrong?",
        intuition="Each step multiplies the solution by a fixed factor R(hλ). If that factor is larger than one in size, "
                  "errors grow every step no matter how smooth the truth is.",
        steps=(Step("y′ = λy ⇒ y_{k+1} = R(hλ)·y_k", "On the test equation every one-step method is a multiplication."),
               Step("Euler: R = 1 + z; Heun: 1 + z + z²/2; RK4: Σ z^j/j!, j ≤ 4", "R is a truncated exponential."),
               Step("stable ⇔ |R(hλ)| ≤ 1", "Stability depends on the product hλ, not on accuracy.")),
        visuals=(view, table),
        takeaway="Explicit methods are only stable when hλ lies in their stability region; stability, not accuracy, can limit h.",
        misconception=("instability means the equation itself is unstable",
                       "here the true solution decays; the blow-up is produced by the step size"),
        result_lines=(f"R = {fmt(e['R'], 4)}, |R| = {fmt(e['abs_R'], 4)}", f"stable if h ≤ {fmt(e['h_max'], 4)}"),
        practice=(Practice(f"Largest stable step for {names[p['method']]} with λ = {fmt(p['lam'])}?", fmt(e["h_max"], 4),
                           "Divide the stability limit by the size of λ."),),
        formal_note="The absolute stability region {z : |R(z)| ≤ 1} is bounded for every explicit Runge–Kutta method, "
                    "which is why stiff systems need implicit (A-stable) schemes.",
        application="Choosing time steps in circuit simulation, chemical kinetics and heat-conduction codes (stiffness).")


STABILITY = Capability(
    id="em.numerical_methods.numerical_stability", domain="engineering_math", category=CAT,
    title="Numerical stability of ODE solvers",
    summary="Amplification factors on y′ = λy and the step-size limit for explicit methods.",
    objectives=("Derive the amplification factor R(hλ)", "Decide stability from |R| ≤ 1",
                "Compute the largest stable step"),
    topics=("Numerical stability",),
    params=(p_choice("method", "euler", ("euler", "heun", "rk4"), "Method"), p_float("lam", -20.0, -60, -1, "Rate λ < 0"),
            p_float("h", 0.12, 0.005, 1.0, "Step size")),
    examples=({"method": "euler", "lam": -20.0, "h": 0.12}, {"method": "euler", "lam": -20.0, "h": 0.05},
              {"method": "rk4", "lam": -10.0, "h": 0.3}, {"method": "heun", "lam": -5.0, "h": 0.45}),
    invalid_examples=({"lam": 2.0}, {"method": "backward_euler"}),
    assumptions=("Linear test equation with negative real λ",), limitations=("Real axis of the stability region only",),
    compute=_stab_compute, oracle=_stab_oracle, teach=_stab_teach,
    oracle_method="Stability function from the Butcher tableau (SymPy); iterates as powers of R", result_kind="numerical",
    difficulty="advanced", prerequisites=("em.numerical_methods.forward_euler",), visual_family="plot")


CAPABILITIES = (BISECTION, NEWTON, SECANT, FIXED_POINT, LAGRANGE, NEWTON_INTERP, NUM_DIFF, TRAPEZOID, SIMPSON, TAYLOR,
                EULER, RUNGE_KUTTA, STABILITY)

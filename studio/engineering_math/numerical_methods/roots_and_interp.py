"""Bisection, Newton, secant, fixed-point iteration, Lagrange, and Newton interpolation."""

from __future__ import annotations

import math
from studio.advanced.capability import (
    Capability,
    Practice,
    Step,
    Teaching,
    all_close,
    close,
    fmt,
    holds,
    p_choice,
    p_float,
    p_int,
    p_vector,
)
from studio.advanced.visuals import (
    Beat,
    Curve,
    Marker,
    Mover,
    PlotView,
    Segment,
    TableView,
    padded_range,
)
from studio.mathcore import roots_interp as ri
from studio.mathcore.reference import roots_interp_ref as rref
from studio.engineering_math.numerical_methods.common import (
    CAT,
    ROOT_CHOICES,
    _expr,
    _text,
    _sample,
    _poly_expr,
    _check_root_inputs,
    _small,
)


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

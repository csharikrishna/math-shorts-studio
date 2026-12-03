"""Numerical differentiation convergence, trapezoidal rule, and Simpson rule."""

from __future__ import annotations

import math
import mpmath
import numpy as np
from studio.advanced.capability import (
    Capability,
    Practice,
    Step,
    Teaching,
    close,
    fmt,
    holds,
    p_choice,
    p_float,
    p_int,
)
from studio.advanced.visuals import (
    Beat,
    Curve,
    Marker,
    Mover,
    PlotView,
    Region,
    TableView,
    padded_range,
)
from studio.mathcore import calculus as calc
from studio.mathcore import roots_interp as ri
from studio.mathcore.reference import calculus_ref as cref
from studio.engineering_math.numerical_methods.common import CAT, FUNCS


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

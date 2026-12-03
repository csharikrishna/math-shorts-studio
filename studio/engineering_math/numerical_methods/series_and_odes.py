"""Taylor polynomials, forward Euler, Runge-Kutta (Heun/RK4), and stability regions."""

from __future__ import annotations

import math
import mpmath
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
)
from studio.advanced.visuals import (
    BarsView,
    Beat,
    Curve,
    Marker,
    Mover,
    PlotView,
    Segment,
    TableView,
    padded_range,
)
from studio.mathcore import calculus as calc
from studio.mathcore import ode
from studio.mathcore.reference import calculus_ref as cref
from studio.mathcore.reference import ode_ref
from studio.engineering_math.numerical_methods.common import CAT, FUNCS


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

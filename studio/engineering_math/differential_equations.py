"""Differential equations and PDE capabilities: thin teaching layers over ``studio.mathcore.ode``.

No solver is implemented here. ``compute`` calls ``studio.mathcore.ode``, ``oracle`` verifies
against ``studio.mathcore.reference.ode_ref`` (SymPy dsolve, exact series, matrix exponential,
conserved invariants) or direct residuals, and ``teach`` turns the verified states into beats
and animations.
"""

from __future__ import annotations

import math

import numpy as np

from studio.advanced.capability import (
    Capability, Practice, Step, Teaching, all_close, close, fmt, holds, p_choice, p_float, p_int, p_vector,
)
from studio.advanced.visuals import (
    BarsView, Beat, Curve, Field, HeatmapView, Marker, Mover, PlotView, Segment, TableView, padded_range,
)
from studio.mathcore import ode
from studio.mathcore.reference import ode_ref

CAT = "differential_equations"


def _series(xs, ys, max_pts: int = 81) -> tuple[tuple[float, float], ...]:
    xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    idx = np.unique(np.linspace(0, xs.size - 1, min(max_pts, xs.size)).round().astype(int))
    return tuple((float(xs[i]), float(ys[i])) for i in idx)


def _sub(arr, max_pts: int = 81) -> list[float]:
    a = np.asarray(arr, dtype=float)
    idx = np.unique(np.linspace(0, a.size - 1, min(max_pts, a.size)).round().astype(int))
    return a[idx].tolist()


def _vec(v, d: int = 3) -> str:
    return "(" + ", ".join(fmt(x, d) for x in v) + ")"


# ============================================================================ first-order ODEs


FIRST_ORDER_EQS = {
    "linear_forcing": ("-y + exp(-t)", "y' = -y + e^(-t)", "1st_linear"),
    "separable_exp": ("-2*t*y", "y' = -2 t y", "separable"),
    "linear_decay_shift": ("2 - 0.5*y", "y' = 2 - 0.5 y", "1st_linear"),
}


def _fo_compute(p):
    rhs, disp, _ = FIRST_ORDER_EQS[p["equation"]]
    sol = ode.solve_first_order_symbolic(rhs, y0=p["y0"], t_span=(0.0, p["t_end"]), samples=61)
    sys_ = ode.make_system(["y"], [rhs])
    num = ode.solve_fixed(sys_, [p["y0"]], (0.0, p["t_end"]), 40, "rk4")
    return {"rhs": rhs, "disp": disp, "method": sol["method"], "general": sol["general_solution"][0],
            "particular": sol["particular_solution"], "verified": sol["verified"],
            "t": sol["t"], "y": sol["y"], "rk4_t": num.t, "rk4_y": num.x[:, 0],
            "y_end": float(sol["y"][-1]), "rk4_end": float(num.x[-1, 0]),
            "max_diff": float(np.max(np.abs(num.x[:, 0] - np.interp(num.t, sol["t"], sol["y"]))))}


def _fo_oracle(p, e):
    return [holds("sympy_checkodesol", bool(e["verified"]), "SymPy checkodesol verified solution", "symbolic ODE check"),
            close("rk4_matches_exact", e["rk4_end"], e["y_end"], tol=1e-5, method="independent RK4 integration")]


def _fo_teach(p, e):
    t, y = e["t"], e["y"]
    pts = _series(t, y)
    yr = padded_range(list(y) + [p["y0"]], 0.1)
    frames = tuple((float(tk), (float(tk), float(yv))) for tk, yv in zip(t[::3], y[::3]))
    view = PlotView(
        title=f"First-order solution: {e['disp']}", x_range=(0.0, p["t_end"]), y_range=yr,
        x_label="t", y_label="y(t)",
        curves=(Curve("sol", points=pts, role="primary", label="exact y(t)"),),
        markers=(Marker("ic", (0.0, p["y0"]), role="secondary", label=f"y(0)={fmt(p['y0'])}"),),
        movers=(Mover("pt", frames, role="highlight", label="y(t)"),),
        beats=(Beat(f"Solve {e['disp']} from y(0) = {fmt(p['y0'])}; SymPy classifies it as {e['method']}.",
                    show=("sol", "ic"), step=f"method: {e['method']}"),
               Beat(f"Fitting the initial condition selects the particular curve {e['particular']}."[:120],
                    show=("pt",), animate=("pt", 0, len(frames) - 1),
                    step=f"y({fmt(p['t_end'])}) = {fmt(e['y_end'], 4)}")),
        panel_title="Closed-form solution", evidence=("y", "y_end"))
    return Teaching(
        hook="Knowing how a quantity changes at every instant, can you recover its entire curve in closed form?",
        intuition="Separable equations group y terms with dy and t terms with dt; first-order linear equations multiply by an integrating factor.",
        steps=(Step("separable: g(y) dy = h(t) dt -> integrate both sides", "Split variables and integrate."),
               Step("linear: y' + P(t) y = Q(t) -> multiply by e^(int P dt)", "Integrating factor collapses the left side."),
               Step("apply y(0) = y0 to fix the constant C1", "Initial value picks one curve from the family.")),
        visuals=(view,),
        takeaway="Separable and first-order linear ODEs admit exact closed-form solutions pinned down by y(0).",
        misconception=("every first-order ODE can be solved in closed form",
                       "most nonlinear ODEs have no elementary closed form and require numerical solvers"),
        result_lines=(f"y(t) = {e['particular']}"[:96], f"y({fmt(p['t_end'])}) = {fmt(e['y_end'], 4)}"),
        practice=(Practice(f"What is y({fmt(p['t_end'])}) along this solution?", fmt(e["y_end"], 4),
                           "Evaluate the particular solution at t_end."),),
        application="RC circuit charging, mixing tanks, radioactive decay and chemical kinetics.")


FIRST_ORDER_ODE = Capability(
    id="em.differential_equations.first_order_odes", domain="engineering_math", category=CAT,
    title="First-order, separable and linear ODEs",
    summary="Classify and solve separable and first-order linear initial-value problems symbolically.",
    objectives=("Distinguish separable and first-order linear ODEs", "Solve an initial value problem",
                "Compare exact solution with RK4"),
    topics=("First-order differential equations", "Separable equations", "First-order linear equations"),
    params=(p_choice("equation", "linear_forcing", tuple(FIRST_ORDER_EQS), "Equation family"),
            p_float("y0", 0.5, -2.0, 4.0, "Initial value y(0)"),
            p_float("t_end", 3.0, 1.0, 6.0, "Final time")),
    examples=({}, {"equation": "separable_exp", "y0": 1.5, "t_end": 2.5},
              {"equation": "linear_decay_shift", "y0": 1.0, "t_end": 4.0}),
    invalid_examples=({"equation": "riccati"}, {"t_end": 0.5}),
    assumptions=("Real smooth initial value problems",),
    limitations=("Preset separable and linear equations",),
    compute=_fo_compute, oracle=_fo_oracle, teach=_fo_teach,
    oracle_method="SymPy checkodesol identity and independent RK4 trajectory",
    result_kind="exact", difficulty="introductory", visual_family="plot")


# ============================================================================ exponential & logistic growth


def _growth_compute(p):
    r, K, y0, T = p["r"], p["K"], p["y0"], p["t_end"]
    ex = ode.exponential_model(r, y0, t_span=(0.0, T), samples=81)
    lg = ode.logistic_model(r, K, y0, t_span=(0.0, T), samples=81)
    return {"t": _sub(lg["t"], 81), "exp_y": _sub(ex["y"], 81), "log_y": _sub(lg["y"], 81),
            "doubling_time": ex["doubling_time"], "inflection_t": lg["inflection_time"],
            "exp_end": float(ex["y"][-1]), "log_end": float(lg["y"][-1]),
            "num_err": lg["numeric_max_error"], "half_K": K / 2.0}


def _growth_oracle(p, e):
    ts = e["t"][::10]
    ex_ref = ode_ref.exponential_values(p["r"], p["y0"], ts)
    lg_ref = ode_ref.logistic_values(p["r"], p["K"], p["y0"], ts)
    return [all_close("exp_matches_dsolve", e["exp_y"][::10], ex_ref, tol=1e-8, method="SymPy dsolve exponential"),
            all_close("logistic_matches_dsolve", e["log_y"][::10], lg_ref, tol=1e-8, method="SymPy dsolve logistic"),
            holds("logistic_bounded_by_K", max(e["log_y"]) <= max(p["K"], p["y0"]) + 1e-9,
                  "logistic curve approaches carrying capacity K", "carrying capacity bound")]


def _growth_teach(p, e):
    t, ex, lg = e["t"], e["exp_y"], e["log_y"]
    yr = padded_range(lg + ex[:20] + [0.0, p["K"]], 0.08)
    cap_line = Segment("cap", (0.0, p["K"]), (p["t_end"], p["K"]), role="tertiary", arrow=False, dashed=True, label="K")
    marks = ()
    if e["inflection_t"] is not None and e["inflection_t"] <= p["t_end"]:
        marks = (Marker("infl", (e["inflection_t"], e["half_K"]), role="highlight", label="K/2"),)
    beats = [Beat(f"Start with population {fmt(p['y0'])} and growth rate {fmt(p['r'])}.", show=("exp", "log")),
             Beat(f"Exponential growth doubles every {fmt(e['doubling_time'], 3)} time units and hits {fmt(e['exp_end'], 3)}.",
                  step=f"exponential: y({fmt(p['t_end'])}) = {fmt(e['exp_end'], 3)}"),
             Beat(f"Logistic growth caps at K = {fmt(p['K'])}, ending at {fmt(e['log_end'], 3)}.",
                  show=("cap",) + tuple(m.id for m in marks), step=f"logistic: y({fmt(p['t_end'])}) = {fmt(e['log_end'], 3)}")]
    view = PlotView(
        title="Unbounded exponential vs logistic growth", x_range=(0.0, p["t_end"]), y_range=yr,
        x_label="t", y_label="population y",
        curves=(Curve("exp", points=_series(t, ex), role="secondary", label="exponential"),
                Curve("log", points=_series(t, lg), role="highlight", label="logistic")),
        segments=(cap_line,), markers=marks, beats=tuple(beats),
        panel_title="Growth models", evidence=("exp_end", "log_end", "doubling_time"))
    return Teaching(
        hook="A single bacterium divides every hour. Why doesn't the whole planet fill with bacteria in a week?",
        intuition="Growth slows as crowding and limited resources reduce the effective rate by the remaining headroom (1 - y/K).",
        steps=(Step("exponential: y' = r y -> y0 e^(rt)", "Constant per-capita rate gives unbounded growth."),
               Step("logistic: y' = r y (1 - y/K)", "Carrying capacity K slows growth as y nears K."),
               Step("fastest growth occurs at y = K / 2", "Inflection point is half the carrying capacity.")),
        visuals=(view,),
        takeaway="Exponential growth models unconstrained compounding; logistic growth bends toward carrying capacity K.",
        misconception=("logistic growth stops only when y reaches K",
                       "growth rate already starts declining past the inflection point y = K/2"),
        result_lines=(f"doubling time = {fmt(e['doubling_time'], 3)}",
                      f"at t={fmt(p['t_end'])}: exp {fmt(e['exp_end'], 3)}, logistic {fmt(e['log_end'], 3)}"),
        practice=(Practice("At what population level is logistic growth rate dy/dt largest?", fmt(e["half_K"], 3),
                           "Half of carrying capacity K."),),
        application="Epidemic waves, ecology, technology adoption S-curves and neural scaling curves.")


GROWTH_MODELS = Capability(
    id="em.differential_equations.exponential_logistic_growth", domain="engineering_math", category=CAT,
    title="Exponential and logistic growth",
    summary="Compare unbounded exponential compounding against carrying-capacity logistic S-curves.",
    objectives=("Compute doubling time for exponential growth", "Interpret carrying capacity K",
                "Locate the logistic inflection point K/2"),
    topics=("Exponential growth and decay", "Logistic growth"),
    params=(p_float("r", 0.7, 0.2, 1.5, "Intrinsic growth rate r"),
            p_float("K", 10.0, 4.0, 20.0, "Carrying capacity K"),
            p_float("y0", 1.0, 0.2, 4.0, "Initial population y0"),
            p_float("t_end", 6.0, 3.0, 10.0, "Time horizon")),
    examples=({}, {"r": 1.0, "K": 12.0, "y0": 0.5, "t_end": 5.0},
              {"r": 0.5, "K": 8.0, "y0": 2.0, "t_end": 8.0}),
    invalid_examples=({"r": -0.5}, {"K": 0.0}),
    assumptions=("Positive growth rate r and positive carrying capacity K",),
    limitations=("Autonomous scalar population models",),
    compute=_growth_compute, oracle=_growth_oracle, teach=_growth_teach,
    oracle_method="SymPy dsolve exponential and logistic curves and carrying-capacity bound",
    result_kind="exact", difficulty="introductory", visual_family="plot")


# ============================================================================ second-order linear ODEs


def _sec_compute(p):
    a, b, c = 1.0, p["b"], p["c"]
    hom = ode.second_order_homogeneous(a, b, c, p["x0"], p["v0"], t_span=(0.0, 8.0), samples=81)
    forcing = {"kind": "sinusoid", "F0": p["F0"], "G0": 0.0, "omega": p["omega"]}
    full = ode.forced_oscillator_solution(a, b, c, forcing, p["x0"], p["v0"], t_span=(0.0, 8.0), samples=81)
    roots = [[float(z.real), float(z.imag)] for z in hom["roots"]]
    return {"t": _sub(full["t"], 81), "x_h": _sub(full["x_h"], 81), "x_p": _sub(full["x_p"], 81),
            "x_total": _sub(full["x"], 81), "roots": roots, "form": hom["form"], "regime": hom["regime"],
            "x_end": float(full["x"][-1]), "xp_end": float(full["x_p"][-1]), "xh_end": float(full["x_h"][-1]),
            "hom_only_end": float(hom["x"][-1])}


def _sec_oracle(p, e):
    ts = e["t"][::10]
    ref_roots = sorted(ode_ref.characteristic_roots(1.0, p["b"], p["c"]), key=lambda z: (z.real, z.imag))
    got_roots = sorted([complex(r, i) for r, i in e["roots"]], key=lambda z: (z.real, z.imag))
    ref_x = ode_ref.second_order_values(1.0, p["b"], p["c"], p["x0"], p["v0"], ts,
                                        forcing=("sinusoid", p["F0"], 0.0, p["omega"]))
    return [all_close("characteristic_roots", [[z.real, z.imag] for z in got_roots],
                      [[z.real, z.imag] for z in ref_roots], tol=1e-9, method="quadratic formula"),
            all_close("total_matches_dsolve", e["x_total"][::10], ref_x, tol=1e-7, method="SymPy dsolve"),
            all_close("superposition_xh_plus_xp", np.array(e["x_h"]) + np.array(e["x_p"]), e["x_total"], tol=1e-9,
                      method="x(t) = x_h(t) + x_p(t)")]


def _sec_teach(p, e):
    t = e["t"]
    yr = padded_range(e["x_total"] + e["x_h"] + e["x_p"], 0.1)
    view = PlotView(
        title="Forced 2nd-order ODE: x(t) = x_h(t) + x_p(t)", x_range=(0.0, 8.0), y_range=yr,
        x_label="t", y_label="x(t)",
        curves=(Curve("xh", points=_series(t, e["x_h"]), role="secondary", label="homogeneous x_h"),
                Curve("xp", points=_series(t, e["x_p"]), role="tertiary", label="particular x_p"),
                Curve("tot", points=_series(t, e["x_total"]), role="highlight", label="total x_h + x_p")),
        beats=(Beat(f"Characteristic roots give {e['form']} ({e['regime']}) homogeneous modes.", show=("xh",),
                    step=f"homogeneous form: {e['form']}"),
               Beat(f"Driving by {fmt(p['F0'])} cos({fmt(p['omega'])}t) adds a particular response x_p.", show=("xp",),
                    step=f"x_p(8) = {fmt(e['xp_end'], 4)}"),
               Beat(f"Adding them matches x(0) and v(0): total at t = 8 is {fmt(e['x_end'], 4)}.", show=("tot",),
                    step=f"x(8) = {fmt(e['x_end'], 4)}")),
        panel_title="Superposition", evidence=("x_total", "x_h", "x_p", "x_end"))
    return Teaching(
        hook="Why does every linear driven system split into a fading startup transient and a steady oscillation?",
        intuition="Any solution equals one particular response to the external drive plus a homogeneous free response tuned to match the initial state.",
        steps=(Step("a r^2 + b r + c = 0 -> homogeneous solution x_h", "Roots classify exponential vs oscillatory modes."),
               Step("particular x_p solves a x'' + b x' + c x = F(t)", "Find one solution driven by F(t)."),
               Step("x(t) = x_h(t) + x_p(t), fit x(0), x'(0)", "Superposition satisfies both equation and initial conditions.")),
        visuals=(view,),
        takeaway="Linear nonhomogeneous ODEs solve by superposing the general homogeneous solution and one particular solution.",
        misconception=("initial conditions are fit to x_h alone before adding x_p",
                       "x(0) and x'(0) must be matched on the total sum x_h + x_p"),
        result_lines=(f"regime: {e['regime']} ({e['form']} roots)",
                      f"at t=8: x_h={fmt(e['xh_end'], 3)}, x_p={fmt(e['xp_end'], 3)}, total={fmt(e['x_end'], 3)}"),
        practice=(Practice("At t = 8, what is x_h(8) + x_p(8)?", fmt(e["x_end"], 4), "Sum the two components."),),
        application="RLC circuits with AC sources, mechanical vibrations and structural dynamics.")


SECOND_ORDER_ODE = Capability(
    id="em.differential_equations.second_order_linear", domain="engineering_math", category=CAT,
    title="Second-order homogeneous and forced ODEs",
    summary="Solve a x'' + b x' + c x = F0 cos(omega t) by characteristic roots and x_h + x_p superposition.",
    objectives=("Classify characteristic roots", "Decompose x = x_h + x_p", "Match initial conditions on the sum"),
    topics=("Second-order differential equations", "Homogeneous and nonhomogeneous equations"),
    params=(p_float("b", 0.8, 0.2, 5.0, "Damping coefficient b"),
            p_float("c", 4.0, 0.5, 6.0, "Stiffness c"),
            p_float("F0", 1.5, 0.5, 3.0, "Forcing amplitude F0"),
            p_float("omega", 1.5, 0.5, 4.0, "Forcing frequency omega"),
            p_float("x0", 1.0, -2.0, 2.0, "Initial displacement x(0)"),
            p_float("v0", 0.0, -2.0, 2.0, "Initial velocity x'(0)")),
    examples=({}, {"b": 4.0, "c": 4.0, "F0": 1.0, "omega": 2.0, "x0": 0.0, "v0": 1.0},
              {"b": 5.0, "c": 4.0, "F0": 2.0, "omega": 1.0, "x0": -1.0, "v0": 0.5}),
    invalid_examples=({"b": 0.1}, {"omega": 0.0}),
    assumptions=("Normalized mass a = 1 with sinusoidal drive",),
    limitations=("Positive damping b >= 0.2 so transients stay bounded",),
    compute=_sec_compute, oracle=_sec_oracle, teach=_sec_teach,
    oracle_method="Quadratic characteristic roots and SymPy dsolve verification",
    result_kind="exact", difficulty="intermediate", visual_family="plot")


# ============================================================================ SHM & damped oscillators


def _osc_compute(p):
    m, k, c = 1.0, p["k"], p["c"]
    shm = ode.simple_harmonic_motion(m, k, p["x0"], p["v0"], t_span=(0.0, 10.0), samples=81)
    dmp = ode.damped_oscillator(m, c, k, p["x0"], p["v0"], t_span=(0.0, 10.0), samples=81)
    return {"t": _sub(shm["t"], 81), "shm_x": _sub(shm["x"], 81), "shm_E": shm["energy"],
            "shm_ke": _sub(shm["kinetic"], 81), "shm_pe": _sub(shm["potential"], 81),
            "omega0": shm["omega"], "period": shm["period"],
            "dmp_x": _sub(dmp["x"], 81), "dmp_E": _sub(dmp["energy"], 81),
            "zeta": dmp["zeta"], "regime": dmp["regime"],
            "E_end": float(dmp["energy"][-1]), "non_inc": dmp["energy_non_increasing"]}


def _osc_oracle(p, e):
    ts = e["t"][::10]
    shm_ref = ode_ref.second_order_values(1.0, 0.0, p["k"], p["x0"], p["v0"], ts)
    dmp_ref = ode_ref.second_order_values(1.0, p["c"], p["k"], p["x0"], p["v0"], ts)
    ke_pe = np.array(e["shm_ke"]) + np.array(e["shm_pe"])
    return [all_close("shm_matches_dsolve", e["shm_x"][::10], shm_ref, tol=1e-8, method="SymPy dsolve SHM"),
            all_close("damped_matches_dsolve", e["dmp_x"][::10], dmp_ref, tol=1e-8, method="SymPy dsolve damped"),
            all_close("shm_energy_conserved", ke_pe, np.full_like(ke_pe, e["shm_E"]), tol=1e-8,
                      method="KE + PE = constant"),
            holds("damped_energy_decays", bool(e["non_inc"]) and e["E_end"] <= e["shm_E"],
                  "damped energy never increases", "dissipative energy invariant")]


def _osc_teach(p, e):
    t = e["t"]
    yr = padded_range(e["shm_x"] + e["dmp_x"], 0.1)
    view = PlotView(
        title="Simple harmonic vs damped oscillation", x_range=(0.0, 10.0), y_range=yr,
        x_label="t", y_label="position x(t)",
        curves=(Curve("shm", points=_series(t, e["shm_x"]), role="secondary", label="undamped SHM"),
                Curve("dmp", points=_series(t, e["dmp_x"]), role="highlight", label=e["regime"])),
        beats=(Beat(f"With zero friction, the spring oscillates forever with period {fmt(e['period'], 3)} and constant energy {fmt(e['shm_E'], 3)}.",
                    show=("shm",), step=f"omega0 = {fmt(e['omega0'], 3)}, E = {fmt(e['shm_E'], 3)}"),
               Beat(f"Add damping c = {fmt(p['c'])}: damping ratio zeta is {fmt(e['zeta'], 3)} ({e['regime']}).",
                    show=("dmp",), step=f"zeta = {fmt(e['zeta'], 3)} -> {e['regime']}"),
               Beat(f"Friction drains total energy from {fmt(e['shm_E'], 3)} down to {fmt(e['E_end'], 4)}.",
                    step=f"E(10) = {fmt(e['E_end'], 4)}")),
        panel_title="Oscillators", evidence=("shm_E", "E_end", "zeta"))
    e_view = PlotView(
        title="Total mechanical energy E(t)", x_range=(0.0, 10.0),
        y_range=padded_range([0.0, e["shm_E"]], 0.1), x_label="t", y_label="energy",
        curves=(Curve("e0", points=((0.0, e["shm_E"]), (10.0, e["shm_E"])), role="secondary", label="SHM energy"),
                Curve("ed", points=_series(t, e["dmp_E"]), role="highlight", label="damped energy")),
        beats=(Beat("Kinetic and potential energy swap back and forth in SHM; damping steadily bleeds their sum away."),),
        evidence=("dmp_E", "shm_E"))
    return Teaching(
        hook="Why does a real pendulum slow to rest while an idealized spring equation oscillates forever?",
        intuition="Without damping, kinetic and potential energy trade endlessly with constant sum; friction turns velocity into heat at rate c v^2.",
        steps=(Step("SHM: m x'' + k x = 0,  omega0 = sqrt(k/m)", "Constant energy 0.5 m v^2 + 0.5 k x^2."),
               Step("damped: m x'' + c x' + k x = 0,  zeta = c/(2 sqrt(mk))", "Damping ratio classifies the decay."),
               Step("zeta < 1 underdamped; zeta = 1 critical; zeta > 1 overdamped", "Critical damping returns fastest without ringing.")),
        visuals=(view, e_view),
        takeaway="SHM conserves mechanical energy; adding damping drains energy at rate c v^2 across underdamped, critical and overdamped regimes.",
        misconception=("heavier damping always settles a system fastest",
                       "critical damping (zeta = 1) settles fastest; overdamped systems creep sluggishly"),
        result_lines=(f"SHM period = {fmt(e['period'], 3)}, energy = {fmt(e['shm_E'], 3)}",
                      f"damped: zeta = {fmt(e['zeta'], 3)} ({e['regime']}), E(10) = {fmt(e['E_end'], 4)}"),
        practice=(Practice("What is the damping ratio zeta here?", fmt(e["zeta"], 3), "Compute c / (2 sqrt(m k))."),),
        application="Car suspension shock absorbers (near critical damping), MEMS resonators and buildings.")


OSCILLATORS = Capability(
    id="em.differential_equations.harmonic_damped_oscillators", domain="engineering_math", category=CAT,
    title="Simple harmonic motion and damped oscillators",
    summary="Compare energy-conserving SHM against underdamped, critically damped and overdamped oscillators.",
    objectives=("Compute natural frequency and period", "Verify energy conservation vs dissipation",
                "Classify damping regimes by zeta"),
    topics=("Simple harmonic motion", "Damped oscillators"),
    params=(p_float("k", 4.0, 1.0, 9.0, "Spring stiffness k"),
            p_float("c", 0.8, 0.1, 8.0, "Damping coefficient c"),
            p_float("x0", 1.5, -2.0, 2.0, "Initial position"),
            p_float("v0", 0.0, -2.0, 2.0, "Initial velocity")),
    examples=({}, {"k": 4.0, "c": 4.0, "x0": 1.5, "v0": 0.0},
              {"k": 2.0, "c": 5.0, "x0": 1.0, "v0": 1.0}),
    invalid_examples=({"k": 0.0}, {"c": -1.0}),
    assumptions=("Unit mass m = 1, linear Hooke spring and viscous damping",),
    limitations=("Fixed 10 s simulation horizon",),
    compute=_osc_compute, oracle=_osc_oracle, teach=_osc_teach,
    oracle_method="SymPy dsolve trajectories and kinetic + potential energy conservation/decay",
    result_kind="exact", difficulty="introductory", visual_family="plot")


# ============================================================================ forced oscillations & resonance


def _res_compute(p):
    m, c, k, F0 = 1.0, p["c"], p["k"], p["F0"]
    fr = ode.frequency_response(m, c, k, F0, points=101)
    ss = ode.forced_steady_state(m, c, k, F0, fr["omega0"])
    return {"omega": _sub(fr["omega"], 101), "amp": _sub(fr["amplitude"], 101),
            "omega0": fr["omega0"], "zeta": fr["zeta"], "static": fr["static_deflection"],
            "has_peak": fr["resonance"]["exists"],
            "res_omega": fr["resonance"]["omega"] if fr["resonance"]["exists"] else fr["omega0"],
            "res_amp": fr["resonance"]["amplitude"] if fr["resonance"]["exists"] else fr["static_deflection"],
            "amp_at_w0": ss["amplitude"], "gain_at_w0": ss["gain"], "phase_at_w0": math.degrees(ss["phase_lag"])}


def _res_oracle(p, e):
    amp0, ph0 = ode_ref.steady_state_phasor(1.0, p["c"], p["k"], p["F0"], e["omega0"])
    pk = ode_ref.resonance_peak(1.0, p["c"], p["k"], p["F0"])
    checks = [close("steady_state_at_w0", e["amp_at_w0"], amp0, tol=1e-9, method="complex phasor |F0 / (k - m w^2 + i c w)|"),
              close("phase_lag_at_w0_90deg", e["phase_at_w0"], math.degrees(ph0), tol=1e-9, method="90 deg phase lag at omega0")]
    if pk is not None:
        checks.append(close("resonance_peak_omega", e["res_omega"], pk[0], tol=1e-9, method="omega0 sqrt(1 - 2 zeta^2)"))
        checks.append(close("resonance_peak_amp", e["res_amp"], pk[1], tol=1e-9, method="analytic peak amplitude"))
    return checks


def _res_teach(p, e):
    ws, amps = e["omega"], e["amp"]
    view = PlotView(
        title="Steady-state amplitude vs driving frequency",
        x_range=padded_range(ws, 0.03), y_range=padded_range(amps + [0.0], 0.1),
        x_label="driving frequency omega", y_label="amplitude",
        curves=(Curve("resp", points=_series(ws, amps), role="primary", label="|H(i omega)| * F0"),),
        markers=(Marker("w0", (e["omega0"], e["amp_at_w0"]), role="secondary", label="omega0"),
                 Marker("pk", (e["res_omega"], e["res_amp"]), role="highlight", label="peak")),
        beats=(Beat(f"Natural frequency is {fmt(e['omega0'], 3)}; static deflection is {fmt(e['static'], 3)}.",
                    show=("resp", "w0"), step=f"omega0 = {fmt(e['omega0'], 3)}, X(0) = {fmt(e['static'], 3)}"),
               Beat(f"At omega0, amplitude reaches {fmt(e['amp_at_w0'], 3)} (gain {fmt(e['gain_at_w0'], 3)}) and lags by {fmt(e['phase_at_w0'], 3)} degrees.",
                    show=("pk",), step=f"peak = {fmt(e['res_amp'], 3)} at omega = {fmt(e['res_omega'], 3)}")),
        panel_title="Frequency response", evidence=("amp_at_w0", "res_amp", "res_omega"))
    return Teaching(
        hook="Why can a small periodic push shatter a wine glass or rock a footbridge violently?",
        intuition="Pushing in step with the system's natural frequency feeds energy in every cycle until damping is all that caps the amplitude.",
        steps=(Step("X(omega) = F0 / sqrt((k - m omega^2)^2 + (c omega)^2)", "Steady-state phasor response."),
               Step("at omega0 = sqrt(k/m): gain = k / (c omega0) = 1 / (2 zeta)", "Light damping gives huge amplification."),
               Step("resonance peak exists iff zeta below 1/sqrt(2)", "Heavy damping flattens the peak.")),
        visuals=(view,),
        takeaway="Forced oscillators peak near natural frequency omega0 when damping is light, with gain proportional to 1/(2 zeta).",
        misconception=("resonance always peaks at exact omega0",
                       "damping shifts the peak below omega0 and destroys it for zeta above 1/sqrt(2)"),
        result_lines=(f"omega0 = {fmt(e['omega0'], 3)}, gain at omega0 = {fmt(e['gain_at_w0'], 3)}",
                      f"peak amplitude = {fmt(e['res_amp'], 3)} at omega = {fmt(e['res_omega'], 3)}"),
        practice=(Practice("What is the steady-state amplitude at omega = omega0?", fmt(e["amp_at_w0"], 3),
                           "Evaluate F0 / (c * omega0)."),),
        application="Acoustic resonators, MRI radio coils, tuned mass dampers in skyscrapers.")


FORCED_RESONANCE = Capability(
    id="em.differential_equations.forced_resonance", domain="engineering_math", category=CAT,
    title="Forced oscillations and resonance",
    summary="Sweep driving frequency on a damped oscillator and locate the resonance peak and phase lag.",
    objectives=("Compute steady-state amplitude and phase lag", "Locate the resonance peak",
                "Relate damping ratio to resonance gain"),
    topics=("Forced oscillations", "Resonance"),
    params=(p_float("k", 4.0, 1.0, 9.0, "Stiffness k"),
            p_float("c", 0.4, 0.1, 4.0, "Damping c"),
            p_float("F0", 1.0, 0.5, 3.0, "Driving force amplitude")),
    examples=({}, {"k": 9.0, "c": 0.3, "F0": 1.5}, {"k": 4.0, "c": 3.2, "F0": 1.0}),
    invalid_examples=({"c": -0.1}, {"k": 0.0}),
    assumptions=("Unit mass m = 1 under harmonic drive F0 cos(omega t)",),
    limitations=("Steady-state sinusoidal response only",),
    compute=_res_compute, oracle=_res_oracle, teach=_res_teach,
    oracle_method="Complex phasor formula and analytic resonance-peak condition",
    result_kind="exact", difficulty="intermediate",
    prerequisites=("em.differential_equations.harmonic_damped_oscillators",), visual_family="plot")


# ============================================================================ linear phase portraits


def _phase_compute(p):
    A = np.array(p["A"], dtype=float)
    cl = ode.classify_linear_2d(A)
    sys_ = ode.make_system(["x", "y"], [f"({float(A[0, 0])!r})*x + ({float(A[0, 1])!r})*y",
                                        f"({float(A[1, 0])!r})*x + ({float(A[1, 1])!r})*y"])
    seeds = np.array([[1.8, 0.5], [-1.8, -0.5], [0.5, -1.8], [-0.5, 1.8]])
    pp = ode.phase_portrait(sys_, seeds, t_span=(0.0, 4.0), steps=120, x_range=(-2.5, 2.5), y_range=(-2.5, 2.5))
    sol = ode.linear_system_solution(A, seeds[0], t_span=(0.0, 4.0), samples=41)
    trajs = [_series(tr["x"][:, 0], tr["x"][:, 1], 45) for tr in pp["trajectories"]]
    return {"A": A, "type": cl["type"], "trace": cl["trace"], "det": cl["determinant"], "disc": cl["discriminant"],
            "trajs": trajs, "sol_t": sol["t"], "sol_x": sol["x"], "x_end": sol["x"][-1],
            "dx_expr": f"({float(A[0, 0])!r})*x + ({float(A[0, 1])!r})*y",
            "dy_expr": f"({float(A[1, 0])!r})*x + ({float(A[1, 1])!r})*y"}


def _phase_oracle(p, e):
    exact_end = ode_ref.matrix_exponential_solution(p["A"], [1.8, 0.5], 4.0)
    td_type = ode_ref.trace_determinant_type(p["A"])
    return [all_close("trajectory_matches_expm", e["x_end"], exact_end, tol=1e-7, method="exact matrix exponential"),
            holds("classification_matches_td", td_type.split()[0] in e["type"] or td_type == e["type"],
                  f"engine {e['type']} vs trace-det {td_type}", "trace-determinant diagram")]


def _phase_teach(p, e):
    curves = tuple(Curve(f"tr{i}", points=tr, role="primary" if i > 0 else "highlight") for i, tr in enumerate(e["trajs"]))
    mover = Mover("state", tuple((float(k), tuple(pt)) for k, pt in enumerate(e["trajs"][0])), role="highlight", label="x(t)")
    n = len(e["trajs"][0]) - 1
    view = PlotView(
        title=f"Phase portrait: {e['type']}", x_range=(-2.5, 2.5), y_range=(-2.5, 2.5), equal_aspect=True,
        x_label="x", y_label="y",
        fields=(Field("f", e["dx_expr"], e["dy_expr"]),),
        curves=curves, markers=(Marker("eq", (0.0, 0.0), role="secondary", label="(0,0)"),),
        movers=(mover,),
        beats=(Beat("Arrows show the velocity vector A x at every point in the phase plane.", show=("f", "eq")),
               Beat(f"Trace is {fmt(e['trace'], 3)} and determinant is {fmt(e['det'], 3)}, classifying the origin as a {e['type']}.",
                    show=tuple(c.id for c in curves), step=f"type: {e['type']}"),
               Beat("Follow one trajectory along the arrows.", show=("state",), animate=("state", 0, n),
                    step=f"tr={fmt(e['trace'], 2)}, det={fmt(e['det'], 2)}")),
        panel_title="Trace-determinant plane", evidence=("trace", "det", "x_end"))
    return Teaching(
        hook="Four numbers in a 2x2 matrix decide whether paths spiral in, fly out, or orbit forever. How?",
        intuition="Plot velocity arrows (x', y') at every point; trajectories surf those arrows, shaped by eigenvalues via trace and determinant.",
        steps=(Step("x' = A x -> solution e^(At) x0", "Coupled linear system."),
               Step("tr(A) = lam1 + lam2,  det(A) = lam1 * lam2", "Trace and determinant encode eigenvalue signs."),
               Step("det < 0 saddle; det > 0, tr < 0 stable node or spiral", "Stability follows from negative real parts.")),
        visuals=(view,),
        takeaway="Trace and determinant classify every 2D linear equilibrium into saddle, node, spiral or center.",
        misconception=("zero trace always means a stable spiral",
                       "with trace 0 and det above 0, pure imaginary eigenvalues give closed center orbits"),
        result_lines=(f"classification: {e['type']}", f"trace = {fmt(e['trace'], 3)}, det = {fmt(e['det'], 3)}"),
        practice=(Practice("What equilibrium type does this matrix produce?", e["type"],
                           "Check signs of determinant, trace and discriminant."),),
        application="Linearized stability of equilibria in robotics, ecology and power grids.")


LINEAR_PHASE_PORTRAIT = Capability(
    id="em.differential_equations.linear_phase_portraits", domain="engineering_math", category=CAT,
    title="Coupled linear systems and phase portraits",
    summary="Draw the direction field and trajectories of x' = A x and classify the origin via trace and determinant.",
    objectives=("Interpret trajectories in a phase portrait", "Classify 2D equilibria using trace and determinant",
                "Connect eigenvalues to stability"),
    topics=("Coupled differential equations", "Phase portraits", "Equilibrium points", "Stability analysis"),
    params=(p_choice("preset", "stable_spiral", ("stable_spiral", "saddle", "center", "stable_node"), "System preset"),
            p_vector("row1", [-0.4, -1.5], -3, 3, 2, 2, "Top row of A (unused if preset overrides)"),
            p_vector("row2", [1.5, -0.4], -3, 3, 2, 2, "Bottom row of A")),
    examples=({"preset": "stable_spiral", "row1": [-0.4, -1.5], "row2": [1.5, -0.4]},
              {"preset": "saddle", "row1": [0.8, 0.3], "row2": [0.3, -0.6]},
              {"preset": "center", "row1": [0.0, -1.2], "row2": [1.2, 0.0]}),
    invalid_examples=({"preset": "chaos"}, {"row1": [1.0]}),
    assumptions=("Autonomous 2x2 linear system x' = A x",),
    limitations=("Fixed 2.5 box and 4 s integration span",),
    compute=lambda p: _phase_compute({**p, "A": _PRESET_A[p["preset"]]}),
    oracle=lambda p, e: _phase_oracle({**p, "A": _PRESET_A[p["preset"]]}, e),
    teach=_phase_teach,
    oracle_method="Exact matrix exponential solution and trace-determinant classification",
    result_kind="exact", difficulty="intermediate", visual_family="vector_field")

_PRESET_A = {
    "stable_spiral": [[-0.4, -1.5], [1.5, -0.4]],
    "saddle": [[0.8, 0.3], [0.3, -0.6]],
    "center": [[0.0, -1.2], [1.2, 0.0]],
    "stable_node": [[-1.2, 0.3], [0.2, -0.6]],
}


# ============================================================================ nonlinear predator-prey


def _lv_compute(p):
    al, be, de, ga = p["alpha"], p["beta"], p["delta"], p["gamma"]
    lv = ode.lotka_volterra(al, be, de, ga, p["x0"], p["y0"], t_end=15.0, steps=1200)
    tr = lv["trajectory"]
    pts = _series(tr.x[:, 0], tr.x[:, 1], 75)
    coex = lv["equilibria"][1]
    return {"pts": pts, "t": _sub(tr.t, 75), "prey": _sub(tr.x[:, 0], 75), "pred": _sub(tr.x[:, 1], 75),
            "inv0": float(lv["invariant"][0]), "inv_end": float(lv["invariant"][-1]),
            "drift": lv["invariant_drift"], "coex": coex["point"], "coex_type": coex["type"],
            "saddle": lv["equilibria"][0]["point"],
            "dx_expr": f"{al!r}*x - {be!r}*x*y", "dy_expr": f"{de!r}*x*y - {ga!r}*y"}


def _lv_oracle(p, e):
    al, be, de, ga = p["alpha"], p["beta"], p["delta"], p["gamma"]
    eqs = ode_ref.exact_equilibria([f"{al!r}*x - {be!r}*x*y", f"{de!r}*x*y - {ga!r}*y"], ["x", "y"])
    v0 = ode_ref.lotka_volterra_invariant(al, be, de, ga, p["x0"], p["y0"])
    vend = ode_ref.lotka_volterra_invariant(al, be, de, ga, e["pts"][-1][0], e["pts"][-1][1])
    return [close("invariant_conserved", vend, v0, tol=1e-4, method="conserved Hamiltonian V(x, y)"),
            all_close("coexistence_equilibrium", e["coex"], [ga / de, al / be], tol=1e-9, method="gamma/delta, alpha/beta"),
            holds("found_both_equilibria", len(eqs) >= 2, f"{len(eqs)} equilibria found", "exact symbolic solve")]


def _lv_teach(p, e):
    xs = [pt[0] for pt in e["pts"]] + [e["coex"][0], 0.0]
    ys = [pt[1] for pt in e["pts"]] + [e["coex"][1], 0.0]
    mover = Mover("orbit", tuple((float(k), pt) for k, pt in enumerate(e["pts"])), role="highlight", label="(prey, pred)")
    view = PlotView(
        title="Predator-prey nonlinear phase orbit", x_range=padded_range(xs, 0.15), y_range=padded_range(ys, 0.15),
        x_label="prey x", y_label="predators y",
        fields=(Field("f", e["dx_expr"], e["dy_expr"]),),
        curves=(Curve("loop", points=e["pts"], role="primary", label="orbit"),),
        markers=(Marker("eq", tuple(e["coex"]), role="secondary", label="coexistence"),),
        movers=(mover,),
        beats=(Beat("Prey breed when predators are scarce; predators thrive when prey are plentiful.", show=("f", "eq")),
               Beat(f"Coexistence equilibrium sits at {_vec(e['coex'])}, a nonlinear center.", show=("loop",),
                    step=f"eq = {_vec(e['coex'])}"),
               Beat(f"Follow the closed cycle; invariant V drifts by only {fmt(e['drift'], 2)}.",
                    show=("orbit",), animate=("orbit", 0, len(e["pts"]) - 1),
                    step=f"conserved V = {fmt(e['inv0'], 3)}")),
        panel_title="Lotka-Volterra", evidence=("coex", "inv0", "drift"))
    return Teaching(
        hook="Why do populations of lynxes and hares rise and fall in endless staggered waves?",
        intuition="More prey feeds more predators, which then eat down the prey, starving the predators so prey recover again.",
        steps=(Step("x' = alpha x - beta x y,  y' = delta x y - gamma y", "Nonlinear interaction terms x y."),
               Step("equilibria at (0, 0) and (gamma/delta, alpha/beta)", "Origin is a saddle; coexistence is a center."),
               Step("V = delta x - gamma ln x + beta y - alpha ln y is constant", "Closed orbits stay on level sets of V.")),
        visuals=(view,),
        takeaway="Nonlinear predator-prey dynamics produce closed periodic cycles around an interior equilibrium with a conserved invariant.",
        misconception=("average prey population depends on prey birth rate alpha",
                       "mean prey equals gamma/delta (predator parameters); alpha sets mean predator count"),
        result_lines=(f"coexistence = {_vec(e['coex'])}", f"conserved V = {fmt(e['inv0'], 3)}"),
        practice=(Practice("What is the coexistence prey level gamma/delta?", fmt(e["coex"][0], 3),
                           "Set predator growth rate to zero."),),
        application="Population ecology, fisheries management and oscillating chemical reactions.")


NONLINEAR_SYSTEMS = Capability(
    id="em.differential_equations.nonlinear_predator_prey", domain="engineering_math", category=CAT,
    title="Nonlinear dynamical systems and predator-prey cycles",
    summary="Integrate the Lotka-Volterra system, locate its equilibria, and verify its conserved invariant.",
    objectives=("Locate equilibria of a nonlinear system", "Linearize stability at equilibria",
                "Observe closed orbits via a conserved quantity"),
    topics=("Predator-prey systems", "Nonlinear dynamical systems"),
    params=(p_float("alpha", 1.1, 0.5, 2.0, "Prey birth rate alpha"),
            p_float("beta", 0.4, 0.2, 1.0, "Predation rate beta"),
            p_float("delta", 0.2, 0.1, 0.8, "Predator conversion delta"),
            p_float("gamma", 0.5, 0.2, 1.5, "Predator death rate gamma"),
            p_float("x0", 4.0, 1.0, 8.0, "Initial prey"),
            p_float("y0", 2.0, 0.5, 5.0, "Initial predators")),
    examples=({}, {"alpha": 1.5, "beta": 0.5, "delta": 0.3, "gamma": 0.6, "x0": 3.0, "y0": 1.5},
              {"alpha": 0.9, "beta": 0.3, "delta": 0.2, "gamma": 0.4, "x0": 2.5, "y0": 4.0}),
    invalid_examples=({"alpha": 0.0}, {"x0": -1.0}),
    assumptions=("Positive initial populations in the first quadrant",),
    limitations=("Two-species Lotka-Volterra without carrying capacity",),
    compute=_lv_compute, oracle=_lv_oracle, teach=_lv_teach,
    oracle_method="Exact symbolic equilibria and conserved Lotka-Volterra Hamiltonian V",
    result_kind="numerical", difficulty="intermediate",
    prerequisites=("em.differential_equations.linear_phase_portraits",), visual_family="vector_field")


# ============================================================================ Heat PDE


def _heat_compute(p):
    alpha, L, nx, t_end = p["alpha"], 1.0, 21, p["t_end"]
    dx = L / (nx - 1)
    dt = p["r"] * dx * dx / alpha
    h = ode.heat_equation_ftcs(alpha, L, nx, dt, t_end, "sin(pi*x) + 0.5*sin(3*pi*x)", snapshots=6)
    snaps = [s.tolist() for s in h["snapshots"]]
    return {"x": h["x"], "snaps": snaps, "snap_t": h["snapshot_t"], "r": h["r"],
            "amp_start": float(h["max_amplitude"][0]), "amp_end": float(h["max_amplitude"][-1]),
            "final": h["final"], "t_final": h["t_final"], "max_ok": h["max_principle_ok"]}


def _heat_oracle(p, e):
    ref_u = ode_ref.heat_series(p["alpha"], 1.0, {1: 1.0, 3: 0.5}, e["x"], e["t_final"])
    return [all_close("matches_fourier_series", e["final"], ref_u, tol=2e-2, method="analytic heat Fourier series"),
            holds("ftcs_stable_r", e["r"] <= 0.5 + 1e-9, f"r = {e['r']:.4f} <= 0.5", "FTCS stability"),
            holds("maximum_principle", bool(e["max_ok"]), "temperature never exceeds initial peak", "maximum principle")]


def _heat_teach(p, e):
    x, snaps = e["x"], e["snaps"]
    curves = tuple(Curve(f"s{i}", points=_series(x, u), role="highlight" if i == len(snaps) - 1 else "primary",
                         label=f"t={fmt(t, 2)}") for i, (t, u) in enumerate(zip(e["snap_t"], snaps)))
    beats = [Beat("Start with a hot rod having two sine harmonics, ends pinned at zero.", show=("s0",),
                  step=f"peak at t=0: {fmt(e['amp_start'], 3)}")]
    for i in range(1, len(snaps)):
        beats.append(Beat(f"At t = {fmt(e['snap_t'][i], 3)}, heat diffuses and smooths out the sharp ripple.",
                          show=(f"s{i}",)))
    beats.append(Beat(f"The peak drops to {fmt(e['amp_end'], 4)}; high frequencies decay nine times faster than the fundamental.",
                      step=f"FTCS r = {fmt(e['r'], 3)} <= 0.5"))
    view = PlotView(
        title="1D heat diffusion u_t = alpha u_xx", x_range=(0.0, 1.0), y_range=padded_range(snaps[0] + [0.0], 0.1),
        x_label="position x", y_label="temperature u", curves=curves, beats=tuple(beats),
        panel_title="Heat smoothing", evidence=("snaps", "amp_end", "r"))
    return Teaching(
        hook="Pour hot and cold ripples onto a metal rod. Which wiggles vanish first?",
        intuition="Heat flows from peaks into valleys at a rate proportional to curvature; sharp wiggles have huge curvature and vanish exponentially faster.",
        steps=(Step("u_t = alpha u_xx,  u(0)=u(L)=0", "Rate of cooling equals thermal diffusivity times curvature."),
               Step("mode n decays like exp(-alpha (n pi/L)^2 t)", "High frequencies decay as n^2."),
               Step("FTCS stable iff r = alpha dt/dx^2 <= 0.5", "Time step scales with dx squared.")),
        visuals=(view,),
        takeaway="The heat equation smooths solutions by damping mode n exponentially at rate n^2.",
        misconception=("explicit FTCS works for any time step dt",
                       "if alpha dt/dx^2 exceeds 0.5, chessboard oscillations explode exponentially"),
        result_lines=(f"peak temperature: {fmt(e['amp_start'], 3)} → {fmt(e['amp_end'], 4)}",
                      f"FTCS parameter r = {fmt(e['r'], 3)}"),
        practice=(Practice("What is the upper stability bound on r = alpha dt/dx^2 for 1D FTCS?", "0.5",
                           "Von Neumann analysis limits r to 1/2."),),
        application="Thermal engineering, Black-Scholes option pricing and Gaussian image smoothing.")


HEAT_PDE = Capability(
    id="em.differential_equations.heat_equation_ftcs", domain="engineering_math", category=CAT,
    title="Introduction to PDEs and the heat equation",
    summary="Evolve the 1D heat equation by FTCS, watch high modes decay fastest, and verify the Fourier series.",
    objectives=("Interpret u_t = alpha u_xx as curvature-driven diffusion", "Verify mode-by-mode decay",
                "Check the FTCS stability condition r <= 0.5"),
    topics=("Introduction to partial differential equations", "Heat equation"),
    params=(p_float("alpha", 0.25, 0.05, 0.8, "Thermal diffusivity alpha"),
            p_float("r", 0.4, 0.1, 0.48, "Courant/diffusion number r = alpha dt/dx^2"),
            p_float("t_end", 0.2, 0.08, 0.5, "Final time")),
    examples=({}, {"alpha": 0.5, "r": 0.25, "t_end": 0.15}, {"alpha": 0.1, "r": 0.45, "t_end": 0.4}),
    invalid_examples=({"r": 0.8}, {"alpha": 0.0}),
    assumptions=("Unit rod with zero-temperature ends", "21 spatial grid points"),
    limitations=("1D explicit FTCS restricted to stable r <= 0.48",),
    compute=_heat_compute, oracle=_heat_oracle, teach=_heat_teach,
    oracle_method="Exact Fourier sine series and FTCS maximum principle",
    result_kind="numerical", difficulty="intermediate", visual_family="plot")


# ============================================================================ Wave & Laplace PDEs


def _wl_compute(p):
    c, L, nx = p["c"], 1.0, 21
    dx = L / (nx - 1)
    dt = p["courant"] * dx / c
    wv = ode.wave_equation_leapfrog(c, L, nx, dt, p["t_end"], "sin(pi*x)", snapshots=5)
    lp = ode.laplace_2d(11, 11, top="sin(pi*x)", max_iter=300, tol=1e-7)
    return {"x": wv["x"], "wave_snaps": [s.tolist() for s in wv["snapshots"]], "wave_t": wv["snapshot_t"],
            "wave_final": wv["final"], "wave_t_final": wv["t_final"], "courant": wv["courant"],
            "laplace_grid": lp["u"], "laplace_mid": float(lp["u"][5, 5]), "laplace_res": lp["laplacian_residual"],
            "laplace_iters": lp["iterations"]}


def _wl_oracle(p, e):
    ref_w = ode_ref.wave_series(p["c"], 1.0, {1: 1.0}, {}, e["x"], e["wave_t_final"])
    ref_mid = ode_ref.laplace_top_series(1.0, 1.0, {1: 1.0}, 0.5, 0.5)
    return [all_close("wave_matches_series", e["wave_final"], ref_w, tol=2e-2, method="exact d'Alembert/Fourier mode"),
            close("laplace_center_matches_series", e["laplace_mid"], ref_mid, tol=5e-3, method="exact harmonic series"),
            holds("cfl_satisfied", e["courant"] <= 1.0 + 1e-9, f"CFL = {e['courant']:.4f} <= 1", "CFL condition")]


def _wl_teach(p, e):
    x, snaps = e["x"], e["wave_snaps"]
    curves = tuple(Curve(f"w{i}", points=_series(x, u), role="highlight" if i == len(snaps) - 1 else "primary",
                         label=f"t={fmt(t, 2)}") for i, (t, u) in enumerate(zip(e["wave_t"], snaps)))
    wave_view = PlotView(
        title="1D wave equation u_tt = c^2 u_xx", x_range=(0.0, 1.0), y_range=(-1.15, 1.15),
        x_label="x", y_label="displacement u", curves=curves,
        beats=(Beat(f"Pluck a string in a sine mode at wave speed c = {fmt(p['c'])}.", show=("w0",),
                    step=f"CFL C = c dt/dx = {fmt(e['courant'], 3)}"),
               Beat("Unlike heat, the wave swings through zero without losing amplitude.",
                    show=tuple(c.id for c in curves[1:]), step="energy oscillates without decay")),
        panel_title="Standing wave", evidence=("wave_final", "courant"))
    lap_view = HeatmapView(
        title="2D Laplace steady potential (top = sin(pi x))",
        values=tuple(tuple(float(v) for v in row) for row in e["laplace_grid"]), digits=2,
        row_labels=tuple(f"y{i}" for i in range(11)), col_labels=tuple(f"x{j}" for j in range(11)),
        beats=(Beat(f"Laplace's equation sets each interior cell to the average of its four neighbors, converging in {e['laplace_iters']} sweeps.",
                    step=f"u(0.5, 0.5) = {fmt(e['laplace_mid'], 4)}"),),
        panel_title="Harmonic steady state", evidence=("laplace_grid", "laplace_mid"))
    return Teaching(
        hook="Heat forgets its past; waves remember and bounce; steady fields smooth out completely. How do their PDEs differ?",
        intuition="Second time derivatives (u_tt) propagate ripples at speed c; zero time derivative (u_xx + u_yy = 0) averages every point with its neighbors.",
        steps=(Step("wave: u_tt = c^2 u_xx,  CFL c dt/dx at most 1", "Waves travel at finite speed c."),
               Step("Laplace: u_xx + u_yy = 0", "Steady equilibrium: each value equals its neighbor average."),
               Step("maximum/minimum occur only on the boundary", "Harmonic functions have no interior extrema.")),
        visuals=(wave_view, lap_view),
        takeaway="The wave equation propagates oscillations at speed c (CFL at most 1), while Laplace's equation gives harmonic steady states.",
        misconception=("waves and heat use the same CFL condition",
                       "hyperbolic waves need dt ~ dx / c, whereas parabolic heat needs dt ~ dx^2 / alpha"),
        result_lines=(f"wave CFL = {fmt(e['courant'], 3)}", f"Laplace center u(0.5, 0.5) = {fmt(e['laplace_mid'], 4)}"),
        practice=(Practice("What is the steady-state temperature at the center (0.5, 0.5)?",
                           fmt(e["laplace_mid"], 4), "Check the center cell of the Laplace grid."),),
        application="Acoustics, electromagnetics, electrostatics and steady incompressible potential flow.")


WAVE_LAPLACE_PDE = Capability(
    id="em.differential_equations.wave_and_laplace_pdes", domain="engineering_math", category=CAT,
    title="Wave and Laplace partial differential equations",
    summary="Simulate a 1D standing wave under CFL and relax a 2D Laplace potential on a square.",
    objectives=("Simulate the wave equation with leapfrog", "Verify the CFL bound c dt/dx at most 1",
                "Solve 2D Laplace's equation by relaxation"),
    topics=("Wave equation", "Laplace equation"),
    params=(p_float("c", 1.0, 0.5, 2.5, "Wave speed c"),
            p_float("courant", 0.8, 0.3, 0.95, "Courant number C = c dt/dx"),
            p_float("t_end", 0.6, 0.3, 1.5, "Wave simulation horizon")),
    examples=({}, {"c": 1.5, "courant": 0.5, "t_end": 0.8}, {"c": 2.0, "courant": 0.9, "t_end": 0.5}),
    invalid_examples=({"courant": 1.2}, {"c": 0.0}),
    assumptions=("Fixed-end unit string and 11x11 unit square",),
    limitations=("First sine mode for analytic cross-verification",),
    compute=_wl_compute, oracle=_wl_oracle, teach=_wl_teach,
    oracle_method="Exact wave Fourier series, exact Laplace series at (0.5, 0.5) and CFL check",
    result_kind="numerical", difficulty="intermediate",
    prerequisites=("em.differential_equations.heat_equation_ftcs",), visual_family="plot")


CAPABILITIES = (
    FIRST_ORDER_ODE, GROWTH_MODELS, SECOND_ORDER_ODE, OSCILLATORS, FORCED_RESONANCE,
    LINEAR_PHASE_PORTRAIT, NONLINEAR_SYSTEMS, HEAT_PDE, WAVE_LAPLACE_PDE,
)

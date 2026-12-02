"""Complex analysis capabilities: thin teaching layers over ``studio.mathcore.complex_analysis``.

No solver is implemented here. ``compute`` calls ``studio.mathcore.complex_analysis``,
``oracle`` calls ``studio.mathcore.reference.complex_ref`` (SymPy residues, closed-form roots,
Cauchy-Riemann symbolic partials, Cauchy integral formula) or direct algebraic identities, and
``teach`` turns the verified states into beats and visuals.
"""

from __future__ import annotations

import cmath
import math

import numpy as np
import sympy as sp

from studio.advanced.capability import (
    Capability, Practice, Step, Teaching, all_close, close, fmt, holds, p_choice, p_float, p_int, p_vector,
)
from studio.advanced.visuals import (
    BarsView, Beat, Curve, HeatmapView, Marker, Mover, MovingVector, PlotView, Region, Segment, TableView,
    padded_range,
)
from studio.mathcore import complex_analysis as ca
from studio.mathcore.reference import complex_ref as ref

CAT = "complex_analysis"


def _cstr(z: complex, digits: int = 3) -> str:
    re, im = z.real, z.imag
    sign = "+" if im >= 0 else "-"
    return f"{fmt(re, digits)} {sign} {fmt(abs(im), digits)}i"


def _cpair(z: complex) -> list[float]:
    return [float(z.real), float(z.imag)]


def _sub(arr, max_pts: int = 81) -> list:
    a = list(arr)
    idx = np.unique(np.linspace(0, len(a) - 1, min(max_pts, len(a))).round().astype(int))
    return [a[int(i)] for i in idx]


# ============================================================================ polar representation & multiplication


def _mul_compute(p):
    z = complex(p["z"][0], p["z"][1])
    w = complex(p["w"][0], p["w"][1])
    pz = ca.polar_form(z)
    pw = ca.polar_form(w)
    pr = ca.multiply_as_rotation(z, w)
    return {"z": _cpair(z), "w": _cpair(w), "product": _cpair(pr["product"]),
            "r_z": pz["r"], "theta_z": pz["theta_deg"], "r_w": pw["r"], "theta_w": pw["theta_deg"],
            "r_prod": pr["modulus"], "theta_prod": math.degrees(pr["principal_argument"]),
            "rot_deg": pr["rotation_deg"], "polar_error": pr["polar_error"]}


def _mul_oracle(p, e):
    a, b = p["z"]
    c, d = p["w"]
    cart = [a * c - b * d, a * d + b * c]
    return [all_close("cartesian_product", e["product"], cart, tol=1e-9, method="(a+ib)(c+id) = (ac-bd) + i(ad+bc)"),
            close("moduli_multiply", e["r_prod"], math.hypot(a, b) * math.hypot(c, d), tol=1e-9, method="|zw| = |z||w|"),
            close("polar_consistency", e["polar_error"], 0.0, tol=1e-9, method="r1*r2 e^{i(t1+t2)} = zw")]


def _mul_teach(p, e):
    pts = [e["z"], e["w"], e["product"], [0.0, 0.0]]
    lim_x = padded_range([pt[0] for pt in pts] + [-1.0, 1.0], 0.2)
    lim_y = padded_range([pt[1] for pt in pts] + [-1.0, 1.0], 0.2)
    z_c, w_c, pr_c = complex(*e["z"]), complex(*e["w"]), complex(*e["product"])
    view = PlotView(
        title="Complex multiplication rotates and scales", x_range=lim_x, y_range=lim_y, equal_aspect=True,
        x_label="Re(z)", y_label="Im(z)",
        segments=(Segment("vz", (0.0, 0.0), tuple(e["z"]), role="primary", label="z"),
                  Segment("vw", (0.0, 0.0), tuple(e["w"]), role="secondary", label="w"),
                  Segment("vzw", (0.0, 0.0), tuple(e["product"]), role="highlight", label="z·w")),
        beats=(Beat(f"Start with z = {_cstr(z_c)}: length {fmt(e['r_z'], 3)} at angle {fmt(e['theta_z'], 3)} degrees.",
                    show=("vz",), step=f"|z| = {fmt(e['r_z'], 3)}, arg = {fmt(e['theta_z'], 3)} deg"),
               Beat(f"Multiply by w = {_cstr(w_c)}: length {fmt(e['r_w'], 3)} at angle {fmt(e['theta_w'], 3)} degrees.",
                    show=("vw",), step=f"|w| = {fmt(e['r_w'], 3)}, arg = {fmt(e['theta_w'], 3)} deg"),
               Beat(f"The product z·w lands at {_cstr(pr_c)}: length {fmt(e['r_prod'], 3)}, rotated by {fmt(e['rot_deg'], 3)} degrees.",
                    show=("vzw",), step=f"|zw| = {fmt(e['r_prod'], 3)}, arg = {fmt(e['theta_prod'], 3)} deg")),
        panel_title="Polar multiplication", evidence=("product", "r_prod", "theta_prod"))
    return Teaching(
        hook="Multiplying two 2D points makes no sense for ordinary vectors—so why does complex multiplication rotate?",
        intuition="Write each complex number as (radius, angle); multiplying multiplies radii and adds angles.",
        steps=(Step("z = r (cos theta + i sin theta) = r e^(i theta)", "Polar representation in the complex plane."),
               Step("z · w = (r1 r2) e^(i(theta1 + theta2))", "Moduli multiply, arguments add."),
               Step("(a + ib)(c + id) = (ac - bd) + i(ad + bc)", "Algebraic rule matches geometric rotation.")),
        visuals=(view,),
        takeaway="Complex multiplication scales by |w| and rotates by arg(w), unifying algebra and 2D rotations.",
        misconception=("multiplying complex numbers multiplies their real and imaginary parts separately",
                       "i^2 = -1 mixes the parts, creating rotation via (ac - bd) + i(ad + bc)"),
        result_lines=(f"z·w = {_cstr(pr_c)}", f"|zw| = {fmt(e['r_prod'], 3)}, arg = {fmt(e['theta_prod'], 3)} deg"),
        practice=(Practice("What is the modulus |z·w|?", fmt(e["r_prod"], 3), "Multiply |z| and |w|."),),
        application="2D rotations in graphics, AC impedance phasors and signal phase shifts.")


COMPLEX_ARITHMETIC = Capability(
    id="em.complex_analysis.polar_multiplication", domain="engineering_math", category=CAT,
    title="Complex plane, polar form and multiplication",
    summary="Convert complex numbers to polar form and see multiplication as scaling plus rotation.",
    objectives=("Convert between Cartesian and polar form", "Multiply complex numbers geometrically",
                "Verify |zw| = |z||w|"),
    topics=("Complex numbers and the complex plane", "Polar representation", "Complex multiplication"),
    params=(p_vector("z", [1.5, 1.0], -3, 3, 2, 2, "First complex number (Re, Im)"),
            p_vector("w", [0.8, 1.2], -3, 3, 2, 2, "Second complex number (Re, Im)")),
    examples=({}, {"z": [2.0, 0.0], "w": [0.0, 1.5]}, {"z": [-1.0, 1.5], "w": [1.0, -1.0]}),
    invalid_examples=({"z": [1.0]}, {"w": [0.0, 0.0]}),
    assumptions=("Nonzero complex numbers",),
    limitations=("2D plane display only",),
    compute=_mul_compute, oracle=_mul_oracle, teach=_mul_teach,
    oracle_method="Cartesian expansion (ac - bd) + i(ad + bc) and modulus product identity",
    result_kind="exact", difficulty="introductory",
    cross_check=lambda p: _nz_complex(p["z"], p["w"]), visual_family="vector_plot")


def _nz_complex(z, w):
    if math.hypot(*z) < 1e-6 or math.hypot(*w) < 1e-6:
        raise ValueError("z and w must be nonzero")


# ============================================================================ Euler's formula


def _euler_compute(p):
    th = p["theta"]
    chk = ca.euler_formula_check([th])
    ser = ca.exp_taylor_partial_sums(1j * th, n_terms=p["terms"])
    pts = [_cpair(complex(z)) for z in ser["partial_sums"]]
    return {"theta": th, "cos_t": math.cos(th), "sin_t": math.sin(th), "limit": _cpair(ser["limit"]),
            "partial_sums": pts, "errors": ser["errors"].tolist(), "final_error": float(ser["errors"][-1]),
            "unit_err": chk["unit_modulus_error"], "formula_err": chk["max_error"]}


def _euler_oracle(p, e):
    th = p["theta"]
    return [all_close("limit_matches_cos_sin", e["limit"], [math.cos(th), math.sin(th)], tol=1e-9,
                      method="cos(theta) + i sin(theta)"),
            close("unit_modulus", math.hypot(*e["limit"]), 1.0, tol=1e-9, method="|e^(i theta)| = 1"),
            close("euler_check_exact", e["formula_err"], 0.0, tol=1e-9, method="max |e^(i theta) - (cos + i sin)|"),
            holds("taylor_converges", e["final_error"] < 1e-3, f"final series error {e['final_error']:.2e}", "series convergence")]


def _euler_teach(p, e):
    pts = [tuple(pt) for pt in e["partial_sums"]]
    xs = [pt[0] for pt in pts] + [-1.1, 1.1]
    ys = [pt[1] for pt in pts] + [-1.1, 1.1]
    mover = Mover("spiral", tuple((float(k), pt) for k, pt in enumerate(pts)), role="highlight", label="S_k")
    view = PlotView(
        title="Taylor polygon of e^(i theta) spirals onto the unit circle",
        x_range=padded_range(xs, 0.15), y_range=padded_range(ys, 0.15), equal_aspect=True,
        x_label="Re", y_label="Im",
        curves=(Curve("circle", parametric="cos(t); sin(t)", t_range=(0.0, 2 * math.pi), role="tertiary", label="|z|=1"),
                Curve("poly", points=tuple(pts), role="primary", label="partial sums")),
        markers=(Marker("lim", tuple(e["limit"]), role="highlight", label="e^(i theta)"),),
        movers=(mover,),
        beats=(Beat(f"Sum the Taylor series of e^(i theta) at theta = {fmt(p['theta'], 3)} radians.", show=("circle", "poly"),
                    step="e^(i theta) = sum (i theta)^k / k!"),
               Beat("Each term turns ninety degrees from the last and shrinks by factorial division.",
                    show=("spiral",), animate=("spiral", 0, len(pts) - 1), step="each step turns 90 deg"),
               Beat(f"It converges to ({fmt(e['cos_t'], 4)}, {fmt(e['sin_t'], 4)}), on the unit circle, with error {fmt(e['final_error'], 2)}.",
                    show=("lim",), step="e^(i theta) = cos theta + i sin theta")),
        panel_title="Euler's formula", evidence=("limit", "final_error", "cos_t", "sin_t"))
    return Teaching(
        hook="How can an exponential function trace out a circle instead of blowing up?",
        intuition="In the Taylor series of e^(i theta), each next term multiplies by i theta / k: turning 90 degrees and shrinking until the polygonal spiral lands on the unit circle.",
        steps=(Step("e^z = 1 + z + z^2/2! + z^3/3! + ...", "Power series definition of the complex exponential."),
               Step("set z = i theta: even powers give cos theta, odd give i sin theta", "Split real and imaginary terms."),
               Step("e^(i theta) = cos theta + i sin theta", "Euler's identity connects exponentials and rotations.")),
        visuals=(view,),
        takeaway="Euler's formula turns pure imaginary exponentials into unit-circle rotations cos(theta) + i sin(theta).",
        misconception=("e^(i pi) = -1 is a mysterious coincidence",
                       "it is simply half a full turn (theta = pi) along the unit circle e^(i theta)"),
        result_lines=(f"e^(i·{fmt(p['theta'], 3)}) = {_cstr(complex(*e['limit']), 4)}",
                      f"Taylor error after {p['terms']} terms = {fmt(e['final_error'], 2)}"),
        practice=(Practice(f"What is the modulus |e^(i·{fmt(p['theta'], 3)})|?", "1",
                           "cos^2 + sin^2 equals 1 for every real theta."),),
        application="Fourier transforms, quantum phase factors and AC phasor analysis.")


EULERS_FORMULA = Capability(
    id="em.complex_analysis.eulers_formula", domain="engineering_math", category=CAT,
    title="Euler's formula from the exponential series",
    summary="Watch the Taylor partial sums of e^(i theta) turn 90 degrees per step and spiral onto the unit circle.",
    objectives=("Interpret e^(i theta) as a point on the unit circle", "Connect the Taylor series to cos and sin",
                "Observe factorial convergence"),
    topics=("Euler's formula",),
    params=(p_float("theta", 2.1, 0.4, 3.14159, "Angle theta (radians)"),
            p_int("terms", 12, 8, 18, "Number of Taylor terms")),
    examples=({}, {"theta": 3.14159, "terms": 15}, {"theta": 1.0, "terms": 10}),
    invalid_examples=({"theta": 5.0}, {"terms": 3}),
    assumptions=("Real angle theta in [0.4, pi]",),
    limitations=("First 18 terms cover angles up to pi accurately",),
    compute=_euler_compute, oracle=_euler_oracle, teach=_euler_teach,
    oracle_method="Exact cos/sin evaluation and unit modulus identity",
    result_kind="exact", difficulty="introductory",
    prerequisites=("em.complex_analysis.polar_multiplication",), visual_family="plot")


# ============================================================================ roots of unity


def _roots_compute(p):
    r = ca.roots_of_unity(p["n"])
    pts = [_cpair(complex(z)) for z in r["roots"]]
    w0 = complex(r["roots"][1]) if p["n"] > 1 else 1 + 0j
    dm = ca.de_moivre_power(w0, p["n"])
    return {"n": p["n"], "roots": pts, "angles_deg": [math.degrees(a) for a in r["angles"]],
            "sum": _cpair(r["sum"]), "max_pow_err": r["max_power_error"], "full_turn_deg": 360.0,
            "w1": _cpair(w0), "w1_pow_n": _cpair(dm["power"]), "path": [_cpair(complex(z)) for z in dm["path"]]}


def _roots_oracle(p, e):
    exact = [[z.real, z.imag] for z in ref.roots_of_unity_closed(p["n"])]
    return [all_close("roots_match_closed_form", e["roots"], exact, tol=1e-9, method="e^(2 pi i k / n)"),
            all_close("roots_sum_to_zero", e["sum"], [0.0, 0.0], tol=1e-9, method="sum of roots = 0"),
            close("max_power_residual", e["max_pow_err"], 0.0, tol=1e-9, method="max |z^n - 1|")]


def _roots_teach(p, e):
    n = p["n"]
    pts = [tuple(pt) for pt in e["roots"]]
    poly = tuple(pts) + (pts[0],)
    marks = tuple(Marker(f"r{k}", pt, role="highlight" if k == 1 else "primary", label=f"w^{k}") for k, pt in enumerate(pts))
    view = PlotView(
        title=f"The {n}th roots of unity form a regular {n}-gon", x_range=(-1.35, 1.35), y_range=(-1.35, 1.35),
        equal_aspect=True, x_label="Re", y_label="Im",
        curves=(Curve("circle", parametric="cos(t); sin(t)", t_range=(0.0, 2 * math.pi), role="tertiary", label="|z|=1"),
                Curve("ngon", points=poly, role="secondary", label=f"{n}-gon")),
        markers=marks,
        beats=(Beat(f"Solve z^{n} = 1 in the complex plane: there are {n} equally spaced roots on the unit circle.",
                    show=("circle",) + tuple(m.id for m in marks), step=f"z_k = e^(2 pi i k / {n})"),
               Beat(f"Joining them draws a regular {n}-gon; the first generator sits at {fmt(e['angles_deg'][1], 2)} degrees, and their vectors sum to zero.",
                    show=("ngon",), step=f"angle step = {fmt(360.0 / n, 2)} deg")),
        panel_title="Roots of unity", evidence=("roots", "angles_deg", "sum"))
    return Teaching(
        hook="In real numbers, x^4 = 1 has only two roots. Where do the other two hide?",
        intuition="Raising to power n multiplies angles by n; any angle that is a multiple of 360/n degrees wraps cleanly back to 1.",
        steps=(Step("z^n = 1 = e^(i · 2 pi k) -> z_k = e^(2 pi i k / n)", "Equally spaced angles around the unit circle."),
               Step("De Moivre: (cos t + i sin t)^n = cos(nt) + i sin(nt)", "Powers advance around the circle."),
               Step("sum_{k=0}^{n-1} z_k = 0 for n at least 2", "Symmetric polygon vectors cancel.")),
        visuals=(view,),
        takeaway="The n-th roots of unity are the vertices of a regular n-gon on the unit circle, spaced by 2 pi / n.",
        misconception=("roots of unity are found only for even n",
                       "every integer n has exactly n complex roots of unity spaced evenly around |z| = 1"),
        result_lines=(f"{n} roots spaced by {fmt(360.0 / n, 2)} deg", f"sum of all roots = {_cstr(complex(*e['sum']))}"),
        practice=(Practice(f"What is the angle in degrees of the first non-1 {n}th root of unity?",
                           fmt(e["angles_deg"][1], 2), "Divide 360 by n."),),
        application="The DFT matrix, FFT twiddle factors and cyclotomic error-correcting codes.")


ROOTS_OF_UNITY = Capability(
    id="em.complex_analysis.roots_of_unity", domain="engineering_math", category=CAT,
    title="Roots of unity and De Moivre's theorem",
    summary="Place all n solutions of z^n = 1 on the unit circle and verify De Moivre powers and zero sum.",
    objectives=("Find all n-th roots of unity", "Interpret powers via De Moivre's formula", "Verify the zero-sum symmetry"),
    topics=("Roots of unity",),
    params=(p_int("n", 6, 3, 12, "Order n of z^n = 1"),),
    examples=({"n": 6}, {"n": 4}, {"n": 8}, {"n": 5}),
    invalid_examples=({"n": 1}, {"n": 20}),
    assumptions=("Integer n from 3 to 12",),
    limitations=("Unit-circle roots z^n = 1",),
    compute=_roots_compute, oracle=_roots_oracle, teach=_roots_teach,
    oracle_method="Closed-form e^(2 pi i k / n), sum = 0 and |z^n - 1| = 0",
    result_kind="exact", difficulty="introductory",
    prerequisites=("em.complex_analysis.eulers_formula",), visual_family="plot")


# ============================================================================ analytic functions & Cauchy-Riemann


CAUCHY_FUNCS = {
    "z_squared": ("z**2", "z^2", True),
    "exp_z": ("exp(z)", "e^z", True),
    "conjugate": ("conj(z)", "conj(z)", False),
    "mod_sq": ("re(z)**2 + im(z)**2", "|z|^2", False),
}


def _cr_compute(p):
    expr, disp, expected_hol = CAUCHY_FUNCS[p["function"]]
    z0 = complex(p["z0"][0], p["z0"][1])
    cr = ca.cauchy_riemann(expr, z0)
    angles = np.linspace(0.0, 2 * math.pi, 9)[:-1]
    dq = ca.directional_difference_quotients(expr, z0, angles)
    dq_off = ca.directional_difference_quotients(expr, z0 + 0.3 + 0.2j, angles)
    verdict = ca.analyticity_verdict(expr, [z0, z0 + 0.3 + 0.2j, z0 - 0.2 + 0.4j])
    return {"expr": expr, "disp": disp, "z0": _cpair(z0),
            "ux": cr["u_x"], "uy": cr["u_y"], "vx": cr["v_x"], "vy": cr["v_y"],
            "r1": cr["residual_1"], "r2": cr["residual_2"], "cr_ok": cr["satisfied"],
            "cr_everywhere": verdict["cr_everywhere_sampled"],
            "quotients": [_cpair(complex(q)) for q in dq["quotients"]],
            "spread": dq["spread"], "off_spread": dq_off["spread"],
            "angles_deg": [math.degrees(a) for a in dq["angles"]],
            "deriv": _cpair(cr["derivative"]) if cr["derivative"] is not None else [0.0, 0.0]}


def _cr_oracle(p, e):
    expr, _, expected_hol = CAUCHY_FUNCS[p["function"]]
    x0, y0 = e["z0"]
    if expected_hol:
        x, y, z = sp.Symbol("x", real=True), sp.Symbol("y", real=True), sp.Symbol("z")
        sym_f = sp.sympify(expr).subs(z, x + sp.I * y)
        u, v = sp.re(sym_f), sp.im(sym_f)
        r1, r2 = ref.cauchy_riemann_symbolic(u, v, x, y, x0, y0)
        return [close("cr_ux_eq_vy_sympy", abs(r1), 0.0, tol=1e-9, method="SymPy partial derivatives u_x - v_y"),
                close("cr_uy_eq_neg_vx_sympy", abs(r2), 0.0, tol=1e-9, method="SymPy partial derivatives u_y + v_x"),
                holds("directional_quotients_agree", e["spread"] < 1e-6,
                      f"spread across 8 angles = {e['spread']:.2e}", "direction-independent derivative")]
    return [holds("not_analytic_everywhere", not e["cr_everywhere"],
                  "CR fails away from isolated points", "Cauchy-Riemann necessary condition"),
            holds("quotients_depend_on_direction", max(e["spread"], e["off_spread"]) > 0.1 or not e["cr_ok"],
                  f"directional spread = {max(e['spread'], e['off_spread']):.3f}", "non-holomorphic spread")]


def _cr_teach(p, e):
    qs = [tuple(pt) for pt in e["quotients"]]
    xs = [pt[0] for pt in qs] + [0.0]
    ys = [pt[1] for pt in qs] + [0.0]
    marks = tuple(Marker(f"q{k}", pt, role="highlight" if k == 0 else "primary", label=f"{int(round(e['angles_deg'][k]))}d" if k in (0, 2) else "")
                  for k, pt in enumerate(qs))
    view = PlotView(
        title=f"Directional difference quotients of {e['disp']}",
        x_range=padded_range(xs, 0.25, min_span=1.0), y_range=padded_range(ys, 0.25, min_span=1.0),
        equal_aspect=True, x_label="Re(q)", y_label="Im(q)", markers=marks,
        beats=(Beat(f"Approach z0 = {_cstr(complex(*e['z0']))} from eight directions around the circle.",
                    show=tuple(m.id for m in marks), step=f"spread = {fmt(e['spread'], 3)}"),
               Beat(f"All eight quotients collapse to one derivative {_cstr(complex(*e['deriv']))}, and Cauchy-Riemann holds."
                    if e["cr_everywhere"] else
                    f"The quotients scatter with spread {fmt(e['spread'], 3)}: the limit depends on direction, so {e['disp']} is not analytic.",
                    step="analytic (CR holds)" if e["cr_everywhere"] else "not analytic")),
        panel_title="Cauchy-Riemann check", evidence=("ux", "vy", "uy", "vx", "spread"))
    table = TableView(
        title="Partial derivatives at z0", headers=("partial", "value"),
        rows=(("u_x", fmt(e["ux"], 4)), ("v_y", fmt(e["vy"], 4)),
              ("u_y", fmt(e["uy"], 4)), ("-v_x", fmt(-e["vx"], 4))),
        beats=(Beat("Cauchy-Riemann requires u_x = v_y and u_y = -v_x across an open neighborhood."),),
        evidence=("ux", "vy", "uy", "vx"))
    return Teaching(
        hook="In 1D, a limit only comes from left or right. In 2D you can approach from any angle—what does that force on f(z)?",
        intuition="Requiring the difference quotient to agree along the real axis and the imaginary axis locks u and v together via Cauchy-Riemann.",
        steps=(Step("f'(z) = lim (f(z + dz) - f(z)) / dz, independent of direction", "Complex differentiability."),
               Step("u_x = v_y  and  u_y = -v_x", "Cauchy-Riemann equations match dx and i dy."),
               Step("analytic = differentiable on an open neighborhood", "Checking one point is not enough (e.g. |z|^2 at 0).")),
        visuals=(view, table),
        takeaway="Complex differentiability forces the Cauchy-Riemann equations and makes all directional difference quotients agree.",
        misconception=("if Cauchy-Riemann holds at z0 = 0, the function is analytic at 0",
                       "|z|^2 satisfies Cauchy-Riemann at 0 alone, yet is differentiable nowhere else"),
        result_lines=(f"u_x={fmt(e['ux'], 3)}, v_y={fmt(e['vy'], 3)}, spread={fmt(e['spread'], 3)}",
                      f"verdict: {'analytic on neighborhood' if e['cr_everywhere'] else 'not analytic'}"),
        practice=(Practice(f"For {e['disp']} around {_cstr(complex(*e['z0']))}, do Cauchy-Riemann equations hold on the neighborhood?",
                           "yes" if e["cr_everywhere"] else "no", "Check u_x = v_y and u_y = -v_x at nearby points."),),
        application="2D potential fluid flow, harmonic conjugate construction and electrostatics.")


ANALYTIC_CAUCHY_RIEMANN = Capability(
    id="em.complex_analysis.analytic_cauchy_riemann", domain="engineering_math", category=CAT,
    title="Complex differentiation, analyticity and Cauchy-Riemann",
    summary="Test directional difference quotients and the Cauchy-Riemann equations on analytic vs non-analytic functions.",
    objectives=("Compare directional difference quotients", "Check u_x = v_y and u_y = -v_x",
                "Distinguish pointwise CR from analyticity"),
    topics=("Complex functions", "Analytic functions", "Cauchy-Riemann equations", "Complex differentiation"),
    params=(p_choice("function", "z_squared", tuple(CAUCHY_FUNCS), "Complex function f(z)"),
            p_vector("z0", [1.0, 0.5], -2, 2, 2, 2, "Test point (x0, y0)")),
    examples=({}, {"function": "conjugate", "z0": [1.0, 0.5]}, {"function": "mod_sq", "z0": [0.0, 0.0]},
              {"function": "exp_z", "z0": [0.5, -0.5]}),
    invalid_examples=({"function": "abs_z"}, {"z0": [1.0]}),
    assumptions=("Smooth real/imaginary parts",),
    limitations=("Four preset complex functions",),
    compute=_cr_compute, oracle=_cr_oracle, teach=_cr_teach,
    oracle_method="SymPy symbolic Cauchy-Riemann partials and 8-direction difference-quotient spread",
    result_kind="exact", difficulty="intermediate",
    prerequisites=("em.complex_analysis.polar_multiplication",), visual_family="plot")


# ============================================================================ conformal mappings


CONF_MAPS = {
    "square": ("z**2", "z^2", (0.4, 1.6), (-0.6, 0.6)),
    "exp": ("exp(z)", "e^z", (-0.5, 0.8), (-1.0, 1.0)),
    "inversion": ("1/z", "1/z", (0.5, 1.8), (-0.6, 0.6)),
}


def _conf_compute(p):
    expr, disp, rx, ry = CONF_MAPS[p["map"]]
    g = ca.conformal_grid_image(expr, rx, ry, n_lines=5, n_points=41)
    h_curves = [[_cpair(complex(w)) for w in row["w"]] for row in g["horizontal"]]
    v_curves = [[_cpair(complex(w)) for w in col["w"]] for col in g["vertical"]]
    reg = [c for c in g["crossings"] if c["status"] == "regular"]
    mid = reg[len(reg) // 2]
    return {"disp": disp, "h_curves": h_curves, "v_curves": v_curves,
            "max_angle_err": g["max_angle_error_deg"], "mid_angle": mid["angle_deg"],
            "mid_stretch": mid["stretch"], "n_reg": len(reg)}


def _conf_oracle(p, e):
    return [holds("right_angles_preserved", e["max_angle_err"] < 1e-3,
                  f"max angle error {e['max_angle_err']:.2e} deg across {e['n_reg']} crossings",
                  "conformal orthogonality at crossings")]


def _conf_teach(p, e):
    all_pts = [pt for c in e["h_curves"] + e["v_curves"] for pt in c]
    xr = padded_range([pt[0] for pt in all_pts], 0.1)
    yr = padded_range([pt[1] for pt in all_pts], 0.1)
    hc = tuple(Curve(f"h{i}", points=tuple(map(tuple, c)), role="primary") for i, c in enumerate(e["h_curves"]))
    vc = tuple(Curve(f"v{i}", points=tuple(map(tuple, c)), role="secondary") for i, c in enumerate(e["v_curves"]))
    view = PlotView(
        title=f"Conformal image of an orthogonal grid under w = {e['disp']}",
        x_range=xr, y_range=yr, equal_aspect=True, x_label="Re(w)", y_label="Im(w)",
        curves=hc + vc,
        beats=(Beat(f"Take horizontal and vertical grid lines meeting at 90 degrees and map them by w = {e['disp']}.",
                    show=tuple(c.id for c in hc), step="horizontal grid lines"),
               Beat(f"Now overlay the mapped vertical lines: every crossing still meets at {fmt(e['mid_angle'], 3)} degrees (max error {fmt(e['max_angle_err'], 2)} deg).",
                    show=tuple(c.id for c in vc), step=f"local stretch = {fmt(e['mid_stretch'], 3)}")),
        panel_title="Conformal grid", evidence=("mid_angle", "max_angle_err", "mid_stretch"))
    return Teaching(
        hook="Maps of the Earth bend straight lines into curves—yet good navigation maps keep compass angles true. How?",
        intuition="Wherever an analytic function has nonzero derivative, locally it just scales by |f'(z)| and rotates by arg f'(z), preserving every angle.",
        steps=(Step("dw approx f'(z0) dz when f'(z0) != 0", "Locally a scaled rotation."),
               Step("orthogonal curves map to orthogonal curves", "Angles between tangents stay 90 degrees."),
               Step("local length scale = |f'(z0)|", "Area scales by |f'(z0)|^2.")),
        visuals=(view,),
        takeaway="Analytic maps with nonzero derivative are conformal: they preserve crossing angles everywhere.",
        misconception=("conformal maps preserve lengths and areas too",
                       "they preserve angles locally, while stretching lengths by |f'(z)| from place to place"),
        result_lines=(f"crossing angle = {fmt(e['mid_angle'], 3)} deg", f"max angle error = {fmt(e['max_angle_err'], 2)} deg"),
        practice=(Practice("What angle do the mapped grid curves make at every regular crossing?", "90 degrees",
                           "Analytic functions with f'(z) != 0 preserve right angles."),),
        application="Aerofoil Joukowsky transforms, electrostatics boundary mapping and Mercator cartography.")


CONFORMAL_MAPPINGS = Capability(
    id="em.complex_analysis.conformal_mappings", domain="engineering_math", category=CAT,
    title="Conformal mappings",
    summary="Map an orthogonal Cartesian grid through analytic functions and verify angle preservation.",
    objectives=("Visualize mapped grid lines", "Verify 90-degree crossings under analytic maps", "Relate |f'(z)| to stretch"),
    topics=("Conformal mappings",),
    params=(p_choice("map", "square", tuple(CONF_MAPS), "Analytic mapping"),),
    examples=({"map": "square"}, {"map": "exp"}, {"map": "inversion"}),
    invalid_examples=({"map": "conjugate"},),
    assumptions=("Domain avoids critical points where f'(z) = 0 or poles",),
    limitations=("5x5 grid lines on preset domains",),
    compute=_conf_compute, oracle=_conf_oracle, teach=_conf_teach,
    oracle_method="Tangent-ratio orthogonality check across all regular grid crossings",
    result_kind="numerical", difficulty="intermediate",
    prerequisites=("em.complex_analysis.analytic_cauchy_riemann",), visual_family="plot")


# ============================================================================ contour integration


CONTOUR_CASES = {
    "pole_inside": ("1 / (z - 0.5)", "1 / (z - 0.5)", 0.0, 1.5, "1 / (z - 1/2)"),
    "analytic_poly": ("z**2 + 2*z", "z^2 + 2z", 0.0, 1.5, "z**2 + 2*z"),
    "pole_outside": ("1 / (z - 2.5)", "1 / (z - 2.5)", 0.0, 1.5, "1 / (z - 5/2)"),
}


def _cont_compute(p):
    expr, disp, c_re, r, sym_s = CONTOUR_CASES[p["integrand"]]
    rad = p["radius"]
    ci = ca.contour_integral_circle(expr, center=complex(c_re, 0.0), radius=rad, n=512)
    sq = [complex(-rad, -rad), complex(rad, -rad), complex(rad, rad), complex(-rad, rad)]
    pg = ca.contour_integral_polygon(expr, sq, n_per_edge=48)
    pole_pos = 0.5 if p["integrand"] == "pole_inside" else (2.5 if p["integrand"] == "pole_outside" else 0.0)
    return {"expr": expr, "disp": disp, "sym_s": sym_s, "radius": rad, "pole_pos": pole_pos,
            "circle_int": _cpair(ci["integral"]), "poly_int": _cpair(pg["integral"]),
            "gap": ci["convergence_gap"], "circle_abs": abs(ci["integral"]), "poly_abs": abs(pg["integral"])}


def _cont_oracle(p, e):
    expr, _, _, _, sym_s = CONTOUR_CASES[p["integrand"]]
    z = sp.Symbol("z")
    rad = p["radius"]
    if p["integrand"] == "pole_inside":
        exact = ref.cauchy_integral_formula(sp.Integer(1), z, sp.Rational(1, 2), 0)
    else:
        exact = 0j
    return [all_close("circle_matches_cauchy", e["circle_int"], [exact.real, exact.imag], tol=1e-7,
                      method="Cauchy integral theorem / formula"),
            all_close("polygon_matches_circle", e["poly_int"], e["circle_int"], tol=1e-6,
                      method="contour deformation invariance (square vs circle)")]


def _cont_teach(p, e):
    r = p["radius"]
    sq = ((-r, -r), (r, -r), (r, r), (-r, r), (-r, -r))
    marks = (Marker("pole", (0.5, 0.0) if p["integrand"] == "pole_inside" else (2.5, 0.0), role="danger", label="pole"),) \
        if p["integrand"] != "analytic_poly" else ()
    view = PlotView(
        title=f"Contour integral of {e['disp']} around |z| = {fmt(r)}",
        x_range=(-r - 1.2, r + 1.2), y_range=(-r - 0.8, r + 0.8), equal_aspect=True,
        x_label="Re(z)", y_label="Im(z)",
        curves=(Curve("circle", parametric=f"{r!r}*cos(t); {r!r}*sin(t)", t_range=(0.0, 2 * math.pi),
                      role="highlight", label=f"|z|={fmt(r)}"),
                Curve("square", points=sq, role="secondary", label="square contour")),
        markers=marks,
        beats=(Beat(f"Integrate {e['disp']} counterclockwise around the circle |z| = {fmt(r)} and around a square.",
                    show=("circle", "square") + tuple(m.id for m in marks)),
               Beat(f"Circle integral = {_cstr(complex(*e['circle_int']), 4)}; square integral = {_cstr(complex(*e['poly_int']), 4)}.",
                    step=f"I = {_cstr(complex(*e['circle_int']), 4)}")),
        panel_title="Path deformation", evidence=("circle_int", "poly_int"))
    return Teaching(
        hook="Change a closed loop from a circle to a jagged square—why doesn't the complex integral change at all?",
        intuition="By Cauchy's theorem, integrals around analytic regions vanish, so any two loops enclosing the same poles give the exact same answer.",
        steps=(Step("Cauchy's theorem: analytic inside & on C -> int_C f(z) dz = 0", "No enclosed poles means zero integral."),
               Step("Cauchy formula: int_C g(z)/(z - a) dz = 2 pi i g(a)", "Enclosed simple pole gives 2 pi i."),
               Step("deforming C without crossing singularities keeps int_C f dz fixed", "Circle and square match.")),
        visuals=(view,),
        takeaway="Complex contour integrals are invariant under continuous contour deformation that avoids singularities.",
        misconception=("contour integrals depend on the exact shape and length of the loop",
                       "for analytic functions, only which singularities lie inside the loop matters"),
        result_lines=(f"circle integral = {_cstr(complex(*e['circle_int']), 4)}",
                      f"square integral = {_cstr(complex(*e['poly_int']), 4)}"),
        practice=(Practice("What is |int_C f(z) dz| around the circle?", fmt(e["circle_abs"], 4),
                           "Compute modulus of the integral (2 pi if pole enclosed, 0 otherwise)."),),
        application="Evaluating real improper integrals, inverse Laplace Bromwich contours and Nyquist stability.")


CONTOUR_INTEGRATION = Capability(
    id="em.complex_analysis.contour_integration", domain="engineering_math", category=CAT,
    title="Contour integration and Cauchy's theorem",
    summary="Compare circle and square contour integrals to demonstrate Cauchy's theorem and deformation invariance.",
    objectives=("Evaluate contour integrals numerically", "Apply Cauchy's theorem and integral formula",
                "Verify contour deformation invariance"),
    topics=("Contour integration",),
    params=(p_choice("integrand", "pole_inside", tuple(CONTOUR_CASES), "Integrand"),
            p_float("radius", 1.5, 1.0, 2.0, "Circle / half-square radius")),
    examples=({}, {"integrand": "analytic_poly", "radius": 1.5}, {"integrand": "pole_outside", "radius": 1.2}),
    invalid_examples=({"integrand": "pole_inside", "radius": 0.5}, {"radius": 4.0}),
    assumptions=("Counterclockwise simple closed contours avoiding poles",),
    limitations=("Three preset integrands with fixed pole positions",),
    compute=_cont_compute, oracle=_cont_oracle, teach=_cont_teach,
    oracle_method="Cauchy integral formula and circle-vs-polygon deformation invariance",
    result_kind="numerical", difficulty="intermediate",
    prerequisites=("em.complex_analysis.analytic_cauchy_riemann",),
    cross_check=lambda p: _off_pole(p["integrand"], p["radius"]), visual_family="plot")


def _off_pole(kind: str, r: float):
    if kind == "pole_inside" and abs(r - 0.5) < 0.2:
        raise ValueError("radius must stay clear of pole at z = 0.5")


# ============================================================================ singularities & residue theorem


RES_CASES = {
    "two_poles": ("1 / (z**2 - 1)", "1 / (z^2 - 1)", (-1.0, 1.0)),
    "double_pole": ("(z + 1) / ((z - 0.5)**2 * (z + 2))", "(z+1) / ((z-0.5)^2 (z+2))", (0.5, -2.0)),
    "essential_exp": ("exp(1/z)", "exp(1/z)", (0.0,)),
}


def _res_compute(p):
    expr, disp, poles = RES_CASES[p["function"]]
    R = p["radius"]
    rt = ca.residue_theorem(expr, poles, center=0.0, radius=R)
    classes = []
    sym_res = []
    for s in poles:
        info = ca.classify_singularity(expr, s)
        classes.append({"z": s, "kind": info["kind"], "order": info["order"]})
        if info["kind"] != "essential":
            sym_res.append(_cpair(ca.residue_symbolic(expr, s)["residue"]))
        else:
            sym_res.append(_cpair(ca.residue_numeric(expr, s, radius=0.3)["residue"]))
    return {"expr": expr, "disp": disp, "radius": R, "poles": list(poles),
            "classes": classes, "sym_residues": sym_res,
            "rows": [{"z": float(r["z"].real), "winding": r["winding_number"], "res": _cpair(r["residue"])} for r in rt["rows"]],
            "contour_int": _cpair(rt["contour_integral"]), "predicted": _cpair(rt["predicted"]),
            "diff": rt["difference"], "enclosed": [r["winding_number"] for r in rt["rows"]]}


def _res_oracle(p, e):
    expr, _, poles = RES_CASES[p["function"]]
    z = sp.Symbol("z")
    sym_expr = sp.nsimplify(sp.sympify(expr), rational=True)
    checks = [close("residue_theorem_matches", e["diff"], 0.0, tol=1e-6,
                    method="contour integral equals 2 pi i * sum(inside residues)")]
    for k, s in enumerate(poles):
        if e["classes"][k]["kind"] != "essential":
            r_ref = ref.residue(sym_expr, z, sp.nsimplify(s, rational=True))
            checks.append(all_close(f"residue_pole_{k}", e["sym_residues"][k], [r_ref.real, r_ref.imag], tol=1e-8,
                                    method="SymPy residue"))
            ord_ref = ref.rational_pole_order(sym_expr, z, sp.nsimplify(s, rational=True))
            checks.append(holds(f"pole_order_{k}", e["classes"][k]["order"] == ord_ref,
                                f"order {e['classes'][k]['order']} == {ord_ref}", "Laurent order"))
    return checks


def _res_teach(p, e):
    R = p["radius"]
    marks = tuple(Marker(f"s{i}", (r["z"], 0.0), role="highlight" if r["winding"] else "tertiary",
                         label=f"z={fmt(r['z'])}") for i, r in enumerate(e["rows"]))
    view = PlotView(
        title=f"Residue theorem for {e['disp']} on |z| = {fmt(R)}",
        x_range=(-R - 1.4, R + 1.4), y_range=(-R - 0.6, R + 0.6), equal_aspect=True,
        x_label="Re(z)", y_label="Im(z)",
        curves=(Curve("loop", parametric=f"{R!r}*cos(t); {R!r}*sin(t)", t_range=(0.0, 2 * math.pi),
                      role="primary", label=f"|z|={fmt(R)}"),),
        markers=marks,
        beats=(Beat(f"Classify each singularity of {e['disp']} and check which lie inside |z| = {fmt(R)}.",
                    show=("loop",) + tuple(m.id for m in marks)),
               Beat(f"2 pi i times the enclosed residues gives {_cstr(complex(*e['predicted']), 4)}, matching the contour integral {_cstr(complex(*e['contour_int']), 4)}.",
                    step=f"integral = {_cstr(complex(*e['contour_int']), 4)}")),
        panel_title="Residue theorem", evidence=("contour_int", "predicted", "diff"))
    t_rows = tuple((fmt(e["rows"][i]["z"], 2), f"{e['classes'][i]['kind']} ({e['classes'][i]['order']})",
                    "in" if e["rows"][i]["winding"] else "out", _cstr(complex(*e["rows"][i]["res"]), 4))
                   for i in range(len(e["rows"])))
    table = TableView(title="Singularities and residues", headers=("z0", "type (order)", "inside", "residue"),
                      rows=t_rows, beats=(Beat("Only singularities enclosed by the contour contribute to the integral."),),
                      evidence=("rows",))
    return Teaching(
        hook="Why can a single Laurent coefficient solve an entire loop integral without parameterizing a curve?",
        intuition="Every z^k except z^(-1) has an antiderivative and integrates to zero around a closed loop; only the 1/(z - z0) residue survives.",
        steps=(Step("Laurent series around z0: sum a_k (z - z0)^k; residue = a_{-1}", "Classify removable, pole of order m, or essential."),
               Step("simple pole: Res = lim (z - z0) f(z)", "Higher order m uses (m-1)th derivative."),
               Step("int_C f dz = 2 pi i * sum_{inside} w(C, z_k) Res(f, z_k)", "Add enclosed residues.")),
        visuals=(view, table),
        takeaway="The residue theorem reduces contour integrals to 2 pi i times the sum of residues enclosed by the loop.",
        misconception=("every pole of f contributes to the integral",
                       "poles outside the contour have winding number zero and contribute nothing"),
        result_lines=(f"contour integral = {_cstr(complex(*e['contour_int']), 4)}",
                      f"2 pi i * sum(Res) = {_cstr(complex(*e['predicted']), 4)}"),
        practice=(Practice("How many listed singularities lie inside the contour?", str(sum(e["enclosed"])),
                           "Count those with |z0| below R."),),
        application="Real definite integrals via semicircle contours, inverse Laplace/Z-transforms and scattering poles.")


RESIDUES_THEOREM = Capability(
    id="em.complex_analysis.residues_and_theorem", domain="engineering_math", category=CAT,
    title="Singularities, residues and the residue theorem",
    summary="Classify poles and essential singularities, compute residues, and verify Cauchy's residue theorem.",
    objectives=("Classify removable, pole and essential singularities", "Compute symbolic and numeric residues",
                "Apply the residue theorem"),
    topics=("Singularities", "Residues", "Residue theorem"),
    params=(p_choice("function", "two_poles", tuple(RES_CASES), "Complex integrand"),
            p_float("radius", 1.5, 0.8, 2.5, "Contour radius |z| = R")),
    examples=({}, {"function": "double_pole", "radius": 1.2}, {"function": "essential_exp", "radius": 1.0}),
    invalid_examples=({"function": "two_poles", "radius": 1.0}, {"radius": 4.0}),
    assumptions=("Contour stays clear of singularities",),
    limitations=("Three preset integrands covering simple poles, double poles and essential singularity",),
    compute=_res_compute, oracle=_res_oracle, teach=_res_teach,
    oracle_method="SymPy symbolic residue and pole order vs numeric contour integration",
    result_kind="numerical", difficulty="intermediate",
    prerequisites=("em.complex_analysis.contour_integration",),
    cross_check=lambda p: _clear_poles(p["function"], p["radius"]), visual_family="plot")


def _clear_poles(kind: str, r: float):
    poles = RES_CASES[kind][2]
    if any(abs(abs(s) - r) < 0.15 for s in poles):
        raise ValueError("contour radius must stay at least 0.15 away from every singularity")


CAPABILITIES = (
    COMPLEX_ARITHMETIC, EULERS_FORMULA, ROOTS_OF_UNITY, ANALYTIC_CAUCHY_RIEMANN,
    CONFORMAL_MAPPINGS, CONTOUR_INTEGRATION, RESIDUES_THEOREM,
)

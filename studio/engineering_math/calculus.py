"""Multivariable calculus capabilities: thin teaching layers over ``studio.mathcore.calculus``.

No algorithm is implemented here. ``compute`` calls the engine (symbolic derivatives,
Newton solves, Gauss-Legendre quadrature), ``oracle`` re-derives the facts with the
independent references in ``studio.mathcore.reference.calculus_ref`` (30-digit numerical
differentiation, exact SymPy integration/solving, seeded Monte Carlo) or a closed form, and
``teach`` turns the verified numbers into beats and visuals.

Functions are chosen from small menus of named expressions so every lesson stays inside a
domain where the engine and the oracles are both well defined.
"""

from __future__ import annotations

import math

import numpy as np

from studio.advanced.capability import (
    Capability, Practice, Step, Teaching, all_close, close, fmt, holds, p_choice, p_float,
)
from studio.advanced.visuals import (
    Beat, BarsView, Curve, Field, HeatmapView, Marker, MatrixView, Mover, MovingVector, PlotView, Region,
    Segment, TableView, padded_range,
)
from studio.mathcore import calculus as calc
from studio.mathcore.reference import calculus_ref as ref

CAT = "multivariable_calculus"
XY = ("x", "y")

# Named scalar functions f(x, y): key -> (display, safe expression).
FUNCS: dict[str, tuple[str, str]] = {
    "bowl": ("x² + 2y²", "x**2 + 2*y**2"),
    "saddle": ("x² − y²", "x**2 - y**2"),
    "wave": ("sin x · cos y", "sin(x)*cos(y)"),
    "hill": ("exp(−(x² + y²)/2)", "exp(-(x**2 + y**2)/2)"),
    "ripple": ("x · exp(−x² − y²)", "x*exp(-x**2 - y**2)"),
}
SMOOTH = ("wave", "hill", "ripple", "log_bowl", "exp_cos")
FUNCS_T2 = {**{k: FUNCS[k] for k in ("wave", "hill", "ripple")},
            "log_bowl": ("ln(1 + x² + y²)", "log(1 + x**2 + y**2)"),
            "exp_cos": ("eˣ · cos y", "exp(x)*cos(y)")}


def _vec(v, d: int = 3) -> str:
    return "(" + ", ".join(fmt(x, d) for x in v) + ")"


def _pts(xs, ys) -> tuple[tuple[float, float], ...]:
    return tuple((float(a), float(b)) for a, b in zip(xs, ys))


def _poly(points) -> tuple[tuple[float, float], ...]:
    """Polygon vertices without consecutive or closing duplicates (validator requirement)."""
    out: list[tuple[float, float]] = []
    for q in points:
        q = (float(q[0]), float(q[1]))
        if not out or math.dist(out[-1], q) > 1e-9:
            out.append(q)
    while len(out) > 1 and math.dist(out[0], out[-1]) <= 1e-9:
        out.pop()
    return tuple(out)


def _finite_list(values) -> list[float]:
    return [float(v) for v in values if math.isfinite(float(v))]


# ============================================================================ functions & partials


def _partials_compute(p):
    f = FUNCS[p["function"]][1]
    pt = [p["x0"], p["y0"]]
    pd = calc.partial_derivatives(f, XY, pt)
    sx = calc.directional_derivative(f, pt, [1.0, 0.0], span=1.0, samples=21)
    sy = calc.directional_derivative(f, pt, [0.0, 1.0], span=1.0, samples=21)
    grid = calc.contour_grid(f, (p["x0"] - 1.5, p["x0"] + 1.5), (p["y0"] - 1.5, p["y0"] + 1.5), n=7, levels=3)
    return {"f0": pd["value"], "fx": pd["partial_values"]["x"], "fy": pd["partial_values"]["y"],
            "fx_expr": pd["partials"]["x"], "fy_expr": pd["partials"]["y"],
            "grid_x": grid["X"][0], "grid_y": grid["Y"][:, 0], "grid_z": grid["Z"],
            "slice_t": sx["slice_t"], "slice_x": sx["slice_values"], "slice_y": sy["slice_values"],
            "tan_x": sx["tangent_line"][[0, -1]], "tan_y": sy["tangent_line"][[0, -1]]}


def _partials_oracle(p, e):
    f = FUNCS[p["function"]][1]
    pt = (p["x0"], p["y0"])
    return [close("f_value", e["f0"], ref.mp_value(f, XY, pt), method="30-digit evaluation"),
            close("partial_x", e["fx"], ref.mp_partial(f, XY, pt, (1, 0)), tol=1e-9, method="mpmath numerical ∂/∂x"),
            close("partial_y", e["fy"], ref.mp_partial(f, XY, pt, (0, 1)), tol=1e-9, method="mpmath numerical ∂/∂y"),
            close("grid_corner", e["grid_z"][0][0], ref.mp_value(f, XY, (pt[0] - 1.5, pt[1] - 1.5)),
                  tol=1e-9, method="30-digit evaluation"),
            close("x_slice_end", e["slice_x"][-1], ref.mp_value(f, XY, (pt[0] + 1.0, pt[1])), tol=1e-9,
                  method="30-digit evaluation")]


def _partials_teach(p, e):
    disp = FUNCS[p["function"]][0]
    z = np.array(e["grid_z"])
    gx, gy = e["grid_x"], e["grid_y"]
    heat = HeatmapView(
        title=f"f(x, y) = {disp} sampled on a grid", values=tuple(tuple(r) for r in z[::-1]), digits=2,
        diverging=bool(z.min() < 0 < z.max()),
        row_labels=tuple(f"y={fmt(v, 3)}" for v in gy[::-1]), col_labels=tuple(f"x={fmt(v, 3)}" for v in gx),
        beats=(Beat(f"A function of two variables takes a point and returns one number. Here f is {disp}."),
               Beat("Each cell holds the output at one grid point; colour shows height, like a contour map."),
               Beat("Reading along a row keeps y fixed and lets only x change: that one-variable slice is what ∂f/∂x differentiates.",
                    step="row = slice with y fixed"),
               Beat("Reading down a column keeps x fixed instead, giving the slice for ∂f/∂y.",
                    step="column = slice with x fixed")),
        panel_title="A surface as a table", evidence=("grid_z",))
    t = e["slice_t"]
    s = float(t[-1])
    ys = [*e["slice_x"], *e["slice_y"], *e["tan_x"], *e["tan_y"]]
    view = PlotView(
        title="Two slices through the point, two slopes", x_range=(-1.2 * s, 1.2 * s), y_range=padded_range(ys),
        x_label="step t from the point", y_label="f",
        curves=(Curve("sx", points=_pts(t, e["slice_x"]), label="y fixed", role="primary"),
                Curve("sy", points=_pts(t, e["slice_y"]), label="x fixed", role="secondary")),
        segments=(Segment("tx", (-s, e["tan_x"][0]), (s, e["tan_x"][1]), role="highlight", arrow=False, label="slope fx"),
                  Segment("ty", (-s, e["tan_y"][0]), (s, e["tan_y"][1]), role="tertiary", arrow=False, label="slope fy")),
        markers=(Marker("p", (0.0, e["f0"]), role="highlight", label="f(p)"),),
        beats=(Beat(f"At the point {_vec((p['x0'], p['y0']))} the function equals {fmt(e['f0'])}.", show=("p",),
                    step=f"f(p) = {fmt(e['f0'])}"),
               Beat("Freeze y and walk along x: this curve is the x-slice.", show=("sx",)),
               Beat(f"Its slope at the point is the partial derivative with respect to x, {fmt(e['fx'])}.", show=("tx",),
                    step=f"∂f/∂x = {e['fx_expr']} = {fmt(e['fx'])}"),
               Beat("Now freeze x and walk along y.", show=("sy",)),
               Beat(f"That slice has slope {fmt(e['fy'])}: the partial derivative with respect to y.", show=("ty",),
                    step=f"∂f/∂y = {e['fy_expr']} = {fmt(e['fy'])}")),
        panel_title="Partial derivatives", evidence=("fx", "fy"))
    return Teaching(
        hook="A hiker on a hillside can walk east or north. Why would the steepness differ?",
        intuition="Slice the surface with a vertical plane: what is left is an ordinary curve with an ordinary slope.",
        steps=(Step("f: (x, y) ↦ z is a surface over the plane", "A function of two variables is a height over a map."),
               Step("∂f/∂x = lim [f(x+h, y) − f(x, y)] / h", "Hold y fixed and differentiate in x."),
               Step("∂f/∂y: hold x fixed, differentiate in y", "Each partial is the slope of one slice.")),
        visuals=(view, heat),
        takeaway="A partial derivative is an ordinary derivative of the slice obtained by freezing every other variable.",
        misconception=("∂f/∂x ignores y completely",
                       "y is held fixed, not removed: the value of ∂f/∂x usually depends on where y is frozen"),
        result_lines=(f"f(p) = {fmt(e['f0'])}", f"∂f/∂x = {fmt(e['fx'])}, ∂f/∂y = {fmt(e['fy'])}"),
        practice=(Practice(f"For f = {disp}, find ∂f/∂x at {_vec((p['x0'], p['y0']))}.", fmt(e["fx"]),
                           f"Differentiate in x with y fixed: {e['fx_expr']}."),),
        application="Sensitivities of a design to each parameter separately, e.g. how drag changes with speed alone.")


PARTIALS = Capability(
    id="em.multivariable_calculus.partial_derivatives", domain="engineering_math", category=CAT,
    title="Functions of several variables and partial derivatives",
    summary="Sample f(x, y) on a grid and read each partial derivative as the slope of a slice.",
    objectives=("Read a function of two variables as a surface or table", "Compute partial derivatives",
                "Interpret a partial as the slope of a slice"),
    topics=("Functions of multiple variables", "Partial derivatives"),
    params=(p_choice("function", "wave", tuple(FUNCS), "Function f(x, y)"),
            p_float("x0", 0.5, -2, 2, "x-coordinate of the point"), p_float("y0", 0.5, -2, 2, "y-coordinate of the point")),
    examples=({"function": "wave", "x0": 0.5, "y0": 0.5}, {"function": "bowl", "x0": 1.0, "y0": -0.5},
              {"function": "ripple", "x0": -0.5, "y0": 0.25}, {"function": "hill", "x0": 1.0, "y0": 1.0}),
    invalid_examples=({"function": "cubic"}, {"x0": 5.0}),
    assumptions=("Smooth functions of two real variables",), limitations=("A fixed menu of functions",),
    compute=_partials_compute, oracle=_partials_oracle, teach=_partials_teach,
    oracle_method="30-digit mpmath numerical partial derivatives and direct evaluation", result_kind="exact",
    difficulty="introductory", visual_family="plot")


# ============================================================================ gradient & directional derivative


def _nonzero_gradient(p):
    g = calc.gradient(FUNCS[p["function"]][1], [p["x0"], p["y0"]])
    if g["magnitude"] < 1e-3:
        raise ValueError("the gradient vanishes at this point (a critical point); choose another point")


def _grad_compute(p):
    f = FUNCS[p["function"]][1]
    pt = [p["x0"], p["y0"]]
    g = calc.gradient(f, pt)
    angles = np.arange(0.0, 361.0, 30.0)
    rates = [calc.directional_derivative(f, pt, [math.cos(math.radians(a)), math.sin(math.radians(a))])["derivative"]
             for a in angles]
    th = math.radians(p["angle_deg"])
    chosen = calc.directional_derivative(f, pt, [math.cos(th), math.sin(th)])
    return {"gradient": g["gradient"], "magnitude": g["magnitude"], "grad_expr": g["expressions"],
            "ascent_angle_deg": math.degrees(math.atan2(g["gradient"][1], g["gradient"][0])) % 360.0,
            "angles_deg": angles, "rates": np.array(rates), "chosen_rate": chosen["derivative"],
            "unit": chosen["unit_direction"], "f0": g["value"]}


def _grad_oracle(p, e):
    f = FUNCS[p["function"]][1]
    pt = (p["x0"], p["y0"])
    g = ref.mp_gradient(f, XY, pt)
    mag = math.hypot(*g)
    th = math.radians(p["angle_deg"])
    expect = [mag * math.cos(math.radians(a) - math.atan2(g[1], g[0])) for a in e["angles_deg"]]
    return [all_close("gradient", e["gradient"], g, tol=1e-9, method="mpmath numerical partials"),
            close("directional_derivative", e["chosen_rate"],
                  ref.mp_directional(f, XY, pt, (math.cos(th), math.sin(th))), tol=1e-9,
                  method="one-variable derivative of f(p + s·u)"),
            all_close("rate_is_|grad|_cos", e["rates"], expect, tol=1e-8, method="D_u f = |∇f| cos θ"),
            holds("max_rate_bound", max(e["rates"]) <= mag * (1 + 1e-9), "no sampled direction beats |∇f|",
                  "Cauchy-Schwarz")]


def _grad_teach(p, e):
    disp = FUNCS[p["function"]][0]
    x0, y0 = p["x0"], p["y0"]
    g = e["gradient"]
    gh = np.array(g) / e["magnitude"]
    lim_x, lim_y = (x0 - 1.5, x0 + 1.5), (y0 - 1.5, y0 + 1.5)
    frames = tuple((float(a), (x0 + 0.8 * math.cos(math.radians(a)), y0 + 0.8 * math.sin(math.radians(a))))
                   for a in e["angles_deg"])
    view = PlotView(
        title="The gradient points uphill", x_range=lim_x, y_range=lim_y, equal_aspect=True,
        fields=(Field("grad_field", e["grad_expr"][0], e["grad_expr"][1]),),
        markers=(Marker("p", (x0, y0), role="highlight", label="p"),),
        segments=(Segment("grad", (x0, y0), (x0 + gh[0], y0 + gh[1]), role="highlight", label="∇f direction"),),
        vectors=(MovingVector("u", frames, start=(x0, y0), role="secondary", label="u"),),
        beats=(Beat(f"Every arrow is the gradient of f equal to {disp}, evaluated at that point of the plane.",
                    show=("grad_field",)),
               Beat(f"At p the gradient is {_vec(g)}, with length {fmt(e['magnitude'])}.", show=("p", "grad"),
                    step=f"∇f(p) = {_vec(g)}"),
               Beat("Now spin a unit direction u all the way round the point.", show=("u",),
                    animate=("u", 0, len(frames) - 1)),
               Beat(f"Walking along the gradient climbs fastest, at rate {fmt(e['magnitude'])}; the opposite way descends fastest.",
                    step=f"max D_u f = |∇f| = {fmt(e['magnitude'])}")),
        panel_title="Gradient", evidence=("gradient", "magnitude"))
    ang, rates = e["angles_deg"], e["rates"]
    rate_view = PlotView(
        title="Directional derivative versus direction", x_range=(-15.0, 375.0),
        y_range=padded_range([*rates, e["magnitude"], -e["magnitude"]]), x_label="angle of u (degrees)",
        y_label="D_u f",
        curves=(Curve("rate", points=_pts(ang, rates), role="primary", label="D_u f"),),
        movers=(Mover("dot", tuple((float(a), (float(a), float(r))) for a, r in zip(ang, rates)), label="u"),),
        markers=(Marker("best", (e["ascent_angle_deg"], e["magnitude"]), role="highlight", label="|∇f|"),
                 Marker("mine", (p["angle_deg"], e["chosen_rate"]), role="secondary", label="chosen u")),
        beats=(Beat("For each direction, the directional derivative is the dot product of the gradient with u.",
                    show=("rate",), step="D_u f = ∇f · u"),
               Beat("As u turns, the rate traces a cosine wave.", show=("dot",), animate=("dot", 0, len(ang) - 1)),
               Beat(f"Its peak, {fmt(e['magnitude'])}, sits at {fmt(e['ascent_angle_deg'], 3)} degrees: the gradient direction.",
                    show=("best",), step=f"θ* = {fmt(e['ascent_angle_deg'], 3)}°"),
               Beat(f"In your direction, {fmt(p['angle_deg'], 3)} degrees, the rate is {fmt(e['chosen_rate'])}.",
                    show=("mine",), step=f"D_u f = {fmt(e['chosen_rate'])}")),
        panel_title="D_u f = |∇f| cos θ", evidence=("rates", "chosen_rate"))
    return Teaching(
        hook="Standing on a slope, which way should you step to climb fastest, and how steep is it?",
        intuition="The gradient is a compass needle pointing uphill; its length is the steepness in that best direction.",
        steps=(Step("∇f = (∂f/∂x, ∂f/∂y)", "Collect the partial derivatives into one vector."),
               Step("D_u f = ∇f · u = |∇f| cos θ", "The rate in any unit direction is a dot product."),
               Step("max over u: |∇f|, attained at u = ∇f / |∇f|", "So the gradient is the steepest-ascent direction.")),
        visuals=(view, rate_view),
        takeaway="The gradient packs every directional derivative into one vector: D_u f is its component along u.",
        misconception=("the gradient points along the surface toward the peak",
                       "it lives in the input plane and points across the level curves, perpendicular to them"),
        result_lines=(f"∇f(p) = {_vec(g)}", f"D_u f at {fmt(p['angle_deg'], 3)}° = {fmt(e['chosen_rate'])}"),
        practice=(Practice(f"What is the largest directional derivative of {disp} at p?", fmt(e["magnitude"]),
                           "It equals the length of the gradient."),
                  Practice(f"Find D_u f at p for u at {fmt(p['angle_deg'], 3)} degrees.", fmt(e["chosen_rate"]),
                           "Dot the gradient with the unit vector."),),
        application="Gradient descent in machine learning steps against ∇f; heat flows against the temperature gradient.")


GRADIENT = Capability(
    id="em.multivariable_calculus.gradient_directional", domain="engineering_math", category=CAT,
    title="Gradients and directional derivatives",
    summary="Compute ∇f, sweep a unit direction around a point and see D_u f = |∇f| cos θ.",
    objectives=("Compute the gradient", "Compute a directional derivative", "Identify steepest ascent"),
    topics=("Gradients", "Directional derivatives"),
    params=(p_choice("function", "hill", tuple(FUNCS), "Function f(x, y)"),
            p_float("x0", 1.0, -2, 2, "x-coordinate"), p_float("y0", 0.5, -2, 2, "y-coordinate"),
            p_float("angle_deg", 45.0, 0, 360, "Direction of u in degrees", unit="deg")),
    examples=({"function": "hill", "x0": 1.0, "y0": 0.5, "angle_deg": 45.0},
              {"function": "bowl", "x0": 1.0, "y0": 1.0, "angle_deg": 180.0},
              {"function": "wave", "x0": 0.3, "y0": 0.8, "angle_deg": 120.0},
              {"function": "saddle", "x0": -1.0, "y0": 0.5, "angle_deg": 270.0}),
    invalid_examples=({"function": "bowl", "x0": 0.0, "y0": 0.0}, {"angle_deg": 400.0}),
    assumptions=("Differentiable f at the point", "u is a unit vector"),
    limitations=("Directions sampled every 30 degrees for the sweep",),
    compute=_grad_compute, oracle=_grad_oracle, teach=_grad_teach,
    oracle_method="mpmath gradient, numerical derivative of f(p + s u), cosine law for every sampled direction",
    result_kind="exact", difficulty="introductory", prerequisites=("em.multivariable_calculus.partial_derivatives",),
    cross_check=_nonzero_gradient, visual_family="vector_field")


# ============================================================================ tangent plane


def _tangent_compute(p):
    f = FUNCS[p["function"]][1]
    tp = calc.tangent_plane(f, [p["x0"], p["y0"]], radius=p["radius"], samples=7)
    gap = np.abs(np.array(tp["surface"]) - np.array(tp["plane"]))
    keep = [i for i, err in enumerate(tp["errors"]) if err > 1e-13]
    orders = _finite_list(tp["observed_orders"])
    return {"f0": tp["value"], "fx": tp["fx"], "fy": tp["fy"], "normal": tp["normal"], "gap": gap,
            "grid_x": tp["X"][0], "grid_y": tp["Y"][:, 0],
            "radii": tp["error_radii"][keep], "errors": tp["errors"][keep],
            "log_radii": np.log10(tp["error_radii"][keep]), "log_errors": np.log10(tp["errors"][keep]),
            "orders": orders, "final_order": orders[-1] if orders else 0.0,
            "halving_factor": 2.0 ** (orders[-1] if orders else 0.0)}


def _tangent_oracle(p, e):
    f = FUNCS[p["function"]][1]
    pt = (p["x0"], p["y0"])
    out = [close("fx", e["fx"], ref.mp_partial(f, XY, pt, (1, 0)), tol=1e-9, method="mpmath ∂/∂x"),
           close("fy", e["fy"], ref.mp_partial(f, XY, pt, (0, 1)), tol=1e-9, method="mpmath ∂/∂y"),
           close("touches_surface", e["f0"], ref.mp_value(f, XY, pt), method="plane passes through (p, f(p))"),
           close("gap_zero_at_point", e["gap"][3][3], 0.0, tol=1e-12, method="L(p) = f(p)")]
    H = np.array(ref.mp_hessian(f, XY, pt))
    angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    curv = max(abs(0.5 * (np.cos(a) * np.array([1, 0]) + np.sin(a) * np.array([0, 1])) @ H
                   @ np.array([np.cos(a), np.sin(a)])) for a in angles)
    if curv > 1e-3 and len(e["radii"]):
        h = e["radii"][-1]
        out.append(close("error_is_half_curvature_h2", e["errors"][-1], curv * h * h, tol=0.05,
                         method="Taylor remainder ½ uᵀHu h² with an mpmath Hessian"))
    out.append(holds("second_order_contact", not e["orders"] or e["final_order"] >= 1.9,
                     f"observed order {e['final_order']:.3f}", "error ≈ C h² or faster"))
    return out


def _tangent_teach(p, e):
    disp = FUNCS[p["function"]][0]
    x0, y0 = p["x0"], p["y0"]
    gap = np.array(e["gap"])
    heat = HeatmapView(
        title="Gap between surface and tangent plane", values=tuple(tuple(r) for r in gap[::-1]), digits=3,
        row_labels=tuple(f"y={fmt(v, 3)}" for v in e["grid_y"][::-1]),
        col_labels=tuple(f"x={fmt(v, 3)}" for v in e["grid_x"]),
        beats=(Beat("Each cell is the distance between the surface and the plane above that grid point."),
               Beat("At the centre, the touching point, the gap is exactly zero.", step="gap(p) = 0"),
               Beat("Moving away the gap grows slowly at first: the plane hugs the surface.",
                    step="gap grows like distance²")),
        panel_title="Linearization error", evidence=("gap",))
    lr, le = e["log_radii"], e["log_errors"]
    plot = PlotView(
        title="Error versus distance (log scales)", x_range=padded_range(list(lr)), y_range=padded_range(list(le)),
        x_label="log₁₀ distance", y_label="log₁₀ max error",
        curves=(Curve("err", points=_pts(lr, le), role="primary", label="|f − L|"),),
        markers=(Marker("last", (float(lr[-1]), float(le[-1])), role="highlight", label="smallest h"),),
        beats=(Beat("Halve the distance again and again and record the worst gap on a circle of that radius.",
                    show=("err",)),
               Beat(f"The points fall on a line of slope about {fmt(e['final_order'], 3)}: halving the distance cuts the error about {fmt(e['halving_factor'], 2)} times.",
                    show=("last",), step=f"observed order ≈ {fmt(e['final_order'], 3)}")),
        panel_title="Second-order contact", evidence=("errors", "orders")) if len(lr) >= 2 else None
    plane = f"z = {fmt(e['f0'])} + {fmt(e['fx'])}(x − {fmt(x0)}) + {fmt(e['fy'])}(y − {fmt(y0)})"
    mat = MatrixView(title="Tangent plane ingredients",
                     rows=(("f(p)", fmt(e["f0"])), ("∂f/∂x", fmt(e["fx"])), ("∂f/∂y", fmt(e["fy"])),
                           ("normal", _vec(e["normal"]))),
                     beats=(Beat(f"At {_vec((x0, y0))}, f equals {fmt(e['f0'])} with slopes {fmt(e['fx'])} and {fmt(e['fy'])}.",
                                 step=f"f(p) = {fmt(e['f0'])}"),
                            Beat("Those three numbers fix the plane through the point with the same two slopes.",
                                 step=plane[:88]),
                            Beat(f"Its normal vector is {_vec(e['normal'])}.", step=f"n = {_vec(e['normal'])}")),
                     panel_title="z = f(p) + fx·Δx + fy·Δy", evidence=("fx", "fy", "normal"))
    return Teaching(
        hook="Zoom in far enough on any smooth hill and it looks flat. Which flat plane is it?",
        intuition="The tangent plane is the best flat approximation: same height and the same slopes in both axis directions.",
        steps=(Step("L(x, y) = f(p) + fx(p)(x − x₀) + fy(p)(y − y₀)", "The plane matches height and both slopes."),
               Step("normal n = (fx, fy, −1)", "Its normal comes straight from the partial derivatives."),
               Step("f − L = O(h²) near p", "The gap shrinks like the square of the distance.")),
        visuals=tuple(v for v in (mat, heat, plot) if v is not None),
        takeaway="The tangent plane is the linearization of f; it is accurate to second order near the touching point.",
        misconception=("any plane through the point touching the surface is the tangent plane",
                       "only the one whose slopes match fx and fy; others cross the surface at first order"),
        result_lines=(plane[:96], f"observed error order ≈ {fmt(e['final_order'], 3)}"),
        practice=(Practice(f"For f = {disp}, what is the slope of the tangent plane in the x-direction at p?",
                           fmt(e["fx"]), "It is ∂f/∂x at p."),),
        application="Linearizing nonlinear models around an operating point in control and circuit design.")


TANGENT = Capability(
    id="em.multivariable_calculus.tangent_plane", domain="engineering_math", category=CAT,
    title="Tangent planes and linearization",
    summary="Build the tangent plane from two partial derivatives and measure its second-order accuracy.",
    objectives=("Write the tangent plane equation", "Find a normal vector", "Measure linearization error"),
    topics=("Tangent planes",),
    params=(p_choice("function", "hill", tuple(FUNCS), "Function f(x, y)"),
            p_float("x0", 0.5, -2, 2, "x-coordinate"), p_float("y0", 0.5, -2, 2, "y-coordinate"),
            p_float("radius", 0.6, 0.2, 1.0, "Half-width of the sampled patch")),
    examples=({"function": "hill", "x0": 0.5, "y0": 0.5, "radius": 0.6},
              {"function": "bowl", "x0": 1.0, "y0": -1.0, "radius": 0.5},
              {"function": "wave", "x0": 0.4, "y0": 1.0, "radius": 0.8}),
    invalid_examples=({"radius": 3.0}, {"function": "plane"}),
    assumptions=("f differentiable with continuous second derivatives near p",),
    limitations=("Error sampled on 16 directions per radius",),
    compute=_tangent_compute, oracle=_tangent_oracle, teach=_tangent_teach,
    oracle_method="mpmath partials; Taylor remainder ½uᵀHu h² from an mpmath Hessian", result_kind="numerical",
    difficulty="introductory", prerequisites=("em.multivariable_calculus.partial_derivatives",), visual_family="plot")


# ============================================================================ Jacobian


MAPS: dict[str, tuple[str, tuple[str, str]]] = {
    "polar": ("(u cos v, u sin v)", ("u*cos(v)", "u*sin(v)")),
    "square": ("(u² − v², 2uv)", ("u**2 - v**2", "2*u*v")),
    "exponential": ("(eᵘ cos v, eᵘ sin v)", ("exp(u)*cos(v)", "exp(u)*sin(v)")),
    "bend": ("(u + v²/2, v − u²/2)", ("u + v**2/2", "v - u**2/2")),
}
UV = ("u", "v")


def _jac_ok(p):
    j = calc.jacobian(MAPS[p["map"]][1], [p["u0"], p["v0"]], UV)
    if abs(j["determinant"]) < 0.05:
        raise ValueError("the Jacobian is (nearly) singular here; choose another point")


def _jac_compute(p):
    comps = MAPS[p["map"]][1]
    u0, v0, h = p["u0"], p["v0"], p["h"]
    j = calc.jacobian(comps, [u0, v0], UV)
    corners = [(u0, v0), (u0 + h, v0), (u0 + h, v0 + h), (u0, v0 + h)]
    edge = []
    for k in range(4):
        a, b = np.array(corners[k]), np.array(corners[(k + 1) % 4])
        for s in np.linspace(0.0, 1.0, 5)[:-1]:
            q = a + s * (b - a)
            edge.append([calc.evaluate(c, q, UV) for c in comps])
    m = np.array(j["matrix"])
    pred = [j["image"] + m @ (np.array(c) - np.array([u0, v0])) for c in corners]
    return {"matrix": m, "determinant": j["determinant"], "image": j["image"], "expressions": j["expressions"],
            "curved_image": np.array(edge), "predicted": np.array(pred), "col_u": m[:, 0] * h, "col_v": m[:, 1] * h,
            "area_ratio_pred": abs(j["determinant"])}


def _jac_oracle(p, e):
    comps = MAPS[p["map"]][1]
    pt = (p["u0"], p["v0"])
    J = ref.mp_jacobian(comps, UV, pt)
    eps = 1e-4
    sq = [(pt[0], pt[1]), (pt[0] + eps, pt[1]), (pt[0] + eps, pt[1] + eps), (pt[0], pt[1] + eps)]
    img = [[ref.mp_value(c, UV, q) for c in comps] for q in sq]
    area = 0.5 * abs(sum(img[k][0] * img[(k + 1) % 4][1] - img[(k + 1) % 4][0] * img[k][1] for k in range(4)))
    return [all_close("jacobian_matrix", e["matrix"], J, tol=1e-9, method="mpmath numerical partials"),
            close("local_area_factor", area / eps**2, abs(e["determinant"]), tol=1e-3,
                  method="shoelace area of the image of a 1e-4 square"),
            all_close("image_point", e["image"], [ref.mp_value(c, UV, pt) for c in comps], method="direct evaluation")]


def _jac_teach(p, e):
    disp = MAPS[p["map"]][0]
    m, det = e["matrix"], e["determinant"]
    curved = [tuple(map(float, q)) for q in e["curved_image"]]
    pred = [tuple(map(float, q)) for q in e["predicted"]]
    allp = curved + pred
    xr = padded_range([q[0] for q in allp], 0.2, min_span=4 * p["h"])
    yr = padded_range([q[1] for q in allp], 0.2, min_span=4 * p["h"])
    F0 = tuple(map(float, e["image"]))
    view = PlotView(
        title=f"A small cell under F(u, v) = {disp}", x_range=xr, y_range=yr, equal_aspect=True,
        regions=(Region("actual", _poly(curved), role="tertiary", label="F(cell)"),
                 Region("linear", _poly(pred), role="highlight", label="J·cell")),
        segments=(Segment("cu", F0, (F0[0] + e["col_u"][0], F0[1] + e["col_u"][1]), role="primary", label="J·h e₁"),
                  Segment("cv", F0, (F0[0] + e["col_v"][0], F0[1] + e["col_v"][1]), role="secondary", label="J·h e₂")),
        markers=(Marker("img", F0, role="highlight", label="F(p)"),),
        beats=(Beat(f"Take a small cell of side {fmt(p['h'])} at the point {_vec((p['u0'], p['v0']))} and push it through the map.",
                    show=("actual", "img"), step=f"F(p) = {_vec(F0)}"),
               Beat("Its image is a slightly curved patch.",),
               Beat("The Jacobian columns say where the two sides of the cell go, to first order.", show=("cu", "cv"),
                    step="columns = ∂F/∂u, ∂F/∂v"),
               Beat(f"They span a parallelogram that nearly matches the patch; its area factor is the absolute determinant, {fmt(abs(det))}.",
                    show=("linear",), step=f"|det J| = {fmt(abs(det))}")),
        panel_title="Local linear map", evidence=("curved_image", "predicted", "determinant"))
    mat = MatrixView(title="Jacobian matrix J at p", rows=tuple(tuple(fmt(v, 4) for v in r) for r in m),
                     beats=(Beat("Row i holds the partial derivatives of output i; column j, the derivatives in input j."),
                            Beat(f"Its determinant is {fmt(det)}" + (", negative, so orientation flips." if det < 0 else "."),
                                 step=f"det J = {fmt(det)}")),
                     panel_title="∂(x, y)/∂(u, v)", evidence=("matrix", "determinant"))
    return Teaching(
        hook="A curved map bends the whole plane. Up close, why does it act like a matrix?",
        intuition="Zoom in on a smooth map and it straightens out: tiny squares become parallelograms, set by one matrix.",
        steps=(Step("J = [∂F_i/∂x_j]", "Stack the gradients of each output as rows."),
               Step("F(p + δ) ≈ F(p) + J δ", "The Jacobian is the best linear approximation of F near p."),
               Step("area(F(S)) ≈ |det J| · area(S)", "Its determinant is the local area scale.")),
        visuals=(view, mat),
        takeaway="The Jacobian is the derivative of a vector map: a matrix whose determinant measures local stretching.",
        misconception=("the Jacobian is a single number", "it is a matrix; the number people quote is its determinant"),
        result_lines=(f"J = [{', '.join(_vec(r, 3) for r in m)}]"[:96], f"det J = {fmt(det)}"),
        practice=(Practice("By what factor does F scale tiny areas near p?", fmt(abs(det)), "Take |det J|."),),
        application="Robot-arm velocity kinematics, change of variables in integrals and Newton's method for systems.")


JACOBIAN = Capability(
    id="em.multivariable_calculus.jacobian", domain="engineering_math", category=CAT,
    title="Jacobian matrices", summary="Map a small square through a nonlinear map and compare it with the Jacobian's parallelogram.",
    objectives=("Assemble a Jacobian matrix", "Interpret it as the local linear map", "Read |det J| as area scaling"),
    topics=("Jacobian matrices",),
    params=(p_choice("map", "polar", tuple(MAPS), "Map F(u, v)"),
            p_float("u0", 1.5, -2, 2, "u-coordinate"), p_float("v0", 0.5, -2, 2, "v-coordinate"),
            p_float("h", 0.3, 0.05, 0.6, "Side of the small square")),
    examples=({"map": "polar", "u0": 1.5, "v0": 0.5, "h": 0.3}, {"map": "square", "u0": 1.0, "v0": 0.5, "h": 0.25},
              {"map": "exponential", "u0": 0.0, "v0": 0.8, "h": 0.4}, {"map": "bend", "u0": 0.5, "v0": -0.5, "h": 0.3}),
    invalid_examples=({"map": "polar", "u0": 0.0, "v0": 0.0}, {"h": 2.0}),
    assumptions=("F is continuously differentiable near p",), limitations=("Two-dimensional maps only",),
    compute=_jac_compute, oracle=_jac_oracle, teach=_jac_teach,
    oracle_method="mpmath Jacobian and shoelace area of a tiny image square", result_kind="exact",
    difficulty="intermediate", prerequisites=("em.multivariable_calculus.partial_derivatives",),
    cross_check=_jac_ok, visual_family="transform_plot")


# ============================================================================ chain rule


PATHS: dict[str, tuple[str, tuple[str, str], tuple[float, float]]] = {
    "circle": ("(cos t, sin t)", ("cos(t)", "sin(t)"), (-math.pi, math.pi)),
    "ellipse": ("(2 cos t, sin t)", ("2*cos(t)", "sin(t)"), (-math.pi, math.pi)),
    "parabola": ("(t, t²)", ("t", "t**2"), (-1.5, 1.5)),
    "line": ("(1 − t, 2t − 1)", ("1 - t", "2*t - 1"), (-1.0, 2.0)),
}


def _t0_ok(p):
    lo, hi = PATHS[p["path"]][2]
    if not lo <= p["t0"] <= hi:
        raise ValueError(f"t0 must lie in [{lo:.4g}, {hi:.4g}] for this path")


def _chain_compute(p):
    f = FUNCS[p["function"]][1]
    comps = PATHS[p["path"]][1]
    lo, _ = PATHS[p["path"]][2]
    cr = calc.chain_rule(f, comps, p["t0"])
    ts = np.linspace(lo, p["t0"], 13)
    pos = np.array([[calc.evaluate(c, [t], ("t",)) for c in comps] for t in ts])
    return {"point": cr["point"], "velocity": cr["velocity"], "gradient": cr["gradient"], "terms": cr["terms"],
            "derivative": cr["derivative"], "derivative_expr": cr["derivative_expression"],
            "mover_t": ts, "mover_xy": pos, "f_on_path": [calc.evaluate(f, q) for q in pos]}


def _chain_oracle(p, e):
    f = FUNCS[p["function"]][1]
    comps = PATHS[p["path"]][1]
    return [close("composite_derivative", e["derivative"], ref.mp_composite_derivative(f, comps, p["t0"], XY),
                  tol=1e-9, method="differentiate f(x(t), y(t)) directly with mpmath"),
            close("terms_sum", float(np.sum(e["terms"])), e["derivative"], tol=1e-12, method="sum of chain terms"),
            all_close("gradient_at_point", e["gradient"], ref.mp_gradient(f, XY, e["point"]), tol=1e-9,
                      method="mpmath gradient")]


def _chain_teach(p, e):
    disp, pdisp = FUNCS[p["function"]][0], PATHS[p["path"]][0]
    comps = PATHS[p["path"]][1]
    lo, hi = PATHS[p["path"]][2]
    pt, vel, g = e["point"], e["velocity"], e["gradient"]
    gl = float(np.linalg.norm(g)) or 1.0
    gtip = (pt[0] + 0.8 * g[0] / gl, pt[1] + 0.8 * g[1] / gl)
    vtip = (pt[0] + vel[0], pt[1] + vel[1])
    ts = np.linspace(lo, hi, 41)
    xs = [calc.evaluate(comps[0], [t], ("t",)) for t in ts]
    ys = [calc.evaluate(comps[1], [t], ("t",)) for t in ts]
    xr = padded_range(xs + [gtip[0], vtip[0]], 0.15)
    yr = padded_range(ys + [gtip[1], vtip[1]], 0.15)
    frames = tuple((float(t), (float(q[0]), float(q[1]))) for t, q in zip(e["mover_t"], e["mover_xy"]))
    view = PlotView(
        title="Riding a path across a landscape", x_range=xr, y_range=yr, equal_aspect=True,
        curves=(Curve("path", parametric=f"{comps[0]}; {comps[1]}", t_range=(lo, hi), role="secondary", label="r(t)"),),
        movers=(Mover("rider", frames, label="r(t)"),),
        segments=(Segment("vel", tuple(map(float, pt)), vtip, role="primary", label="r′(t)"),
                  Segment("grad", tuple(map(float, pt)), gtip, role="highlight", label="∇f direction")),
        beats=(Beat(f"A point moves along the path r(t) = {pdisp} while we watch the height f = {disp} beneath it.",
                    show=("path",)),
               Beat(f"Let it travel until t equals {fmt(p['t0'])}.", show=("rider",), animate=("rider", 0, len(frames) - 1)),
               Beat(f"There its velocity is {_vec(vel)}.", show=("vel",), step=f"r′(t₀) = {_vec(vel)}"),
               Beat(f"And the gradient of f is {_vec(g)}.", show=("grad",), step=f"∇f = {_vec(g)}"),
               Beat(f"The rate of change of height is their dot product, {fmt(e['derivative'])}.",
                    step=f"df/dt = ∇f · r′ = {fmt(e['derivative'])}")),
        panel_title="Chain rule", evidence=("velocity", "gradient", "derivative"))
    bars = BarsView(
        title="Contributions to df/dt", values=(float(e["terms"][0]), float(e["terms"][1]), float(e["derivative"])),
        labels=("∂f/∂x · dx/dt", "∂f/∂y · dy/dt", "df/dt"),
        beats=(Beat(f"Motion in x contributes {fmt(e['terms'][0])}.", step=f"fx·x′ = {fmt(e['terms'][0])}"),
               Beat(f"Motion in y contributes {fmt(e['terms'][1])}.", step=f"fy·y′ = {fmt(e['terms'][1])}"),
               Beat(f"Add them: {fmt(e['derivative'])}, exactly the derivative of the composed function.",
                    step=f"total = {fmt(e['derivative'])}")),
        panel_title="Sum of the paths of influence", evidence=("terms", "derivative"))
    return Teaching(
        hook="Your height on a hill depends on where you are, and where you are depends on time. How fast is your height changing?",
        intuition="Each input passes on its own change: how fast x moves times how much f cares about x, plus the same for y.",
        steps=(Step("z = f(x(t), y(t))", "A composition: time drives position, position drives height."),
               Step("dz/dt = (∂f/∂x)(dx/dt) + (∂f/∂y)(dy/dt)", "Add the influence along every path from t to z."),
               Step("dz/dt = ∇f · r′(t)", "Compactly, gradient dotted with velocity.")),
        visuals=(view, bars),
        takeaway="The multivariable chain rule sums the contributions of every intermediate variable: ∇f · r′.",
        misconception=("you can just multiply df/dx by dx/dt",
                       "every intermediate variable contributes its own term, and the terms are added"),
        result_lines=(f"df/dt at t₀ = {fmt(e['derivative'])}", f"terms: {fmt(e['terms'][0])} + {fmt(e['terms'][1])}"),
        practice=(Practice(f"Find d/dt f(r(t)) at t = {fmt(p['t0'])} for f = {disp}, r = {pdisp}.", fmt(e["derivative"]),
                           "Dot the gradient with the velocity."),),
        application="Backpropagation in neural networks is the chain rule applied along a computational graph.")


CHAIN = Capability(
    id="em.multivariable_calculus.chain_rule", domain="engineering_math", category=CAT,
    title="The multivariable chain rule", summary="Differentiate f along a moving path as gradient dotted with velocity.",
    objectives=("Apply the chain rule to f(x(t), y(t))", "Interpret it as ∇f · r′"),
    topics=("Multivariable chain rule",),
    params=(p_choice("function", "hill", tuple(FUNCS), "Function f(x, y)"),
            p_choice("path", "circle", tuple(PATHS), "Path r(t)"), p_float("t0", 0.8, -3.1, 3.1, "Time t₀")),
    examples=({"function": "hill", "path": "circle", "t0": 0.8}, {"function": "bowl", "path": "ellipse", "t0": 1.2},
              {"function": "saddle", "path": "parabola", "t0": 0.7}, {"function": "wave", "path": "line", "t0": 0.5}),
    invalid_examples=({"path": "parabola", "t0": 3.0}, {"path": "helix"}),
    assumptions=("f differentiable; path differentiable",), limitations=("Planar paths",),
    compute=_chain_compute, oracle=_chain_oracle, teach=_chain_teach,
    oracle_method="Direct mpmath derivative of the composed one-variable function", result_kind="exact",
    difficulty="intermediate", prerequisites=("em.multivariable_calculus.gradient_directional",),
    cross_check=_t0_ok, visual_family="plot")


# ============================================================================ critical points


CRIT_FUNCS: dict[str, tuple[str, str]] = {
    "cubic": ("x³ − 3x + y²", "x**3 - 3*x + y**2"),
    "double_well": ("x⁴ − 2x² + y²", "x**4 - 2*x**2 + y**2"),
    "folium": ("x³ + y³ − 3xy", "x**3 + y**3 - 3*x*y"),
    "egg_crate": ("(x² − 1)(y² − 1)", "(x**2 - 1)*(y**2 - 1)"),
}


def _crit_compute(p):
    f = CRIT_FUNCS[p["function"]][1]
    w = p["half_width"]
    cp = calc.critical_points(f, (-w, w), (-w, w), seeds_per_axis=8)
    pts = cp["points"]
    best = None
    for k, q in enumerate(pts):
        path = np.array(q["newton_path"])
        if len(path) >= 3 and np.all(np.abs(path) <= w) and (best is None or len(path) > len(pts[best]["newton_path"])):
            best = k
    path = np.array(pts[best]["newton_path"])[:12] if best is not None else np.zeros((0, 2))
    return {"points": [q["point"] for q in pts], "values": [q["value"] for q in pts],
            "eigenvalues": [q["eigenvalues"] for q in pts], "hessians": [q["hessian"] for q in pts],
            "classes": [q["classification"] for q in pts], "gradient_expr": cp["gradient"],
            "newton_path": path, "newton_target": best if best is not None else -1, "count": len(pts)}


def _crit_oracle(p, e):
    f = CRIT_FUNCS[p["function"]][1]
    w = p["half_width"]
    exact = [q for q in ref.exact_critical_points(f, XY) if abs(q[0]) <= w and abs(q[1]) <= w]
    out = [holds("count", len(exact) == e["count"], f"engine {e['count']} vs exact {len(exact)}", "sympy.solve ∇f = 0")]
    if len(exact) == e["count"]:
        got = sorted((float(q[0]), float(q[1]), c) for q, c in zip(e["points"], e["classes"]))
        out.append(all_close("locations", [g[:2] for g in got], [q[:2] for q in exact], tol=1e-7,
                             method="exact roots of ∇f = 0"))
        out.append(holds("classification", [g[2] for g in got] == [q[2] for q in exact],
                         f"{[g[2] for g in got]}", "D = fxx fyy − fxy² test"))
    for q, h in zip(e["points"], e["hessians"]):
        out.append(all_close("hessian", h, ref.mp_hessian(f, XY, q), tol=1e-7, method="mpmath Hessian"))
    return out


def _crit_teach(p, e):
    disp = CRIT_FUNCS[p["function"]][0]
    w = p["half_width"]
    mk = tuple(Marker(f"c{k}", (float(q[0]), float(q[1])), role="highlight" if c == "minimum" else
                      "primary" if c == "maximum" else "secondary", label=c)
               for k, (q, c) in enumerate(zip(e["points"], e["classes"])))[:6]
    beats = [Beat(f"The arrows are the gradient of f = {disp}; critical points are where every arrow shrinks to zero.")]
    for k, (q, c, ev) in enumerate(list(zip(e["points"], e["classes"], e["eigenvalues"]))[:6]):
        beats.append(Beat(f"At {_vec(q)} the Hessian eigenvalues are {fmt(ev[0], 3)} and {fmt(ev[1], 3)}: a {c}.",
                          show=(f"c{k}",), step=f"{_vec(q)}: {c}"))
    movers = ()
    path = np.array(e["newton_path"])
    if len(path) >= 2:
        movers = (Mover("newton", tuple((float(i), (float(a), float(b))) for i, (a, b) in enumerate(path)),
                        role="tertiary", label="Newton"),)
        beats.insert(1, Beat(f"Newton's method on the gradient equations walks from a seed onto a critical point in {len(path) - 1} steps.",
                             show=("newton",), animate=("newton", 0, len(path) - 1)))
    view = PlotView(title="Where the gradient vanishes", x_range=(-w, w), y_range=(-w, w), equal_aspect=True,
                    fields=(Field("gf", e["gradient_expr"][0], e["gradient_expr"][1]),), markers=mk, movers=movers,
                    beats=tuple(beats[:10]), panel_title="∇f = 0, then classify", evidence=("points", "classes"))
    rows = tuple((_vec(q), fmt(v, 4), f"{fmt(ev[0], 3)}, {fmt(ev[1], 3)}", c)
                 for q, v, ev, c in zip(e["points"], e["values"], e["eigenvalues"], e["classes"]))
    table = TableView(title="Second-derivative test", headers=("point", "f", "Hessian eigenvalues", "type"), rows=rows,
                      beats=(Beat("Both eigenvalues positive: the surface curves up every way, a local minimum.",
                                  step="λ₁, λ₂ > 0 → minimum"),
                             Beat("Both negative: a local maximum.", step="λ₁, λ₂ < 0 → maximum"),
                             Beat("Opposite signs: up one way, down another, a saddle.", step="mixed signs → saddle")),
                      panel_title="Hessian eigenvalues", evidence=("eigenvalues",))
    first = 0 if e["count"] else None
    practice = ()
    if first is not None:
        q, c = e["points"][0], e["classes"][0]
        practice = (Practice(f"Classify the critical point {_vec(q)} of {disp}.", c,
                             f"Hessian eigenvalues {fmt(e['eigenvalues'][0][0], 3)} and {fmt(e['eigenvalues'][0][1], 3)}."),)
    counts = {c: e["classes"].count(c) for c in ("minimum", "maximum", "saddle", "degenerate")}
    return Teaching(
        hook="Every peak, pit and mountain pass of a landscape has one thing in common. What is it?",
        intuition="At a flat spot the tangent plane is horizontal; the curvature in different directions then tells peak from pit from pass.",
        steps=(Step("critical point: ∇f = 0", "Both partial derivatives vanish."),
               Step("H = [[fxx, fxy], [fxy, fyy]]", "The Hessian collects the second derivatives."),
               Step("eigenvalues of H: all + min, all − max, mixed saddle", "Its eigenvalues are the principal curvatures.")),
        visuals=(view, table),
        takeaway="Find critical points by solving ∇f = 0; classify them by the signs of the Hessian eigenvalues.",
        misconception=("a zero gradient means a maximum or a minimum", "it can be a saddle: up in one direction, down in another"),
        result_lines=(f"{e['count']} critical points in the box",
                      ", ".join(f"{n} {k}" for k, n in counts.items() if n)),
        practice=practice,
        formal_note="If det H = 0 the second-derivative test is inconclusive (degenerate); higher-order terms decide.",
        application="Equilibria of potential energy, stability of structures and loss-surface analysis in training.")


CRITICAL = Capability(
    id="em.multivariable_calculus.critical_points", domain="engineering_math", category=CAT,
    title="Critical points and the Hessian test",
    summary="Solve ∇f = 0 with Newton from many seeds and classify each point by Hessian eigenvalues.",
    objectives=("Locate critical points", "Compute the Hessian", "Classify minima, maxima and saddles"),
    topics=("Hessian matrices", "Critical points", "Local minima, maxima and saddle points"),
    params=(p_choice("function", "cubic", tuple(CRIT_FUNCS), "Function f(x, y)"),
            p_float("half_width", 2.0, 1.5, 2.5, "Search box is [−w, w]²")),
    examples=({"function": "cubic", "half_width": 2.0}, {"function": "double_well", "half_width": 1.5},
              {"function": "folium", "half_width": 2.0}, {"function": "egg_crate", "half_width": 2.0}),
    invalid_examples=({"half_width": 10.0}, {"function": "monkey_saddle"}),
    assumptions=("f twice continuously differentiable", "Only critical points inside the box are reported"),
    limitations=("Newton from an 8×8 seed grid; degenerate points are flagged, not resolved",),
    compute=_crit_compute, oracle=_crit_oracle, teach=_crit_teach,
    oracle_method="Exact sympy.solve of ∇f = 0 with the D-test, and mpmath Hessians", result_kind="numerical",
    difficulty="intermediate", prerequisites=("em.multivariable_calculus.gradient_directional",),
    visual_family="vector_field")


# ============================================================================ Lagrange multipliers


OBJECTIVES: dict[str, tuple[str, str]] = {
    "linear": ("x + 2y", "x + 2*y"),
    "product": ("xy", "x*y"),
    "quadratic": ("x² + 3y²", "x**2 + 3*y**2"),
    "distance": ("(x − 1)² + y²", "(x - 1)**2 + y**2"),
}
CONSTRAINTS = ("circle", "ellipse")


def _constraint(p):
    r2 = p["R"] ** 2
    if p["constraint"] == "circle":
        return (f"x**2 + y**2 - {r2!r}", f"{p['R']!r}*cos(t)", f"{p['R']!r}*sin(t)", p["R"], p["R"],
                f"x² + y² = {fmt(r2)}")
    return (f"x**2/4 + y**2 - {r2!r}", f"{2 * p['R']!r}*cos(t)", f"{p['R']!r}*sin(t)", 2 * p["R"], p["R"],
            f"x²/4 + y² = {fmt(r2)}")


def _lag_compute(p):
    f = OBJECTIVES[p["objective"]][1]
    g, X, Y, a, b, _ = _constraint(p)
    box = 2 * p["R"] + 0.5
    lm = calc.lagrange_multipliers(f, g, (-box, box), (-box, box), seeds_per_axis=10)
    cands = lm["candidates"]
    if not cands:
        raise ValueError("no constrained extrema found")
    ts = np.linspace(0.0, 2 * math.pi, 49)
    prof = [calc.evaluate(f, [a * math.cos(t), b * math.sin(t)]) for t in ts]
    t_c = [math.atan2(c["point"][1] / b, c["point"][0] / a) % (2 * math.pi) for c in cands]
    return {"points": [c["point"] for c in cands], "lambdas": [c["lambda"] for c in cands],
            "values": [c["objective"] for c in cands], "grad_f_max": cands[-1]["grad_f"], "grad_g_max": cands[-1]["grad_g"],
            "min_value": cands[0]["objective"], "max_value": cands[-1]["objective"],
            "min_point": cands[0]["point"], "max_point": cands[-1]["point"], "lambda_max": cands[-1]["lambda"],
            "profile_t": ts, "profile": np.array(prof), "candidate_t": t_c, "R2": p["R"] ** 2, "count": len(cands)}


def _lag_oracle(p, e):
    f = OBJECTIVES[p["objective"]][1]
    g = _constraint(p)[0]
    exact = ref.exact_lagrange(f, g, XY)
    out = [holds("candidate_count", len(exact) == e["count"], f"engine {e['count']} vs exact {len(exact)}",
                 "sympy.solve of ∇f = λ∇g, g = 0")]
    if len(exact) == e["count"]:
        got = sorted((float(q[0]), float(q[1]), float(l), float(v)) for q, l, v in zip(e["points"], e["lambdas"], e["values"]))
        out.append(all_close("candidates", got, [list(x) for x in exact], tol=1e-7, method="exact Lagrange system"))
    out.append(holds("extremes_bound_profile", e["min_value"] <= min(e["profile"]) + 1e-9 and
                     e["max_value"] >= max(e["profile"]) - 1e-9, "no sampled constraint point beats the candidates",
                     "brute-force sampling of f on the constraint"))
    return out


def _lag_teach(p, e):
    fd = OBJECTIVES[p["objective"]][0]
    _, X, Y, a, b, gd = _constraint(p)
    mx, mn = e["max_point"], e["min_point"]
    gf, gg = np.array(e["grad_f_max"]), np.array(e["grad_g_max"])
    nf = gf / (np.linalg.norm(gf) or 1.0) * 0.6 * p["R"]
    ng = gg / (np.linalg.norm(gg) or 1.0) * 0.6 * p["R"]
    lim = padded_range([-a, a, -b, b, mx[0] + nf[0], mx[1] + nf[1], mx[0] + ng[0], mx[1] + ng[1]], 0.1)
    view = PlotView(
        title="Best point on a constraint curve", x_range=lim, y_range=lim, equal_aspect=True,
        curves=(Curve("g", parametric=f"{X}; {Y}", t_range=(0.0, 2 * math.pi), role="secondary", label="g = 0"),),
        markers=tuple(Marker(f"k{i}", (float(q[0]), float(q[1])), role="tertiary") for i, q in enumerate(e["points"][:6]))
        + (Marker("mx", (float(mx[0]), float(mx[1])), role="highlight", label="max"),
           Marker("mn", (float(mn[0]), float(mn[1])), role="primary", label="min")),
        segments=(Segment("gf", tuple(map(float, mx)), (float(mx[0] + nf[0]), float(mx[1] + nf[1])), role="highlight", label="∇f"),
                  Segment("gg", tuple(map(float, mx)), (float(mx[0] + ng[0]), float(mx[1] + ng[1])), role="primary", label="∇g")),
        beats=(Beat(f"We may only move on the curve {gd}, and we want to make f = {fd} as large or small as possible.",
                    show=("g",)),
               Beat(f"Solving the Lagrange system gives {e['count']} candidate points.",
                    show=tuple(f"k{i}" for i in range(min(6, e["count"]))), step="∇f = λ ∇g, g = 0"),
               Beat(f"The largest value, {fmt(e['max_value'])}, occurs at {_vec(mx)}.", show=("mx",),
                    step=f"max f = {fmt(e['max_value'])}"),
               Beat(f"There the gradients of f and g are parallel, with multiplier {fmt(e['lambda_max'])}.",
                    show=("gf", "gg"), step=f"λ = {fmt(e['lambda_max'])}"),
               Beat(f"The smallest value, {fmt(e['min_value'])}, occurs at {_vec(mn)}.", show=("mn",),
                    step=f"min f = {fmt(e['min_value'])}")),
        panel_title="Lagrange multipliers", evidence=("points", "values", "lambdas"))
    ts, prof = e["profile_t"], e["profile"]
    prof_view = PlotView(
        title="f measured while walking around the constraint", x_range=(-0.3, 6.6), y_range=padded_range(list(prof)),
        x_label="position t on the curve", y_label="f",
        curves=(Curve("prof", points=_pts(ts, prof), role="primary", label="f on g = 0"),),
        movers=(Mover("walker", tuple((float(t), (float(t), float(v))) for t, v in zip(ts[::4], prof[::4])), label="walker"),),
        markers=tuple(Marker(f"t{i}", (float(t), float(v)), role="highlight")
                      for i, (t, v) in enumerate(zip(e["candidate_t"][:6], e["values"][:6]))),
        beats=(Beat("Walk once around the constraint and record f.", show=("prof",)),
               Beat("The walker rises and falls.", show=("walker",), animate=("walker", 0, len(ts[::4]) - 1)),
               Beat("Its peaks and valleys are exactly the Lagrange candidates.",
                    show=tuple(f"t{i}" for i in range(min(6, e["count"]))))),
        panel_title="Constrained profile", evidence=("profile",))
    return Teaching(
        hook="A fence of fixed shape: where on it is the ground highest?",
        intuition="At the best point, moving along the curve cannot change f to first order, so ∇f must point straight across the curve, just like ∇g.",
        steps=(Step("maximize f(x, y) subject to g(x, y) = 0", "A constrained optimization problem."),
               Step("∇f = λ ∇g", "At an extremum the level curve of f is tangent to the constraint."),
               Step("solve with g = 0: three equations, three unknowns", "Unknowns x, y and the multiplier λ.")),
        visuals=(view, prof_view),
        takeaway="Constrained extrema occur where ∇f is parallel to ∇g; the multiplier λ is the ratio of their sizes.",
        misconception=("set ∇f = 0 and then check the constraint", "the constrained optimum usually has ∇f ≠ 0; only its tangential part vanishes"),
        result_lines=(f"max f = {fmt(e['max_value'])} at {_vec(mx)}", f"min f = {fmt(e['min_value'])} at {_vec(mn)}"),
        practice=(Practice(f"Maximum of {fd} on {gd}?", fmt(e["max_value"]), "Compare f at all Lagrange candidates."),),
        formal_note="λ is the sensitivity of the optimal value to the constraint level: dF*/dc = λ for g = c.",
        application="Designing under budgets, maximum-entropy distributions and support vector machines.")


LAGRANGE = Capability(
    id="em.multivariable_calculus.lagrange_multipliers", domain="engineering_math", category=CAT,
    title="Constrained optimization with Lagrange multipliers",
    summary="Extremize f on a circle or ellipse by solving ∇f = λ∇g and confirm on the walk around the curve.",
    objectives=("Set up a constrained problem", "Solve the Lagrange system", "Interpret parallel gradients"),
    topics=("Constrained optimization", "Lagrange multipliers"),
    params=(p_choice("objective", "linear", tuple(OBJECTIVES), "Objective f(x, y)"),
            p_choice("constraint", "circle", CONSTRAINTS, "Constraint curve"),
            p_float("R", 1.0, 0.5, 2.0, "Size of the constraint curve")),
    examples=({"objective": "linear", "constraint": "circle", "R": 1.0},
              {"objective": "product", "constraint": "ellipse", "R": 1.0},
              {"objective": "quadratic", "constraint": "circle", "R": 1.5},
              {"objective": "distance", "constraint": "ellipse", "R": 0.8}),
    invalid_examples=({"R": 5.0}, {"constraint": "line"}),
    assumptions=("∇g ≠ 0 on the constraint (regular points)",), limitations=("Circle and ellipse constraints",),
    compute=_lag_compute, oracle=_lag_oracle, teach=_lag_teach,
    oracle_method="Exact sympy.solve of the Lagrange system and brute-force sampling along the curve",
    result_kind="numerical", difficulty="intermediate", prerequisites=("em.multivariable_calculus.gradient_directional",),
    visual_family="plot")


# ============================================================================ double integral


INTEGRANDS: dict[str, tuple[str, str]] = {
    "one": ("1 (area)", "1"), "xy": ("xy", "x*y"), "x_plus_y": ("x + y", "x + y"), "r2": ("x² + y²", "x**2 + y**2"),
}
REGIONS = ("rectangle", "triangle", "parabola", "arch")


def _region(p):
    a = p["a"]
    return {"rectangle": ("0", "1", f"0 ≤ y ≤ 1"),
            "triangle": ("0", "x", "0 ≤ y ≤ x"),
            "parabola": (f"x**2/{a!r}", "x", f"x²/{fmt(a)} ≤ y ≤ x"),
            "arch": ("0", f"x*({a!r} - x)", f"0 ≤ y ≤ x({fmt(a)} − x)")}[p["region"]]


def _double_compute(p):
    f = INTEGRANDS[p["integrand"]][1]
    lo, hi, _ = _region(p)
    a = p["a"]
    di = calc.double_integral(f, (0.0, a), (lo, hi), order=32)
    xs = np.linspace(0.0, a, 9)[1:]
    cum = [0.0] + [calc.double_integral(f, (0.0, float(x)), (lo, hi), order=32)["value"] for x in xs]
    return {"value": di["value"], "area": di["area"], "region_x": di["region"]["x"],
            "region_lower": di["region"]["lower"], "region_upper": di["region"]["upper"],
            "cum_x": np.concatenate([[0.0], xs]), "cumulative": np.array(cum), "a2": a * a}


def _double_oracle(p, e):
    f = INTEGRANDS[p["integrand"]][1]
    lo, hi, _ = _region(p)
    exact = ref.exact_integral(f, [("y", lo, hi), ("x", 0.0, p["a"])], XY)
    area = ref.exact_integral("1", [("y", lo, hi), ("x", 0.0, p["a"])], XY)
    tol = 1e-9
    return [close("integral", e["value"], exact, tol=tol, method="exact iterated SymPy integral"),
            close("region_area", e["area"], area, tol=tol, method="exact area"),
            holds("cumulative_monotone_end", abs(e["cumulative"][-1] - e["value"]) <= 1e-9 * max(1, abs(e["value"])),
                  "accumulated integral at x = a equals the full integral", "consistency")]


def _double_teach(p, e):
    fd = INTEGRANDS[p["integrand"]][0]
    _, _, rd = _region(p)
    a = p["a"]
    rx, rl, ru = e["region_x"], e["region_lower"], e["region_upper"]
    poly = _poly(_pts(rx, rl) + _pts(rx[::-1], ru[::-1]))
    uu = list(ru)
    idx = np.linspace(0, len(rx) - 1, 9).astype(int)
    frames = tuple((float(rx[i]), (float(rx[i]), float(ru[i]))) for i in idx)
    view = PlotView(
        title="The region, sliced into vertical strips", x_range=padded_range([0.0, a]),
        y_range=padded_range(list(rl) + uu), equal_aspect=True,
        regions=(Region("region", poly, role="tertiary", label="R"),),
        movers=(Mover("slice", frames, label="x"),),
        beats=(Beat(f"Integrate f = {fd} over the region with x from 0 to {fmt(a)} and {rd}.", show=("region",),
                    step=f"0 ≤ x ≤ {fmt(a)}, {rd}"),
               Beat("Fix x: the inner integral adds f along the vertical strip from the lower to the upper curve.",
                    step="inner: ∫ f dy over the strip"),
               Beat("Then sweep x across the region, adding strip after strip.", show=("slice",),
                    animate=("slice", 0, len(frames) - 1), step="outer: ∫ (strip total) dx")),
        panel_title="Iterated integral", evidence=("region_x", "region_upper"))
    cx, cy = e["cum_x"], e["cumulative"]
    acc = PlotView(
        title="Accumulated integral as x sweeps", x_range=padded_range(list(cx)), y_range=padded_range(list(cy)),
        x_label="x", y_label="∫∫ so far",
        curves=(Curve("acc", points=_pts(cx, cy), role="primary", label="running total"),),
        movers=(Mover("run", tuple((float(x), (float(x), float(y))) for x, y in zip(cx, cy)), label="total"),),
        markers=(Marker("end", (float(cx[-1]), float(cy[-1])), role="highlight", label="∬ f dA"),),
        beats=(Beat("Each strip adds its contribution to a running total.", show=("acc",)),
               Beat("Watch the total grow as the sweep crosses the region.", show=("run",), animate=("run", 0, len(cx) - 1)),
               Beat(f"When x reaches {fmt(a)} the double integral is {fmt(e['value'])}.", show=("end",),
                    step=f"∬ f dA = {fmt(e['value'])}")),
        panel_title="Result", evidence=("cumulative", "value"))
    return Teaching(
        hook="How do you add up a quantity spread over a curved region, like the load on an oddly shaped plate?",
        intuition="Cut the region into thin strips, total each strip with an ordinary integral, then add the strips.",
        steps=(Step("∬_R f dA = ∫ₐᵇ ( ∫_{g₁(x)}^{g₂(x)} f(x, y) dy ) dx", "Write the double integral as an iterated one."),
               Step("inner limits depend on x; outer limits are numbers", "The region's shape lives in the inner limits."),
               Step("f = 1 gives the area of R", "Integrating one measures area.")),
        visuals=(view, acc),
        takeaway="A double integral is an integral of integrals: strip totals, summed across the region.",
        misconception=("the limits of both integrals are always constants", "for non-rectangular regions the inner limits are functions of the outer variable"),
        result_lines=(f"∬ f dA = {fmt(e['value'])}", f"area of R = {fmt(e['area'])}"),
        practice=(Practice(f"Compute ∬ {fd} dA over this region.", fmt(e["value"]), "Inner integral in y, then outer in x."),
                  Practice("What is the area of the region?", fmt(e["area"]), "Integrate f = 1.")),
        application="Mass, centroids and moments of plates; probability over a region of a joint density.")


DOUBLE = Capability(
    id="em.multivariable_calculus.double_integral", domain="engineering_math", category=CAT,
    title="Double integrals over regions", summary="Evaluate an iterated double integral over a type-I region and watch it accumulate.",
    objectives=("Set up iterated limits", "Evaluate a double integral", "Compute area as ∬ 1 dA"),
    topics=("Double integrals",),
    params=(p_choice("integrand", "xy", tuple(INTEGRANDS), "Integrand f(x, y)"),
            p_choice("region", "triangle", REGIONS, "Region of integration"), p_float("a", 1.0, 0.5, 2.0, "Width a of the region")),
    examples=({"integrand": "xy", "region": "triangle", "a": 1.0}, {"integrand": "r2", "region": "arch", "a": 1.5},
              {"integrand": "x_plus_y", "region": "parabola", "a": 2.0}, {"integrand": "one", "region": "rectangle", "a": 1.5}),
    invalid_examples=({"a": 0.0}, {"region": "annulus"}),
    assumptions=("Type-I regions 0 ≤ x ≤ a, g₁(x) ≤ y ≤ g₂(x)",), limitations=("Polynomial integrands",),
    compute=_double_compute, oracle=_double_oracle, teach=_double_teach,
    oracle_method="Exact iterated SymPy integration", result_kind="numerical", difficulty="intermediate",
    visual_family="plot")


# ============================================================================ triple integral


SOLIDS = ("box", "tetrahedron", "wedge")
DENSITIES: dict[str, tuple[str, str]] = {"one": ("1 (volume)", "1"), "sum": ("x + y + z", "x + y + z"),
                                         "height": ("z", "z"), "product": ("xyz", "x*y*z")}


def _solid(p):
    a = p["a"]
    return {"box": (("0", "1"), ("0", "1"), ("0 ≤ y ≤ 1", "0 ≤ z ≤ 1")),
            "tetrahedron": (("0", f"{a!r} - x"), ("0", f"{a!r} - x - y"),
                            (f"0 ≤ y ≤ {fmt(a)} − x", f"0 ≤ z ≤ {fmt(a)} − x − y")),
            "wedge": (("0", "1"), ("0", "x"), ("0 ≤ y ≤ 1", "0 ≤ z ≤ x"))}[p["solid"]]


def _triple_compute(p):
    f = DENSITIES[p["density"]][1]
    yb, zb, _ = _solid(p)
    a = p["a"]
    ti = calc.triple_integral(f, (0.0, a), yb, zb, order=16)
    edges = np.linspace(0.0, a, 7)
    slabs = [calc.triple_integral(f, (float(edges[i]), float(edges[i + 1])), yb, zb, order=12)["value"] for i in range(6)]
    return {"value": ti["value"], "volume": ti["volume"], "slab_edges": edges, "slabs": np.array(slabs),
            "running": np.cumsum(slabs)}


def _triple_oracle(p, e):
    f = DENSITIES[p["density"]][1]
    yb, zb, _ = _solid(p)
    b = [("z", zb[0], zb[1]), ("y", yb[0], yb[1]), ("x", 0.0, p["a"])]
    return [close("integral", e["value"], ref.exact_integral(f, b, ("x", "y", "z")), tol=1e-9, method="exact SymPy"),
            close("volume", e["volume"], ref.exact_integral("1", b, ("x", "y", "z")), tol=1e-9, method="exact SymPy volume"),
            close("slabs_add_up", float(np.sum(e["slabs"])), e["value"], tol=1e-9, method="additivity over x-slabs")]


def _triple_teach(p, e):
    dd = DENSITIES[p["density"]][0]
    yb, zb, (yd, zd) = _solid(p)
    a = p["a"]
    n = len(e["slabs"])
    labels = tuple(f"x {fmt(e['slab_edges'][i], 2)}–{fmt(e['slab_edges'][i + 1], 2)}" for i in range(n))
    frames = tuple((float(k), tuple(float(v) if i <= k else 0.0 for i, v in enumerate(e["slabs"])), (k,)) for k in range(n))
    bars = BarsView(
        title="Contribution of each slab", values=tuple(float(v) for v in e["slabs"]), labels=labels,
        frames=frames,
        beats=(Beat(f"Slice the solid into {n} slabs across x and integrate {dd} over each one."),
               Beat("Each bar is a slab's share; add them one at a time.", animate=("bars", 0, n - 1),
                    step="∭ = Σ slab integrals"),
               Beat(f"The total is {fmt(e['value'])}.", step=f"∭ f dV = {fmt(e['value'])}")),
        panel_title="Slab by slab", evidence=("slabs", "value"))
    table = TableView(
        title="Limits of integration, innermost first", headers=("variable", "limits"),
        rows=(("z", zd), ("y", yd), ("x", f"0 ≤ x ≤ {fmt(a)}")),
        beats=(Beat(f"Innermost, z runs over {zd}: a vertical stick through the solid.", step="inner: z"),
               Beat(f"Then y runs over {yd}, sweeping sticks into a slab.", step="middle: y"),
               Beat(f"Finally x runs from 0 to {fmt(a)}.", step="outer: x"),
               Beat(f"The solid's volume, the integral of one, is {fmt(e['volume'])}.", step=f"V = {fmt(e['volume'])}")),
        panel_title="Nested limits", evidence=("volume",))
    return Teaching(
        hook="How heavy is a solid whose density changes from point to point?",
        intuition="Same idea as a double integral with one more layer: sticks make slabs, slabs make the solid.",
        steps=(Step("∭_E f dV = ∫ ∫ ∫ f dz dy dx", "Three nested one-variable integrals."),
               Step("inner limits may depend on the outer variables", "z-limits depend on x and y; y-limits on x."),
               Step("f = 1 gives the volume", "Integrating one measures volume.")),
        visuals=(table, bars),
        takeaway="A triple integral adds a density over a solid by nesting three ordinary integrals.",
        misconception=("the order of integration never matters for the limits",
                       "the value is the same, but the limits must be rewritten when the order changes"),
        result_lines=(f"∭ f dV = {fmt(e['value'])}", f"volume = {fmt(e['volume'])}"),
        practice=(Practice(f"Compute ∭ {dd} dV over this solid.", fmt(e["value"]), "Integrate z, then y, then x."),),
        application="Mass, centre of mass and moments of inertia of machine parts and fluid volumes.")


TRIPLE = Capability(
    id="em.multivariable_calculus.triple_integral", domain="engineering_math", category=CAT,
    title="Triple integrals", summary="Integrate a density over a box, tetrahedron or wedge with nested limits.",
    objectives=("Write nested limits for a solid", "Evaluate a triple integral", "Interpret mass and volume"),
    topics=("Triple integrals",),
    params=(p_choice("density", "sum", tuple(DENSITIES), "Density f(x, y, z)"),
            p_choice("solid", "tetrahedron", SOLIDS, "Solid E"), p_float("a", 1.0, 0.5, 2.0, "Size a")),
    examples=({"density": "sum", "solid": "tetrahedron", "a": 1.0}, {"density": "one", "solid": "wedge", "a": 2.0},
              {"density": "height", "solid": "box", "a": 1.5}, {"density": "product", "solid": "tetrahedron", "a": 2.0}),
    invalid_examples=({"a": 3.0}, {"solid": "cone"}),
    assumptions=("Solids described with z-limits over a type-I base",), limitations=("Polynomial densities",),
    compute=_triple_compute, oracle=_triple_oracle, teach=_triple_teach,
    oracle_method="Exact iterated SymPy integration and slab additivity", result_kind="numerical",
    difficulty="intermediate", prerequisites=("em.multivariable_calculus.double_integral",), visual_family="bars")


# ============================================================================ coordinate transformations


SYSTEMS = ("polar", "cylindrical", "spherical")
RADIAL: dict[str, tuple[str, str]] = {"one": ("1", "1"), "r2": ("x² + y²", "x**2 + y**2"),
                                      "gauss": ("exp(−(x² + y²))", "exp(-(x**2 + y**2))"), "z2": ("z²", "z**2")}
JAC_TEXT = {"polar": "r", "cylindrical": "r", "spherical": "ρ² sin φ"}


def _coord_ok(p):
    if p["integrand"] == "z2" and p["system"] == "polar":
        raise ValueError("z² needs a three-dimensional region")


def _coord_ranges(p, r0=0.0, r1=None):
    R, H = p["R"], p["H"]
    r1 = R if r1 is None else r1
    return {"polar": [(r0, r1), (0.0, 2 * math.pi)], "cylindrical": [(r0, r1), (0.0, 2 * math.pi), (0.0, H)],
            "spherical": [(r0, r1), (0.0, math.pi), (0.0, 2 * math.pi)]}[p["system"]]


def _coord_compute(p):
    f = RADIAL[p["integrand"]][1]
    ci = calc.coordinate_integral(f, p["system"], _coord_ranges(p), order=24)
    edges = np.linspace(0.0, p["R"], 7)
    shells = [calc.coordinate_integral(f, p["system"], _coord_ranges(p, float(edges[i]), float(edges[i + 1])), order=16)["value"]
              for i in range(6)]
    return {"value": ci["value"], "jacobian_factor": ci["jacobian_factor"], "shell_edges": edges,
            "shells": np.array(shells), "R2": p["R"] ** 2}


def _coord_oracle(p, e):
    f = RADIAL[p["integrand"]][1]
    R, H, sysn = p["R"], p["H"], p["system"]
    if sysn == "polar":
        names, box, ind = XY, [(-R, R), (-R, R)], f"heaviside({R * R!r} - x**2 - y**2)"
        jac_pt, jac_expect, jvars = (0.7, 0.3), 0.7, ("r", "theta")
    elif sysn == "cylindrical":
        names, box, ind = ("x", "y", "z"), [(-R, R), (-R, R), (0.0, H)], f"heaviside({R * R!r} - x**2 - y**2)"
        jac_pt, jac_expect, jvars = (0.7, 0.3, 0.2), 0.7, ("r", "theta", "z")
    else:
        names, box, ind = ("x", "y", "z"), [(-R, R)] * 3, f"heaviside({R * R!r} - x**2 - y**2 - z**2)"
        jac_pt, jac_expect, jvars = (0.7, 0.6, 0.2), 0.49 * math.sin(0.6), ("rho", "fi", "theta")
    est, se = ref.monte_carlo_integral(f, box, names, samples=400_000, seed=7, indicator=ind)
    jf = e["jacobian_factor"].replace("phi", "fi")
    out = [holds("monte_carlo_cartesian", abs(est - e["value"]) <= 6 * se + 1e-6,
                 f"MC {est:.6g} ± {se:.2g} vs {e['value']:.10g}", "seeded Monte Carlo in Cartesian coordinates"),
           close("jacobian_factor", ref.mp_value(jf, jvars, jac_pt), jac_expect, tol=1e-12,
                 method="closed form r or ρ² sin φ"),
           close("shells_add_up", float(np.sum(e["shells"])), e["value"], tol=1e-9, method="additivity over shells")]
    if p["integrand"] == "one":
        closed = {"polar": math.pi * R * R, "cylindrical": math.pi * R * R * H, "spherical": 4 / 3 * math.pi * R ** 3}[sysn]
        out.append(close("closed_form_measure", e["value"], closed, tol=1e-10, method="πR², πR²H, 4πR³/3"))
    return out


def _coord_teach(p, e):
    fd = RADIAL[p["integrand"]][0]
    sysn, R = p["system"], p["R"]
    jt = JAC_TEXT[sysn]
    edges = e["shell_edges"]
    circles = tuple(Curve(f"ring{i}", parametric=f"{float(r)!r}*cos(t); {float(r)!r}*sin(t)", t_range=(0.0, 2 * math.pi),
                          role="secondary") for i, r in enumerate(edges[1:]))
    rays = tuple(Segment(f"ray{k}", (0.0, 0.0), (R * math.cos(k * math.pi / 4), R * math.sin(k * math.pi / 4)),
                         role="tertiary", arrow=False) for k in range(8))
    r1, r2 = float(edges[4]), float(edges[5])
    cell = tuple((r * math.cos(t), r * math.sin(t)) for r, t in
                 [(r1, 0.0), (r2, 0.0), (r2, math.pi / 8), (r2, math.pi / 4), (r1, math.pi / 4), (r1, math.pi / 8)])
    lim = (-1.15 * R, 1.15 * R)
    grid = PlotView(
        title="A polar grid: cells widen with r" if sysn != "spherical" else "Cross-section of spherical shells",
        x_range=lim, y_range=lim, equal_aspect=True, curves=circles, segments=rays,
        regions=(Region("cell", cell, role="highlight", label="dA"),),
        beats=(Beat("Describe points by distance and angle instead of x and y.",
                    show=tuple(c.id for c in circles) + tuple(s.id for s in rays)),
               Beat("A grid cell is not a square: its width grows in proportion to the radius.", show=("cell",),
                    step="dA = r dr dθ" if sysn != "spherical" else "dV = ρ² sin φ dρ dφ dθ"),
               Beat(f"So every integral picks up the Jacobian factor {jt}.", step=f"|det J| = {jt}")),
        panel_title="Jacobian factor", evidence=("jacobian_factor",))
    n = len(e["shells"])
    labels = tuple(f"{fmt(edges[i], 2)}–{fmt(edges[i + 1], 2)}" for i in range(n))
    bars = BarsView(
        title="Contribution of each radial shell", values=tuple(float(v) for v in e["shells"]), labels=labels,
        frames=tuple((float(k), tuple(float(v) if i <= k else 0.0 for i, v in enumerate(e["shells"])), (k,)) for k in range(n)),
        beats=(Beat(f"Integrate {fd} over the region shell by shell, from the centre outward."),
               Beat("Outer shells contribute more, partly because the Jacobian factor grows with radius.",
                    animate=("bars", 0, n - 1)),
               Beat(f"Altogether the integral is {fmt(e['value'])}.", step=f"total = {fmt(e['value'])}")),
        panel_title="Shells add up", evidence=("shells", "value"))
    region = {"polar": f"the disk of radius {fmt(R)}", "cylindrical": f"a cylinder of radius {fmt(R)} and height {fmt(p['H'])}",
              "spherical": f"a ball of radius {fmt(R)}"}[sysn]
    return Teaching(
        hook="Integrating over a disk in x and y gives square roots everywhere. Why does switching to polar make it easy?",
        intuition="Use coordinates that fit the region's shape, but pay the toll: the stretch factor of the coordinate map.",
        steps=(Step("x = r cos θ, y = r sin θ", "Polar coordinates; cylindrical adds z; spherical uses ρ, φ, θ."),
               Step("dA = |det ∂(x, y)/∂(r, θ)| dr dθ = r dr dθ", "The Jacobian determinant converts cell sizes."),
               Step("dV = ρ² sin φ dρ dφ dθ in spherical coordinates", "In 3D the factor is ρ² sin φ.")),
        visuals=(grid, bars),
        takeaway="Changing coordinates simplifies the limits; the Jacobian determinant keeps the integral honest.",
        misconception=("dA = dr dθ", "dA = r dr dθ: forgetting the Jacobian undercounts the outer region"),
        result_lines=(f"∫ {fd} over {region} = {fmt(e['value'])}"[:96], f"Jacobian factor = {jt}"),
        practice=(Practice(f"Integrate {fd} over {region}."[:93], fmt(e["value"]), f"Use the factor {jt}."),),
        application="Heat flow in pipes (cylindrical), gravitational and electric fields of spheres (spherical).")


COORD = Capability(
    id="em.multivariable_calculus.coordinate_change", domain="engineering_math", category=CAT,
    title="Coordinate transformations in integrals",
    summary="Integrate over disks, cylinders and balls in polar, cylindrical and spherical coordinates with the Jacobian.",
    objectives=("Choose coordinates that fit a region", "Include the Jacobian factor", "Evaluate the transformed integral"),
    topics=("Coordinate transformations",),
    params=(p_choice("system", "polar", SYSTEMS, "Coordinate system"),
            p_choice("integrand", "gauss", tuple(RADIAL), "Integrand in Cartesian form"),
            p_float("R", 1.0, 0.5, 2.0, "Radius"), p_float("H", 1.0, 0.5, 2.0, "Cylinder height (cylindrical only)")),
    examples=({"system": "polar", "integrand": "gauss", "R": 1.0, "H": 1.0},
              {"system": "cylindrical", "integrand": "r2", "R": 1.5, "H": 2.0},
              {"system": "spherical", "integrand": "one", "R": 1.2, "H": 1.0},
              {"system": "spherical", "integrand": "z2", "R": 1.0, "H": 1.0}),
    invalid_examples=({"system": "polar", "integrand": "z2"}, {"R": 4.0}),
    assumptions=("Regions centred at the origin", "Spherical φ is the polar angle from +z"),
    limitations=("Disks, cylinders and balls only",),
    compute=_coord_compute, oracle=_coord_oracle, teach=_coord_teach,
    oracle_method="Seeded Monte Carlo in Cartesian coordinates, closed-form Jacobian and measures",
    result_kind="numerical", difficulty="intermediate",
    prerequisites=("em.multivariable_calculus.jacobian", "em.multivariable_calculus.double_integral"),
    cross_check=_coord_ok, visual_family="plot")


# ============================================================================ Taylor expansion in two variables


def _taylor_compute(p):
    f = FUNCS_T2[p["function"]][1]
    t2 = calc.taylor_2d(f, [p["x0"], p["y0"]], radius=p["radius"])
    keep = [i for i in range(len(t2["radii"])) if t2["linear_errors"][i] > 1e-12 and t2["quadratic_errors"][i] > 1e-12]
    r = t2["radii"][keep]
    lo, qo = _finite_list(t2["linear_orders"]), _finite_list(t2["quadratic_orders"])
    return {"f0": t2["value"], "gradient": t2["gradient"], "hessian": t2["hessian"], "polynomial": t2["polynomial"],
            "radii": r, "linear_errors": t2["linear_errors"][keep], "quadratic_errors": t2["quadratic_errors"][keep],
            "log_r": np.log10(r), "log_lin": np.log10(t2["linear_errors"][keep]),
            "log_quad": np.log10(t2["quadratic_errors"][keep]),
            "linear_order": lo[-1] if lo else 0.0, "quadratic_order": qo[-1] if qo else 0.0,
            "quadratic_halving_factor": 2.0 ** (qo[-1] if qo else 0.0)}


def _taylor_ok(p):
    f = FUNCS_T2[p["function"]][1]
    t2 = calc.taylor_2d(f, [p["x0"], p["y0"]], radius=p["radius"])
    good = sum(1 for a, b in zip(t2["linear_errors"], t2["quadratic_errors"]) if a > 1e-12 and b > 1e-12)
    if good < 3:
        raise ValueError("the expansion is exact or nearly exact here; choose another point")


def _taylor_oracle(p, e):
    f = FUNCS_T2[p["function"]][1]
    pt = (p["x0"], p["y0"])
    return [close("value", e["f0"], ref.mp_value(f, XY, pt), method="30-digit evaluation"),
            all_close("gradient", e["gradient"], ref.mp_gradient(f, XY, pt), tol=1e-9, method="mpmath gradient"),
            all_close("hessian", e["hessian"], ref.mp_hessian(f, XY, pt), tol=1e-8, method="mpmath Hessian"),
            holds("linear_order_at_least_2", e["linear_order"] >= 1.8, f"{e['linear_order']:.3f}", "remainder O(h²)"),
            holds("quadratic_order_at_least_3", e["quadratic_order"] >= 2.7, f"{e['quadratic_order']:.3f}", "remainder O(h³)"),
            holds("quadratic_not_worse", e["quadratic_errors"][-1] <= e["linear_errors"][-1] * (1 + 1e-9) + 1e-14,
                  "adding the Hessian term never hurts at small h", "comparison")]


def _taylor_teach(p, e):
    disp = FUNCS_T2[p["function"]][0]
    g, H = e["gradient"], e["hessian"]
    lr, ll, lq = e["log_r"], e["log_lin"], e["log_quad"]
    plot = PlotView(
        title="Error of first- and second-order models", x_range=padded_range(list(lr)),
        y_range=padded_range(list(ll) + list(lq)), x_label="log₁₀ distance", y_label="log₁₀ max error",
        curves=(Curve("lin", points=_pts(lr, ll), role="secondary", label="linear"),
                Curve("quad", points=_pts(lr, lq), role="primary", label="quadratic")),
        markers=(Marker("lend", (float(lr[-1]), float(ll[-1])), role="secondary"),
                 Marker("qend", (float(lr[-1]), float(lq[-1])), role="highlight")),
        beats=(Beat("Measure each model's worst error on circles of shrinking radius, on log scales."),
               Beat(f"The linear model's error falls with slope about {fmt(e['linear_order'], 3)}.", show=("lin", "lend"),
                    step=f"linear: order ≈ {fmt(e['linear_order'], 3)}"),
               Beat(f"Adding the Hessian term steepens it to about {fmt(e['quadratic_order'], 3)}: each halving now gains a factor of about {fmt(e['quadratic_halving_factor'], 2)}.",
                    show=("quad", "qend"), step=f"quadratic: order ≈ {fmt(e['quadratic_order'], 3)}")),
        panel_title="Order of accuracy", evidence=("linear_errors", "quadratic_errors"))
    mat = MatrixView(
        title="Ingredients of the expansion",
        rows=(("f(p)", fmt(e["f0"]), ""), ("∇f", fmt(g[0]), fmt(g[1])), ("H row 1", fmt(H[0][0]), fmt(H[0][1])),
              ("H row 2", fmt(H[1][0]), fmt(H[1][1]))),
        beats=(Beat(f"At {_vec((p['x0'], p['y0']))} the function {disp} has value {fmt(e['f0'])}.", step=f"f(p) = {fmt(e['f0'])}"),
               Beat(f"Its gradient {_vec(g)} gives the tilt.", step=f"∇f = {_vec(g)}"),
               Beat("The Hessian gives the curvature; half of the quadratic form completes the model.",
                    step="T₂ = f + ∇f·d + ½ dᵀ H d")),
        panel_title="Second-order Taylor model", evidence=("gradient", "hessian"))
    return Teaching(
        hook="A plane matches a surface's tilt. What does it take to also match its bend?",
        intuition="Add a quadratic bowl or saddle shaped by the Hessian on top of the tangent plane.",
        steps=(Step("f(p + d) ≈ f(p) + ∇f(p)·d + ½ dᵀ H(p) d", "The second-order Taylor polynomial."),
               Step("linear remainder O(|d|²), quadratic remainder O(|d|³)", "Each extra order adds one power of accuracy."),
               Step("H symmetric: fxy = fyx", "Mixed partials agree for smooth functions.")),
        visuals=(mat, plot),
        takeaway="The second-order Taylor model adds Hessian curvature to the tangent plane and gains one order of accuracy.",
        misconception=("more terms always help at any distance", "Taylor models are local: far from p a higher order can be worse"),
        result_lines=(f"∇f = {_vec(g)}", f"orders ≈ {fmt(e['linear_order'], 3)} (linear), {fmt(e['quadratic_order'], 3)} (quadratic)"),
        practice=(Practice(f"What is ∂²f/∂x² of {disp} at p?", fmt(H[0][0]), "Top-left entry of the Hessian."),),
        application="Newton's method and trust-region optimizers use this quadratic model at every step.")


TAYLOR2 = Capability(
    id="em.multivariable_calculus.taylor_two_variables", domain="engineering_math", category=CAT,
    title="Taylor expansion in two variables",
    summary="Build the second-order Taylor model from gradient and Hessian and measure its error order.",
    objectives=("Write the quadratic Taylor polynomial", "Use the Hessian as curvature", "Compare error orders"),
    topics=("Taylor expansion in multiple variables",),
    params=(p_choice("function", "exp_cos", tuple(FUNCS_T2), "Function f(x, y)"),
            p_float("x0", 0.3, -1.5, 1.5, "x-coordinate"), p_float("y0", 0.4, -1.5, 1.5, "y-coordinate"),
            p_float("radius", 0.5, 0.2, 1.0, "Largest test radius")),
    examples=({"function": "exp_cos", "x0": 0.3, "y0": 0.4, "radius": 0.5},
              {"function": "hill", "x0": 0.5, "y0": -0.5, "radius": 0.6},
              {"function": "log_bowl", "x0": 1.0, "y0": 0.5, "radius": 0.4},
              {"function": "ripple", "x0": 0.2, "y0": 0.6, "radius": 0.5}),
    invalid_examples=({"radius": 0.01}, {"function": "bowl"}),
    assumptions=("f three times continuously differentiable near p",),
    limitations=("Errors sampled on 16 directions per radius",),
    compute=_taylor_compute, oracle=_taylor_oracle, teach=_taylor_teach,
    oracle_method="mpmath gradient and Hessian; observed remainder orders", result_kind="numerical",
    difficulty="advanced", prerequisites=("em.multivariable_calculus.tangent_plane", "em.multivariable_calculus.critical_points"),
    cross_check=_taylor_ok, visual_family="plot")


CAPABILITIES = (PARTIALS, GRADIENT, TANGENT, JACOBIAN, CHAIN, CRITICAL, LAGRANGE, DOUBLE, TRIPLE, COORD, TAYLOR2)

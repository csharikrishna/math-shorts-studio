"""Partial derivatives, gradients, tangent planes, Jacobians, and chain rule."""

from __future__ import annotations

import math
import numpy as np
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
)
from studio.advanced.visuals import (
    Beat,
    BarsView,
    Curve,
    Field,
    HeatmapView,
    Marker,
    MatrixView,
    Mover,
    MovingVector,
    PlotView,
    Region,
    Segment,
    padded_range,
)
from studio.mathcore import calculus as calc
from studio.mathcore.reference import calculus_ref as ref
from studio.engineering_math.calculus.common import (
    CAT,
    XY,
    FUNCS,
    _vec,
    _pts,
    _poly,
    _finite_list,
)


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

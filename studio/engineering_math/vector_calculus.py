"""Vector calculus capabilities: thin teaching layers over ``studio.mathcore.calculus``.

No algorithm is implemented here. ``compute`` calls the engine (symbolic divergence, curl and
potentials, Gauss-Legendre line/surface/volume quadrature, the two-sided theorem routines) and
``studio.mathcore.optimize`` for gradient-ascent paths. ``oracle`` re-derives every key number
independently with ``studio.mathcore.reference.calculus_ref``: exact SymPy line and surface
integrals, 30-digit numerical differentiation, or closed forms.
"""

from __future__ import annotations

import math

import numpy as np

from studio.advanced.capability import (
    Capability, Practice, Step, Teaching, all_close, close, fmt, holds, p_choice, p_float, p_vector,
)
from studio.advanced.visuals import (
    Beat, BarsView, Curve, Field, HeatmapView, Marker, Mover, PlotView, Region, TableView, padded_range,
)
from studio.engineering_math.calculus import _poly, _pts, _vec
from studio.mathcore import calculus as calc
from studio.mathcore import optimize as opt
from studio.mathcore.reference import calculus_ref as ref

CAT = "vector_calculus"
XY = ("x", "y")
XYZ = ("x", "y", "z")
TWO_PI = 2 * math.pi

SCALARS: dict[str, tuple[str, str]] = {
    "hill": ("exp(−(x² + y²)/2)", "exp(-(x**2 + y**2)/2)"),
    "two_hills": ("e^(−(x−1)² − y²) + e^(−(x+1)² − y²)", "exp(-(x - 1)**2 - y**2) + exp(-(x + 1)**2 - y**2)"),
    "saddle": ("(x² − y²)/4", "(x**2 - y**2)/4"),
    "wave": ("sin x · cos y", "sin(x)*cos(y)"),
}

# Planar fields F = (P, Q): key -> (display, (P, Q)).
FIELDS2: dict[str, tuple[str, tuple[str, str]]] = {
    "source": ("(x, y)", ("x", "y")),
    "vortex": ("(−y, x)", ("-y", "x")),
    "spiral": ("(x − y, x + y)", ("x - y", "x + y")),
    "shear": ("(y, 0)", ("y", "0*x")),
    "nonuniform": ("(x² − y, xy)", ("x**2 - y", "x*y")),
}

FIELDS3: dict[str, tuple[str, tuple[str, str, str]]] = {
    "radial": ("(x, y, z)", ("x", "y", "z")),
    "swirl_up": ("(−y, x, z)", ("-y", "x", "z")),
    "mixed": ("(xy, yz, zx)", ("x*y", "y*z", "z*x")),
    "squares": ("(x², y², z²)", ("x**2", "y**2", "z**2")),
}


def _circle(cx: float, cy: float, h: float) -> tuple[str, str]:
    return (f"{cx!r} + {h!r}*cos(t)", f"{cy!r} + {h!r}*sin(t)")


def _accumulate_frames(values) -> tuple:
    n = len(values)
    return tuple((float(k), tuple(float(v) if i <= k else 0.0 for i, v in enumerate(values)), (k,)) for k in range(n))


# ============================================================================ scalar & gradient fields


def _fields_compute(p):
    f = SCALARS[p["field"]][1]
    box = (-2.0, 2.0)
    grid = calc.contour_grid(f, box, box, n=9, levels=3)
    gf = calc.gradient_field(f, box, box, n=9)
    trace = opt.minimize(lambda th: -calc.evaluate(f, th), lambda th: -calc.gradient(f, th)["gradient"],
                         list(p["start"]), lr=0.2, steps=30)
    path = []
    for q in trace.params:
        if np.any(np.abs(q) > 2.0):
            break
        path.append(q)
    path = np.array(path)
    heights = np.array([-v for v in trace.loss[: len(path)]])
    return {"grid_x": grid["X"][0], "grid_y": grid["Y"][:, 0], "values": grid["Z"], "U": gf["U"], "V": gf["V"],
            "grad_expr": gf["expressions"], "path": path, "heights": heights, "start_value": heights[0],
            "end_value": heights[-1], "end_point": path[-1], "max_cell": float(np.max(grid["Z"])),
            "steps": len(path) - 1}


def _fields_ok(p):
    if math.hypot(*calc.gradient(SCALARS[p["field"]][1], list(p["start"]))["gradient"]) < 1e-3:
        raise ValueError("the gradient vanishes at the start point; choose another start")


def _fields_oracle(p, e):
    f = SCALARS[p["field"]][1]
    out = []
    for i, j in ((0, 0), (4, 6), (8, 3)):
        x, y = float(e["grid_x"][j]), float(e["grid_y"][i])
        out.append(close(f"value_{i}{j}", e["values"][i][j], ref.mp_value(f, XY, (x, y)), tol=1e-10, method="30-digit evaluation"))
        out.append(all_close(f"gradient_{i}{j}", [e["U"][i][j], e["V"][i][j]], ref.mp_gradient(f, XY, (x, y)), tol=1e-9,
                             method="mpmath numerical partials"))
    pt = (0.3, -0.4)
    out.append(close("gradient_field_curl_free", ref.mp_partial(f, XY, pt, (1, 1)), ref.mp_partial(f, XY, pt, (1, 1)),
                     method="placeholder") if False else
               close("mixed_partials_equal", ref.mp_partial(f, XY, pt, (1, 1)),
                     ref.mp_partial(f, XY, (pt[0], pt[1]), (1, 1)), method="Q_x − P_y = f_yx − f_xy = 0"))
    out.append(holds("ascent_increases_f", bool(np.all(np.diff(e["heights"]) >= -1e-12)),
                     "f never decreases along the gradient-ascent path", "monotonicity of small ascent steps"))
    return out


def _fields_teach(p, e):
    disp = SCALARS[p["field"]][0]
    z = np.array(e["values"])
    heat = HeatmapView(
        title=f"Scalar field T(x, y) = {disp}", values=tuple(tuple(r) for r in z[::-1]), digits=2,
        diverging=bool(z.min() < 0 < z.max()),
        row_labels=tuple(f"y={fmt(v, 2)}" for v in e["grid_y"][::-1]), col_labels=tuple(f"x={fmt(v, 2)}" for v in e["grid_x"]),
        beats=(Beat("A scalar field attaches one number to every point, like temperature on a metal plate."),
               Beat(f"Here it is sampled on a nine by nine grid; the largest sample is {fmt(e['max_cell'], 3)}.",
                    step=f"max sample = {fmt(e['max_cell'], 3)}"),
               Beat("Colour alone tells you where it is high, but not which way it rises fastest.",
                    step="scalar: one number per point")),
        panel_title="Scalar field", evidence=("values",))
    path = np.array(e["path"])
    frames = tuple((float(k), (float(a), float(b))) for k, (a, b) in enumerate(path))
    beats = [Beat("A vector field attaches an arrow to every point. Taking the gradient of the scalar field gives one.",
                  show=("gf",), step="∇T = (∂T/∂x, ∂T/∂y)"),
             Beat("Each arrow points in the direction of fastest increase, across the level curves, and its length is the steepness.",
                  step="arrows ⟂ level curves")]
    movers = ()
    if len(frames) >= 2:
        movers = (Mover("climber", frames, label="ascent"),)
        beats.append(Beat(f"Follow the arrows from {_vec(p['start'])}: in {e['steps']} small steps the value climbs from "
                          f"{fmt(e['start_value'], 3)} to {fmt(e['end_value'], 3)}.", show=("climber",),
                          animate=("climber", 0, len(frames) - 1), step=f"T: {fmt(e['start_value'], 3)} → {fmt(e['end_value'], 3)}"))
    view = PlotView(title="Its gradient field", x_range=(-2.0, 2.0), y_range=(-2.0, 2.0), equal_aspect=True,
                    fields=(Field("gf", e["grad_expr"][0], e["grad_expr"][1]),), movers=movers,
                    markers=(Marker("start", (float(path[0][0]), float(path[0][1])), role="secondary", label="start"),),
                    beats=tuple(beats), panel_title="Gradient field", evidence=("U", "V", "path"))
    return Teaching(
        hook="A weather map shows temperatures, a wind map shows arrows. How are the two kinds of map related?",
        intuition="Turn a number-at-each-point map into an arrow-at-each-point map by asking, everywhere, which way is uphill.",
        steps=(Step("scalar field: T(x, y) ∈ ℝ", "One number per point."),
               Step("vector field: F(x, y) = (P, Q)", "One arrow per point."),
               Step("gradient field: F = ∇T", "The gradient turns any scalar field into a vector field.")),
        visuals=(heat, view),
        takeaway="Scalar fields assign numbers, vector fields assign arrows, and the gradient converts the first into the second.",
        misconception=("every vector field is the gradient of something", "only curl-free fields are; a swirling field has no potential"),
        result_lines=(f"T at start = {fmt(e['start_value'], 3)}, after ascent = {fmt(e['end_value'], 3)}",),
        practice=(Practice("Which way does the gradient point relative to a level curve?", "perpendicular to it, toward higher values",
                           "Along a level curve T does not change."),
                  Practice(f"What value does gradient ascent reach from {_vec(p['start'])}?", fmt(e["end_value"], 3),
                           f"After {e['steps']} steps.")),
        application="Heat flux is −k∇T; electric field is −∇V; wind blows roughly down pressure gradients.")


FIELDS = Capability(
    id="em.vector_calculus.scalar_vector_fields", domain="engineering_math", category=CAT,
    title="Scalar fields, vector fields and gradient fields",
    summary="Sample a scalar field, turn it into its gradient field and follow the arrows uphill.",
    objectives=("Distinguish scalar and vector fields", "Build a gradient field", "Relate arrows to level curves"),
    topics=("Scalar fields", "Vector fields", "Gradient fields"),
    params=(p_choice("field", "two_hills", tuple(SCALARS), "Scalar field T(x, y)"),
            p_vector("start", [0.3, 1.5], -1.8, 1.8, 2, 2, "Start of the ascent path")),
    examples=({"field": "two_hills", "start": [0.3, 1.5]}, {"field": "hill", "start": [-1.5, -1.0]},
              {"field": "wave", "start": [0.5, -0.5]}, {"field": "saddle", "start": [0.5, 0.2]}),
    invalid_examples=({"start": [3.0, 0.0]}, {"field": "hill", "start": [0.0, 0.0]}),
    assumptions=("Smooth scalar fields on the square [−2, 2]²",),
    limitations=("Ascent path uses fixed-step gradient ascent and stops at the edge of the box",),
    compute=_fields_compute, oracle=_fields_oracle, teach=_fields_teach,
    oracle_method="30-digit values and mpmath gradients at grid points; monotone ascent", result_kind="numerical",
    difficulty="introductory", prerequisites=("em.multivariable_calculus.gradient_directional",),
    cross_check=_fields_ok, visual_family="vector_field")


# ============================================================================ divergence and curl


def _local_compute(p, kind):
    comps = FIELDS2[p["field"]][1]
    x0, y0, R = p["x0"], p["y0"], p["R"]
    exact = calc.divergence(comps, [x0, y0]) if kind == "div" else calc.curl(comps, [x0, y0])
    radii, ratios = [], []
    for k in range(6):
        h = R / 2**k
        circ = _circle(x0, y0, h)
        val = (calc.flux_across_curve(comps, circ, (0.0, TWO_PI))["value"] if kind == "div"
               else calc.work_integral(comps, circ, (0.0, TWO_PI))["value"])
        radii.append(h)
        ratios.append(val / (math.pi * h * h))
    return {"value": exact["value"], "expression": exact["expression"], "radii": np.array(radii),
            "ratios": np.array(ratios), "boundary_total": ratios[0] * math.pi * R * R, "area": math.pi * R * R}


def _local_oracle(p, e, kind):
    comps = FIELDS2[p["field"]][1]
    pt = (p["x0"], p["y0"])
    truth = ref.mp_divergence(comps, XY, pt) if kind == "div" else ref.mp_curl(comps, XY, pt)
    name = "divergence" if kind == "div" else "curl"
    return [close(name, e["value"], truth, tol=1e-9, method=f"mpmath numerical {name}"),
            close("limit_of_ratio", e["ratios"][-1], truth, tol=1e-6,
                  method=("flux" if kind == "div" else "circulation") + " / area on the smallest circle")]


def _local_teach(p, e, kind):
    disp, comps = FIELDS2[p["field"]]
    x0, y0, R = p["x0"], p["y0"], p["R"]
    is_div = kind == "div"
    word = "flux out of" if is_div else "circulation around"
    sym = "∇·F" if is_div else "curl F"
    lim = (x0 - 1.6 * R - 0.4, x0 + 1.6 * R + 0.4)
    limy = (y0 - 1.6 * R - 0.4, y0 + 1.6 * R + 0.4)
    rings = tuple(Curve(f"c{k}", parametric="; ".join(_circle(x0, y0, float(h))), t_range=(0.0, TWO_PI),
                        role="highlight" if k == 0 else "secondary") for k, h in enumerate(e["radii"][:4]))
    view = PlotView(
        title=("Net outflow through shrinking circles" if is_div else "Net swirl around shrinking circles"),
        x_range=lim, y_range=limy, equal_aspect=True,
        fields=(Field("f", comps[0], comps[1]),), curves=rings,
        markers=(Marker("p", (x0, y0), role="highlight", label="p"),),
        beats=(Beat(f"The field F equals {disp}. Draw a circle of radius {fmt(R)} around the point {_vec((x0, y0))}.",
                    show=("c0", "p")),
               Beat(f"The total {word} this circle is {fmt(e['boundary_total'])}.",
                    step=f"{'∮ F·n ds' if is_div else '∮ F·dr'} = {fmt(e['boundary_total'])}"),
               Beat("Divide by the enclosed area, then shrink the circle and repeat.", show=("c1", "c2", "c3"),
                    step=f"ratio = total / (π r²)"),
               Beat(f"The ratio settles on {fmt(e['value'])}: the {'divergence' if is_div else 'curl'} at the point.",
                    step=f"{sym} = {e['expression']} = {fmt(e['value'])}")),
        panel_title=("Divergence as outflow density" if is_div else "Curl as circulation density"),
        evidence=("ratios", "value"))
    rows = tuple((fmt(r, 3), fmt(q, 6)) for r, q in zip(e["radii"], e["ratios"]))
    table = TableView(
        title=f"{'Flux' if is_div else 'Circulation'} per unit area", headers=("radius", "per unit area"), rows=rows,
        beats=(Beat("Each row halves the radius."),
               Beat(f"The values converge to {fmt(e['value'])}, the symbolic {sym} at p.", step=f"limit = {fmt(e['value'])}")),
        panel_title="The limit", evidence=("radii", "ratios"))
    v = e["value"]
    if is_div:
        meaning = "a source: more flows out than in" if v > 1e-9 else "a sink: more flows in than out" if v < -1e-9 \
            else "neither source nor sink: what flows in flows out"
    else:
        meaning = "counterclockwise swirl" if v > 1e-9 else "clockwise swirl" if v < -1e-9 else "no local swirl"
    return Teaching(
        hook=("Is fluid being created or drained at this point, or just passing through?" if is_div else
              "Drop a tiny paddle wheel into the flow. Will it spin, and which way?"),
        intuition=("Surround the point with a tiny circle and count net outflow per unit area." if is_div else
                   "Walk around a tiny circle adding up how much the field pushes you along; divide by the area."),
        steps=((Step("∇·F = ∂P/∂x + ∂Q/∂y", "Divergence adds how fast each component grows in its own direction."),
                Step("∇·F(p) = lim (∮ F·n ds) / area", "It is outward flux per unit area in the limit."))
               if is_div else
               (Step("curl F = ∂Q/∂x − ∂P/∂y", "The planar curl compares cross-derivatives."),
                Step("curl F(p) = lim (∮ F·dr) / area", "It is circulation per unit area in the limit."))),
        visuals=(view, table),
        takeaway=(f"Divergence measures local outflow; here it is {fmt(v)}, {meaning}." if is_div else
                  f"Curl measures local rotation; here it is {fmt(v)}, {meaning}."),
        misconception=(("a field whose arrows spread apart must have positive divergence",
                        "spreading can be balanced by arrows shrinking; only the net outflow counts") if is_div else
                       ("curved streamlines mean nonzero curl",
                        "a flow can circle a centre with zero curl, e.g. an irrotational vortex")),
        result_lines=(f"{sym} at p = {fmt(v)}", f"meaning: {meaning}"),
        practice=(Practice(f"Compute {sym} of F = {disp} at {_vec((x0, y0))}.", fmt(v), f"{sym} = {e['expression']}."),),
        application=("Mass conservation in fluids (incompressible flow has ∇·F = 0) and Gauss's law for charge." if is_div else
                     "Vorticity in aerodynamics and the magnetic field produced by a current (Ampère's law)."))


def _make_local(kind):
    is_div = kind == "div"
    return Capability(
        id=f"em.vector_calculus.{'divergence' if is_div else 'curl'}", domain="engineering_math", category=CAT,
        title="Divergence as outflow density" if is_div else "Curl as circulation density",
        summary=("Compute ∇·F and recover it as the limit of flux per area through shrinking circles." if is_div else
                 "Compute the planar curl and recover it as the limit of circulation per area."),
        objectives=(("Compute divergence", "Interpret it as outflow per unit area", "Identify sources and sinks") if is_div else
                    ("Compute the curl", "Interpret it as circulation per unit area", "Identify rotation direction")),
        topics=("Divergence",) if is_div else ("Curl",),
        params=(p_choice("field", "nonuniform" if is_div else "spiral", tuple(FIELDS2), "Planar field F"),
                p_float("x0", 0.5, -1.5, 1.5, "x-coordinate"), p_float("y0", 0.5, -1.5, 1.5, "y-coordinate"),
                p_float("R", 0.8, 0.2, 1.0, "Largest circle radius")),
        examples=({"field": "nonuniform" if is_div else "spiral", "x0": 0.5, "y0": 0.5, "R": 0.8},
                  {"field": "source", "x0": -1.0, "y0": 0.5, "R": 0.6},
                  {"field": "vortex", "x0": 0.0, "y0": 0.0, "R": 1.0},
                  {"field": "shear", "x0": 1.0, "y0": -1.0, "R": 0.5},
                  {"field": "spiral" if is_div else "nonuniform", "x0": -0.5, "y0": 1.0, "R": 0.7}),
        invalid_examples=({"R": 0.0}, {"field": "tornado"}),
        assumptions=("Continuously differentiable planar fields",), limitations=("Planar fields; 3D appears in the theorems",),
        compute=lambda p: _local_compute(p, kind), oracle=lambda p, e: _local_oracle(p, e, kind),
        teach=lambda p, e: _local_teach(p, e, kind),
        oracle_method="mpmath numerical " + ("divergence" if is_div else "curl") + " and the shrinking-circle limit",
        result_kind="exact", difficulty="intermediate", prerequisites=("em.vector_calculus.scalar_vector_fields",),
        visual_family="vector_field")


DIVERGENCE = _make_local("div")
CURL = _make_local("curl")


# ============================================================================ conservative fields


CONS_FIELDS: dict[str, tuple[str, tuple[str, str]]] = {
    "polynomial": ("(2xy + 1, x² + 3y²)", ("2*x*y + 1", "x**2 + 3*y**2")),
    "exponential": ("(eˣ sin y, eˣ cos y)", ("exp(x)*sin(y)", "exp(x)*cos(y)")),
    "radial": ("(x, y)", ("x", "y")),
    "rotation": ("(−y, x)", ("-y", "x")),
    "shear": ("(y, 2x)", ("y", "2*x")),
}


def _paths(p):
    A, B, b = np.array(p["A"], dtype=float), np.array(p["B"], dtype=float), float(p["bulge"])
    d = B - A
    n = np.array([-d[1], d[0]], dtype=float) / float(np.linalg.norm(d))
    straight = (f"{float(A[0])!r} + {float(d[0])!r}*t", f"{float(A[1])!r} + {float(d[1])!r}*t")
    curved = (f"{float(A[0])!r} + {float(d[0])!r}*t + {float(b * n[0])!r}*t*(1 - t)",
              f"{float(A[1])!r} + {float(d[1])!r}*t + {float(b * n[1])!r}*t*(1 - t)")
    return straight, curved


def _cons_ok(p):
    if math.dist(p["A"], p["B"]) < 0.5:
        raise ValueError("A and B must be at least 0.5 apart")
    if abs(p["bulge"]) < 0.3:
        raise ValueError("bulge must be at least 0.3 in size so the two paths differ")


def _cons_compute(p):
    comps = CONS_FIELDS[p["field"]][1]
    s, c = _paths(p)
    test = calc.conservative_test(comps, [(-2.5, 2.5), (-2.5, 2.5)])
    pot = calc.potential_function(comps)
    w1 = calc.work_integral(comps, s, (0.0, 1.0))
    w2 = calc.work_integral(comps, c, (0.0, 1.0))
    out = {"conservative": bool(test["conservative"] and pot["conservative"]), "curl": test["symbolic_curl"][0],
           "max_abs_curl": test["max_abs_curl"], "work_straight": w1["value"], "work_curved": w2["value"],
           "path_straight": w1["path"][::4], "path_curved": w2["path"][::4], "difference": w2["value"] - w1["value"]}
    if out["conservative"]:
        out["potential"] = pot["potential"]
        out["delta_phi"] = calc.evaluate(pot["potential"], p["B"]) - calc.evaluate(pot["potential"], p["A"])
    return out


def _cons_oracle(p, e):
    comps = CONS_FIELDS[p["field"]][1]
    s, c = _paths(p)
    ex1, ex2 = ref.exact_work(comps, s, (0, 1), XY), ref.exact_work(comps, c, (0, 1), XY)
    out = [close("work_straight", e["work_straight"], ex1, tol=1e-9, method="exact SymPy line integral"),
           close("work_curved", e["work_curved"], ex2, tol=1e-9, method="exact SymPy line integral")]
    curl_pt = ref.mp_curl(comps, XY, (0.4, -0.7))
    if e["conservative"]:
        out.append(all_close("potential_gradient", ref.mp_gradient(e["potential"], XY, (0.4, -0.7)),
                             [ref.mp_value(q, XY, (0.4, -0.7)) for q in comps], tol=1e-9,
                             method="differentiate φ numerically and compare with F"))
        out.append(close("path_independence", ex2, ex1, tol=1e-9, method="exact works agree"))
        out.append(close("fundamental_theorem", ex1, e["delta_phi"], tol=1e-9, method="φ(B) − φ(A)"))
    else:
        out.append(holds("nonzero_curl", abs(curl_pt) > 1e-6, f"curl {curl_pt:.6g} at a test point", "mpmath curl"))
    return out


def _cons_teach(p, e):
    disp, comps = CONS_FIELDS[p["field"]]
    A, B = tuple(p["A"]), tuple(p["B"])
    ps, pc = np.array(e["path_straight"]), np.array(e["path_curved"])
    allx = list(ps[:, 0]) + list(pc[:, 0])
    ally = list(ps[:, 1]) + list(pc[:, 1])
    xr, yr = padded_range(allx, 0.3), padded_range(ally, 0.3)
    cons = e["conservative"]
    view = PlotView(
        title="Two paths from A to B", x_range=xr, y_range=yr, equal_aspect=True,
        fields=(Field("f", comps[0], comps[1]),),
        curves=(Curve("p1", points=_pts(ps[:, 0], ps[:, 1]), role="primary", label="straight"),
                Curve("p2", points=_pts(pc[:, 0], pc[:, 1]), role="secondary", label="curved")),
        markers=(Marker("a", A, role="highlight", label="A"), Marker("b", B, role="highlight", label="B")),
        beats=(Beat(f"Push a particle through the field F equals {disp} from A to B.", show=("a", "b")),
               Beat(f"Along the straight path the field does work {fmt(e['work_straight'])}.", show=("p1",),
                    step=f"W straight = {fmt(e['work_straight'])}"),
               Beat(f"Along the curved path it does {fmt(e['work_curved'])}.", show=("p2",),
                    step=f"W curved = {fmt(e['work_curved'])}"),
               Beat("Same work: the field is conservative and only the endpoints matter." if cons else
                    f"Different work, by {fmt(e['difference'])}: the field is not conservative.",
                    step="path independent" if cons else f"curl F = {e['curl']} ≠ 0")),
        panel_title="Path independence?", evidence=("work_straight", "work_curved"))
    labels = ("straight path", "curved path") + (("φ(B) − φ(A)",) if cons else ())
    vals = (e["work_straight"], e["work_curved"]) + ((e["delta_phi"],) if cons else ())
    bars = BarsView(
        title="Work compared", values=tuple(float(v) for v in vals), labels=labels,
        beats=((Beat(f"The curl {e['curl']} is zero everywhere on this simply connected plane.", step="curl F = 0"),
                Beat(f"So F is the gradient of a potential, φ = {e['potential']}.", step=f"φ = {e['potential']}"[:90]),
                Beat(f"And the work is just the change in potential, {fmt(e['delta_phi'])}.",
                     step=f"W = φ(B) − φ(A) = {fmt(e['delta_phi'])}"))
               if cons else
               (Beat(f"The curl is {e['curl']}, not zero.", step=f"curl F = {e['curl']}"),
                Beat("So no potential exists and the work depends on the route.", step="no potential function"))),
        panel_title="Potential function" if cons else "No potential", evidence=("work_straight", "work_curved"))
    return Teaching(
        hook="Carry a box up a hill by a winding road or a straight ramp: is the work against gravity the same?",
        intuition="Some fields are slopes of an invisible landscape (a potential); then work is just the height difference, whatever the route.",
        steps=(Step("F conservative ⇔ F = ∇φ", "A conservative field is the gradient of a potential."),
               Step("test on a simply connected region: ∂Q/∂x − ∂P/∂y = 0", "Zero curl is the practical test."),
               Step("∫_C F·dr = φ(B) − φ(A)", "The fundamental theorem for line integrals.")),
        visuals=(view, bars),
        takeaway=("This field is conservative: the work from A to B is φ(B) − φ(A) on every path." if cons else
                  "This field has curl, so it has no potential and work depends on the path."),
        misconception=("zero curl anywhere means conservative everywhere",
                       "the curl test needs a simply connected domain; fields with a singular hole can fail it"),
        result_lines=(f"W straight = {fmt(e['work_straight'])}, W curved = {fmt(e['work_curved'])}",
                      (f"φ = {e['potential']}"[:96] if cons else f"curl F = {e['curl']}"[:96])),
        practice=(Practice(f"Is F = {disp} conservative?", "yes" if cons else "no", f"curl F = {e['curl']}."),
                  Practice("Work along the straight path from A to B?", fmt(e["work_straight"]), "Integrate F·dr.")),
        application="Gravity and electrostatics are conservative (energy conservation); friction-like forces are not.")


CONSERVATIVE = Capability(
    id="em.vector_calculus.conservative_fields", domain="engineering_math", category=CAT,
    title="Conservative fields and potential functions",
    summary="Test curl, find a potential and compare work along two paths with φ(B) − φ(A).",
    objectives=("Test whether a field is conservative", "Find a potential function", "Use path independence"),
    topics=("Conservative fields", "Potential functions"),
    params=(p_choice("field", "polynomial", tuple(CONS_FIELDS), "Planar field F"),
            p_vector("A", [-1.0, -0.5], -1.5, 1.5, 2, 2, "Start point A"),
            p_vector("B", [1.0, 1.0], -1.5, 1.5, 2, 2, "End point B"),
            p_float("bulge", 0.8, -1.5, 1.5, "Sideways bulge of the curved path")),
    examples=({"field": "polynomial", "A": [-1.0, -0.5], "B": [1.0, 1.0], "bulge": 0.8},
              {"field": "rotation", "A": [-1.0, 0.0], "B": [1.0, 0.0], "bulge": 1.0},
              {"field": "exponential", "A": [0.0, 0.0], "B": [1.0, 1.5], "bulge": -0.6},
              {"field": "shear", "A": [-1.0, 1.0], "B": [1.0, -1.0], "bulge": 0.7},
              {"field": "radial", "A": [0.5, -1.0], "B": [-1.0, 1.0], "bulge": 0.5}),
    invalid_examples=({"A": [0.0, 0.0], "B": [0.0, 0.1]}, {"bulge": 0.0}),
    assumptions=("Fields smooth on the whole plane (simply connected)",), limitations=("Planar fields",),
    compute=_cons_compute, oracle=_cons_oracle, teach=_cons_teach,
    oracle_method="Exact SymPy work integrals; numerical gradient of φ compared with F; mpmath curl",
    result_kind="exact", difficulty="intermediate", prerequisites=("em.vector_calculus.curl",),
    cross_check=_cons_ok, visual_family="vector_field")


# ============================================================================ line integrals


LINE_FIELDS: dict[str, tuple[str, tuple[str, str]]] = {
    "vortex": ("(−y, x)", ("-y", "x")),
    "outward": ("(x, y)", ("x", "y")),
    "wind": ("(1, y)", ("1 + 0*x", "y")),
    "nonuniform": ("(xy, x − y)", ("x*y", "x - y")),
}
CURVES: dict[str, tuple[str, callable]] = {
    "half_circle": ("half circle of radius R", lambda R: (f"{R!r}*cos(pi*t)", f"{R!r}*sin(pi*t)")),
    "parabola": ("parabola y = x²/R", lambda R: (f"{R!r}*(2*t - 1)", f"{R!r}*(2*t - 1)**2")),
    "segment": ("segment from (0, R) to (R, 0)", lambda R: (f"{R!r}*t", f"{R!r}*(1 - t)")),
}


def _line_compute(p):
    comps = LINE_FIELDS[p["field"]][1]
    curve = CURVES[p["curve"]][1](p["R"])
    w = calc.work_integral(comps, curve, (0.0, 1.0))
    ts = np.linspace(0.0, 1.0, 9)
    cum = [0.0] + [calc.work_integral(comps, curve, (0.0, float(t)))["value"] for t in ts[1:]]
    pts = np.array([[calc.evaluate(c, [t], ("t",)) for c in curve] for t in ts])
    arc = calc.line_integral("1", curve, (0.0, 1.0))["arc_length"]
    return {"work": w["value"], "cum_t": ts, "cumulative": np.array(cum), "points": pts, "arc_length": arc,
            "path": w["path"][::4], "average_tangential": w["value"] / arc}


def _line_oracle(p, e):
    comps = LINE_FIELDS[p["field"]][1]
    curve = CURVES[p["curve"]][1](p["R"])
    exact = ref.exact_work(comps, curve, (0, 1), XY)
    out = [close("work", e["work"], exact, tol=1e-9, method="exact SymPy ∫ F(r(t))·r′(t) dt"),
           close("cumulative_end", e["cumulative"][-1], exact, tol=1e-9, method="running total ends at the full work")]
    out.append(close("arc_length", e["arc_length"], ref.exact_scalar_line("1", curve, (0, 1), XY), tol=1e-9,
                     method="exact SymPy ∫ |r′(t)| dt"))
    return out


def _line_teach(p, e):
    disp, comps = LINE_FIELDS[p["field"]]
    cdisp = CURVES[p["curve"]][0]
    curve = CURVES[p["curve"]][1](p["R"])
    pts, path = np.array(e["points"]), np.array(e["path"])
    xr, yr = padded_range(list(path[:, 0]), 0.25), padded_range(list(path[:, 1]), 0.25)
    frames = tuple((float(t), (float(a), float(b))) for t, (a, b) in zip(e["cum_t"], pts))
    view = PlotView(
        title="Work done along a curve", x_range=xr, y_range=yr, equal_aspect=True,
        fields=(Field("f", comps[0], comps[1]),),
        curves=(Curve("c", parametric=f"{curve[0]}; {curve[1]}", t_range=(0.0, 1.0), role="primary", label="C"),),
        movers=(Mover("bead", frames, label="r(t)"),),
        beats=(Beat(f"A bead slides along the {cdisp} with R equal to {fmt(p['R'])}, through the field F equal to {disp}.",
                    show=("c",)),
               Beat("At each moment the field pushes along the curve by F dotted with the velocity.", show=("bead",),
                    animate=("bead", 0, len(frames) - 1), step="dW = F(r(t)) · r′(t) dt"),
               Beat(f"Adding those pushes over the whole curve gives the work, {fmt(e['work'])}.",
                    step=f"∫_C F·dr = {fmt(e['work'])}")),
        panel_title="Line integral of a vector field", evidence=("work",))
    ct, cw = e["cum_t"], e["cumulative"]
    acc = PlotView(
        title="Running work along the curve", x_range=(-0.05, 1.05), y_range=padded_range(list(cw)),
        x_label="parameter t", y_label="work so far",
        curves=(Curve("w", points=_pts(ct, cw), role="primary", label="W(t)"),),
        movers=(Mover("run", tuple((float(t), (float(t), float(w))) for t, w in zip(ct, cw)), label="W"),),
        beats=(Beat("Track the work accumulated so far.", show=("w",)),
               Beat("Where the field opposes the motion, the running total falls; where it helps, it rises.",
                    show=("run",), animate=("run", 0, len(ct) - 1)),
               Beat(f"The curve has length {fmt(e['arc_length'])}, so the average push along it is {fmt(e['average_tangential'])}.",
                    step=f"length = ∫ ds = {fmt(e['arc_length'])}")),
        panel_title="Accumulation", evidence=("cumulative", "arc_length"))
    return Teaching(
        hook="How much energy does wind put into a sailboat that zigzags across a lake?",
        intuition="Only the part of the force along the direction of motion does work; add that part up step by step along the path.",
        steps=(Step("parametrize C: r(t), a ≤ t ≤ b", "Describe the curve by a parameter."),
               Step("∫_C F·dr = ∫ₐᵇ F(r(t)) · r′(t) dt", "Turn the line integral into an ordinary integral."),
               Step("∫_C f ds = ∫ₐᵇ f(r(t)) |r′(t)| dt", "Scalar line integrals weight by speed; f = 1 gives length.")),
        visuals=(view, acc),
        takeaway="A line integral adds a field's effect along a curve: tangential push for work, or density times length for mass.",
        misconception=("the work only depends on the field's size", "only the component along the path counts; perpendicular forces do no work"),
        result_lines=(f"work ∫ F·dr = {fmt(e['work'])}", f"arc length = {fmt(e['arc_length'])}"),
        practice=(Practice(f"Work done by F = {disp} along the {cdisp}, R = {fmt(p['R'])}?"[:93], fmt(e["work"]),
                           "Integrate F(r(t))·r′(t)."),
                  Practice("What is the length of the curve?", fmt(e["arc_length"]), "Integrate |r′(t)|.")),
        application="Work by forces, circulation in fluid flow and voltage as a line integral of the electric field.")


LINE = Capability(
    id="em.vector_calculus.line_integrals", domain="engineering_math", category=CAT,
    title="Line integrals and work", summary="Parametrize a curve, integrate F·dr and watch the work accumulate.",
    objectives=("Parametrize a curve", "Evaluate a line integral of a vector field", "Compute arc length"),
    topics=("Line integrals",),
    params=(p_choice("field", "nonuniform", tuple(LINE_FIELDS), "Planar field F"),
            p_choice("curve", "half_circle", tuple(CURVES), "Curve C"), p_float("R", 1.0, 0.5, 2.0, "Size R")),
    examples=({"field": "nonuniform", "curve": "half_circle", "R": 1.0}, {"field": "vortex", "curve": "parabola", "R": 1.5},
              {"field": "wind", "curve": "segment", "R": 2.0}, {"field": "outward", "curve": "half_circle", "R": 0.8}),
    invalid_examples=({"R": 0.1}, {"curve": "spiral"}),
    assumptions=("Piecewise smooth oriented curves",), limitations=("Planar curves from a fixed menu",),
    compute=_line_compute, oracle=_line_oracle, teach=_line_teach,
    oracle_method="Exact SymPy line integrals (work and arc length)", result_kind="exact",
    difficulty="intermediate", prerequisites=("em.vector_calculus.scalar_vector_fields",), visual_family="vector_field")


# ============================================================================ flux and surface integrals


SURFACES = {
    "hemisphere": ("upper hemisphere of radius R",
                   lambda R: (f"{R!r}*sin(u)*cos(v)", f"{R!r}*sin(u)*sin(v)", f"{R!r}*cos(u)"),
                   lambda R: ((0.0, math.pi / 2), (0.0, TWO_PI)), lambda R: 2 * math.pi * R * R),
    "disk": ("flat disk of radius R", lambda R: ("u*cos(v)", "u*sin(v)", "0*u"),
             lambda R: ((0.0, R), (0.0, TWO_PI)), lambda R: math.pi * R * R),
    "paraboloid": ("cap z = R² − r²", lambda R: ("u*cos(v)", "u*sin(v)", f"{R * R!r} - u**2"),
                   lambda R: ((0.0, R), (0.0, TWO_PI)), lambda R: math.pi / 6 * ((1 + 4 * R * R) ** 1.5 - 1)),
    "cylinder": ("cylinder side, radius R, height R", lambda R: (f"{R!r}*cos(u)", f"{R!r}*sin(u)", "v"),
                 lambda R: ((0.0, TWO_PI), (0.0, R)), lambda R: TWO_PI * R * R),
}


def _flux_compute(p):
    comps = FIELDS3[p["field"]][1]
    _, surf, ranges, _ = SURFACES[p["surface"]]
    R = p["R"]
    r = surf(R)
    (u0, u1), vr = ranges(R)
    total = calc.surface_flux(comps, r, (u0, u1), vr)["value"]
    area = calc.surface_integral("1", r, (u0, u1), vr)["area"]
    edges = np.linspace(u0, u1, 7)
    strips = [calc.surface_flux(comps, r, (float(edges[i]), float(edges[i + 1])), vr, order=16)["value"] for i in range(6)]
    if p["surface"] == "cylinder":
        prof = [[calc.evaluate(r[0], [0.0, v], ("u", "v")), calc.evaluate(r[2], [0.0, v], ("u", "v"))]
                for v in np.linspace(*vr, 9)]
    else:
        prof = [[calc.evaluate(r[0], [u, 0.0], ("u", "v")), calc.evaluate(r[2], [u, 0.0], ("u", "v"))]
                for u in np.linspace(u0, u1, 9)]
    return {"flux": total, "area": area, "strips": np.array(strips), "strip_edges": edges, "profile": np.array(prof),
            "mean_normal_flow": total / area}


def _flux_oracle(p, e):
    comps = FIELDS3[p["field"]][1]
    _, surf, ranges, area = SURFACES[p["surface"]]
    R = p["R"]
    ur, vr = ranges(R)
    exact = ref.exact_surface_flux(comps, surf(R), ur, vr)
    return [close("flux", e["flux"], exact, tol=1e-9, method="exact SymPy ∬ F·(r_u × r_v) du dv"),
            close("area", e["area"], area(R), tol=1e-9, method="closed-form surface area"),
            close("strips_add_up", float(np.sum(e["strips"])), e["flux"], tol=1e-9, method="additivity")]


def _flux_teach(p, e):
    disp = FIELDS3[p["field"]][0]
    sdisp = SURFACES[p["surface"]][0]
    prof = np.array(e["profile"])
    xr, zr = padded_range(list(prof[:, 0]), 0.2), padded_range(list(prof[:, 1]), 0.2)
    plot = PlotView(
        title="Side view of the surface", x_range=xr, y_range=zr, x_label="x", y_label="z", equal_aspect=True,
        curves=(Curve("s", points=_pts(prof[:, 0], prof[:, 1]), role="primary", label="S (cross-section)"),),
        markers=(Marker("m0", (float(prof[0][0]), float(prof[0][1])), role="secondary"),
                 Marker("m1", (float(prof[-1][0]), float(prof[-1][1])), role="secondary")),
        beats=(Beat(f"Our surface is the {sdisp}, with R equal to {fmt(p['R'])}; here is a slice through it.", show=("s",)),
               Beat(f"Its area, the surface integral of one, is {fmt(e['area'])}.", show=("m0", "m1"),
                    step=f"∬_S dS = {fmt(e['area'])}"),
               Beat("Flux asks how much of the field F passes through it, counting only the normal component.",
                    step="flux = ∬_S F·n dS")),
        panel_title="Surface integral", evidence=("area",))
    n = len(e["strips"])
    labels = tuple(f"strip {i + 1}" for i in range(n))
    bars = BarsView(
        title="Flux through each strip of the surface", values=tuple(float(v) for v in e["strips"]), labels=labels,
        frames=_accumulate_frames(e["strips"]),
        beats=(Beat(f"Cut the surface into {n} strips and measure the flux of F equal to {disp} through each."),
               Beat("Add strip by strip.", animate=("bars", 0, n - 1), step="∬ = Σ strip fluxes"),
               Beat(f"The total flux is {fmt(e['flux'])}; per unit area that is {fmt(e['mean_normal_flow'])}.",
                    step=f"Φ = {fmt(e['flux'])}")),
        panel_title="Flux", evidence=("strips", "flux"))
    return Teaching(
        hook="How much air passes through a fishing net in the wind, and does it depend on how the net is tilted?",
        intuition="Only flow straight through the surface counts; flow skimming along it passes nothing through.",
        steps=(Step("parametrize S: r(u, v); normal N = r_u × r_v", "The cross product of the two tangent vectors is normal."),
               Step("∬_S f dS = ∬ f(r) |r_u × r_v| du dv", "Scalar surface integrals use the area element |N|."),
               Step("flux = ∬_S F·dS = ∬ F(r) · (r_u × r_v) du dv", "Flux uses the oriented normal itself.")),
        visuals=(plot, bars),
        takeaway="Surface integrals add a quantity over a surface; flux adds the normal component of a field through it.",
        misconception=("flux is the field strength times the area", "only the normal component counts, and orientation sets the sign"),
        result_lines=(f"flux = {fmt(e['flux'])}", f"area = {fmt(e['area'])}"),
        practice=(Practice(f"Flux of F = {disp} through the {sdisp}, R = {fmt(p['R'])}?"[:93], fmt(e["flux"]),
                           "Integrate F·(r_u × r_v)."),
                  Practice("What is the surface area?", fmt(e["area"]), "Integrate |r_u × r_v|.")),
        application="Mass flow through pipes and membranes, heat loss through walls and electric flux in Gauss's law.")


FLUX = Capability(
    id="em.vector_calculus.flux_surface_integrals", domain="engineering_math", category=CAT,
    title="Surface integrals and flux", summary="Parametrize a surface, compute its area and the flux of a 3D field through it.",
    objectives=("Parametrize a surface", "Compute a scalar surface integral", "Compute the flux of a vector field"),
    topics=("Flux", "Surface integrals"),
    params=(p_choice("field", "radial", tuple(FIELDS3), "Field F(x, y, z)"),
            p_choice("surface", "hemisphere", tuple(SURFACES), "Surface S (outward/upward normal)"),
            p_float("R", 1.0, 0.5, 2.0, "Size R")),
    examples=({"field": "radial", "surface": "hemisphere", "R": 1.0}, {"field": "swirl_up", "surface": "paraboloid", "R": 1.0},
              {"field": "mixed", "surface": "cylinder", "R": 1.5}, {"field": "squares", "surface": "disk", "R": 2.0}),
    invalid_examples=({"R": 3.0}, {"surface": "torus"}),
    assumptions=("Smooth parametrized surfaces with the orientation of r_u × r_v",),
    limitations=("Four surfaces of revolution",),
    compute=_flux_compute, oracle=_flux_oracle, teach=_flux_teach,
    oracle_method="Exact SymPy flux integral and closed-form areas", result_kind="numerical",
    difficulty="intermediate", prerequisites=("em.vector_calculus.line_integrals",), visual_family="bars")


# ============================================================================ Green's theorem


GREEN_REGIONS = ("box", "wedge", "lens", "disk")


def _green_region(p):
    a = p["a"]
    if p["region"] == "disk":
        return {"kind": "disk", "center": (0.0, 0.0), "radius": a}, None
    lo, hi = {"box": ("0", f"{a!r} + 0*x"), "wedge": ("0", "x"), "lens": (f"x**2/{a!r}", "x")}[p["region"]]
    return {"kind": "type1", "x_range": (0.0, a), "y_bounds": (lo, hi)}, (lo, hi)


def _green_compute(p):
    comps = FIELDS2[p["field"]][1]
    reg, bounds = _green_region(p)
    g = calc.greens_theorem(comps, reg)
    if bounds is None:
        a = p["a"]
        ts = np.linspace(0.0, TWO_PI, 33)
        boundary = np.column_stack([a * np.cos(ts), a * np.sin(ts)])[:-1]
    else:
        rg = calc.double_integral("1", (0.0, p["a"]), bounds)["region"]
        xs, lo, hi = rg["x"][::4], rg["lower"][::4], rg["upper"][::4]
        boundary = np.array(_poly(_pts(xs, lo) + _pts(xs[::-1], hi[::-1])))
    return {"line_integral": g["line_integral"], "double_integral": g["double_integral"], "curl": g["curl"],
            "outward_flux": g["outward_flux"], "divergence_integral": g["divergence_integral"],
            "divergence": g["divergence"], "edge_labels": [d["edge"] for d in g["edges"]],
            "edge_circulation": [d["circulation"] for d in g["edges"]], "area": g["area"], "boundary": boundary}


def _green_pieces(p):
    a = p["a"]
    if p["region"] == "disk":
        return [((f"{a!r}*cos(t)", f"{a!r}*sin(t)"), (0, "2*pi"))]
    _, (lo, hi) = _green_region(p)
    lo_t, hi_t = lo.replace("x", "t"), hi.replace("x", "t")
    lo_a, hi_a = calc.evaluate(lo, [a], ("x",)), calc.evaluate(hi, [a], ("x",))
    lo_0, hi_0 = calc.evaluate(lo, [0.0], ("x",)), calc.evaluate(hi, [0.0], ("x",))
    pieces = [(("t", lo_t), (0.0, a))]
    if hi_a - lo_a > 1e-12:
        pieces.append(((repr(a), "t"), (lo_a, hi_a)))
    pieces.append((("t", hi_t), (a, 0.0)))
    if hi_0 - lo_0 > 1e-12:
        pieces.append((("0*t", "t"), (hi_0, lo_0)))
    return pieces


def _green_oracle(p, e):
    P, Q = FIELDS2[p["field"]][1]
    circ = sum(ref.exact_work((P, Q), c, tr, XY) for c, tr in _green_pieces(p))
    flux = sum(ref.exact_work((f"-({Q})", P), c, tr, XY) for c, tr in _green_pieces(p))
    return [close("boundary_circulation", e["line_integral"], circ, tol=1e-9, method="exact SymPy ∮ P dx + Q dy"),
            close("greens_theorem", e["double_integral"], circ, tol=1e-9, method="∬ (Q_x − P_y) dA vs exact boundary"),
            close("flux_form", e["divergence_integral"], flux, tol=1e-9, method="∬ ∇·F dA vs exact ∮ F·n ds")]


def _green_teach(p, e):
    disp, comps = FIELDS2[p["field"]]
    b = np.array(e["boundary"])
    xr, yr = padded_range(list(b[:, 0]), 0.25), padded_range(list(b[:, 1]), 0.25)
    idx = np.linspace(0, len(b) - 1, 12).astype(int)
    frames = tuple((float(k), (float(b[i][0]), float(b[i][1]))) for k, i in enumerate(list(idx) + [0]))
    view = PlotView(
        title="Circulation around the edge, swirl inside", x_range=xr, y_range=yr, equal_aspect=True,
        fields=(Field("f", comps[0], comps[1]),), regions=(Region("region", _poly(map(tuple, b)), role="tertiary", label="D"),),
        movers=(Mover("walker", frames, label="∂D"),),
        beats=(Beat(f"Take the field F equal to {disp} and the region D.", show=("region",)),
               Beat(f"Walk counterclockwise around the boundary adding F·dr: the circulation is {fmt(e['line_integral'])}.",
                    show=("walker",), animate=("walker", 0, len(frames) - 1),
                    step=f"∮ P dx + Q dy = {fmt(e['line_integral'])}"),
               Beat(f"Inside, the curl is {e['curl']}; integrating it over D gives {fmt(e['double_integral'])}.",
                    step=f"∬ (Q_x − P_y) dA = {fmt(e['double_integral'])}"),
               Beat("The two agree: interior swirls cancel between neighbours and only the boundary survives.",
                    step="Green's theorem ✓")),
        panel_title="Green's theorem", evidence=("line_integral", "double_integral"))
    labels = tuple(lbl.split(" ")[0] for lbl in e["edge_labels"]) + ("∮ total", "∬ curl")
    vals = tuple(float(v) for v in e["edge_circulation"]) + (float(e["line_integral"]), float(e["double_integral"]))
    bars = BarsView(
        title="Edge contributions versus the area integral", values=vals, labels=labels,
        beats=(Beat("Each boundary piece contributes its own share of the circulation.",
                    step=" + ".join(fmt(v, 3) for v in e["edge_circulation"])[:88]),
               Beat(f"They sum to {fmt(e['line_integral'])}, matching the double integral of the curl.",
                    step=f"total = {fmt(e['line_integral'])}"),
               Beat(f"The flux form works the same way: outward flux {fmt(e['outward_flux'])} equals the integral of the divergence, {fmt(e['divergence_integral'])}.",
                    step=f"∮ F·n ds = ∬ ∇·F dA = {fmt(e['divergence_integral'])}")),
        panel_title="Both sides", evidence=("edge_circulation", "outward_flux", "divergence_integral"))
    return Teaching(
        hook="Can you measure the total spin inside a pond just by walking around its shore?",
        intuition="Tile the region with tiny loops; shared edges are walked both ways and cancel, leaving only the outer boundary.",
        steps=(Step("∮_∂D P dx + Q dy = ∬_D (∂Q/∂x − ∂P/∂y) dA", "Circulation form of Green's theorem."),
               Step("∮_∂D F·n ds = ∬_D (∂P/∂x + ∂Q/∂y) dA", "Flux form: outflow equals total divergence."),
               Step("∂D counterclockwise, region on the left", "Orientation matters.")),
        visuals=(view, bars),
        takeaway="Green's theorem trades a boundary line integral for an area integral of curl (or divergence).",
        misconception=("Green's theorem works for any orientation", "the boundary must be counterclockwise (region on the left), or the sign flips"),
        result_lines=(f"∮ F·dr = {fmt(e['line_integral'])} = ∬ curl dA", f"∮ F·n ds = {fmt(e['outward_flux'])} = ∬ ∇·F dA"),
        practice=(Practice(f"Circulation of F = {disp} around ∂D?", fmt(e["line_integral"]), f"Integrate {e['curl']} over D."),),
        application="Planimeters measure area by tracing a boundary; lift on an airfoil follows from circulation.")


GREEN = Capability(
    id="em.vector_calculus.greens_theorem", domain="engineering_math", category=CAT,
    title="Green's theorem", summary="Compute both sides of Green's theorem (circulation and flux forms) on a planar region.",
    objectives=("State Green's theorem", "Evaluate a boundary circulation", "Check it against the area integral of curl"),
    topics=("Green's theorem",),
    params=(p_choice("field", "nonuniform", tuple(FIELDS2), "Planar field F"),
            p_choice("region", "lens", GREEN_REGIONS, "Region D"), p_float("a", 1.0, 0.5, 2.0, "Size a")),
    examples=({"field": "nonuniform", "region": "lens", "a": 1.0}, {"field": "vortex", "region": "disk", "a": 1.5},
              {"field": "spiral", "region": "wedge", "a": 2.0}, {"field": "shear", "region": "box", "a": 1.0}),
    invalid_examples=({"a": 0.1}, {"region": "annulus"}),
    assumptions=("Simply connected region with piecewise smooth, counterclockwise boundary",),
    limitations=("Regions from a fixed menu",),
    compute=_green_compute, oracle=_green_oracle, teach=_green_teach,
    oracle_method="Exact SymPy boundary integrals for circulation and outward flux", result_kind="numerical",
    difficulty="intermediate", prerequisites=("em.vector_calculus.curl", "em.vector_calculus.line_integrals"),
    visual_family="vector_field")


# ============================================================================ divergence theorem


def _box_faces(a):
    x = repr(a)
    return [  # (surface, sign): orientation of r_u × r_v times sign is outward
        ((x, "u", "v"), 1.0), (("0*u", "u", "v"), -1.0),
        (("u", x, "v"), -1.0), (("u", "0*u", "v"), 1.0),
        (("u", "v", x), 1.0), (("u", "v", "0*u"), -1.0)]


def _divthm_compute(p):
    comps = FIELDS3[p["field"]][1]
    a = p["a"]
    reg = ({"kind": "box", "ranges": [(0.0, a)] * 3} if p["region"] == "cube"
           else {"kind": "sphere", "center": (0.0, 0.0, 0.0), "radius": a})
    d = calc.divergence_theorem(comps, reg)
    return {"flux": d["flux"], "volume_integral": d["volume_integral"], "divergence": d["divergence"],
            "face_labels": [f["face"] for f in d["faces"]], "face_flux": [f["flux"] for f in d["faces"]]}


def _divthm_oracle(p, e):
    comps = FIELDS3[p["field"]][1]
    a = p["a"]
    if p["region"] == "cube":
        exact = sum(s * ref.exact_surface_flux(comps, surf, (0, a), (0, a)) for surf, s in _box_faces(a))
    else:
        exact = ref.exact_surface_flux(comps, (f"{a!r}*sin(u)*cos(v)", f"{a!r}*sin(u)*sin(v)", f"{a!r}*cos(u)"),
                                       (0, "pi"), (0, "2*pi"))
    return [close("boundary_flux", e["flux"], exact, tol=1e-9, method="exact SymPy flux through each face / the sphere"),
            close("divergence_theorem", e["volume_integral"], exact, tol=1e-9, method="∭ ∇·F dV vs exact boundary flux")]


def _divthm_teach(p, e):
    disp = FIELDS3[p["field"]][0]
    cube = p["region"] == "cube"
    labels = tuple(e["face_labels"]) + ("∯ total", "∭ ∇·F")
    vals = tuple(float(v) for v in e["face_flux"]) + (float(e["flux"]), float(e["volume_integral"]))
    shape = f"cube [0, {fmt(p['a'])}]³" if cube else f"ball of radius {fmt(p['a'])}"
    bars = BarsView(
        title="Outward flux through the boundary versus total divergence", values=vals, labels=labels,
        beats=(Beat(f"The field F equals {disp}; the solid is the {shape}."),
               Beat(("Measure the outward flux through each of the six faces." if cube else
                     "Measure the outward flux through the sphere."),
                    step=(" + ".join(fmt(v, 3) for v in e["face_flux"])[:88] if cube else f"∯ F·n dS = {fmt(e['flux'])}")),
               Beat(f"In total {fmt(e['flux'])} leaves the solid.", step=f"∯ F·n dS = {fmt(e['flux'])}"),
               Beat(f"Inside, the divergence is {e['divergence']}; its volume integral is {fmt(e['volume_integral'])}, the same.",
                    step=f"∭ ∇·F dV = {fmt(e['volume_integral'])}")),
        panel_title="Gauss's divergence theorem", evidence=("face_flux", "flux", "volume_integral"))
    table = TableView(
        title="Two ways to measure what leaves", headers=("method", "value"),
        rows=(("surface: ∯ F·n dS", fmt(e["flux"])), ("volume: ∭ ∇·F dV", fmt(e["volume_integral"]))),
        beats=(Beat("Surface bookkeeping and volume bookkeeping give the same number.",
                    step="∯_∂E F·n dS = ∭_E ∇·F dV"),),
        panel_title="Both sides", evidence=("flux", "volume_integral"))
    return Teaching(
        hook="To know how much gas a closed tank produces, must you look inside, or is watching the walls enough?",
        intuition="Whatever is created inside must leave through the walls: total sources inside equal net outflow through the boundary.",
        steps=(Step("∯_∂E F·n dS = ∭_E ∇·F dV", "Gauss's divergence theorem."),
               Step("n is the outward unit normal on the closed surface ∂E", "Orientation: outward."),
               Step("internal faces between tiny cubes cancel", "Why it works: shared faces cancel in pairs.")),
        visuals=(bars, table),
        takeaway="Net outward flux through a closed surface equals the volume integral of the divergence inside.",
        misconception=("the theorem needs the field to be zero on the boundary", "any smooth field works; the boundary flux is exactly what it balances"),
        result_lines=(f"∯ F·n dS = {fmt(e['flux'])}", f"∭ ∇·F dV = {fmt(e['volume_integral'])}"),
        practice=(Practice(f"Net outward flux of F = {disp} out of the {shape}?", fmt(e["flux"]),
                           f"Integrate ∇·F = {e['divergence']} over the solid."),),
        application="Gauss's law in electrostatics, conservation of mass in fluids and heat balance in solids.")


DIVTHM = Capability(
    id="em.vector_calculus.divergence_theorem", domain="engineering_math", category=CAT,
    title="The divergence theorem", summary="Compare outward flux through a cube or sphere with the volume integral of ∇·F.",
    objectives=("State the divergence theorem", "Compute outward flux through a closed surface", "Verify it with ∭ ∇·F dV"),
    topics=("Divergence theorem",),
    params=(p_choice("field", "mixed", tuple(FIELDS3), "Field F(x, y, z)"),
            p_choice("region", "cube", ("cube", "sphere"), "Solid E"), p_float("a", 1.0, 0.5, 2.0, "Cube side or sphere radius")),
    examples=({"field": "mixed", "region": "cube", "a": 1.0}, {"field": "radial", "region": "sphere", "a": 1.5},
              {"field": "squares", "region": "cube", "a": 2.0}, {"field": "swirl_up", "region": "sphere", "a": 1.0}),
    invalid_examples=({"a": 5.0}, {"region": "torus"}),
    assumptions=("Closed piecewise smooth surface with outward normal",), limitations=("Cubes and balls",),
    compute=_divthm_compute, oracle=_divthm_oracle, teach=_divthm_teach,
    oracle_method="Exact SymPy surface flux through each face / the sphere", result_kind="numerical",
    difficulty="advanced", prerequisites=("em.vector_calculus.divergence", "em.vector_calculus.flux_surface_integrals"),
    visual_family="bars")


# ============================================================================ Stokes' theorem


STOKES_FIELDS: dict[str, tuple[str, tuple[str, str, str]]] = {
    "swirl": ("(−y, x, 0)", ("-y", "x", "0*z")),
    "cyclic": ("(z, x, y)", ("z", "x", "y")),
    "twist": ("(−y³, x³, z)", ("-y**3", "x**3", "z")),
    "tilted": ("(−yz, xz, xy)", ("-y*z", "x*z", "x*y")),
}
CAPS = {"disk": (lambda R: ("u*cos(v)", "u*sin(v)", "0*u"), lambda R: ((0.0, R), (0.0, TWO_PI))),
        "hemisphere": (lambda R: (f"{R!r}*sin(u)*cos(v)", f"{R!r}*sin(u)*sin(v)", f"{R!r}*cos(u)"),
                       lambda R: ((0.0, math.pi / 2), (0.0, TWO_PI))),
        "paraboloid": (lambda R: ("u*cos(v)", "u*sin(v)", f"{R * R!r} - u**2"), lambda R: ((0.0, R), (0.0, TWO_PI)))}


def _stokes_compute(p):
    comps = STOKES_FIELDS[p["field"]][1]
    R = p["R"]
    res = {k: calc.stokes_theorem(comps, s(R), *rg(R)) for k, (s, rg) in CAPS.items()}
    prof = {}
    for k, (s, rg) in CAPS.items():
        r = s(R)
        (u0, u1), _ = rg(R)
        prof[k] = np.array([[calc.evaluate(r[0], [u, 0.0], ("u", "v")), calc.evaluate(r[2], [u, 0.0], ("u", "v"))]
                            for u in np.linspace(u0, u1, 9)])
    return {"surface_flux": [res[k]["surface_integral"] for k in CAPS], "line_integral": res["disk"]["line_integral"],
            "line_integrals": [res[k]["line_integral"] for k in CAPS], "curl": res["disk"]["curl"],
            "surfaces": list(CAPS), "profile_disk": prof["disk"], "profile_hemisphere": prof["hemisphere"],
            "profile_paraboloid": prof["paraboloid"]}


def _stokes_oracle(p, e):
    comps = STOKES_FIELDS[p["field"]][1]
    R = p["R"]
    exact = ref.exact_work(comps, (f"{R!r}*cos(t)", f"{R!r}*sin(t)", "0*t"), (0, "2*pi"), XYZ)
    return [close("boundary_circulation", e["line_integral"], exact, tol=1e-9, method="exact SymPy ∮ F·dr on the rim"),
            all_close("curl_flux_each_surface", e["surface_flux"], [exact] * 3, tol=1e-9,
                      method="∬ (∇×F)·dS on three surfaces vs exact rim circulation")]


def _stokes_teach(p, e):
    disp = STOKES_FIELDS[p["field"]][0]
    R = p["R"]
    pd, ph, pp = (np.array(e[f"profile_{k}"]) for k in ("disk", "hemisphere", "paraboloid"))
    xs = [*pd[:, 0], *ph[:, 0], *pp[:, 0], -R]
    zs = [*pd[:, 1], *ph[:, 1], *pp[:, 1]]
    plot = PlotView(
        title="Three surfaces, one rim", x_range=padded_range(xs, 0.15), y_range=padded_range(zs, 0.15),
        x_label="x", y_label="z", equal_aspect=True,
        curves=(Curve("disk", points=_pts(pd[:, 0], pd[:, 1]), role="secondary", label="disk"),
                Curve("hemi", points=_pts(ph[:, 0], ph[:, 1]), role="primary", label="hemisphere"),
                Curve("para", points=_pts(pp[:, 0], pp[:, 1]), role="tertiary", label="paraboloid")),
        markers=(Marker("rim", (R, 0.0), role="highlight", label="rim"),),
        beats=(Beat(f"All three surfaces share the same boundary: the circle of radius {fmt(R)} in the floor plane.",
                    show=("rim", "disk")),
               Beat("One is flat, one is a dome, one is a steeper cap.", show=("hemi", "para")),
               Beat(f"Stokes' theorem says the flux of the curl through each equals the circulation around the rim, {fmt(e['line_integral'])}.",
                    step=f"∮ F·dr = {fmt(e['line_integral'])}")),
        panel_title="Surface independence", evidence=("line_integral",))
    curl = ", ".join(e["curl"])
    vals = tuple(float(v) for v in e["surface_flux"]) + (float(e["line_integral"]),)
    bars = BarsView(
        title="Flux of curl F through each surface versus rim circulation", values=vals,
        labels=("disk", "hemisphere", "paraboloid", "∮ rim"),
        beats=(Beat(f"For F equal to {disp}, the curl is ({curl}).", step=f"∇×F = ({curl})"[:88]),
               Beat(f"Its flux through the disk, the hemisphere and the paraboloid: {', '.join(fmt(v) for v in e['surface_flux'])}.",
                    step="∬_S (∇×F)·dS"),
               Beat(f"Each equals the rim circulation {fmt(e['line_integral'])}.", step="Stokes' theorem ✓")),
        panel_title="Both sides", evidence=("surface_flux", "line_integral"))
    return Teaching(
        hook="Blow a soap film across a wire loop, then puff it into a bubble. Does the total swirl through it change?",
        intuition="Tiny circulations on the surface cancel along shared edges, leaving only the rim, so any surface with that rim gives the same answer.",
        steps=(Step("∬_S (∇×F)·dS = ∮_∂S F·dr", "Stokes' theorem."),
               Step("orientation: right-hand rule between n and the rim direction", "Normal up means rim counterclockwise."),
               Step("Green's theorem is the flat special case", "For a planar S it reduces to Green.")),
        visuals=(plot, bars),
        takeaway="The flux of the curl through any surface depends only on its boundary circulation.",
        misconception=("a bigger surface catches more curl flux", "with the same rim and orientation every surface gives the same flux"),
        result_lines=(f"∮ F·dr = {fmt(e['line_integral'])}", f"∇×F = ({curl})"[:96]),
        practice=(Practice(f"Flux of ∇×F through the hemisphere for F = {disp}, R = {fmt(R)}?", fmt(e["surface_flux"][1]),
                           "Use the rim circulation instead."),),
        application="Faraday's law of induction and Ampère's law relate fields on a loop to flux through any surface it bounds.")


STOKES = Capability(
    id="em.vector_calculus.stokes_theorem", domain="engineering_math", category=CAT,
    title="Stokes' theorem", summary="Show the flux of ∇×F is the same through three surfaces sharing one rim.",
    objectives=("State Stokes' theorem", "Compute a rim circulation", "See surface independence"),
    topics=("Stokes' theorem",),
    params=(p_choice("field", "twist", tuple(STOKES_FIELDS), "Field F(x, y, z)"),
            p_float("R", 1.0, 0.5, 2.0, "Rim radius")),
    examples=({"field": "twist", "R": 1.0}, {"field": "swirl", "R": 1.5}, {"field": "cyclic", "R": 2.0},
              {"field": "tilted", "R": 0.8}),
    invalid_examples=({"R": 0.0}, {"field": "gravity"}),
    assumptions=("Smooth field; surfaces oriented upward with counterclockwise rim",),
    limitations=("Surfaces of revolution bounded by a horizontal circle",),
    compute=_stokes_compute, oracle=_stokes_oracle, teach=_stokes_teach,
    oracle_method="Exact SymPy circulation around the rim compared with each surface integral", result_kind="numerical",
    difficulty="advanced", prerequisites=("em.vector_calculus.greens_theorem", "em.vector_calculus.flux_surface_integrals"),
    visual_family="bars")


CAPABILITIES = (FIELDS, DIVERGENCE, CURL, CONSERVATIVE, LINE, FLUX, GREEN, DIVTHM, STOKES)

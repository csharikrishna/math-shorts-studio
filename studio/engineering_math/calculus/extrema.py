"""Critical points Hessian test and constrained Lagrange multipliers."""

from __future__ import annotations

import math
import numpy as np
from studio.advanced.capability import (
    Capability,
    Practice,
    Step,
    Teaching,
    all_close,
    fmt,
    holds,
    p_choice,
    p_float,
)
from studio.advanced.visuals import (
    Beat,
    Curve,
    Field,
    Marker,
    Mover,
    PlotView,
    Segment,
    TableView,
    padded_range,
)
from studio.mathcore import calculus as calc
from studio.mathcore.reference import calculus_ref as ref
from studio.engineering_math.calculus.common import (
    CAT,
    XY,
    _vec,
    _pts,
)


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

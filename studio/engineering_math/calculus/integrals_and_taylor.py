"""Double/triple integrals, coordinate transformations, and 2D Taylor polynomials."""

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
    Marker,
    MatrixView,
    Mover,
    PlotView,
    Region,
    Segment,
    TableView,
    padded_range,
)
from studio.mathcore import calculus as calc
from studio.mathcore.reference import calculus_ref as ref
from studio.engineering_math.calculus.common import (
    CAT,
    XY,
    FUNCS_T2,
    _vec,
    _pts,
    _poly,
    _finite_list,
)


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

"""Multiple integrals, Taylor expansions, quadrature, and finite-difference tables."""

from __future__ import annotations

import math
from typing import Any, Sequence
import numpy as np
import sympy as sp
from studio.mathcore._util import MAX_GRID, EngineError, as_vector, check_size, require_finite
from studio.mathcore.calculus.core import (
    MAX_ORDER,
    MAX_PANELS,
    MAX_INTERVALS,
    MAX_TABLE,
    MAX_TAYLOR_DEGREE,
    _XYZ,
    COORDINATE_SYSTEMS,
    _names,
    _parse,
    _compile,
    _symbols,
    _num,
    _value,
    _scalar,
    _interval,
    _point,
    _finite,
    _leggauss,
    _gl,
    _bound_fn,
    _type1_nodes,
)
from studio.mathcore.calculus.differential import (
    _grad_exprs,
    _hess_exprs,
    coordinate_jacobian,
    _orders,
)


# ============================================================================ integration


def integrate_1d(f: Any, a: float, b: float, *, order: int = 32, panels: int = 1, variable: str = "x") -> dict:
    """Composite Gauss-Legendre ∫_a^b f dx."""
    (v,) = _names(variable, (1,))
    lo, hi = _interval((a, b), "interval")
    nodes, w = _gl(lo, hi, order, panels)
    vals = _finite(_compile(f, (v,))(nodes), "integrand")
    return {"value": float(w @ vals), "nodes": nodes, "weights": w, "values": vals}


def double_integral(f: Any, x_range: Any, y_bounds: Any, *, order: int = 24, variables: Any = ("x", "y")) -> dict:
    """∬ f over {a<=x<=b, g1(x)<=y<=g2(x)}; bounds are numbers or expressions in x (tensor Gauss-Legendre)."""
    names = _names(variables, (2,))
    check_size(order, MAX_ORDER, "quadrature order")
    a, b = _interval(x_range, "x_range")
    lower, upper = _pair(y_bounds, "y_bounds")
    X, Y, W = _type1_nodes(a, b, lower, upper, names[0], order)
    vals = _finite(_compile(f, names)(X, Y), "integrand")
    xs = np.linspace(a, b, 65)
    g1, _ = _bound_fn(lower, (names[0],))
    g2, _ = _bound_fn(upper, (names[0],))
    return {"value": float(np.sum(W * vals)), "nodes": int(W.size),
            "area": float(np.sum(W)),
            "region": {"x": xs, "lower": _finite(g1(xs), "lower bound"), "upper": _finite(g2(xs), "upper bound")}}


def _pair(bounds: Any, name: str) -> tuple[Any, Any]:
    try:
        lo, hi = bounds
    except (TypeError, ValueError):
        raise EngineError(f"{name} must be a pair (lower, upper)") from None
    return lo, hi


def triple_integral(f: Any, x_range: Any, y_bounds: Any, z_bounds: Any, *, order: int = 16,
                    variables: Any = ("x", "y", "z")) -> dict:
    """∭ f over {a<=x<=b, g1(x)<=y<=g2(x), h1(x,y)<=z<=h2(x,y)} (tensor Gauss-Legendre)."""
    names = _names(variables, (3,))
    check_size(order, MAX_ORDER, "quadrature order")
    a, b = _interval(x_range, "x_range")
    ylo, yhi = _pair(y_bounds, "y_bounds")
    zlo, zhi = _pair(z_bounds, "z_bounds")
    X, Y, W = _type1_nodes(a, b, ylo, yhi, names[0], order)
    h1, _ = _bound_fn(zlo, names[:2])
    h2, _ = _bound_fn(zhi, names[:2])
    lo, hi = _finite(h1(X, Y), "lower z bound"), _finite(h2(X, Y), "upper z bound")
    s, sw = _leggauss(order)
    X3 = np.repeat(X[..., None], order, axis=2)
    Y3 = np.repeat(Y[..., None], order, axis=2)
    Z3 = lo[..., None] + (hi - lo)[..., None] * (s + 1.0) / 2.0
    W3 = W[..., None] * sw * (hi - lo)[..., None] / 2.0
    vals = _finite(_compile(f, names)(X3, Y3, Z3), "integrand")
    return {"value": float(np.sum(W3 * vals)), "nodes": int(W3.size), "volume": float(np.sum(W3))}


def coordinate_integral(f: Any, system: str, ranges: Any, *, order: int = 24, native: bool = False) -> dict:
    """Integral in polar (r,θ), cylindrical (r,θ,z) or spherical (ρ,φ,θ) coordinates with the Jacobian.

    ``f`` is written in Cartesian x, y[, z] unless ``native`` is true (then in the system's own
    variables). Spherical ranges are (ρ, φ, θ) with φ the polar angle from +z and θ the azimuth,
    so the Jacobian is ρ² sin φ.
    """
    if system not in COORDINATE_SYSTEMS:
        raise EngineError(f"unknown coordinate system {system!r}")
    check_size(order, MAX_ORDER, "quadrature order")
    native_names, _ = COORDINATE_SYSTEMS[system]
    dim = len(native_names)
    rs = list(ranges)
    if len(rs) != dim:
        raise EngineError(f"{system} needs {dim} ranges {native_names}")
    ivs = [_interval(r, f"{native_names[i]} range") for i, r in enumerate(rs)]
    if ivs[0][0] < 0:
        raise EngineError("radial range must be non-negative")
    if system == "spherical" and (ivs[1][0] < 0 or ivs[1][1] > math.pi + 1e-12):
        raise EngineError("polar angle phi must lie in [0, pi]")
    axes = [_gl(lo, hi, order) for lo, hi in ivs]
    grids = np.meshgrid(*[ax[0] for ax in axes], indexing="ij")
    W = np.ones_like(grids[0])
    for i, ax in enumerate(axes):
        shape = [1] * dim
        shape[i] = order
        W = W * ax[1].reshape(shape)
    if system == "spherical":
        rho, ph, th = grids
        cart = (rho * np.sin(ph) * np.cos(th), rho * np.sin(ph) * np.sin(th), rho * np.cos(ph))
        jac = rho**2 * np.sin(ph)
    else:
        r, th = grids[0], grids[1]
        cart = (r * np.cos(th), r * np.sin(th)) + ((grids[2],) if dim == 3 else ())
        jac = r
    if native:
        vals = _compile(f, native_names)(*grids)
    else:
        vals = _compile(f, _XYZ[:dim])(*cart)
    vals = _finite(vals, "integrand")
    cj = coordinate_jacobian(system)
    return {"value": float(np.sum(W * jac * vals)), "system": system, "variables": list(native_names),
            "jacobian_factor": cj["determinant"], "nodes": int(W.size)}


# ============================================================================ Taylor


def taylor_polynomial(f: Any, x0: float, degree: int, *, variable: str = "x", x_range: Any = None,
                      samples: int = 201) -> dict:
    """Taylor coefficients c_k = f^(k)(x0)/k! (SymPy series), partial sums and error samples."""
    (v,) = _names(variable, (1,))
    expr = _parse(f, (v,))
    x0 = _scalar(x0, "x0")
    if type(degree) is not int or not 0 <= degree <= MAX_TAYLOR_DEGREE:
        raise EngineError(f"degree must be an integer in [0, {MAX_TAYLOR_DEGREE}]")
    check_size(samples, MAX_GRID, "samples")
    _value(expr, (v,), np.array([x0]), "f(x0)")
    sym = sp.Symbol(v, real=True)
    h = sp.Symbol("h_", real=True)
    x0r = sp.nsimplify(x0, rational=True)
    try:
        shifted = expr.subs(sym, x0r + h)
        ser = sp.expand(sp.series(shifted, h, 0, degree + 1).removeO())
        left = sp.expand(sp.series(shifted, h, 0, degree + 1, dir="-").removeO())
        if sp.simplify(ser - left) != 0:  # e.g. |x| at 0: one-sided expansions disagree
            raise ValueError("one-sided expansions differ")
        poly = sp.Poly(ser, h)
        coeffs = np.array([float(poly.coeff_monomial(h**k)) for k in range(degree + 1)])
    except (sp.PolynomialError, TypeError, ValueError, NotImplementedError) as exc:
        raise EngineError(f"f is not analytic at x0 = {x0:g} ({exc})") from None
    require_finite(coeffs, "Taylor coefficients")
    lo, hi = _interval(x_range, "x_range") if x_range is not None else (x0 - 1.0, x0 + 1.0)
    xs = np.linspace(lo, hi, samples)
    fx = _finite(_num(expr, (v,), xs), "f on x_range (choose a range inside the domain)")
    powers = (xs - x0)[None, :] ** np.arange(degree + 1)[:, None]
    partial = np.cumsum(coeffs[:, None] * powers, axis=0)
    poly_expr = sum((sp.Float(c, 15) * (sym - x0r) ** k for k, c in enumerate(coeffs)), sp.Integer(0))
    return {"x0": x0, "degree": degree, "coefficients": coeffs, "polynomial": str(poly_expr),
            "latex": sp.latex(poly_expr), "x": xs, "f": fx, "partial_sums": partial,
            "approximation": partial[-1], "error": np.abs(fx - partial[-1]),
            "max_error": float(np.max(np.abs(fx - partial[-1])))}


def taylor_2d(f: Any, point: Any, *, radius: float = 1.0, variables: Any = ("x", "y")) -> dict:
    """Second-order Taylor polynomial of f(x, y) at a point and its error versus distance (O(h^3))."""
    names = _names(variables, (2,))
    expr = _parse(f, names)
    p = _point(point, 2)
    radius = _scalar(radius, "radius")
    if radius <= 0:
        raise EngineError("radius must be positive")
    f0 = _value(expr, names, p)
    g = np.array([_value(e, names, p, "gradient") for e in _grad_exprs(expr, names)])
    H = np.array([[_value(e, names, p, "Hessian") for e in row] for row in _hess_exprs(expr, names)])
    angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    dirs = np.column_stack([np.cos(angles), np.sin(angles)])
    hs = radius * 0.5 ** np.arange(0, 8)
    e1, e2 = [], []
    for h in hs:
        d = h * dirs
        fv = _finite(_num(expr, names, p[0] + d[:, 0], p[1] + d[:, 1]), "function near the point")
        lin = f0 + d @ g
        quad = lin + 0.5 * np.einsum("ki,ij,kj->k", d, H, d)
        e1.append(float(np.max(np.abs(fv - lin))))
        e2.append(float(np.max(np.abs(fv - quad))))
    xs, ys = _symbols(names)
    dx, dy = xs - sp.nsimplify(p[0], rational=True), ys - sp.nsimplify(p[1], rational=True)
    poly = (sp.Float(f0, 15) + sp.Float(g[0], 15) * dx + sp.Float(g[1], 15) * dy
            + sp.Float(H[0, 0] / 2, 15) * dx**2 + sp.Float(H[0, 1], 15) * dx * dy + sp.Float(H[1, 1] / 2, 15) * dy**2)
    e1a, e2a = np.array(e1), np.array(e2)
    return {"point": p, "value": f0, "gradient": g, "hessian": H, "polynomial": str(poly),
            "latex": sp.latex(poly), "radii": hs, "linear_errors": e1a, "quadratic_errors": e2a,
            "linear_orders": _orders(hs, e1a), "quadratic_orders": _orders(hs, e2a)}


# ============================================================================ numerical integration / differentiation


def _check_n(n: int) -> int:
    return check_size(n, MAX_INTERVALS, "number of subintervals")


def riemann_sum(f: Any, a: float, b: float, n: int, rule: str = "left", *, variable: str = "x") -> dict:
    """Left / right / midpoint Riemann sum with the rectangles for drawing."""
    (v,) = _names(variable, (1,))
    lo, hi = _interval((a, b), "interval")
    _check_n(n)
    if rule not in ("left", "right", "midpoint"):
        raise EngineError("rule must be 'left', 'right' or 'midpoint'")
    edges = np.linspace(lo, hi, n + 1)
    dx = (hi - lo) / n
    xs = {"left": edges[:-1], "right": edges[1:], "midpoint": (edges[:-1] + edges[1:]) / 2.0}[rule]
    heights = _finite(_compile(f, (v,))(xs), "f at sample points")
    return {"value": float(np.sum(heights) * dx), "rule": rule, "n": n, "dx": dx, "x_left": edges[:-1],
            "x_right": edges[1:], "sample_x": xs, "heights": heights, "areas": heights * dx}


def trapezoid(f: Any, a: float, b: float, n: int, *, variable: str = "x") -> dict:
    """Composite trapezoid rule (error O(h^2))."""
    (v,) = _names(variable, (1,))
    lo, hi = _interval((a, b), "interval")
    _check_n(n)
    xs = np.linspace(lo, hi, n + 1)
    ys = _finite(_compile(f, (v,))(xs), "f at nodes")
    h = (hi - lo) / n
    w = np.full(n + 1, h)
    w[0] = w[-1] = h / 2.0
    return {"value": float(w @ ys), "n": n, "h": h, "nodes": xs, "values": ys, "weights": w,
            "panel_areas": h * (ys[:-1] + ys[1:]) / 2.0}


def simpson(f: Any, a: float, b: float, n: int, *, variable: str = "x") -> dict:
    """Composite Simpson 1/3 rule (n even; error O(h^4); exact for cubics)."""
    (v,) = _names(variable, (1,))
    lo, hi = _interval((a, b), "interval")
    _check_n(n)
    if n % 2:
        raise EngineError("Simpson's rule needs an even number of subintervals")
    xs = np.linspace(lo, hi, n + 1)
    ys = _finite(_compile(f, (v,))(xs), "f at nodes")
    h = (hi - lo) / n
    w = np.ones(n + 1)
    w[1:-1:2] = 4.0
    w[2:-1:2] = 2.0
    w *= h / 3.0
    return {"value": float(w @ ys), "n": n, "h": h, "nodes": xs, "values": ys, "weights": w,
            "panel_areas": h / 3.0 * (ys[0:-1:2] + 4.0 * ys[1::2] + ys[2::2])}


_QUAD_RULES = ("left", "right", "midpoint", "trapezoid", "simpson")


def _quad(f, a, b, n, rule, variable):
    if rule in ("left", "right", "midpoint"):
        return riemann_sum(f, a, b, n, rule, variable=variable)["value"]
    if rule == "trapezoid":
        return trapezoid(f, a, b, n, variable=variable)["value"]
    return simpson(f, a, b, n, variable=variable)["value"]


def quadrature_error_table(f: Any, a: float, b: float, ns: Sequence[int], rule: str, *,
                           exact: float | None = None, variable: str = "x") -> dict:
    """Errors of a rule for increasing n and the observed order (≈1 Riemann, 2 trapezoid/midpoint, 4 Simpson)."""
    if rule not in _QUAD_RULES:
        raise EngineError(f"rule must be one of {_QUAD_RULES}")
    ns_list = [int(n) for n in ns]
    if not 2 <= len(ns_list) <= MAX_TABLE or any(n2 <= n1 for n1, n2 in zip(ns_list, ns_list[1:])):
        raise EngineError(f"ns must be 2..{MAX_TABLE} strictly increasing integers")
    if exact is None:
        exact = integrate_1d(f, a, b, order=MAX_ORDER, panels=MAX_PANELS, variable=variable)["value"]
    exact = _scalar(exact, "exact")
    vals = np.array([_quad(f, a, b, n, rule, variable) for n in ns_list])
    errs = np.abs(vals - exact)
    hs = (float(b) - float(a)) / np.array(ns_list, dtype=float)
    return {"rule": rule, "n": np.array(ns_list), "h": hs, "values": vals, "exact": exact,
            "errors": errs, "observed_orders": _orders(hs, errs)}


_DIFF_SCHEMES = ("forward", "backward", "central", "second_central")


def _diff(fn, x0: float, h: float, scheme: str) -> tuple[float, np.ndarray, np.ndarray]:
    stencil = {"forward": ([0.0, 1.0], [-1.0, 1.0], 1), "backward": ([-1.0, 0.0], [-1.0, 1.0], 1),
               "central": ([-1.0, 1.0], [-0.5, 0.5], 1), "second_central": ([-1.0, 0.0, 1.0], [1.0, -2.0, 1.0], 2)}
    offs, coefs, power = stencil[scheme]
    xs = x0 + h * np.array(offs)
    ys = _finite(fn(xs), "f at stencil points")
    return float(np.dot(coefs, ys) / h**power), xs, ys


def numerical_derivative(f: Any, x0: float, h: float, scheme: str = "central", *, variable: str = "x") -> dict:
    """Finite-difference derivative (forward/backward O(h), central O(h^2), second_central for f'')."""
    (v,) = _names(variable, (1,))
    if scheme not in _DIFF_SCHEMES:
        raise EngineError(f"scheme must be one of {_DIFF_SCHEMES}")
    x0, h = _scalar(x0, "x0"), _scalar(h, "h")
    if not 1e-10 <= h <= 1e3:
        raise EngineError("h must lie in [1e-10, 1e3]")
    value, xs, ys = _diff(_compile(f, (v,)), x0, h, scheme)
    return {"value": value, "scheme": scheme, "h": h, "stencil": xs, "stencil_values": ys}


def derivative_error_table(f: Any, x0: float, hs: Sequence[float], scheme: str = "central", *,
                           variable: str = "x") -> dict:
    """Finite-difference error against the symbolic derivative for a list of h, with observed orders."""
    (v,) = _names(variable, (1,))
    if scheme not in _DIFF_SCHEMES:
        raise EngineError(f"scheme must be one of {_DIFF_SCHEMES}")
    hv = as_vector(hs, max_len=MAX_TABLE, name="hs")
    if hv.size < 2 or np.any(hv < 1e-10) or np.any(hv > 1e3):
        raise EngineError("hs needs 2+ step sizes in [1e-10, 1e3]")
    x0 = _scalar(x0, "x0")
    expr = _parse(f, (v,))
    order = 2 if scheme == "second_central" else 1
    exact = _value(sp.diff(expr, sp.Symbol(v, real=True), order), (v,), np.array([x0]), "exact derivative")
    fn = _compile(f, (v,))
    approx = np.array([_diff(fn, x0, float(h), scheme)[0] for h in hv])
    errs = np.abs(approx - exact)
    return {"scheme": scheme, "h": hv, "approximations": approx, "exact": exact, "errors": errs,
            "observed_orders": _orders(hv, errs)}

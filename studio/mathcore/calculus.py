"""Multivariable, integral and vector calculus engine with animatable intermediate data.

User functions are strings parsed only through the repository's safe parsers:
symbolic work (derivatives, Hessians, curls, potentials, Taylor coefficients) uses
``studio.ai.math_truth.safe_sympy_from_expr`` and purely numeric integrands use
``studio.ai.expr.compile_expr``. Symbolic results are evaluated on NumPy arrays by a
small tree walker (``_num``) instead of ``lambdify`` so nothing is ever ``exec``-ed.

Every routine is bounded (grid <= ``MAX_GRID`` per axis, quadrature order <= ``MAX_ORDER``,
Newton seeds <= ``MAX_SEEDS``, iteration caps) and raises ``EngineError`` for unsupported or
non-finite input. Each theorem routine (Green, divergence, Stokes) computes both sides by
its own method so the equality is a genuine check, not an identity. Independent oracles
live in ``studio.mathcore.reference.calculus_ref``.
"""

from __future__ import annotations

from functools import lru_cache
import math
import re
from typing import Any, Callable, Sequence

import numpy as np
import sympy as sp

from studio.ai.expr import ExprError, compile_expr
from studio.ai.math_truth import safe_sympy_from_expr
from studio.mathcore._util import MAX_GRID, EngineError, as_vector, check_size, require_finite

MAX_ORDER = 64          # Gauss-Legendre nodes per axis (per panel)
MAX_PANELS = 64         # composite panels for 1D path quadrature
MAX_SEEDS = 400         # Newton seeds for critical points / Lagrange systems
MAX_POINTS = 64         # distinct critical points / candidates reported
MAX_INTERVALS = 4096    # subintervals for Riemann / trapezoid / Simpson
MAX_TABLE = 24          # rows in convergence / error tables
MAX_TAYLOR_DEGREE = 20
MAX_SOURCE = 400        # characters in a user expression
MAX_COORD = 1e6         # |bounds| and |points|
NEWTON_ITER = 100

_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,15}$")
_RESERVED = {
    "pi", "e", "E", "tau", "inf", "sum", "sin", "cos", "tan", "arcsin", "arccos", "arctan", "arctan2",
    "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh", "exp", "log", "ln", "log10", "log2", "sqrt",
    "abs", "Abs", "sign", "floor", "ceil", "round", "min", "max", "minimum", "maximum", "mod",
    "heaviside", "factorial", "gamma",
}
_XYZ = ("x", "y", "z")

COORDINATE_SYSTEMS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "polar": (("r", "theta"), ("r*cos(theta)", "r*sin(theta)")),
    "cylindrical": (("r", "theta", "z"), ("r*cos(theta)", "r*sin(theta)", "z")),
    "spherical": (("rho", "phi", "theta"),
                  ("rho*sin(phi)*cos(theta)", "rho*sin(phi)*sin(theta)", "rho*cos(phi)")),
}


# ============================================================================ parsing helpers


def _names(variables: Any, sizes: Sequence[int] = (1, 2, 3), what: str = "variables") -> tuple[str, ...]:
    names = (variables,) if isinstance(variables, str) else tuple(variables)
    if len(names) not in sizes:
        raise EngineError(f"{what} must name {' or '.join(map(str, sizes))} variable(s)")
    for n in names:
        if not isinstance(n, str) or not _NAME.match(n) or n in _RESERVED:
            raise EngineError(f"invalid variable name {n!r}")
    if len(set(names)) != len(names):
        raise EngineError(f"{what} must be distinct")
    return names


def _source(source: Any) -> str:
    if isinstance(source, bool):
        raise EngineError("expression must be a string or number")
    if isinstance(source, (int, float, np.integer, np.floating)):
        if not math.isfinite(float(source)):
            raise EngineError("numeric expression must be finite")
        return repr(float(source))
    if not isinstance(source, str) or not source.strip():
        raise EngineError("expression must be a non-empty string")
    if len(source) > MAX_SOURCE:
        raise EngineError(f"expression exceeds {MAX_SOURCE} characters")
    return source.strip().replace("^", "**")


def _parse(source: Any, variables: tuple[str, ...]) -> sp.Expr:
    """Safe symbolic parse (AST whitelist, never sympify/eval)."""
    text = _source(source)
    try:
        expr = safe_sympy_from_expr(text, variables)
    except (ValueError, TypeError, SyntaxError, RecursionError, ZeroDivisionError, OverflowError) as exc:
        raise EngineError(f"cannot parse {text!r}: {exc}") from None
    if expr.has(sp.zoo, sp.oo, -sp.oo, sp.nan):
        raise EngineError(f"expression {text!r} is undefined (division by zero or infinity)")
    return expr


def _compile(source: Any, variables: tuple[str, ...]) -> Callable[..., np.ndarray]:
    """Safe numeric compile through ``studio.ai.expr.compile_expr``."""
    text = _source(source)
    try:
        fn = compile_expr(text, variables)
    except ExprError as exc:
        raise EngineError(str(exc)) from None

    def call(*arrays: Any) -> np.ndarray:
        return fn(**{n: np.asarray(a, dtype=float) for n, a in zip(variables, arrays)})

    return call


def _symbols(variables: tuple[str, ...]) -> tuple[sp.Symbol, ...]:
    return tuple(sp.Symbol(v, real=True) for v in variables)


_NP_FUNCS: dict[type, Callable] = {
    sp.sin: np.sin, sp.cos: np.cos, sp.tan: np.tan, sp.asin: np.arcsin, sp.acos: np.arccos,
    sp.atan: np.arctan, sp.sinh: np.sinh, sp.cosh: np.cosh, sp.tanh: np.tanh, sp.exp: np.exp,
    sp.log: np.log, sp.Abs: np.abs, sp.sign: np.sign,
    sp.sec: lambda a: 1.0 / np.cos(a), sp.csc: lambda a: 1.0 / np.sin(a), sp.cot: lambda a: 1.0 / np.tan(a),
    sp.asinh: np.arcsinh, sp.acosh: np.arccosh, sp.atanh: np.arctanh,
}


def _ev(e: sp.Basic, env: dict[str, np.ndarray]):
    if e.is_Symbol:
        if e.name not in env:
            raise EngineError(f"expression depends on unknown variable {e.name!r}")
        return env[e.name]
    if e.is_Number or e.is_NumberSymbol:
        return float(e)
    if e.is_Add:
        total = 0.0
        for a in e.args:
            total = total + _ev(a, env)
        return total
    if e.is_Mul:
        prod = 1.0
        for a in e.args:
            prod = prod * _ev(a, env)
        return prod
    if e.is_Pow:
        return np.power(np.asarray(_ev(e.args[0], env), dtype=float), _ev(e.args[1], env))
    fn = _NP_FUNCS.get(type(e))
    if fn is not None and len(e.args) == 1:
        return fn(_ev(e.args[0], env))
    raise EngineError(f"cannot evaluate symbolic form {type(e).__name__} numerically")


def _num(expr: sp.Expr, variables: tuple[str, ...], *arrays: Any) -> np.ndarray:
    """Evaluate a SymPy expression on NumPy arrays (tree walk; no lambdify/exec)."""
    env = {n: np.asarray(a, dtype=float) for n, a in zip(variables, arrays)}
    with np.errstate(all="ignore"):
        out = _ev(expr, env)
    shape = np.broadcast(*env.values()).shape if env else ()
    return np.broadcast_to(np.asarray(out, dtype=float), shape).copy()


def _value(expr: sp.Expr, variables: tuple[str, ...], point: np.ndarray, what: str = "value") -> float:
    v = float(_num(expr, variables, *[float(c) for c in point]))
    if not math.isfinite(v):
        raise EngineError(f"{what} is not finite at {list(map(float, point))}")
    return v


def _scalar(v: Any, name: str) -> float:
    if isinstance(v, bool):
        raise EngineError(f"{name} must be a number")
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise EngineError(f"{name} must be a number") from None
    if not math.isfinite(f) or abs(f) > MAX_COORD:
        raise EngineError(f"{name} must be finite with magnitude <= {MAX_COORD:g}")
    return f


def _interval(r: Any, name: str) -> tuple[float, float]:
    try:
        a, b = r
    except (TypeError, ValueError):
        raise EngineError(f"{name} must be a pair (a, b)") from None
    a, b = _scalar(a, f"{name}[0]"), _scalar(b, f"{name}[1]")
    if not a < b:
        raise EngineError(f"{name} must satisfy a < b")
    return a, b


def _point(p: Any, n: int, name: str = "point") -> np.ndarray:
    v = as_vector(p, max_len=3, name=name)
    if v.size != n:
        raise EngineError(f"{name} must have {n} coordinates")
    if np.any(np.abs(v) > MAX_COORD):
        raise EngineError(f"{name} is outside the bounded domain")
    return v


def _finite(arr: Any, what: str) -> np.ndarray:
    a = np.asarray(arr, dtype=float)
    require_finite(a, what)
    return a


def _field_names(field: Any, variables: Any, sizes: Sequence[int] = (2, 3)) -> tuple[list, tuple[str, ...]]:
    comps = [field] if isinstance(field, str) else list(field)
    if len(comps) not in sizes:
        raise EngineError(f"vector field must have {' or '.join(map(str, sizes))} components")
    names = _names(variables if variables is not None else _XYZ[: len(comps)], (len(comps),))
    return comps, names


def _field(field: Any, variables: Any, sizes: Sequence[int] = (2, 3)) -> tuple[list[sp.Expr], tuple[str, ...]]:
    comps, names = _field_names(field, variables, sizes)
    return [_parse(c, names) for c in comps], names


def _classify(eigs: np.ndarray) -> str:
    tol = 1e-7 * max(1.0, float(np.max(np.abs(eigs))))
    if np.all(eigs > tol):
        return "minimum"
    if np.all(eigs < -tol):
        return "maximum"
    if np.any(eigs > tol) and np.any(eigs < -tol):
        return "saddle"
    return "degenerate"


# ============================================================================ quadrature core


@lru_cache(maxsize=MAX_ORDER)
def _leggauss(order: int) -> tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.legendre.leggauss(order)
    x.setflags(write=False)
    w.setflags(write=False)
    return x, w


def _gl(a: float, b: float, order: int, panels: int = 1) -> tuple[np.ndarray, np.ndarray]:
    check_size(order, MAX_ORDER, "quadrature order")
    check_size(panels, MAX_PANELS, "panels")
    x, w = _leggauss(order)
    edges = np.linspace(a, b, panels + 1)
    half = (edges[1:] - edges[:-1]) / 2.0
    mid = (edges[1:] + edges[:-1]) / 2.0
    return (mid[:, None] + half[:, None] * x[None, :]).ravel(), (half[:, None] * w[None, :]).ravel()


def gauss_legendre(order: int, a: float = -1.0, b: float = 1.0) -> dict:
    """Gauss-Legendre nodes and weights on [a, b] (exact for polynomials of degree <= 2*order-1)."""
    lo, hi = _interval((a, b), "interval")
    nodes, weights = _gl(lo, hi, order)
    return {"nodes": nodes, "weights": weights, "order": order, "exact_degree": 2 * order - 1}


def _bound_fn(bound: Any, variables: tuple[str, ...]) -> tuple[Callable[..., np.ndarray], sp.Expr]:
    if isinstance(bound, (int, float, np.integer, np.floating)) and not isinstance(bound, bool):
        c = _scalar(bound, "bound")
        return (lambda *a: np.full(np.broadcast(*[np.asarray(t) for t in a]).shape, c)), sp.Float(c)
    expr = _parse(bound, variables)
    return (lambda *a: _num(expr, variables, *a)), expr


def _type1_nodes(a: float, b: float, lower: Any, upper: Any, var: str, order: int):
    """Tensor Gauss-Legendre nodes for {a<=x<=b, g1(x)<=y<=g2(x)}: returns X, Y, W."""
    g1, _ = _bound_fn(lower, (var,))
    g2, _ = _bound_fn(upper, (var,))
    xn, xw = _gl(a, b, order)
    s, sw = _leggauss(order)
    lo, hi = _finite(g1(xn), "lower bound"), _finite(g2(xn), "upper bound")
    X = np.repeat(xn[:, None], order, axis=1)
    Y = lo[:, None] + (hi - lo)[:, None] * (s[None, :] + 1.0) / 2.0
    W = xw[:, None] * sw[None, :] * (hi - lo)[:, None] / 2.0
    return X, Y, W


# ============================================================================ differential calculus


def evaluate(f: Any, point: Any, variables: Any = ("x", "y")) -> float:
    """f at a point (safe symbolic parse, numeric evaluation)."""
    names = _names(variables)
    return _value(_parse(f, names), names, _point(point, len(names)))


def partial_derivatives(f: Any, variables: Any = ("x", "y"), point: Any = None) -> dict:
    """Symbolic first partials of f, plus their values at ``point`` when given."""
    names = _names(variables)
    expr = _parse(f, names)
    parts = {v: sp.diff(expr, s) for v, s in zip(names, _symbols(names))}
    out: dict = {"function": str(expr), "latex": sp.latex(expr), "variables": list(names),
                 "partials": {v: str(d) for v, d in parts.items()},
                 "partials_latex": {v: sp.latex(d) for v, d in parts.items()}}
    if point is not None:
        p = _point(point, len(names))
        out["point"] = p
        out["value"] = _value(expr, names, p)
        out["partial_values"] = {v: _value(d, names, p, f"d/d{v}") for v, d in parts.items()}
    return out


def _grad_exprs(expr: sp.Expr, names: tuple[str, ...]) -> list[sp.Expr]:
    return [sp.diff(expr, s) for s in _symbols(names)]


def _hess_exprs(expr: sp.Expr, names: tuple[str, ...]) -> list[list[sp.Expr]]:
    syms = _symbols(names)
    return [[sp.diff(expr, a, b) for b in syms] for a in syms]


def gradient(f: Any, point: Any, variables: Any = ("x", "y")) -> dict:
    """∇f symbolically and at a point; steepest-ascent direction and rate."""
    names = _names(variables, (2, 3))
    expr = _parse(f, names)
    p = _point(point, len(names))
    g_expr = _grad_exprs(expr, names)
    g = np.array([_value(d, names, p, "gradient") for d in g_expr])
    mag = float(np.linalg.norm(g))
    return {"expressions": [str(d) for d in g_expr], "latex": [sp.latex(d) for d in g_expr],
            "point": p, "value": _value(expr, names, p), "gradient": g, "magnitude": mag,
            "ascent_direction": g / mag if mag > 0 else None}


def directional_derivative(f: Any, point: Any, direction: Any, variables: Any = ("x", "y"),
                           *, span: float = 1.0, samples: int = 41) -> dict:
    """D_u f = ∇f·u for the unit vector u along ``direction``, plus the 1D slice f(p + t u)."""
    names = _names(variables, (2, 3))
    expr = _parse(f, names)
    p = _point(point, len(names))
    d = _point(direction, len(names), "direction")
    nd = float(np.linalg.norm(d))
    if nd < 1e-14:
        raise EngineError("direction must be non-zero")
    u = d / nd
    span = _scalar(span, "span")
    if span <= 0:
        raise EngineError("span must be positive")
    check_size(samples, MAX_GRID, "samples")
    g = np.array([_value(e, names, p, "gradient") for e in _grad_exprs(expr, names)])
    rate = float(g @ u)
    t = np.linspace(-span, span, samples)
    pts = p[None, :] + t[:, None] * u[None, :]
    vals = _finite(_num(expr, names, *pts.T), "slice values")
    f0 = _value(expr, names, p)
    return {"point": p, "unit_direction": u, "gradient": g, "value": f0, "derivative": rate,
            "slice_t": t, "slice_values": vals, "tangent_line": f0 + rate * t,
            "max_rate": float(np.linalg.norm(g))}


def hessian(f: Any, point: Any, variables: Any = ("x", "y")) -> dict:
    """Hessian matrix (symbolic and numeric), eigenvalues, determinant and second-derivative class."""
    names = _names(variables, (2, 3))
    expr = _parse(f, names)
    p = _point(point, len(names))
    h_expr = _hess_exprs(expr, names)
    h = np.array([[_value(e, names, p, "Hessian") for e in row] for row in h_expr])
    h = (h + h.T) / 2.0
    eigs = np.linalg.eigvalsh(h)
    return {"expressions": [[str(e) for e in row] for row in h_expr], "point": p, "hessian": h,
            "eigenvalues": eigs, "determinant": float(np.linalg.det(h)), "classification": _classify(eigs)}


def jacobian(components: Any, point: Any = None, variables: Any = ("x", "y")) -> dict:
    """Jacobian matrix ∂F_i/∂x_j of a vector function (1-3 components, 1-3 variables)."""
    names = _names(variables)
    comps = [components] if isinstance(components, str) else list(components)
    if not 1 <= len(comps) <= 3:
        raise EngineError("vector function must have 1 to 3 components")
    exprs = [_parse(c, names) for c in comps]
    syms = _symbols(names)
    j_expr = [[sp.diff(e, s) for s in syms] for e in exprs]
    out: dict = {"expressions": [[str(e) for e in row] for row in j_expr],
                 "latex": sp.latex(sp.Matrix(j_expr)), "shape": [len(exprs), len(names)]}
    if point is not None:
        p = _point(point, len(names))
        m = np.array([[_value(e, names, p, "Jacobian") for e in row] for row in j_expr])
        out["point"] = p
        out["matrix"] = m
        out["image"] = np.array([_value(e, names, p) for e in exprs])
        if m.shape[0] == m.shape[1]:
            out["determinant"] = float(np.linalg.det(m))
    return out


def jacobian_determinant(components: Any, variables: Any, point: Any = None) -> dict:
    """Symbolic det(∂(x..)/∂(u..)) of a coordinate transform (simplified), optionally at a point."""
    names = _names(variables, (2, 3))
    comps = list(components)
    if len(comps) != len(names):
        raise EngineError("a coordinate transform needs as many components as variables")
    exprs = [_parse(c, names) for c in comps]
    det = sp.simplify(sp.Matrix([[sp.diff(e, s) for s in _symbols(names)] for e in exprs]).det())
    out: dict = {"determinant": str(det), "latex": sp.latex(det)}
    if point is not None:
        out["value"] = _value(det, names, _point(point, len(names)), "Jacobian determinant")
    return out


def coordinate_jacobian(system: str) -> dict:
    """Jacobian factor of polar / cylindrical / spherical coordinates (r, r, rho^2 sin(phi))."""
    if system not in COORDINATE_SYSTEMS:
        raise EngineError(f"unknown coordinate system {system!r}; use {sorted(COORDINATE_SYSTEMS)}")
    names, comps = COORDINATE_SYSTEMS[system]
    return {"system": system, "variables": list(names), "transform": list(comps),
            **jacobian_determinant(comps, names)}


def chain_rule(f: Any, inner: Any, t0: float, variables: Any = ("x", "y"), parameter: str = "t") -> dict:
    """d/dt f(x(t), y(t)[, z(t)]) = Σ ∂f/∂x_i · dx_i/dt, term by term at t0."""
    names = _names(variables, (2, 3))
    (pname,) = _names(parameter, (1,), "parameter")
    if pname in names:
        raise EngineError("parameter name must differ from the outer variables")
    expr = _parse(f, names)
    inner_list = list(inner)
    if len(inner_list) != len(names):
        raise EngineError("one inner function per outer variable")
    t_sym = sp.Symbol(pname, real=True)
    in_exprs = [_parse(c, (pname,)) for c in inner_list]
    in_ders = [sp.diff(e, t_sym) for e in in_exprs]
    t0 = _scalar(t0, "t0")
    pos = np.array([_value(e, (pname,), np.array([t0]), "inner function") for e in in_exprs])
    vel = np.array([_value(e, (pname,), np.array([t0]), "inner derivative") for e in in_ders])
    g_expr = _grad_exprs(expr, names)
    grad = np.array([_value(e, names, pos, "partial derivative") for e in g_expr])
    terms = grad * vel
    subs = dict(zip(_symbols(names), in_exprs))
    total_expr = sum((ge.subs(subs, simultaneous=True) * d for ge, d in zip(g_expr, in_ders)), sp.Integer(0))
    return {"t0": t0, "point": pos, "velocity": vel, "gradient": grad, "terms": terms,
            "derivative": float(np.sum(terms)), "derivative_expression": str(total_expr),
            "term_labels": [f"df/d{v} * d{v}/d{pname}" for v in names]}


def tangent_plane(f: Any, point: Any, *, radius: float = 1.0, samples: int = 21,
                  variables: Any = ("x", "y")) -> dict:
    """Tangent plane z = f0 + fx(x-x0) + fy(y-y0), a drawable patch, and linearization error vs distance."""
    names = _names(variables, (2,))
    expr = _parse(f, names)
    p = _point(point, 2)
    radius = _scalar(radius, "radius")
    if radius <= 0:
        raise EngineError("radius must be positive")
    check_size(samples, MAX_GRID, "samples")
    f0 = _value(expr, names, p)
    fx, fy = (_value(e, names, p, "partial derivative") for e in _grad_exprs(expr, names))
    xs = np.linspace(p[0] - radius, p[0] + radius, samples)
    ys = np.linspace(p[1] - radius, p[1] + radius, samples)
    X, Y = np.meshgrid(xs, ys)
    plane = f0 + fx * (X - p[0]) + fy * (Y - p[1])
    surface = _num(expr, names, X, Y)
    angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    hs = radius * 0.5 ** np.arange(1, 9)
    errors = []
    for h in hs:
        px, py = p[0] + h * np.cos(angles), p[1] + h * np.sin(angles)
        fv = _finite(_num(expr, names, px, py), "function near the point")
        errors.append(float(np.max(np.abs(fv - (f0 + fx * (px - p[0]) + fy * (py - p[1]))))))
    errors_a = np.array(errors)
    return {"point": p, "value": f0, "fx": fx, "fy": fy, "normal": np.array([fx, fy, -1.0]),
            "equation": f"z = {f0:.12g} + {fx:.12g}*(x - {p[0]:.12g}) + {fy:.12g}*(y - {p[1]:.12g})",
            "X": X, "Y": Y, "plane": plane, "surface": surface,
            "error_radii": hs, "errors": errors_a, "observed_orders": _orders(hs, errors_a)}


def _orders(hs: np.ndarray, errs: np.ndarray) -> np.ndarray:
    """Observed order p in err ~ C h^p between consecutive rows (nan where an error is ~0)."""
    out = np.full(max(0, len(hs) - 1), np.nan)
    for i in range(len(hs) - 1):
        if errs[i] > 0 and errs[i + 1] > 0:
            out[i] = math.log(errs[i] / errs[i + 1]) / math.log(hs[i] / hs[i + 1])
    return out


def gradient_field(f: Any, x_range: Any, y_range: Any, n: int = 15, variables: Any = ("x", "y")) -> dict:
    """∇f sampled on an n×n grid (arrows for a quiver overlay)."""
    names = _names(variables, (2,))
    expr = _parse(f, names)
    check_size(n, MAX_GRID, "grid size")
    (a, b), (c, d) = _interval(x_range, "x_range"), _interval(y_range, "y_range")
    X, Y = np.meshgrid(np.linspace(a, b, n), np.linspace(c, d, n))
    gx, gy = _grad_exprs(expr, names)
    U, V = _finite(_num(gx, names, X, Y), "gradient field"), _finite(_num(gy, names, X, Y), "gradient field")
    return {"X": X, "Y": Y, "U": U, "V": V, "magnitude": np.hypot(U, V),
            "expressions": [str(gx), str(gy)]}


def contour_grid(f: Any, x_range: Any, y_range: Any, n: int = 101, levels: Any = 9,
                 variables: Any = ("x", "y")) -> dict:
    """f on an n×n grid plus a level list (count or explicit) and per-level crossing-cell counts."""
    names = _names(variables, (2,))
    fn = _compile(f, names)
    check_size(n, MAX_GRID, "grid size")
    (a, b), (c, d) = _interval(x_range, "x_range"), _interval(y_range, "y_range")
    X, Y = np.meshgrid(np.linspace(a, b, n), np.linspace(c, d, n))
    Z = _finite(fn(X, Y), "function values on the grid")
    if isinstance(levels, (int, np.integer)) and not isinstance(levels, bool):
        check_size(int(levels), 64, "level count")
        lv = np.linspace(float(Z.min()), float(Z.max()), int(levels) + 2)[1:-1]
    else:
        lv = as_vector(levels, max_len=64, name="levels")
    lo = np.minimum.reduce([Z[:-1, :-1], Z[1:, :-1], Z[:-1, 1:], Z[1:, 1:]])
    hi = np.maximum.reduce([Z[:-1, :-1], Z[1:, :-1], Z[:-1, 1:], Z[1:, 1:]])
    crossings = np.array([int(np.sum((lo <= L) & (hi >= L))) for L in lv])
    return {"X": X, "Y": Y, "Z": Z, "levels": lv, "crossing_cells": crossings,
            "min": float(Z.min()), "max": float(Z.max())}


# ============================================================================ optimization


def _seed_grid(x_range, y_range, seeds_per_axis: int) -> np.ndarray:
    check_size(seeds_per_axis, int(math.isqrt(MAX_SEEDS)), "seeds_per_axis")
    (a, b), (c, d) = x_range, y_range
    # Interior points avoid seeding exactly on symmetry lines of the box.
    xs = a + (b - a) * (np.arange(seeds_per_axis) + 0.5) / seeds_per_axis
    ys = c + (d - c) * (np.arange(seeds_per_axis) + 0.5) / seeds_per_axis
    X, Y = np.meshgrid(xs, ys)
    return np.column_stack([X.ravel(), Y.ravel()])


def _newton(residual: Callable, jac: Callable, z0: np.ndarray, box_lo: np.ndarray, box_hi: np.ndarray):
    """Batched Newton with pseudo-inverse steps. Returns final z, converged mask, history, iterations."""
    z = z0.copy()
    k = z.shape[0]
    active = np.ones(k, dtype=bool)
    done = np.zeros(k, dtype=bool)
    iters = np.full(k, NEWTON_ITER)
    history = [z.copy()]
    width = box_hi - box_lo
    for it in range(NEWTON_ITER):
        if not active.any():
            break
        r = residual(z)
        J = jac(z)
        bad = active & ~(np.all(np.isfinite(r), axis=1) & np.all(np.isfinite(J), axis=(1, 2)))
        active &= ~bad
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        step = np.einsum("kij,kj->ki", np.linalg.pinv(J[idx], rcond=1e-13), r[idx])
        z[idx] -= step
        snorm = np.linalg.norm(step, axis=1)
        znorm = np.linalg.norm(z[idx], axis=1)
        rnorm = np.linalg.norm(r[idx], axis=1)
        finished = (snorm <= 1e-13 * (1.0 + znorm)) & (rnorm <= 1e-8)
        done[idx[finished]] = True
        iters[idx[finished]] = it + 1
        active[idx[finished]] = False
        far = np.any((z[idx, : len(width)] < box_lo - 2 * width) | (z[idx, : len(width)] > box_hi + 2 * width), axis=1)
        far |= ~np.all(np.isfinite(z[idx]), axis=1)
        active[idx[far]] = False
        history.append(z.copy())
    # Seeds that hit the iteration cap are accepted only if the residual is tiny.
    rest = np.flatnonzero(~done)
    if rest.size:
        r = residual(z[rest])
        ok = np.all(np.isfinite(r), axis=1) & (np.linalg.norm(np.nan_to_num(r, nan=np.inf), axis=1) <= 1e-9)
        done[rest[ok]] = True
    inside = np.all((z[:, : len(width)] >= box_lo - 1e-9 * width) & (z[:, : len(width)] <= box_hi + 1e-9 * width), axis=1)
    return z, done & inside, np.stack(history), iters


def _dedupe(z: np.ndarray, ok: np.ndarray, tol: float = 1e-6) -> list[int]:
    keep: list[int] = []
    for i in np.flatnonzero(ok):
        if all(np.linalg.norm(z[i] - z[j]) > tol * (1.0 + np.linalg.norm(z[j])) for j in keep):
            keep.append(int(i))
            if len(keep) > MAX_POINTS:
                raise EngineError(f"more than {MAX_POINTS} distinct solutions (a curve of critical points?)")
    return keep


def _path(history: np.ndarray, seed: int, iters: int) -> np.ndarray:
    return history[: min(iters, history.shape[0] - 1) + 1, seed, :]


def critical_points(f: Any, x_range: Any, y_range: Any, *, seeds_per_axis: int = 8,
                    variables: Any = ("x", "y")) -> dict:
    """Solve ∇f = 0 by Newton from a seed grid, dedupe, classify by Hessian eigenvalues."""
    names = _names(variables, (2,))
    expr = _parse(f, names)
    xr, yr = _interval(x_range, "x_range"), _interval(y_range, "y_range")
    g_expr = _grad_exprs(expr, names)
    h_expr = _hess_exprs(expr, names)

    def residual(z):
        return np.column_stack([_num(e, names, z[:, 0], z[:, 1]) for e in g_expr])

    def jac(z):
        return np.stack([np.column_stack([_num(e, names, z[:, 0], z[:, 1]) for e in row]) for row in h_expr], axis=1)

    seeds = _seed_grid(xr, yr, seeds_per_axis)
    lo, hi = np.array([xr[0], yr[0]]), np.array([xr[1], yr[1]])
    z, ok, history, iters = _newton(residual, jac, seeds, lo, hi)
    points = []
    for i in _dedupe(z, ok):
        p = z[i]
        h = hessian(f, p, names)
        points.append({"point": p, "value": _value(expr, names, p), "hessian": h["hessian"],
                       "eigenvalues": h["eigenvalues"], "determinant": h["determinant"],
                       "classification": h["classification"], "seed": seeds[i],
                       "newton_path": _path(history, i, int(iters[i]))})
    points.sort(key=lambda d: (round(float(d["point"][0]), 9), round(float(d["point"][1]), 9)))
    return {"points": points, "gradient": [str(e) for e in g_expr], "seeds": seeds,
            "converged_seeds": int(ok.sum())}


def lagrange_multipliers(f: Any, g: Any, x_range: Any, y_range: Any, *, seeds_per_axis: int = 8,
                         variables: Any = ("x", "y")) -> dict:
    """Extremize f subject to g = 0 by Newton on the 3×3 system ∇f = λ∇g, g = 0 from many seeds."""
    names = _names(variables, (2,))
    fe, ge = _parse(f, names), _parse(g, names)
    xr, yr = _interval(x_range, "x_range"), _interval(y_range, "y_range")
    fg, gg = _grad_exprs(fe, names), _grad_exprs(ge, names)
    fh, gh = _hess_exprs(fe, names), _hess_exprs(ge, names)

    def ev(e, z):
        return _num(e, names, z[:, 0], z[:, 1])

    def residual(z):
        lam = z[:, 2]
        return np.column_stack([ev(fg[0], z) - lam * ev(gg[0], z), ev(fg[1], z) - lam * ev(gg[1], z), ev(ge, z)])

    def jac(z):
        lam = z[:, 2]
        k = z.shape[0]
        J = np.zeros((k, 3, 3))
        for i in range(2):
            for j in range(2):
                J[:, i, j] = ev(fh[i][j], z) - lam * ev(gh[i][j], z)
            J[:, i, 2] = -ev(gg[i], z)
            J[:, 2, i] = ev(gg[i], z)
        return J

    seeds_xy = _seed_grid(xr, yr, seeds_per_axis)
    gfx = np.column_stack([ev(e, seeds_xy) for e in fg])
    ggx = np.column_stack([ev(e, seeds_xy) for e in gg])
    denom = np.sum(ggx * ggx, axis=1)
    with np.errstate(all="ignore"):
        lam0 = np.where(denom > 1e-12, np.sum(gfx * ggx, axis=1) / np.where(denom > 1e-12, denom, 1.0), 0.0)
    lam0 = np.nan_to_num(lam0, nan=0.0, posinf=0.0, neginf=0.0)
    seeds = np.column_stack([seeds_xy, lam0])
    lo, hi = np.array([xr[0], yr[0]]), np.array([xr[1], yr[1]])
    z, ok, history, iters = _newton(residual, jac, seeds, lo, hi)
    cands = []
    for i in _dedupe(z, ok):
        p = z[i, :2]
        grad_g = np.array([_value(e, names, p) for e in gg])
        cands.append({"point": p, "lambda": float(z[i, 2]), "objective": _value(fe, names, p),
                      "constraint_residual": _value(ge, names, p),
                      "grad_f": np.array([_value(e, names, p) for e in fg]), "grad_g": grad_g,
                      "regular": bool(np.linalg.norm(grad_g) > 1e-9),
                      "newton_path": _path(history, i, int(iters[i]))})
    cands.sort(key=lambda d: d["objective"])
    out: dict = {"candidates": cands, "converged_seeds": int(ok.sum())}
    if cands:
        out["minimum"] = cands[0]
        out["maximum"] = cands[-1]
    return out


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


# ============================================================================ vector calculus


def divergence(field: Any, point: Any = None, variables: Any = None) -> dict:
    """∇·F symbolically, and at a point when given."""
    exprs, names = _field(field, variables)
    div = sum((sp.diff(e, s) for e, s in zip(exprs, _symbols(names))), sp.Integer(0))
    out: dict = {"expression": str(div), "latex": sp.latex(div)}
    if point is not None:
        out["value"] = _value(div, names, _point(point, len(names)), "divergence")
    return out


def _curl_exprs(exprs: list[sp.Expr], names: tuple[str, ...]) -> list[sp.Expr]:
    s = _symbols(names)
    if len(exprs) == 2:
        P, Q = exprs
        return [sp.diff(Q, s[0]) - sp.diff(P, s[1])]
    P, Q, R = exprs
    x, y, z = s
    return [sp.diff(R, y) - sp.diff(Q, z), sp.diff(P, z) - sp.diff(R, x), sp.diff(Q, x) - sp.diff(P, y)]


def curl(field: Any, point: Any = None, variables: Any = None) -> dict:
    """Curl: scalar ∂Q/∂x − ∂P/∂y for 2D fields, vector ∇×F for 3D fields."""
    exprs, names = _field(field, variables)
    c = _curl_exprs(exprs, names)
    out: dict = {"dimension": len(names),
                 "expression": str(c[0]) if len(c) == 1 else [str(e) for e in c],
                 "latex": sp.latex(c[0]) if len(c) == 1 else [sp.latex(e) for e in c]}
    if point is not None:
        p = _point(point, len(names))
        vals = [_value(e, names, p, "curl") for e in c]
        out["value"] = vals[0] if len(vals) == 1 else np.array(vals)
    return out


def _vec_eval(exprs: list[sp.Expr], names: tuple[str, ...], *coords) -> np.ndarray:
    return np.stack([_num(e, names, *coords) for e in exprs])


def _curve(curve: Any, parameter: str, dim: int | None = None):
    (pname,) = _names(parameter, (1,), "parameter")
    comps = list(curve)
    if len(comps) not in (2, 3) or (dim is not None and len(comps) != dim):
        raise EngineError(f"curve must have {dim or '2 or 3'} components")
    t = sp.Symbol(pname, real=True)
    ex = [_parse(c, (pname,)) for c in comps]
    dx = [sp.diff(e, t) for e in ex]
    return (lambda tt: _vec_eval(ex, (pname,), tt)), (lambda tt: _vec_eval(dx, (pname,), tt))


def _path_quad(integrand: Callable[[np.ndarray], np.ndarray], t0: float, t1: float, order: int, panels: int):
    t, w = _gl(t0, t1, order, panels)
    vals = _finite(integrand(t), "path integrand")
    return float(w @ vals), t, vals


def line_integral(f: Any, curve: Any, t_range: Any, *, order: int = 32, panels: int = 4,
                  parameter: str = "t", variables: Any = None) -> dict:
    """∫_C f ds = ∫ f(r(t)) |r'(t)| dt (scalar line integral; also returns arc length)."""
    comps = list(curve)
    names = _names(variables if variables is not None else _XYZ[: len(comps)], (len(comps),))
    r, dr = _curve(comps, parameter)
    t0, t1 = _interval(t_range, "t_range")
    fn = _compile(f, names)
    value, t, vals = _path_quad(lambda tt: fn(*r(tt)) * np.linalg.norm(dr(tt), axis=0), t0, t1, order, panels)
    length, *_ = _path_quad(lambda tt: np.linalg.norm(dr(tt), axis=0), t0, t1, order, panels)
    ts = np.linspace(t0, t1, 65)
    return {"value": value, "arc_length": length, "path": _finite(r(ts).T, "curve"), "nodes": t, "integrand": vals}


def work_integral(field: Any, curve: Any, t_range: Any, *, order: int = 32, panels: int = 4,
                  parameter: str = "t", variables: Any = None) -> dict:
    """∫_C F·dr = ∫ F(r(t))·r'(t) dt, with the running (cumulative) work at sample nodes."""
    exprs, names = _field(field, variables)
    r, dr = _curve(curve, parameter, len(names))
    t0, t1 = _interval(t_range, "t_range")
    value, t, vals = _path_quad(lambda tt: np.sum(_vec_eval(exprs, names, *r(tt)) * dr(tt), axis=0),
                                t0, t1, order, panels)
    ts = np.linspace(t0, t1, 65)
    return {"value": value, "path": _finite(r(ts).T, "curve"),
            "field_on_path": _finite(_vec_eval(exprs, names, *r(ts)).T, "field on the curve"),
            "nodes": t, "integrand": vals}


def flux_across_curve(field: Any, curve: Any, t_range: Any, *, order: int = 32, panels: int = 4,
                      parameter: str = "t", variables: Any = None) -> dict:
    """Outward flux ∮ F·n ds = ∫ (P y'(t) − Q x'(t)) dt of a 2D field across a counterclockwise curve."""
    exprs, names = _field(field, variables, (2,))
    r, dr = _curve(curve, parameter, 2)
    t0, t1 = _interval(t_range, "t_range")

    def integrand(tt):
        F, d = _vec_eval(exprs, names, *r(tt)), dr(tt)
        return F[0] * d[1] - F[1] * d[0]

    value, t, vals = _path_quad(integrand, t0, t1, order, panels)
    return {"value": value, "path": _finite(r(np.linspace(t0, t1, 65)).T, "curve"), "nodes": t, "integrand": vals}


def _surface(surface: Any, parameters: Any):
    pn = _names(parameters, (2,), "parameters")
    comps = list(surface)
    if len(comps) != 3:
        raise EngineError("parametric surface needs 3 components r(u, v)")
    ex = [_parse(c, pn) for c in comps]
    u, v = _symbols(pn)
    eu = [sp.diff(e, u) for e in ex]
    evv = [sp.diff(e, v) for e in ex]
    return (lambda U, V: _vec_eval(ex, pn, U, V)), (lambda U, V: _vec_eval(eu, pn, U, V)), \
        (lambda U, V: _vec_eval(evv, pn, U, V))


def _surface_nodes(u_range, v_range, order):
    (u0, u1), (v0, v1) = _interval(u_range, "u_range"), _interval(v_range, "v_range")
    un, uw = _gl(u0, u1, order)
    vn, vw = _gl(v0, v1, order)
    U, V = np.meshgrid(un, vn, indexing="ij")
    return U, V, uw[:, None] * vw[None, :]


def surface_integral(f: Any, surface: Any, u_range: Any, v_range: Any, *, order: int = 24,
                     parameters: Any = ("u", "v"), variables: Any = ("x", "y", "z")) -> dict:
    """∬_S f dS = ∬ f(r(u,v)) |r_u × r_v| du dv (also returns the surface area)."""
    names = _names(variables, (3,))
    r, ru, rv = _surface(surface, parameters)
    U, V, W = _surface_nodes(u_range, v_range, order)
    dS = np.linalg.norm(np.cross(ru(U, V), rv(U, V), axis=0), axis=0)
    vals = _finite(_compile(f, names)(*r(U, V)) * dS, "surface integrand")
    return {"value": float(np.sum(W * vals)), "area": float(np.sum(W * _finite(dS, "area element")))}


def surface_flux(field: Any, surface: Any, u_range: Any, v_range: Any, *, order: int = 24,
                 parameters: Any = ("u", "v"), variables: Any = None) -> dict:
    """∬_S F·dS = ∬ F(r(u,v))·(r_u × r_v) du dv (orientation from r_u × r_v)."""
    exprs, names = _field(field, variables, (3,))
    r, ru, rv = _surface(surface, parameters)
    U, V, W = _surface_nodes(u_range, v_range, order)
    N = np.cross(ru(U, V), rv(U, V), axis=0)
    vals = _finite(np.sum(_vec_eval(exprs, names, *r(U, V)) * N, axis=0), "flux integrand")
    return {"value": float(np.sum(W * vals)), "nodes": int(W.size)}


def potential_function(field: Any, variables: Any = None) -> dict:
    """Potential φ with ∇φ = F by successive symbolic integration, verified by differentiation.

    Returns ``conservative: False`` (no potential) when the curl is not identically zero.
    The curl test is only sufficient on simply connected domains free of singularities.
    """
    exprs, names = _field(field, variables)
    syms = _symbols(names)
    curl_e = [sp.simplify(c) for c in _curl_exprs(exprs, names)]
    if any(c != 0 for c in curl_e):
        return {"conservative": False, "curl": [str(c) for c in curl_e], "potential": None}
    phi = sp.integrate(exprs[0], syms[0], conds="none")
    for i in range(1, len(syms)):
        resid = sp.simplify(exprs[i] - sp.diff(phi, syms[i]))
        if resid.free_symbols & set(syms[:i]):
            raise EngineError("could not separate the potential (curl test inconclusive)")
        phi = phi + sp.integrate(resid, syms[i], conds="none")
    if phi.has(sp.Integral):
        raise EngineError("no closed-form antiderivative for the potential")
    phi = sp.simplify(phi)
    residuals = [sp.simplify(sp.diff(phi, s) - e) for s, e in zip(syms, exprs)]
    if any(r != 0 for r in residuals):
        raise EngineError("potential failed verification ∇φ = F")
    return {"conservative": True, "curl": [str(c) for c in curl_e], "potential": str(phi),
            "latex": sp.latex(phi), "variables": list(names)}


def conservative_test(field: Any, box: Any, *, samples: int = 9, variables: Any = None) -> dict:
    """Curl == 0 test: symbolic simplification plus numeric sampling on a (simply connected) box."""
    exprs, names = _field(field, variables)
    boxes = list(box)
    if len(boxes) != len(names):
        raise EngineError("box needs one range per variable")
    check_size(samples, 41, "samples per axis")
    axes = [np.linspace(*_interval(b, f"{n}-range"), samples) for b, n in zip(boxes, names)]
    grids = np.meshgrid(*axes, indexing="ij")
    c = _curl_exprs(exprs, names)
    F = _finite(_vec_eval(exprs, names, *grids), "field on the box (singularity inside?)")
    C = _finite(_vec_eval(c, names, *grids), "curl on the box")
    scale = 1.0 + float(np.max(np.abs(F)))
    max_curl = float(np.max(np.abs(C)))
    symbolic_zero = all(sp.simplify(e) == 0 for e in c)
    return {"symbolic_curl": [str(sp.simplify(e)) for e in c], "symbolic_zero": bool(symbolic_zero),
            "max_abs_curl": max_curl, "conservative": bool(symbolic_zero or max_curl <= 1e-10 * scale),
            "simply_connected_domain": True}


# ============================================================================ integral theorems


def _boundary_sums(exprs, names, pieces, order, panels):
    """Circulation ∮F·dr and outward flux ∮F·n ds over oriented 2D pieces (r, r', t0, t1, sign, label)."""
    circ, flux, details = 0.0, 0.0, []
    for r, dr, t0, t1, sign, label in pieces:
        t, w = _gl(t0, t1, order, panels)
        F, d = _vec_eval(exprs, names, *r(t)), dr(t)
        c = sign * float(w @ _finite(F[0] * d[0] + F[1] * d[1], "boundary integrand"))
        fl = sign * float(w @ _finite(F[0] * d[1] - F[1] * d[0], "boundary integrand"))
        circ += c
        flux += fl
        details.append({"edge": label, "circulation": c, "flux": fl})
    return circ, flux, details


def greens_theorem(field: Any, region: dict, *, order: int = 32, panels: int = 4, variables: Any = None) -> dict:
    """Green's theorem, both sides: ∮ P dx + Q dy vs ∬ (Q_x − P_y) dA, and ∮ F·n ds vs ∬ ∇·F dA.

    ``region``: {"kind": "type1", "x_range": (a, b), "y_bounds": (g1, g2)} with g1 <= g2
    (numbers or expressions in x), or {"kind": "disk", "center": (cx, cy), "radius": R}.
    """
    exprs, names = _field(field, variables, (2,))
    curl_e = _curl_exprs(exprs, names)[0]
    div_e = sp.diff(exprs[0], _symbols(names)[0]) + sp.diff(exprs[1], _symbols(names)[1])
    check_size(order, MAX_ORDER, "quadrature order")
    kind = region.get("kind") if isinstance(region, dict) else None
    if kind == "type1":
        a, b = _interval(region.get("x_range"), "x_range")
        lower, upper = _pair(region.get("y_bounds"), "y_bounds")
        g1, e1 = _bound_fn(lower, (names[0],))
        g2, e2 = _bound_fn(upper, (names[0],))
        xs = np.linspace(a, b, 201)
        if np.any(_finite(g2(xs), "upper bound") - _finite(g1(xs), "lower bound") < -1e-12):
            raise EngineError("region needs g1(x) <= g2(x) on [a, b]")
        x_sym = sp.Symbol(names[0], real=True)
        d1, d2 = sp.diff(e1, x_sym), sp.diff(e2, x_sym)

        def edge_graph(g, d):
            return (lambda t: np.stack([t, g(t)]),
                    lambda t: np.stack([np.ones_like(t), _num(d, (names[0],), t)]))

        ga, gb = float(g1(np.array(b))), float(g2(np.array(b)))
        la, lb = float(g1(np.array(a))), float(g2(np.array(a)))
        def vert(xc):
            return (lambda t: np.stack([np.full_like(t, xc), t]),
                    lambda t: np.stack([np.zeros_like(t), np.ones_like(t)]))

        pieces = [(*edge_graph(g1, d1), a, b, 1.0, "bottom y = g1(x)")]
        if gb - ga > 1e-14:
            pieces.append((*vert(b), ga, gb, 1.0, "right x = b"))
        pieces.append((*edge_graph(g2, d2), a, b, -1.0, "top y = g2(x)"))
        if lb - la > 1e-14:
            pieces.append((*vert(a), la, lb, -1.0, "left x = a"))
        X, Y, W = _type1_nodes(a, b, lower, upper, names[0], order)
    elif kind == "disk":
        c = _point(region.get("center"), 2, "center")
        R = _scalar(region.get("radius"), "radius")
        if R <= 0:
            raise EngineError("radius must be positive")
        pieces = [(lambda t: np.stack([c[0] + R * np.cos(t), c[1] + R * np.sin(t)]),
                   lambda t: np.stack([-R * np.sin(t), R * np.cos(t)]), 0.0, 2.0 * math.pi, 1.0, "circle")]
        rn, rw = _gl(0.0, R, order)
        tn, tw = _gl(0.0, 2.0 * math.pi, order)
        Rr, T = np.meshgrid(rn, tn, indexing="ij")
        X, Y = c[0] + Rr * np.cos(T), c[1] + Rr * np.sin(T)
        W = rw[:, None] * tw[None, :] * Rr
    else:
        raise EngineError("region kind must be 'type1' or 'disk'")
    circ, flux, details = _boundary_sums(exprs, names, pieces, order, panels)
    area_curl = float(np.sum(W * _finite(_num(curl_e, names, X, Y), "curl on the region")))
    area_div = float(np.sum(W * _finite(_num(div_e, names, X, Y), "divergence on the region")))
    return {"line_integral": circ, "double_integral": area_curl, "circulation_difference": circ - area_curl,
            "outward_flux": flux, "divergence_integral": area_div, "flux_difference": flux - area_div,
            "curl": str(curl_e), "divergence": str(div_e), "edges": details, "area": float(np.sum(W))}


def divergence_theorem(field: Any, region: dict, *, order: int = 24, variables: Any = None) -> dict:
    """Divergence theorem, both sides: outward flux through the boundary vs ∭ ∇·F dV.

    ``region``: {"kind": "box", "ranges": [(x0,x1), (y0,y1), (z0,z1)]} (six faces, each its own
    tensor quadrature) or {"kind": "sphere", "center": (cx,cy,cz), "radius": R}.
    """
    exprs, names = _field(field, variables, (3,))
    check_size(order, MAX_ORDER, "quadrature order")
    div_e = sum((sp.diff(e, s) for e, s in zip(exprs, _symbols(names))), sp.Integer(0))
    kind = region.get("kind") if isinstance(region, dict) else None
    faces = []
    if kind == "box":
        rs = list(region.get("ranges", ()))
        if len(rs) != 3:
            raise EngineError("box needs three ranges")
        iv = [_interval(r, f"{n}-range") for r, n in zip(rs, names)]
        flux = 0.0
        for axis in range(3):
            others = [k for k in range(3) if k != axis]
            an, aw = _gl(*iv[others[0]], order)
            bn, bw = _gl(*iv[others[1]], order)
            A, B = np.meshgrid(an, bn, indexing="ij")
            W = aw[:, None] * bw[None, :]
            for side, sign in ((1, 1.0), (0, -1.0)):
                coords = [None, None, None]
                coords[axis] = np.full_like(A, iv[axis][side])
                coords[others[0]], coords[others[1]] = A, B
                val = sign * float(np.sum(W * _finite(_num(exprs[axis], names, *coords), "field on a face")))
                faces.append({"face": f"{names[axis]} = {iv[axis][side]:g}", "flux": val})
                flux += val
        axes = [_gl(lo, hi, order) for lo, hi in iv]
        G = np.meshgrid(*[ax[0] for ax in axes], indexing="ij")
        WV = axes[0][1][:, None, None] * axes[1][1][None, :, None] * axes[2][1][None, None, :]
        volume = float(np.sum(WV * _finite(_num(div_e, names, *G), "divergence in the box")))
    elif kind == "sphere":
        c = _point(region.get("center"), 3, "center")
        R = _scalar(region.get("radius"), "radius")
        if R <= 0:
            raise EngineError("radius must be positive")
        pn, pw = _gl(0.0, math.pi, order)
        tn, tw = _gl(0.0, 2.0 * math.pi, order)
        PH, TH = np.meshgrid(pn, tn, indexing="ij")
        nhat = np.stack([np.sin(PH) * np.cos(TH), np.sin(PH) * np.sin(TH), np.cos(PH)])
        pts = c[:, None, None] + R * nhat
        W = pw[:, None] * tw[None, :] * R**2 * np.sin(PH)
        flux = float(np.sum(W * _finite(np.sum(_vec_eval(exprs, names, *pts) * nhat, axis=0), "field on sphere")))
        faces.append({"face": "sphere", "flux": flux})
        rn, rw = _gl(0.0, R, order)
        RR, PP, TT = np.meshgrid(rn, pn, tn, indexing="ij")
        WV = rw[:, None, None] * pw[None, :, None] * tw[None, None, :] * RR**2 * np.sin(PP)
        X = c[0] + RR * np.sin(PP) * np.cos(TT)
        Y = c[1] + RR * np.sin(PP) * np.sin(TT)
        Z = c[2] + RR * np.cos(PP)
        volume = float(np.sum(WV * _finite(_num(div_e, names, X, Y, Z), "divergence in the ball")))
    else:
        raise EngineError("region kind must be 'box' or 'sphere'")
    return {"flux": flux, "volume_integral": volume, "difference": flux - volume,
            "divergence": str(div_e), "faces": faces}


def stokes_theorem(field: Any, surface: Any, u_range: Any, v_range: Any, *, order: int = 24,
                   panels: int = 4, parameters: Any = ("u", "v"), variables: Any = None) -> dict:
    """Stokes' theorem, both sides: ∬_S (∇×F)·dS vs ∮_∂S F·dr over the image of the parameter rectangle.

    The boundary is traversed as the counterclockwise boundary of [u0,u1]×[v0,v1], matching the
    r_u × r_v orientation; seams traversed twice cancel and collapsed edges contribute zero.
    """
    exprs, names = _field(field, variables, (3,))
    curl_e = _curl_exprs(exprs, names)
    r, ru, rv = _surface(surface, parameters)
    U, V, W = _surface_nodes(u_range, v_range, order)
    N = np.cross(ru(U, V), rv(U, V), axis=0)
    flux = float(np.sum(W * _finite(np.sum(_vec_eval(curl_e, names, *r(U, V)) * N, axis=0), "curl flux")))
    (u0, u1), (v0, v1) = _interval(u_range, "u_range"), _interval(v_range, "v_range")
    edges = [("v = v0", lambda t: (t, np.full_like(t, v0)), ru, u0, u1, 1.0),
             ("u = u1", lambda t: (np.full_like(t, u1), t), rv, v0, v1, 1.0),
             ("v = v1", lambda t: (t, np.full_like(t, v1)), ru, u0, u1, -1.0),
             ("u = u0", lambda t: (np.full_like(t, u0), t), rv, v0, v1, -1.0)]
    circ, details = 0.0, []
    for label, uv, tangent, t0, t1, sign in edges:
        t, w = _gl(t0, t1, order, panels)
        a, b = uv(t)
        val = sign * float(w @ _finite(np.sum(_vec_eval(exprs, names, *r(a, b)) * tangent(a, b), axis=0),
                                       "boundary integrand"))
        details.append({"edge": label, "circulation": val})
        circ += val
    return {"surface_integral": flux, "line_integral": circ, "difference": flux - circ,
            "curl": [str(e) for e in curl_e], "edges": details}

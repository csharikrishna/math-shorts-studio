"""Calculus bounds, safe symbolic/numeric parsing, and Gauss-Legendre core."""

from __future__ import annotations

from functools import lru_cache
import math
import re
from typing import Any, Callable, Sequence
import numpy as np
import sympy as sp
from studio.ai.expr import ExprError, compile_expr
from studio.ai.math_truth import safe_sympy_from_expr
from studio.mathcore._util import EngineError, as_vector, check_size, require_finite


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

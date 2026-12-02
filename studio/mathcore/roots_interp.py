"""Root-finding and polynomial-interpolation engine with recorded iterates.

Root finders (bisection, Newton-Raphson, secant, fixed-point iteration) return every
iterate so lessons animate the real computation, and report *how* they stopped
(``converged``, ``max_iter``, ``zero_derivative``, ``flat_secant``, ``diverged``) instead of
returning a misleading number. Interpolation builds the unique polynomial through distinct
nodes in Lagrange form (basis polynomials) and in Newton form (divided-difference table).

User functions are strings parsed only through the repository's safe parsers (the AST
whitelist of ``studio.ai.expr`` for numbers, ``studio.ai.math_truth`` for symbolic
derivatives) via the calculus engine helpers; nothing is ever ``eval``-ed. Independent
oracles live in ``studio.mathcore.reference.roots_interp_ref``.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import sympy as sp

from studio.mathcore._util import EngineError, as_vector, check_size
from studio.mathcore.calculus import _compile, _num, _parse

MAX_ROOT_ITER = 200
MAX_NODES = 12
MAX_SAMPLES = 401
DIVERGENCE_BOUND = 1e8


# ----------------------------------------------------------------------------- helpers


def _real(v: Any, name: str) -> float:
    if isinstance(v, bool):
        raise EngineError(f"{name} must be a real number")
    try:
        f = float(v)
    except (TypeError, ValueError) as exc:
        raise EngineError(f"{name} must be a real number") from exc
    if not math.isfinite(f) or abs(f) > 1e6:
        raise EngineError(f"{name} must be finite with |{name}| <= 1e6")
    return f


def _tol(tol: Any) -> float:
    t = _real(tol, "tol")
    if not 1e-15 <= t <= 1.0:
        raise EngineError("tol must lie in [1e-15, 1]")
    return t


def _scalar_fn(source: Any, variable: str):
    fn = _compile(source, (variable,))

    def call(x: float) -> float:
        with np.errstate(all="ignore"):
            return float(fn(np.asarray(x, dtype=float)))

    return call


def _symbolic_derivative(source: Any, variable: str):
    expr = _parse(source, (variable,))
    d = sp.diff(expr, sp.Symbol(variable, real=True))

    def call(x: float) -> float:
        return float(_num(d, (variable,), x))

    return d, call


def _finite_or(value: float, what: str) -> float:
    if not math.isfinite(value):
        raise EngineError(f"{what} is not finite")
    return value


# ----------------------------------------------------------------------------- bracketing


def bisection(f: Any, a: float, b: float, *, tol: float = 1e-8, max_iter: int = 60, variable: str = "x") -> dict:
    """Halve a sign-change bracket until the midpoint is within ``tol`` of a root.

    After k halvings the midpoint m_k satisfies |m_k - r| <= (b - a) / 2^k, so the run stops at
    the first k with (b - a)/2^k <= tol (``predicted_iterations``) unless f(m_k) is exactly 0.
    """
    fn = _scalar_fn(f, variable)
    lo, hi = _real(a, "a"), _real(b, "b")
    if hi <= lo:
        raise EngineError("bracket must satisfy a < b")
    t = _tol(tol)
    check_size(max_iter, MAX_ROOT_ITER, "max_iter")
    fa, fb = _finite_or(fn(lo), "f(a)"), _finite_or(fn(hi), "f(b)")
    if fa * fb > 0:
        raise EngineError("f(a) and f(b) have the same sign: the bracket does not certify a root")
    width0 = hi - lo
    predicted = max(1, math.ceil(math.log2(width0 / t)))
    steps: list[dict] = []
    if fa == 0 or fb == 0:
        root = lo if fa == 0 else hi
        return {"root": root, "f_root": 0.0, "steps": steps, "iterations": 0, "converged": True,
                "status": "endpoint_root", "a0": lo, "b0": hi, "f_a0": fa, "f_b0": fb,
                "error_bound": 0.0, "predicted_iterations": predicted}
    status = "max_iter"
    m = fm = float("nan")
    for k in range(1, max_iter + 1):
        m = 0.5 * (lo + hi)
        fm = _finite_or(fn(m), f"f at midpoint {m:g}")
        bound = width0 / 2 ** k
        steps.append({"k": k, "a": lo, "b": hi, "m": m, "f_a": fa, "f_m": fm, "error_bound": bound})
        if fm == 0:
            status = "exact_zero"
            break
        if fa * fm < 0:
            hi = m
        else:
            lo, fa = m, fm
        if bound <= t:
            status = "converged"
            break
    return {"root": m, "f_root": fm, "steps": steps, "iterations": len(steps),
            "converged": status in ("converged", "exact_zero"), "status": status, "a0": float(a), "b0": float(b),
            "f_a0": _finite_or(fn(float(a)), "f(a)"), "f_b0": _finite_or(fn(float(b)), "f(b)"),
            "error_bound": steps[-1]["error_bound"] if status != "exact_zero" else 0.0,
            "predicted_iterations": predicted}


# ----------------------------------------------------------------------------- open methods


def newton_raphson(f: Any, x0: float, *, tol: float = 1e-12, max_iter: int = 30, variable: str = "x") -> dict:
    """x_{k+1} = x_k - f(x_k)/f'(x_k) with the symbolic derivative; every tangent step recorded."""
    fn = _scalar_fn(f, variable)
    d_expr, dfn = _symbolic_derivative(f, variable)
    x = _real(x0, "x0")
    t = _tol(tol)
    check_size(max_iter, MAX_ROOT_ITER, "max_iter")
    iterates, steps = [x], []
    status = "max_iter"
    for k in range(max_iter):
        fx = _finite_or(fn(x), f"f({x:g})")
        dx = dfn(x)
        if not math.isfinite(dx) or abs(dx) <= 1e-14 * max(1.0, abs(fx)):
            status = "zero_derivative"
            break
        x_next = x - fx / dx
        steps.append({"k": k, "x": x, "f": fx, "df": dx, "x_next": x_next})
        if not math.isfinite(x_next) or abs(x_next) > DIVERGENCE_BOUND:
            status = "diverged"
            break
        iterates.append(x_next)
        done = abs(x_next - x) <= t * (1.0 + abs(x_next))
        x = x_next
        if done:
            status = "converged"
            break
    f_final = fn(x)
    return {"derivative": sp.sstr(d_expr), "iterates": iterates, "steps": steps, "root": x, "f_root": f_final,
            "iterations": len(steps), "status": status, "converged": status == "converged"}


def secant(f: Any, x0: float, x1: float, *, tol: float = 1e-12, max_iter: int = 40, variable: str = "x") -> dict:
    """x_{k+1} = x_k - f(x_k)(x_k - x_{k-1})/(f(x_k) - f(x_{k-1})): Newton with a chord slope."""
    fn = _scalar_fn(f, variable)
    a, b = _real(x0, "x0"), _real(x1, "x1")
    if a == b:
        raise EngineError("the two starting points must differ")
    t = _tol(tol)
    check_size(max_iter, MAX_ROOT_ITER, "max_iter")
    fa, fb = _finite_or(fn(a), "f(x0)"), _finite_or(fn(b), "f(x1)")
    iterates, steps = [a, b], []
    status = "max_iter"
    for k in range(1, max_iter + 1):
        if fb == fa:
            status = "flat_secant"
            break
        slope = (fb - fa) / (b - a)
        c = b - fb / slope
        steps.append({"k": k, "x_prev": a, "x": b, "f_prev": fa, "f": fb, "slope": slope, "x_next": c})
        if not math.isfinite(c) or abs(c) > DIVERGENCE_BOUND:
            status = "diverged"
            break
        iterates.append(c)
        fc = _finite_or(fn(c), f"f({c:g})")
        done = abs(c - b) <= t * (1.0 + abs(c)) or fc == 0
        a, fa, b, fb = b, fb, c, fc
        if done:
            status = "converged"
            break
    return {"iterates": iterates, "steps": steps, "root": b, "f_root": fb, "iterations": len(steps),
            "status": status, "converged": status == "converged"}


def fixed_point(g: Any, x0: float, *, tol: float = 1e-10, max_iter: int = 60, variable: str = "x") -> dict:
    """x_{k+1} = g(x_k). Reports the contraction factor |g'(x*)| at the limit when it converges."""
    gfn = _scalar_fn(g, variable)
    d_expr, dg = _symbolic_derivative(g, variable)
    x = _real(x0, "x0")
    t = _tol(tol)
    check_size(max_iter, MAX_ROOT_ITER, "max_iter")
    iterates = [x]
    status = "max_iter"
    for _ in range(max_iter):
        x_next = gfn(x)
        if not math.isfinite(x_next) or abs(x_next) > DIVERGENCE_BOUND:
            status = "left_domain" if math.isnan(x_next) else "diverged"
            break
        iterates.append(x_next)
        done = abs(x_next - x) <= t * (1.0 + abs(x_next))
        x = x_next
        if done:
            status = "converged"
            break
    diffs = [abs(b - a) for a, b in zip(iterates, iterates[1:])]
    ratios = [d2 / d1 for d1, d2 in zip(diffs, diffs[1:]) if d1 > 0]
    slope = dg(x) if status == "converged" else None
    return {"derivative": sp.sstr(d_expr), "iterates": iterates, "increments": diffs, "increment_ratios": ratios,
            "limit": x if status == "converged" else None, "g_prime_at_limit": slope,
            "iterations": len(iterates) - 1, "status": status, "converged": status == "converged"}


# ----------------------------------------------------------------------------- interpolation


def _nodes(xs: Any, ys: Any) -> tuple[np.ndarray, np.ndarray]:
    x = as_vector(xs, max_len=MAX_NODES, name="nodes")
    y = as_vector(ys, max_len=MAX_NODES, name="values")
    if x.size != y.size or x.size < 2:
        raise EngineError(f"need 2 to {MAX_NODES} nodes with one value each")
    if np.any(np.abs(x) > 1e4) or np.any(np.abs(y) > 1e6):
        raise EngineError("nodes and values must be moderate (|x| <= 1e4, |y| <= 1e6)")
    gaps = np.abs(x[:, None] - x[None, :]) + np.eye(x.size) * 1e300
    if float(np.min(gaps)) <= 1e-9 * max(1.0, float(np.max(np.abs(x)))):
        raise EngineError("interpolation nodes must be distinct")
    return x, y


def _grid(x: np.ndarray, samples: int, x_range: Sequence[float] | None) -> np.ndarray:
    check_size(samples, MAX_SAMPLES, "samples")
    lo, hi = (float(np.min(x)), float(np.max(x))) if x_range is None else (_real(x_range[0], "x min"), _real(x_range[1], "x max"))
    if hi <= lo:
        raise EngineError("x_range must be increasing")
    return np.linspace(lo, hi, samples)


def _horner(coeffs_ascending: np.ndarray, x: np.ndarray) -> np.ndarray:
    out = np.zeros_like(np.asarray(x, dtype=float))
    for c in coeffs_ascending[::-1]:
        out = out * x + c
    return out


def lagrange_interpolation(xs: Any, ys: Any, *, x_eval: float | None = None, samples: int = 121,
                           x_range: Sequence[float] | None = None) -> dict:
    """p(x) = Σ y_j L_j(x) with L_j(x) = Π_{m≠j} (x - x_m)/(x_j - x_m); monomial coefficients included."""
    x, y = _nodes(xs, ys)
    n = x.size
    basis = np.zeros((n, n))                       # row j: ascending coefficients of L_j
    for j in range(n):
        poly = np.array([1.0])
        for m in range(n):
            if m != j:
                poly = np.convolve(poly, np.array([-x[m], 1.0])) / (x[j] - x[m])
        basis[j] = poly
    coeffs = y @ basis
    grid = _grid(x, samples, x_range)
    basis_vals = np.array([_horner(basis[j], grid) for j in range(n)])
    out = {"nodes": x, "values": y, "degree_bound": n - 1, "basis_coefficients": basis, "coefficients": coeffs,
           "x": grid, "basis": basis_vals, "p": _horner(coeffs, grid),
           "node_residual": float(np.max(np.abs(_horner(coeffs, x) - y)))}
    if x_eval is not None:
        xe = _real(x_eval, "x_eval")
        b_at = np.array([_horner(basis[j], np.array([xe]))[0] for j in range(n)])
        out.update({"x_eval": xe, "basis_at_eval": b_at, "terms_at_eval": y * b_at, "p_eval": float(y @ b_at)})
    return out


def divided_differences(xs: Any, ys: Any) -> dict:
    """Triangular divided-difference table: column k holds f[x_i, ..., x_{i+k}]."""
    x, y = _nodes(xs, ys)
    n = x.size
    cols = [y.copy()]
    for k in range(1, n):
        prev = cols[-1]
        cols.append((prev[1:] - prev[:-1]) / (x[k:] - x[:-k]))
    return {"nodes": x, "values": y, "columns": cols, "coefficients": np.array([c[0] for c in cols])}


def newton_interpolation(xs: Any, ys: Any, *, x_eval: float | None = None, samples: int = 121,
                         x_range: Sequence[float] | None = None) -> dict:
    """Newton form p(x) = c0 + c1(x-x0) + c2(x-x0)(x-x1) + ... from the divided-difference table.

    ``partial`` holds p_k (through the first k+1 nodes) on the grid: adding a node adds one term.
    Evaluation uses the nested (Horner-like) form, recorded step by step at ``x_eval``.
    """
    dd = divided_differences(xs, ys)
    x, c = dd["nodes"], dd["coefficients"]
    n = x.size
    grid = _grid(x, samples, x_range)
    partial, acc, prod = [], np.zeros_like(grid), np.ones_like(grid)
    for k in range(n):
        acc = acc + c[k] * prod
        partial.append(acc.copy())
        prod = prod * (grid - x[k])
    out = {**dd, "x": grid, "partial": np.array(partial), "p": partial[-1]}
    if x_eval is not None:
        xe = _real(x_eval, "x_eval")
        val, nested = c[-1], [float(c[-1])]
        for k in range(n - 2, -1, -1):
            val = c[k] + (xe - x[k]) * val
            nested.append(float(val))
        out.update({"x_eval": xe, "nested_steps": nested, "p_eval": float(val)})
    return out


__all__ = [
    "bisection", "newton_raphson", "secant", "fixed_point", "lagrange_interpolation", "divided_differences",
    "newton_interpolation", "MAX_ROOT_ITER", "MAX_NODES",
]

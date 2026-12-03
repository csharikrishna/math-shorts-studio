"""Partial derivatives, Jacobians, Hessians, critical points, and Lagrange multipliers."""

from __future__ import annotations

import math
from typing import Any, Callable
import numpy as np
import sympy as sp
from studio.mathcore._util import MAX_GRID, EngineError, as_vector, check_size
from studio.mathcore.calculus.core import (
    MAX_SEEDS,
    MAX_POINTS,
    NEWTON_ITER,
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
    _classify,
)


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

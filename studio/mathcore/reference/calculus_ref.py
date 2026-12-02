"""Independent calculus oracles: high-precision numerical differentiation, exact SymPy
integration/solving, exact rational Riemann sums and seeded Monte Carlo.

Nothing here imports ``studio.mathcore.calculus``. Where the engine differentiates
symbolically, these oracles differentiate numerically (``mpmath.diff`` at 30 digits);
where the engine integrates by Gauss-Legendre quadrature, these integrate exactly
(``sympy.integrate``) or by Monte Carlo; where the engine runs Newton iterations, these
solve polynomial systems exactly (``sympy.solve``) and classify by the D-test.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any, Sequence

import mpmath
import numpy as np
import sympy as sp

from studio.ai.expr import compile_expr
from studio.ai.math_truth import safe_sympy_from_expr

DPS = 30


def _expr(source: Any, variables: Sequence[str]) -> sp.Expr:
    text = repr(float(source)) if isinstance(source, (int, float)) else str(source)
    return safe_sympy_from_expr(text.replace("^", "**"), tuple(variables))


def _syms(variables: Sequence[str]) -> list[sp.Symbol]:
    return [sp.Symbol(v, real=True) for v in variables]


def _exact_number(v: Any) -> sp.Expr:
    if isinstance(v, str):
        return _expr(v, ())
    return sp.Rational(Fraction(repr(float(v))))


def _mp_eval(expr: sp.Expr, syms: Sequence[sp.Symbol], values: Sequence[Any]):
    dps = mpmath.mp.dps + 10  # mpmath.diff raises the working precision; follow it
    subs = {s: sp.Float(mpmath.nstr(mpmath.mpf(v), dps), dps) for s, v in zip(syms, values)}
    val = expr.evalf(n=dps, subs=subs)
    if not val.is_real:
        raise ValueError(f"non-real value {val}")
    return mpmath.mpf(str(val))


def mp_function(source: Any, variables: Sequence[str]):
    """High-precision callable f(*args) (SymPy evalf at 30 digits)."""
    e, s = _expr(source, variables), _syms(variables)
    return lambda *args: _mp_eval(e, s, args)


def mp_value(source: Any, variables: Sequence[str], point: Sequence[float]) -> float:
    with mpmath.workdps(DPS):
        return float(mp_function(source, variables)(*point))


def mp_partial(source: Any, variables: Sequence[str], point: Sequence[float], orders: Sequence[int]) -> float:
    """∂^|orders| f / ∂x^orders by mpmath numerical differentiation (finite differences at 30 digits)."""
    with mpmath.workdps(DPS):
        f = mp_function(source, variables)
        return float(mpmath.diff(f, tuple(mpmath.mpf(repr(float(p))) for p in point), tuple(orders)))


def _unit(i: int, n: int, k: int = 1) -> tuple[int, ...]:
    return tuple(k if j == i else 0 for j in range(n))


def mp_gradient(source: Any, variables: Sequence[str], point: Sequence[float]) -> list[float]:
    n = len(variables)
    return [mp_partial(source, variables, point, _unit(i, n)) for i in range(n)]


def mp_hessian(source: Any, variables: Sequence[str], point: Sequence[float]) -> list[list[float]]:
    n = len(variables)
    out = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            orders = [0] * n
            orders[i] += 1
            orders[j] += 1
            out[i][j] = mp_partial(source, variables, point, orders)
    return out


def mp_jacobian(components: Sequence[str], variables: Sequence[str], point: Sequence[float]) -> list[list[float]]:
    n = len(variables)
    return [[mp_partial(c, variables, point, _unit(j, n)) for j in range(n)] for c in components]


def mp_divergence(field: Sequence[str], variables: Sequence[str], point: Sequence[float]) -> float:
    n = len(variables)
    return sum(mp_partial(c, variables, point, _unit(i, n)) for i, c in enumerate(field))


def mp_curl(field: Sequence[str], variables: Sequence[str], point: Sequence[float]):
    """Scalar curl (2D) or curl vector (3D) by numerical differentiation."""
    n = len(variables)

    def d(i, j):  # ∂F_i/∂x_j
        return mp_partial(field[i], variables, point, _unit(j, n))

    if n == 2:
        return d(1, 0) - d(0, 1)
    return [d(2, 1) - d(1, 2), d(0, 2) - d(2, 0), d(1, 0) - d(0, 1)]


def mp_directional(source: Any, variables: Sequence[str], point: Sequence[float], direction: Sequence[float]) -> float:
    """d/ds f(p + s u) at s = 0 for the unit vector u (one-variable numerical derivative)."""
    u = np.asarray(direction, dtype=float)
    u = u / np.linalg.norm(u)
    with mpmath.workdps(DPS):
        f = mp_function(source, variables)
        return float(mpmath.diff(lambda s: f(*[mpmath.mpf(repr(float(p))) + s * mpmath.mpf(repr(float(c)))
                                               for p, c in zip(point, u)]), 0))


def mp_composite_derivative(source: Any, inner: Sequence[str], t0: float, variables: Sequence[str],
                            parameter: str = "t") -> float:
    """Differentiate the composed one-variable function f(g(t)) directly (no chain-rule sum)."""
    e = _expr(source, variables)
    comp = e.subs({s: _expr(c, (parameter,)) for s, c in zip(_syms(variables), inner)}, simultaneous=True)
    (t,) = _syms((parameter,))
    with mpmath.workdps(DPS):
        return float(mpmath.diff(lambda v: _mp_eval(comp, (t,), (v,)), mpmath.mpf(repr(float(t0)))))


def mp_taylor_coefficients(source: Any, x0: float, degree: int, variable: str = "x") -> list[float]:
    """Taylor coefficients by mpmath.taylor (high-precision numerical differentiation)."""
    with mpmath.workdps(DPS + 20):
        f = mp_function(source, (variable,))
        return [float(c) for c in mpmath.taylor(f, mpmath.mpf(repr(float(x0))), degree)]


def exact_derivative(source: Any, x0: float, order: int = 1, variable: str = "x") -> float:
    return mp_partial(source, (variable,), (x0,), (order,))


def exact_critical_points(source: Any, variables: Sequence[str] = ("x", "y")) -> list[tuple[float, float, str]]:
    """Real solutions of ∇f = 0 by sympy.solve, classified by the second-derivative (D) test."""
    e = _expr(source, variables)
    x, y = _syms(variables)
    fx, fy = sp.diff(e, x), sp.diff(e, y)
    D = sp.diff(e, x, 2) * sp.diff(e, y, 2) - sp.diff(e, x, y) ** 2
    out = []
    for sol in sp.solve([fx, fy], [x, y], dict=True):
        px, py = complex(sp.N(sol[x], 30)), complex(sp.N(sol[y], 30))
        if abs(px.imag) > 1e-12 or abs(py.imag) > 1e-12:
            continue
        sub = {x: sol[x], y: sol[y]}
        dv, fxx = float(sp.N(D.subs(sub), 30)), float(sp.N(sp.diff(e, x, 2).subs(sub), 30))
        kind = "degenerate" if abs(dv) < 1e-12 else "saddle" if dv < 0 else ("minimum" if fxx > 0 else "maximum")
        out.append((px.real, py.real, kind))
    return sorted(out)


def exact_lagrange(f: Any, g: Any, variables: Sequence[str] = ("x", "y")) -> list[tuple[float, float, float, float]]:
    """Real solutions (x, y, λ, f) of ∇f = λ∇g, g = 0 by sympy.solve."""
    fe, ge = _expr(f, variables), _expr(g, variables)
    x, y = _syms(variables)
    lam = sp.Symbol("lam", real=True)
    eqs = [sp.diff(fe, x) - lam * sp.diff(ge, x), sp.diff(fe, y) - lam * sp.diff(ge, y), ge]
    out = []
    for sol in sp.solve(eqs, [x, y, lam], dict=True):
        vals = [complex(sp.N(sol[s], 30)) for s in (x, y, lam)]
        if any(abs(v.imag) > 1e-12 for v in vals):
            continue
        px, py, pl = (v.real for v in vals)
        out.append((px, py, pl, float(sp.N(fe.subs({x: sol[x], y: sol[y]}), 30))))
    return sorted(out)


def exact_integral(source: Any, bounds: Sequence[tuple[str, Any, Any]], variables: Sequence[str]) -> float:
    """Iterated exact integral; ``bounds`` lists (var, lower, upper) from innermost to outermost."""
    e = _expr(source, variables)
    for var, lo, hi in bounds:
        lo_e = _expr(lo, variables) if isinstance(lo, str) else _exact_number(lo)
        hi_e = _expr(hi, variables) if isinstance(hi, str) else _exact_number(hi)
        e = sp.integrate(e, (sp.Symbol(var, real=True), lo_e, hi_e))
    return float(sp.N(e, 30))


def monte_carlo_integral(source: Any, ranges: Sequence[tuple[float, float]], variables: Sequence[str], *,
                         samples: int = 200_000, seed: int = 0, indicator: str | None = None) -> tuple[float, float]:
    """Plain Monte Carlo over a box (optionally times a 0/1 region indicator); returns (estimate, std error)."""
    g = np.random.default_rng(seed)
    pts = [g.uniform(a, b, samples) for a, b in ranges]
    vol = float(np.prod([b - a for a, b in ranges]))
    env = dict(zip(variables, pts))
    vals = compile_expr(str(source), tuple(variables))(**env)
    if indicator is not None:
        vals = vals * compile_expr(indicator, tuple(variables))(**env)
    return vol * float(np.mean(vals)), vol * float(np.std(vals)) / samples**0.5


def exact_riemann_sum(source: Any, a: float, b: float, n: int, rule: str, variable: str = "x") -> float:
    """Riemann / trapezoid / Simpson sums evaluated with exact rational nodes in SymPy."""
    e = _expr(source, (variable,))
    (x,) = _syms((variable,))
    A, B = _exact_number(a), _exact_number(b)
    h = (B - A) / n

    def node(k: int) -> sp.Expr:
        return A + k * h

    def fv(p: sp.Expr) -> sp.Expr:
        return e.subs(x, p)

    if rule == "left":
        total = h * sum(fv(node(k)) for k in range(n))
    elif rule == "right":
        total = h * sum(fv(node(k)) for k in range(1, n + 1))
    elif rule == "midpoint":
        total = h * sum(fv(node(k) + h / 2) for k in range(n))
    elif rule == "trapezoid":
        total = h * (fv(A) / 2 + fv(B) / 2 + sum(fv(node(k)) for k in range(1, n)))
    elif rule == "simpson":
        total = h / 3 * (fv(A) + fv(B) + sum((4 if k % 2 else 2) * fv(node(k)) for k in range(1, n)))
    else:
        raise ValueError(rule)
    return float(sp.N(total, 30))


def exact_work(field: Sequence[str], curve: Sequence[str], t_range: tuple[Any, Any],
               variables: Sequence[str], parameter: str = "t") -> float:
    """∫ F(r(t))·r'(t) dt integrated exactly by SymPy."""
    (t,) = _syms((parameter,))
    r = [_expr(c, (parameter,)) for c in curve]
    sub = dict(zip(_syms(variables), r))
    integrand = sum(_expr(F, variables).subs(sub, simultaneous=True) * sp.diff(rc, t) for F, rc in zip(field, r))
    return float(sp.N(sp.integrate(sp.expand(integrand), (t, _exact_number(t_range[0]), _exact_number(t_range[1]))), 30))


def exact_scalar_line(source: Any, curve: Sequence[str], t_range: tuple[Any, Any], variables: Sequence[str],
                      parameter: str = "t") -> float:
    """∫ f(r(t)) |r'(t)| dt integrated exactly by SymPy (for curves with simplifiable speed)."""
    (t,) = _syms((parameter,))
    r = [_expr(c, (parameter,)) for c in curve]
    speed = sp.simplify(sp.sqrt(sum(sp.diff(rc, t) ** 2 for rc in r)))
    integrand = _expr(source, variables).subs(dict(zip(_syms(variables), r)), simultaneous=True) * speed
    return float(sp.N(sp.integrate(sp.simplify(integrand), (t, _exact_number(t_range[0]), _exact_number(t_range[1]))), 30))


def exact_surface_flux(field: Sequence[str], surface: Sequence[str], u_range: tuple[Any, Any],
                       v_range: tuple[Any, Any], variables: Sequence[str] = ("x", "y", "z"),
                       parameters: Sequence[str] = ("u", "v")) -> float:
    """∬ F(r)·(r_u × r_v) du dv integrated exactly by SymPy."""
    u, v = _syms(parameters)
    r = sp.Matrix([_expr(c, parameters) for c in surface])
    n = r.diff(u).cross(r.diff(v))
    F = sp.Matrix([_expr(c, variables) for c in field]).subs(dict(zip(_syms(variables), r)), simultaneous=True)
    integrand = sp.expand(sp.simplify(F.dot(n)))
    val = sp.integrate(integrand, (u, _exact_number(u_range[0]), _exact_number(u_range[1])),
                       (v, _exact_number(v_range[0]), _exact_number(v_range[1])))
    return float(sp.N(val, 30))

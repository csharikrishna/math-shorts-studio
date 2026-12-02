"""Independent differential-equation oracles (SymPy dsolve / matrix exponential, series, mpmath Taylor).

Nothing here imports ``studio.mathcore.ode``. Closed forms come from SymPy's own solvers
with exact rational coefficients, PDE references from separation-of-variables series, and
nonlinear references from mpmath's arbitrary-precision Taylor-series ODE integrator.
"""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
import cmath
import math
from typing import Callable, Sequence

import mpmath as mp
import sympy as sp

_t = sp.Symbol("t", real=True)


def _q(v: float) -> sp.Rational:
    """Exact rational from a short decimal input."""
    return sp.Rational(Fraction(repr(float(v))).limit_denominator(10**12))


def _values(expr: sp.Expr, ts: Sequence[float]) -> list[float]:
    out = []
    for tv in ts:
        z = complex(sp.N(expr.subs(_t, _q(tv)), 30))
        out.append(z.real)
    return out


# ----------------------------------------------------------------------------- scalar closed forms


@lru_cache(maxsize=64)
def _dsolve_first(kind: str, args: tuple) -> sp.Expr:
    y = sp.Function("y")
    if kind == "exponential":
        k, y0 = (_q(v) for v in args)
        eq = sp.Eq(y(_t).diff(_t), k * y(_t))
    else:
        raise ValueError(kind)
    return sp.dsolve(eq, y(_t), ics={y(0): y0}).rhs


def exponential_values(k: float, y0: float, ts: Sequence[float]) -> list[float]:
    """y' = k y by SymPy dsolve with the initial condition."""
    return _values(_dsolve_first("exponential", (k, y0)), ts)


def logistic_values(r: float, K: float, y0: float, ts: Sequence[float]) -> list[float]:
    """Logistic solution in the form K / (1 + ((K - y0)/y0) e^{-rt}) (mpmath, 30 digits)."""
    with mp.workdps(30):
        a = (mp.mpf(K) - y0) / mp.mpf(y0)
        return [float(mp.mpf(K) / (1 + a * mp.exp(-mp.mpf(r) * t))) for t in ts]


@lru_cache(maxsize=64)
def _dsolve_second(a: float, b: float, c: float, x0: float, v0: float, forcing: tuple) -> sp.Expr:
    x = sp.Function("x")
    A, B, C = _q(a), _q(b), _q(c)
    if not forcing:
        rhs = sp.Integer(0)
    elif forcing[0] == "sinusoid":
        F0, G0, w = (_q(v) for v in forcing[1:])
        rhs = F0 * sp.cos(w * _t) + G0 * sp.sin(w * _t)
    else:
        rhs = sum((_q(qj) * _t ** j for j, qj in enumerate(forcing[1:])), sp.Integer(0))
    eq = sp.Eq(A * x(_t).diff(_t, 2) + B * x(_t).diff(_t) + C * x(_t), rhs)
    sol = sp.dsolve(eq, x(_t), ics={x(0): _q(x0), x(_t).diff(_t).subs(_t, 0): _q(v0)})
    return sol.rhs


def second_order_values(a: float, b: float, c: float, x0: float, v0: float, ts: Sequence[float],
                        forcing: tuple = ()) -> list[float]:
    """a x'' + b x' + c x = F(t) solved by SymPy dsolve. ``forcing`` = ("sinusoid", F0, G0, ω) or
    ("polynomial", q0, q1, ...) or () for the homogeneous equation."""
    return _values(_dsolve_second(a, b, c, x0, v0, tuple(forcing)), ts)


def characteristic_roots(a: float, b: float, c: float) -> list[complex]:
    r = sp.Symbol("r")
    roots = sp.roots(sp.Poly(_q(a) * r ** 2 + _q(b) * r + _q(c), r), multiple=True)
    return sorted((complex(sp.N(z, 30)) for z in roots), key=lambda z: (z.real, z.imag))


def steady_state_phasor(m: float, c: float, k: float, F0: float, w: float) -> tuple[float, float]:
    """Complex phasor X = F0 / (k - m ω² + i c ω): returns (|X|, phase lag = -arg X)."""
    H = 1 / complex(k - m * w * w, c * w)          # transfer function; F0 > 0 assumed for the phase
    return abs(F0 * H), -cmath.phase(H)


def resonance_peak(m: float, c: float, k: float, F0: float = 1.0) -> tuple[float, float] | None:
    """Maximum of |X(ω)| over ω > 0 by dense search + mpmath root of the derivative; None if at ω = 0."""
    amp = lambda w: abs(F0) / mp.sqrt((k - m * w ** 2) ** 2 + (c * w) ** 2)  # noqa: E731
    w0 = math.sqrt(k / m)
    grid = [3 * w0 * i / 4000 for i in range(4001)]
    vals = [float(amp(w)) for w in grid]
    i = max(range(len(vals)), key=vals.__getitem__)
    if i == 0:
        return None
    with mp.workdps(30):
        w_star = mp.findroot(lambda w: mp.diff(amp, w), grid[i])
    return float(w_star), float(amp(w_star))


# ----------------------------------------------------------------------------- linear systems


def matrix_exponential_solution(A: Sequence[Sequence[float]], x0: Sequence[float], t: float) -> list[float]:
    """x(t) = exp(A t) x0 using SymPy's exact matrix exponential (Jordan form) on rationals."""
    M = sp.Matrix([[_q(v) for v in row] for row in A])
    E = (M * _q(t)).exp()
    v = E * sp.Matrix([_q(v) for v in x0])
    return [complex(sp.N(z, 30)).real for z in v]


def trace_determinant_type(A: Sequence[Sequence[float]]) -> str:
    """Classification of a 2x2 linear system from exact eigenvalues (independent of trace/det rules)."""
    M = sp.Matrix([[_q(v) for v in row] for row in A])
    ev = list(M.eigenvals(multiple=True))
    re = [sp.re(z) for z in ev]
    im = [sp.im(z) for z in ev]
    if any(z == 0 for z in ev):
        return "degenerate (non-isolated equilibria)"
    if re[0] * re[1] < 0 and all(i == 0 for i in im):
        return "saddle"
    stab = "stable" if re[0] < 0 else "unstable"
    if any(i != 0 for i in im):
        return "center" if re[0] == 0 else f"{stab} spiral"
    if ev[0] == ev[1]:
        return f"{stab} star" if M.is_diagonal() else f"{stab} degenerate node"
    return f"{stab} node"


# ----------------------------------------------------------------------------- numerical integration oracle


def taylor_reference(f: Callable[[float, list], list], t0: float, x0: Sequence[float], t1: float,
                     dps: int = 25) -> list[float]:
    """mpmath.odefun: adaptive high-order Taylor series integrator (independent of every RK scheme)."""
    with mp.workdps(dps):
        sol = mp.odefun(lambda t, x: f(t, x), t0, [mp.mpf(v) for v in x0])
        return [float(v) for v in sol(t1)]


def butcher_stability(method: str, z: complex) -> complex:
    """R(z) = 1 + z bᵀ(I - zA)⁻¹·1 evaluated exactly from the Butcher tableau."""
    tableaux = {
        "euler": ([[0]], [1]),
        "heun": ([[0, 0], [1, 0]], [sp.Rational(1, 2), sp.Rational(1, 2)]),
        "rk4": ([[0, 0, 0, 0], [sp.Rational(1, 2), 0, 0, 0], [0, sp.Rational(1, 2), 0, 0], [0, 0, 1, 0]],
                [sp.Rational(1, 6), sp.Rational(1, 3), sp.Rational(1, 3), sp.Rational(1, 6)]),
    }
    A, b = tableaux[method]
    Am, bm = sp.Matrix(A), sp.Matrix(b)
    zs = sp.Symbol("z")
    s = Am.shape[0]
    R = 1 + zs * (bm.T * (sp.eye(s) - zs * Am).inv() * sp.ones(s, 1))[0, 0]
    poly = sp.expand(sp.simplify(R))
    return complex(sp.N(poly.subs(zs, sp.Float(complex(z).real, 30) + sp.I * sp.Float(complex(z).imag, 30)), 30))


# ----------------------------------------------------------------------------- PDE series


def heat_series(alpha: float, L: float, modes: dict[int, float], xs: Sequence[float], t: float) -> list[float]:
    """u = Σ b_n sin(nπx/L) exp(-α (nπ/L)² t) for sine initial data on [0, L] with u = 0 ends."""
    return [sum(bn * math.sin(n * math.pi * x / L) * math.exp(-alpha * (n * math.pi / L) ** 2 * t)
                for n, bn in modes.items()) for x in xs]


def heat_ftcs_mode_factor(r: float, n: int, intervals: int) -> float:
    """Exact per-step amplification of the discrete sine mode n under FTCS: 1 - 4 r sin²(nπ/(2N))."""
    return 1 - 4 * r * math.sin(n * math.pi / (2 * intervals)) ** 2


def wave_series(c: float, L: float, disp_modes: dict[int, float], vel_modes: dict[int, float],
                xs: Sequence[float], t: float) -> list[float]:
    """u = Σ sin(nπx/L) [a_n cos(ω_n t) + (b_n/ω_n) sin(ω_n t)], ω_n = c n π / L."""
    out = []
    for x in xs:
        total = 0.0
        for n in set(disp_modes) | set(vel_modes):
            wn = c * n * math.pi / L
            total += math.sin(n * math.pi * x / L) * (disp_modes.get(n, 0.0) * math.cos(wn * t)
                                                       + vel_modes.get(n, 0.0) / wn * math.sin(wn * t))
        out.append(total)
    return out


def laplace_top_series(lx: float, ly: float, modes: dict[int, float], x: float, y: float) -> float:
    """u = Σ b_n sin(nπx/lx) sinh(nπy/lx)/sinh(nπ ly/lx): top edge u = Σ b_n sin(nπx/lx), others 0."""
    return sum(bn * math.sin(n * math.pi * x / lx) * math.sinh(n * math.pi * y / lx) / math.sinh(n * math.pi * ly / lx)
               for n, bn in modes.items())


# ----------------------------------------------------------------------------- nonlinear systems


def lotka_volterra_invariant(alpha: float, beta: float, delta: float, gamma: float, x: float, y: float) -> float:
    return delta * x - gamma * math.log(x) + beta * y - alpha * math.log(y)


def exact_equilibria(exprs: Sequence[str], names: Sequence[str], params: dict[str, float] | None = None) -> list[tuple[float, ...]]:
    """Real solutions of f(x) = 0 by SymPy ``solve`` on the AST-parsed expressions."""
    from studio.qa.engine import safe_sympy_from_expr

    pm = params or {}
    syms = [sp.Symbol(n, real=True) for n in names]
    eqs = [safe_sympy_from_expr(e, (*names, *pm)).subs({sp.Symbol(k, real=True): _q(v) for k, v in pm.items()})
           for e in exprs]
    sols = sp.solve(eqs, syms, dict=True)
    out = []
    for s in sols:
        vals = [complex(sp.N(s.get(v, v), 30)) for v in syms]
        if all(abs(z.imag) < 1e-12 for z in vals):
            out.append(tuple(z.real for z in vals))
    return sorted(out)

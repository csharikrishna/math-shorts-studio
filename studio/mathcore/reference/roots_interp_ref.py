"""Independent root-finding and interpolation oracles (mpmath high precision, exact SymPy rationals).

Nothing here imports ``studio.mathcore.roots_interp``. Roots come from mpmath's bracketing
Anderson-Björck / Muller solvers at 30 digits; interpolating polynomials from SymPy's exact
rational ``interpolate``; Newton-form coefficients from the leading coefficients of the exact
interpolants through growing node prefixes (a property, not a re-run of the table).
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any, Sequence

import mpmath
import sympy as sp

from studio.ai.math_truth import safe_sympy_from_expr

DPS = 30


def _expr(source: Any, variable: str) -> sp.Expr:
    return safe_sympy_from_expr(str(source).replace("^", "**"), (variable,))


def _mp_fn(source: Any, variable: str):
    e = _expr(source, variable)
    s = sp.Symbol(variable, real=True)

    def call(v):
        dps = mpmath.mp.dps + 10      # mpmath.diff raises the working precision; follow it
        val = e.evalf(n=dps, subs={s: sp.Float(mpmath.nstr(mpmath.mpf(v), dps), dps)})
        return mpmath.mpf(str(sp.re(val)))

    return call


def _rat(v: float) -> sp.Rational:
    return sp.Rational(Fraction(repr(float(v))))


def root_in_bracket(source: Any, a: float, b: float, variable: str = "x") -> float:
    """Root of f in [a, b] (sign change required) by mpmath's Anderson-Björck bracketing solver."""
    with mpmath.workdps(DPS):
        return float(mpmath.findroot(_mp_fn(source, variable), (mpmath.mpf(a), mpmath.mpf(b)), solver="anderson"))


def root_near(source: Any, x0: float, variable: str = "x") -> float:
    """Root of f near x0 by mpmath's Muller method (quadratic interpolation, no derivative)."""
    with mpmath.workdps(DPS):
        f = _mp_fn(source, variable)
        x = mpmath.mpf(x0)
        return float(mpmath.findroot(f, (x - mpmath.mpf("0.25"), x, x + mpmath.mpf("0.25")), solver="muller"))


def mp_value(source: Any, x: float, variable: str = "x") -> float:
    with mpmath.workdps(DPS):
        return float(_mp_fn(source, variable)(x))


def mp_derivative(source: Any, x: float, variable: str = "x") -> float:
    """f'(x) by mpmath numerical differentiation at 30 digits (independent of symbolic diff)."""
    with mpmath.workdps(DPS):
        return float(mpmath.diff(_mp_fn(source, variable), mpmath.mpf(x)))


def exact_interpolant(xs: Sequence[float], ys: Sequence[float]) -> list[float]:
    """Ascending monomial coefficients of the unique interpolant, by exact rational SymPy interpolate."""
    t = sp.Symbol("t")
    pts = [(_rat(x), _rat(y)) for x, y in zip(xs, ys)]
    poly = sp.Poly(sp.interpolate(pts, t), t)
    coeffs = [float(poly.coeff_monomial(t ** k)) for k in range(len(pts))]
    return coeffs


def exact_interpolant_value(xs: Sequence[float], ys: Sequence[float], x: float) -> float:
    t = sp.Symbol("t")
    pts = [(_rat(a), _rat(b)) for a, b in zip(xs, ys)]
    return float(sp.interpolate(pts, t).subs(t, _rat(x)))


def newton_coefficients(xs: Sequence[float], ys: Sequence[float]) -> list[float]:
    """c_k = leading coefficient of the exact interpolant through the first k+1 nodes."""
    t = sp.Symbol("t")
    out = []
    for k in range(1, len(xs) + 1):
        pts = [(_rat(a), _rat(b)) for a, b in zip(xs[:k], ys[:k])]
        poly = sp.Poly(sp.interpolate(pts, t), t) if k > 1 else sp.Poly(pts[0][1], t)
        out.append(float(poly.coeff_monomial(t ** (k - 1))))
    return out

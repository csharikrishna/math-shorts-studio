"""Independent complex-analysis oracles: SymPy residue/series, closed forms and the Cauchy
integral formula. Inputs are SymPy expressions built directly by the caller.

Nothing here calls ``studio.mathcore.complex_analysis``.
"""

from __future__ import annotations

import sympy as sp


def residue(expr: sp.Expr, z: sp.Symbol, z0) -> complex:
    """SymPy's series-based residue."""
    return complex(sp.N(sp.residue(expr, z, z0)))


def laurent_coefficient(expr: sp.Expr, z: sp.Symbol, z0, k: int, order: int = 8) -> complex:
    """Coefficient of (z - z0)^k from SymPy's Laurent series."""
    w = sp.Symbol("w")
    ser = sp.series(expr.subs(z, w + z0), w, 0, order).removeO()
    return complex(sp.N(sp.expand(ser).coeff(w, k)))


def rational_pole_order(expr: sp.Expr, z: sp.Symbol, z0) -> int:
    """Pole order of a rational function from root multiplicities of numerator and denominator."""
    num, den = sp.fraction(sp.together(expr))
    md = sp.roots(sp.Poly(den, z)).get(sp.nsimplify(z0), 0)
    mn = sp.roots(sp.Poly(num, z)).get(sp.nsimplify(z0), 0) if sp.Poly(num, z).degree() > 0 else 0
    return max(0, md - mn)


def roots_of_unity_closed(n: int) -> list[complex]:
    return [complex(sp.N(sp.cos(2 * sp.pi * k / n) + sp.I * sp.sin(2 * sp.pi * k / n), 20)) for k in range(n)]


def cauchy_integral_formula(f: sp.Expr, z: sp.Symbol, a, n: int = 0) -> complex:
    """oint f(z) / (z - a)^{n+1} dz = 2 pi i f^{(n)}(a) / n! for f analytic inside the contour."""
    return complex(sp.N(2 * sp.pi * sp.I * sp.diff(f, z, n).subs(z, a) / sp.factorial(n)))


def cauchy_riemann_symbolic(u: sp.Expr, v: sp.Expr, x: sp.Symbol, y: sp.Symbol, x0, y0) -> tuple[float, float]:
    """(u_x - v_y, u_y + v_x) at (x0, y0) by exact differentiation."""
    pt = {x: x0, y: y0}
    r1 = sp.diff(u, x) - sp.diff(v, y)
    r2 = sp.diff(u, y) + sp.diff(v, x)
    return float(sp.N(r1.subs(pt))), float(sp.N(r2.subs(pt)))

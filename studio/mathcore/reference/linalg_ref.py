"""Independent linear-algebra oracles (exact SymPy rationals, cofactors, characteristic polynomials).

Nothing here calls ``numpy.linalg`` or ``studio.mathcore.linalg``; these functions exist
so that engine results are checked by a *different* method, never against themselves.
"""

from __future__ import annotations

from fractions import Fraction
from itertools import permutations

import sympy as sp


def _exact(a) -> sp.Matrix:
    """Exact rational matrix from floats (via their decimal repr; lesson inputs are short decimals)."""
    return sp.Matrix([[sp.Rational(Fraction(repr(float(v))).limit_denominator(10**12)) for v in row] for row in a])


def leibniz_determinant(a) -> float:
    """Determinant by the Leibniz permutation formula (n <= 6), exact arithmetic."""
    m = _exact(a)
    n = m.rows
    if n != m.cols or n > 6:
        raise ValueError("Leibniz oracle supports square matrices up to 6x6")
    total = sp.Integer(0)
    for perm in permutations(range(n)):
        inv = sum(1 for i in range(n) for j in range(i + 1, n) if perm[i] > perm[j])
        term = sp.Integer(-1) ** inv
        for i, p in enumerate(perm):
            term *= m[i, p]
        total += term
    return float(total)


def exact_rank(a) -> int:
    return int(_exact(a).rank())


def exact_solve(a, b) -> list[float] | None:
    """Unique solution by exact Cramer/LU in SymPy, or None if not unique."""
    m, v = _exact(a), _exact([[x] for x in b])
    if m.rows != m.cols or m.det() == 0:
        return None
    return [float(x) for x in m.LUsolve(v)]


def exact_rref(a) -> tuple[list[list[float]], tuple[int, ...]]:
    r, piv = _exact(a).rref()
    return [[float(x) for x in r.row(i)] for i in range(r.rows)], tuple(piv)


def characteristic_eigenvalues(a) -> list[complex]:
    """Roots of det(λI − A) found symbolically (exact for n <= 4)."""
    m = _exact(a)
    lam = sp.Symbol("lam")
    poly = sp.Poly((lam * sp.eye(m.rows) - m).det(), lam)
    roots = sp.roots(poly, multiple=True)
    if len(roots) != m.rows:  # fall back to high-precision numeric roots of the exact polynomial
        roots = sp.Poly(poly).nroots(n=30)
    return [complex(sp.N(r, 30)) for r in roots]


def singular_values_from_gram(a) -> list[float]:
    """σ_i = sqrt(eigenvalues of AᵀA), via the exact characteristic polynomial."""
    m = _exact(a)
    gram = (m.T * m) if m.cols <= m.rows else (m * m.T)
    vals = characteristic_eigenvalues(gram.tolist())
    return sorted((max(0.0, v.real) ** 0.5 for v in vals), reverse=True)


def exact_inverse(a) -> list[list[float]] | None:
    m = _exact(a)
    if m.det() == 0:
        return None
    inv = m.inv()
    return [[float(x) for x in inv.row(i)] for i in range(inv.rows)]


def sylvester_definiteness(a) -> str:
    """Classify a symmetric matrix by leading principal minors (Sylvester's criterion)."""
    m = _exact(a)
    m = (m + m.T) / 2
    n = m.rows
    minors = [m[:k, :k].det() for k in range(1, n + 1)]
    if all(d > 0 for d in minors):
        return "positive definite"
    if all((d < 0) if k % 2 == 1 else (d > 0) for k, d in enumerate(minors, start=1)):
        return "negative definite"
    # Semidefinite / indefinite need all principal minors; use exact eigen signs instead.
    eig = [complex(v).real for v in characteristic_eigenvalues(m.tolist())]
    tol = 1e-12
    if all(v >= -tol for v in eig):
        return "positive semidefinite"
    if all(v <= tol for v in eig):
        return "negative semidefinite"
    return "indefinite"

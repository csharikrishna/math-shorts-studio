"""Numerical methods capabilities: thin teaching layers over ``studio.mathcore`` engines.

Root finding and interpolation call ``studio.mathcore.roots_interp``; differentiation,
quadrature and Taylor polynomials call ``studio.mathcore.calculus``; Euler, Runge-Kutta and
stability analysis call ``studio.mathcore.ode``. No algorithm is implemented here. Oracles use
``studio.mathcore.reference`` (mpmath solvers, exact SymPy sums/integrals, Butcher tableaux,
SymPy dsolve) or a direct invariant, never the engine call that produced the evidence."""

from __future__ import annotations

from studio.engineering_math.numerical_methods.roots_and_interp import (
    BISECTION,
    NEWTON,
    SECANT,
    FIXED_POINT,
    LAGRANGE,
    NEWTON_INTERP,
)
from studio.engineering_math.numerical_methods.diff_and_quad import (
    NUM_DIFF,
    TRAPEZOID,
    SIMPSON,
)
from studio.engineering_math.numerical_methods.series_and_odes import (
    TAYLOR,
    EULER,
    RUNGE_KUTTA,
    STABILITY,
)

CAPABILITIES = (
    BISECTION,
    NEWTON,
    SECANT,
    FIXED_POINT,
    LAGRANGE,
    NEWTON_INTERP,
    NUM_DIFF,
    TRAPEZOID,
    SIMPSON,
    TAYLOR,
    EULER,
    RUNGE_KUTTA,
    STABILITY,
)

__all__ = [
    "BISECTION",
    "NEWTON",
    "SECANT",
    "FIXED_POINT",
    "LAGRANGE",
    "NEWTON_INTERP",
    "NUM_DIFF",
    "TRAPEZOID",
    "SIMPSON",
    "TAYLOR",
    "EULER",
    "RUNGE_KUTTA",
    "STABILITY",
    "CAPABILITIES",
]

"""Multivariable calculus capabilities: thin teaching layers over ``studio.mathcore.calculus``.

No algorithm is implemented here. ``compute`` calls the engine (symbolic derivatives,
Newton solves, Gauss-Legendre quadrature), ``oracle`` re-derives the facts with the
independent references in ``studio.mathcore.reference.calculus_ref`` (30-digit numerical
differentiation, exact SymPy integration/solving, seeded Monte Carlo) or a closed form, and
``teach`` turns the verified numbers into beats and visuals.

Functions are chosen from small menus of named expressions so every lesson stays inside a
domain where the engine and the oracles are both well defined."""

from __future__ import annotations

from studio.engineering_math.calculus.derivatives import (
    PARTIALS,
    GRADIENT,
    TANGENT,
    JACOBIAN,
    CHAIN,
)
from studio.engineering_math.calculus.extrema import (
    CRITICAL,
    LAGRANGE,
)
from studio.engineering_math.calculus.integrals_and_taylor import (
    DOUBLE,
    TRIPLE,
    COORD,
    TAYLOR2,
)
from studio.engineering_math.calculus.common import (
    _poly,
    _pts,
    _vec,
)

CAPABILITIES = (
    PARTIALS,
    GRADIENT,
    TANGENT,
    JACOBIAN,
    CHAIN,
    CRITICAL,
    LAGRANGE,
    DOUBLE,
    TRIPLE,
    COORD,
    TAYLOR2,
)

__all__ = [
    "PARTIALS",
    "GRADIENT",
    "TANGENT",
    "JACOBIAN",
    "CHAIN",
    "CRITICAL",
    "LAGRANGE",
    "DOUBLE",
    "TRIPLE",
    "COORD",
    "TAYLOR2",
    "_poly",
    "_pts",
    "_vec",
    "CAPABILITIES",
]

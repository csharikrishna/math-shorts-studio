"""Shared surface definitions, plotting samplers, and polynomial helpers."""

from __future__ import annotations

import math
from studio.advanced.capability import fmt


CAT = "multivariable_calculus"
XY = ("x", "y")

# Named scalar functions f(x, y): key -> (display, safe expression).
FUNCS: dict[str, tuple[str, str]] = {
    "bowl": ("x² + 2y²", "x**2 + 2*y**2"),
    "saddle": ("x² − y²", "x**2 - y**2"),
    "wave": ("sin x · cos y", "sin(x)*cos(y)"),
    "hill": ("exp(−(x² + y²)/2)", "exp(-(x**2 + y**2)/2)"),
    "ripple": ("x · exp(−x² − y²)", "x*exp(-x**2 - y**2)"),
}
SMOOTH = ("wave", "hill", "ripple", "log_bowl", "exp_cos")
FUNCS_T2 = {**{k: FUNCS[k] for k in ("wave", "hill", "ripple")},
            "log_bowl": ("ln(1 + x² + y²)", "log(1 + x**2 + y**2)"),
            "exp_cos": ("eˣ · cos y", "exp(x)*cos(y)")}


def _vec(v, d: int = 3) -> str:
    return "(" + ", ".join(fmt(x, d) for x in v) + ")"


def _pts(xs, ys) -> tuple[tuple[float, float], ...]:
    return tuple((float(a), float(b)) for a, b in zip(xs, ys))


def _poly(points) -> tuple[tuple[float, float], ...]:
    """Polygon vertices without consecutive or closing duplicates (validator requirement)."""
    out: list[tuple[float, float]] = []
    for q in points:
        q = (float(q[0]), float(q[1]))
        if not out or math.dist(out[-1], q) > 1e-9:
            out.append(q)
    while len(out) > 1 and math.dist(out[0], out[-1]) <= 1e-9:
        out.pop()
    return tuple(out)


def _finite_list(values) -> list[float]:
    return [float(v) for v in values if math.isfinite(float(v))]

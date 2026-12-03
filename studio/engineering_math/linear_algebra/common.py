"""Shared matrix formatting and vector coordinate helpers for linear algebra."""

from __future__ import annotations

import math
from studio.advanced.capability import fmt


CAT = "linear_algebra"


def _mat_str(m) -> tuple[tuple[str, ...], ...]:
    return tuple(tuple(fmt(v, 3) for v in row) for row in m)


def _vec(v) -> str:
    return "(" + ", ".join(fmt(x, 3) for x in v) + ")"


def _square_range(points, pad: float = 0.25) -> tuple[float, float]:
    r = max(1.0, max(abs(float(c)) for p in points for c in p)) * (1 + pad)
    r = math.ceil(r * 2) / 2
    return (-r, r)

"""Reusable integer visual progressions; every displayed count has an exact meaning."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class SharingState:
    groups_filled: int
    distributed: int
    remaining: int


def sharing_states(total: int, groups: int) -> list[SharingState]:
    if not 1 <= groups <= total <= 60:
        raise ValueError("Visual sharing requires 1 <= groups <= total <= 60")
    q, rem = divmod(total, groups)
    states = [SharingState(i, i*q, total-i*q) for i in range(groups+1)]
    assert states[-1].remaining == rem
    return states


def row_counts(rows: int, cols: int) -> list[int]:
    if not 1 <= rows <= 60 or not 1 <= cols <= 60 or rows*cols > 400:
        raise ValueError("Visual array exceeds bounded capacity")
    return [i*cols for i in range(rows+1)]


def percent_model(part: int, whole: int) -> tuple[Fraction, int | None]:
    """A hundred-square grid is exact only for an integral number of cells."""
    if not 0 <= part <= whole <= 200 or whole == 0:
        raise ValueError("Part-to-whole model requires 0 <= part <= whole <= 200")
    pct = Fraction(100*part, whole)
    return pct, int(pct) if pct.denominator == 1 else None


def midpoint_rectangles(fn, a: float, b: float, n: int) -> list[list[float]]:
    """Bounded world-space rectangles for signed midpoint sums."""
    import math
    if type(n) is not int or not 1 <= n <= 64 or not all(map(math.isfinite, (a, b))) or b <= a:
        raise ValueError("Expected a finite increasing interval and 1..64 slices")
    dx = (b - a) / n
    out = []
    for i in range(n):
        left, right = a + i * dx, a + (i + 1) * dx
        height = float(fn((left + right) / 2))
        if not math.isfinite(height):
            raise ValueError("Nonfinite rectangle height")
        out.append([left, min(0.0, height), right, max(0.0, height)])
    return out

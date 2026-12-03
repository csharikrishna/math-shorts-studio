"""Shared density helpers and trajectory formatters for generative ML lessons."""

from __future__ import annotations

import math
import numpy as np
from studio.advanced.capability import fmt


CAT = "generative_ai"
TOY = "Simplified educational model: tiny, seeded and analytic; production generators use large learned networks."


def _pt(v) -> str:
    return "(" + ", ".join(fmt(x, 3) for x in v) + ")"


def _sub(seq, count: int) -> list[int]:
    """Evenly spaced indices into a sequence (always keeps the first and last)."""
    n = len(seq)
    if n <= count:
        return list(range(n))
    return sorted({int(round(i)) for i in np.linspace(0, n - 1, count)})


def _pdf_expr(mean: float, sd: float, weight: float = 1.0) -> str:
    return f"{weight:.8g}*exp(-(x-({mean:.8g}))**2/(2*{sd:.8g}**2))/({sd:.8g}*sqrt(2*pi))"


def _normal_logpdf(x: float, mean: float, var: float) -> float:
    return -0.5 * math.log(2 * math.pi * var) - (x - mean) ** 2 / (2 * var)


# ============================================================================ autoencoders & latent spaces


def _line_data(seed: int, n: int, angle_deg: float, noise: float) -> np.ndarray:
    g = np.random.default_rng(seed)
    t = np.linspace(-2.0, 2.0, n) + 0.15 * g.standard_normal(n)
    u = np.array([math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))])
    return t[:, None] * u[None, :] + noise * g.standard_normal((n, 2))

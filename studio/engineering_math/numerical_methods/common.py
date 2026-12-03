"""Shared root-finding functions, sampling helpers, and window utilities."""

from __future__ import annotations

import math
import numpy as np
from studio.advanced.capability import fmt
from studio.ai.expr import compile_expr


CAT = "numerical_methods"

# Preset equations f(x) = 0 with one parameter a: (safe expression, readable form).
ROOT_FUNCS = {
    "square_root": (lambda a: f"x**2 - ({a!r})", lambda a: f"x² − {fmt(a)}"),
    "cubic": (lambda a: f"x**3 - x - ({a!r})", lambda a: f"x³ − x − {fmt(a)}"),
    "cosine": (lambda a: f"cos(x) - ({a!r})*x", lambda a: f"cos x − {fmt(a)}·x"),
    "exponential": (lambda a: f"exp(x) - ({a!r})", lambda a: f"eˣ − {fmt(a)}"),
}
ROOT_CHOICES = tuple(ROOT_FUNCS)

# Smooth functions of x used by differentiation, quadrature and Taylor lessons.
FUNCS = {"sin": ("sin(x)", "sin x"), "exp": ("exp(x)", "eˣ"), "log": ("log(x)", "ln x"),
         "cube": ("x**3", "x³"), "bell": ("1/(1 + x**2)", "1/(1 + x²)"), "cos": ("cos(x)", "cos x"),
         "log1p": ("log(1 + x)", "ln(1 + x)")}


def _expr(kind: str, a: float) -> str:
    return ROOT_FUNCS[kind][0](a)


def _text(kind: str, a: float) -> str:
    return ROOT_FUNCS[kind][1](a)


def _sample(expr: str, xr: tuple[float, float], n: int = 121) -> list[float]:
    """Plain evaluation of f on the plot window (safe compiled expression), for axis bounds only."""
    xs = np.linspace(xr[0], xr[1], n)
    with np.errstate(all="ignore"):
        ys = np.asarray(compile_expr(expr, ("x",))(x=xs), dtype=float)
    return [float(v) for v in ys if math.isfinite(v)]


def _poly_expr(coeffs) -> str:
    return " + ".join(f"({float(c)!r})*x**{k}" for k, c in enumerate(coeffs))


def _check_root_inputs(p):
    if p["f"] in ("square_root", "exponential", "cosine") and p["a"] <= 0:
        raise ValueError("a must be positive for this equation")


def _small(v: float) -> str:
    """Narration-friendly size of a tiny residual (no number for values below 1e-9)."""
    return "below one in a billion" if abs(v) < 1e-9 else f"about {fmt(abs(v), 3)}"

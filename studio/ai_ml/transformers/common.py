"""Shared tensor formatting and projection helpers for transformer capabilities."""

from __future__ import annotations

import numpy as np
from studio.advanced.capability import Check, all_close, fmt


CAT = "transformers"
TOY = ("Toy scale: a few tokens and a model width of 2 to 4, versus thousands of tokens, widths in the "
       "thousands and dozens of layers in production LLMs")
UNTRAINED = "Projection weights are seeded random numbers, not learned; the patterns carry no linguistic meaning"


def _grid(m) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(float(v) for v in row) for row in np.asarray(m, dtype=float))


def _flat(m) -> tuple[float, ...]:
    return tuple(float(v) for v in np.asarray(m, dtype=float).ravel())


def _vec(v, digits: int = 3) -> str:
    return "(" + ", ".join(fmt(x, digits) for x in v) + ")"


def _labels(prefix: str, n: int) -> tuple[str, ...]:
    return tuple(f"{prefix}{i + 1}" for i in range(n))


def _mat_str(m, digits: int = 3) -> tuple[tuple[str, ...], ...]:
    return tuple(tuple(fmt(v, digits) for v in row) for row in np.asarray(m, dtype=float))


def _row_sums_one(name: str, w) -> Check:
    return all_close(name, np.asarray(w, dtype=float).sum(axis=-1), np.ones(np.asarray(w).shape[:-1]), tol=1e-9,
                     method="softmax rows are probability distributions")


def _proj(x, w) -> np.ndarray:
    return np.asarray(x, dtype=float) @ np.asarray(w, dtype=float)

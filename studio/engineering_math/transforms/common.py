"""Shared waveform, polynomial display, and series formatting helpers."""

from __future__ import annotations

import numpy as np


CAT = "transforms_signals"


def _series(xs, ys, max_pts: int = 160) -> tuple[tuple[float, float], ...]:
    xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    idx = np.unique(np.linspace(0, xs.size - 1, min(max_pts, xs.size)).round().astype(int))
    return tuple((float(xs[i]), float(ys[i])) for i in idx)


def _sub(arr, max_pts: int = 160) -> list[float]:
    a = np.asarray(arr, dtype=float)
    idx = np.unique(np.linspace(0, a.size - 1, min(max_pts, a.size)).round().astype(int))
    return a[idx].tolist()


def _cpair(z) -> list[float]:
    return [float(np.real(z)), float(np.imag(z))]


def _cx(v) -> complex:
    """Evidence complex numbers are stored as [re, im]."""
    return complex(float(v[0]), float(v[1]))


def _poly_display(expr: str) -> str:
    return expr.replace("**", "^").replace("*", "·")

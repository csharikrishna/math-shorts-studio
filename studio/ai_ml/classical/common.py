"""Shared constants, geometry helpers, and dataset utilities for classical ML lessons."""

from __future__ import annotations

import numpy as np
from studio.advanced.capability import fmt
from studio.advanced.visuals import Marker, padded_range
from studio.mathcore.ml import datasets as ds


CAT = "classical_ml"
CLASS_ROLES = ("primary", "secondary", "success")
CLASS_NAMES = ("class 0", "class 1", "class 2")


# ============================================================================ shared display helpers


def _vec(v, d: int = 3) -> str:
    return "(" + ", ".join(fmt(x, d) for x in v) + ")"


def _box(points, frac: float = 0.1, min_span: float = 1.0) -> tuple[tuple[float, float], tuple[float, float]]:
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    return padded_range(pts[:, 0].tolist(), frac, min_span), padded_range(pts[:, 1].tolist(), frac, min_span)


def _scatter(X, labels, prefix: str = "pt") -> tuple[Marker, ...]:
    return tuple(Marker(f"{prefix}{i}", (float(x[0]), float(x[1])), role=CLASS_ROLES[int(c) % 3])
                 for i, (x, c) in enumerate(zip(X, labels)))


def _ids(markers) -> tuple[str, ...]:
    return tuple(m.id for m in markers)


def _subsample(n: int, limit: int) -> list[int]:
    """Indices 0..n-1 thinned to at most ``limit`` (first and last kept)."""
    if n <= limit:
        return list(range(n))
    return sorted(set(int(round(v)) for v in np.linspace(0, n - 1, limit)))


def _classes(kind: str, n: int, spread: float, seed: int) -> ds.Dataset:
    if kind == "two_blobs":
        return ds.two_blobs(n, separation=2.5, std=max(spread, 0.05) * 1.2, seed=seed)
    if kind == "three_blobs":
        return ds.three_blobs(n, radius=2.0, std=max(spread, 0.05) * 1.2, seed=seed)
    if kind == "two_moons":
        return ds.two_moons(n, noise=spread * 0.4, seed=seed)
    if kind == "xor":
        return ds.xor(n, noise=spread * 0.6, seed=seed)
    if kind == "circles":
        return ds.circles(n, factor=0.45, noise=spread * 0.25, seed=seed)
    raise ValueError(f"unknown dataset {kind}")


def _mse_direct(D, y):
    D, y = np.asarray(D, float), np.asarray(y, float)
    return lambda th: float(np.mean((D @ th - y) ** 2))

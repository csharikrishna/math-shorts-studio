"""Deterministic, bounded toy datasets for ML lessons.

Every generator takes an explicit ``seed`` and draws from ``rng(seed)`` only, so the same
call always yields the same points. Sizes are bounded: at most ``MAX_POINTS`` rows and
``MAX_FEATURES`` columns. Classification labels are integers ``0..k-1``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from studio.mathcore._util import EngineError, as_matrix, as_vector, check_size, rng

MAX_POINTS = 400
MAX_FEATURES = 12
MAX_NOISE = 10.0


@dataclass
class Dataset:
    name: str
    X: np.ndarray            # (n, d)
    y: np.ndarray            # (n,) float targets or int labels
    task: str                # "regression" | "classification" | "anomaly"
    meta: dict = field(default_factory=dict)


def _n(n: int, minimum: int = 2) -> int:
    check_size(n, MAX_POINTS, "number of points")
    if n < minimum:
        raise EngineError(f"need at least {minimum} points")
    return n


def _scalar(v, name: str, low: float, high: float) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)) or not math.isfinite(float(v)):
        raise EngineError(f"{name} must be a finite number")
    if not low <= float(v) <= high:
        raise EngineError(f"{name} must lie in [{low}, {high}]")
    return float(v)


def _range(r, name: str = "x_range") -> tuple[float, float]:
    v = as_vector(r, max_len=2, name=name)
    if v.size != 2 or not v[0] < v[1] or max(abs(v[0]), abs(v[1])) > 1e3:
        raise EngineError(f"{name} must be (low, high) with low < high and |values| <= 1000")
    return float(v[0]), float(v[1])


def _balanced_counts(n: int, k: int) -> list[int]:
    return [n // k + (1 if i < n % k else 0) for i in range(k)]


def linear(n: int, *, slope: float = 2.0, intercept: float = 1.0, noise: float = 0.5,
           x_range=(-3.0, 3.0), seed: int = 0) -> Dataset:
    """``y = slope x + intercept + noise * N(0, 1)`` with sorted uniform ``x``."""
    g = rng(seed)
    _n(n)
    lo, hi = _range(x_range)
    s, c = _scalar(slope, "slope", -1e3, 1e3), _scalar(intercept, "intercept", -1e3, 1e3)
    sd = _scalar(noise, "noise", 0.0, MAX_NOISE)
    x = np.sort(g.uniform(lo, hi, n))
    y = s * x + c + sd * g.standard_normal(n)
    return Dataset("linear", x[:, None], y, "regression", {"slope": s, "intercept": c, "noise": sd})


def linear_multi(n: int, weights, *, bias: float = 0.0, noise: float = 0.5, seed: int = 0) -> Dataset:
    """Multiple regression: ``X ~ N(0, I)``, ``y = X w + bias + noise``."""
    g = rng(seed)
    _n(n)
    w = as_vector(weights, max_len=MAX_FEATURES, name="weights")
    b = _scalar(bias, "bias", -1e3, 1e3)
    sd = _scalar(noise, "noise", 0.0, MAX_NOISE)
    X = g.standard_normal((n, w.size))
    y = X @ w + b + sd * g.standard_normal(n)
    return Dataset("linear_multi", X, y, "regression", {"weights": w, "bias": b, "noise": sd})


def polynomial(n: int, coeffs, *, noise: float = 0.1, x_range=(-1.0, 1.0), seed: int = 0) -> Dataset:
    """``y = sum_k coeffs[k] x^k + noise`` (ascending coefficients, degree <= 12)."""
    g = rng(seed)
    _n(n)
    c = as_vector(coeffs, max_len=13, name="coefficients")
    lo, hi = _range(x_range)
    sd = _scalar(noise, "noise", 0.0, MAX_NOISE)
    x = np.sort(g.uniform(lo, hi, n))
    clean = np.polynomial.polynomial.polyval(x, c)
    y = clean + sd * g.standard_normal(n)
    return Dataset("polynomial", x[:, None], y, "regression", {"coefficients": c, "noise": sd, "clean": clean})


def blobs(n: int, centers, *, std=0.6, seed: int = 0) -> Dataset:
    """Isotropic Gaussian clusters; label ``i`` belongs to ``centers[i]`` (balanced sizes)."""
    g = rng(seed)
    c = as_matrix(centers, max_dim=MAX_FEATURES, name="centers")
    k, d = c.shape
    _n(n, minimum=k)
    sds = as_vector(np.broadcast_to(np.asarray(std, dtype=float), (k,)), max_len=MAX_FEATURES, name="std")
    if np.any(sds <= 0) or np.any(sds > MAX_NOISE):
        raise EngineError(f"std must lie in (0, {MAX_NOISE}]")
    X, y = [], []
    for i, m in enumerate(_balanced_counts(n, k)):
        X.append(c[i] + sds[i] * g.standard_normal((m, d)))
        y.append(np.full(m, i))
    return Dataset("blobs", np.vstack(X), np.concatenate(y).astype(int), "classification",
                   {"centers": c, "std": sds})


def two_blobs(n: int, *, separation: float = 3.0, std: float = 0.6, seed: int = 0) -> Dataset:
    s = _scalar(separation, "separation", 0.0, 100.0)
    ds = blobs(n, [[-s / 2, 0.0], [s / 2, 0.0]], std=std, seed=seed)
    ds.name = "two_blobs"
    return ds


def three_blobs(n: int, *, radius: float = 2.5, std: float = 0.6, seed: int = 0) -> Dataset:
    r = _scalar(radius, "radius", 0.0, 100.0)
    ang = np.pi / 2 + 2 * np.pi * np.arange(3) / 3
    ds = blobs(n, np.column_stack([r * np.cos(ang), r * np.sin(ang)]), std=std, seed=seed)
    ds.name = "three_blobs"
    return ds


def two_moons(n: int, *, noise: float = 0.1, seed: int = 0) -> Dataset:
    """Two interleaving half circles (outer: label 0, inner: label 1)."""
    g = rng(seed)
    _n(n)
    sd = _scalar(noise, "noise", 0.0, 2.0)
    n0, n1 = _balanced_counts(n, 2)
    t0, t1 = np.linspace(0, np.pi, n0), np.linspace(0, np.pi, n1)
    outer = np.column_stack([np.cos(t0), np.sin(t0)])
    inner = np.column_stack([1.0 - np.cos(t1), 0.5 - np.sin(t1)])
    X = np.vstack([outer, inner]) + sd * g.standard_normal((n, 2))
    return Dataset("two_moons", X, np.repeat([0, 1], [n0, n1]), "classification", {"noise": sd})


def circles(n: int, *, factor: float = 0.5, noise: float = 0.05, seed: int = 0) -> Dataset:
    """Concentric circles (outer radius 1: label 0, inner radius ``factor``: label 1)."""
    g = rng(seed)
    _n(n)
    f = _scalar(factor, "factor", 0.0, 0.999)
    if f <= 0:
        raise EngineError("factor must be positive")
    sd = _scalar(noise, "noise", 0.0, 2.0)
    n0, n1 = _balanced_counts(n, 2)
    a0 = np.linspace(0, 2 * np.pi, n0, endpoint=False)
    a1 = np.linspace(0, 2 * np.pi, n1, endpoint=False)
    X = np.vstack([np.column_stack([np.cos(a0), np.sin(a0)]), f * np.column_stack([np.cos(a1), np.sin(a1)])])
    X = X + sd * g.standard_normal((n, 2))
    return Dataset("circles", X, np.repeat([0, 1], [n0, n1]), "classification", {"factor": f, "noise": sd})


def xor(n: int, *, noise: float = 0.25, seed: int = 0) -> Dataset:
    """Four clusters at ``(+-1, +-1)``; label 1 when the coordinate signs differ."""
    g = rng(seed)
    _n(n, minimum=4)
    sd = _scalar(noise, "noise", 0.0, 2.0)
    corners = np.array([[1.0, 1.0], [-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0]])
    labels = np.array([0, 0, 1, 1])
    X, y = [], []
    for i, m in enumerate(_balanced_counts(n, 4)):
        X.append(corners[i] + sd * g.standard_normal((m, 2)))
        y.append(np.full(m, labels[i]))
    return Dataset("xor", np.vstack(X), np.concatenate(y).astype(int), "classification", {"noise": sd})


def anomaly_with_outliers(n: int, n_outliers: int, *, d: int = 2, std: float = 1.0,
                          outlier_distance: float = 6.0, seed: int = 0) -> Dataset:
    """Gaussian inliers plus ``n_outliers`` points at radius in ``[dist, dist + 2] * std``.

    ``y`` is 1 for outliers (placed last) and 0 for inliers.
    """
    g = rng(seed)
    _n(n, minimum=3)
    check_size(d, MAX_FEATURES, "dimension")
    if type(n_outliers) is not int or not 1 <= n_outliers <= n // 4:
        raise EngineError("n_outliers must be an integer in [1, n/4]")
    sd = _scalar(std, "std", 1e-3, MAX_NOISE)
    dist = _scalar(outlier_distance, "outlier_distance", 1.0, 50.0)
    inl = sd * g.standard_normal((n - n_outliers, d))
    dirs = g.standard_normal((n_outliers, d))
    dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12)
    out = dirs * (sd * g.uniform(dist, dist + 2.0, n_outliers))[:, None]
    y = np.concatenate([np.zeros(n - n_outliers, dtype=int), np.ones(n_outliers, dtype=int)])
    return Dataset("anomaly_with_outliers", np.vstack([inl, out]), y, "anomaly",
                   {"outlier_indices": np.arange(n - n_outliers, n), "std": sd})


def train_test_split(X, y, *, test_fraction: float = 0.25, seed: int = 0) -> dict:
    """Seeded shuffle split; both parts are non-empty."""
    g = rng(seed)
    Xm = np.asarray(X, dtype=float)
    if Xm.ndim == 1:
        Xm = Xm[:, None]
    yv = np.asarray(y)
    if Xm.ndim != 2 or yv.ndim != 1 or Xm.shape[0] != yv.size:
        raise EngineError("X must be (n, d) and y must have n entries")
    n = _n(Xm.shape[0])
    f = _scalar(test_fraction, "test_fraction", 0.0, 1.0)
    n_test = min(max(1, int(round(f * n))), n - 1)
    perm = g.permutation(n)
    te, tr = np.sort(perm[:n_test]), np.sort(perm[n_test:])
    return {"X_train": Xm[tr], "y_train": yv[tr], "X_test": Xm[te], "y_test": yv[te],
            "train_index": tr, "test_index": te}

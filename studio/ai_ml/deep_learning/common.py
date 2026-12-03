"""Shared activation tables and clip helpers for deep learning capabilities."""

from __future__ import annotations

import math
import numpy as np
from studio.advanced.capability import fmt
from studio.mathcore.reference import ml_ref


CAT = "deep_learning"
_ACT_NAME = {"sigmoid": "σ", "tanh": "tanh", "relu": "ReLU", "gelu": "GELU"}


def _vec(v, d: int = 3) -> str:
    return "(" + ", ".join(fmt(x, d) for x in np.asarray(v, dtype=float).reshape(-1)) + ")"


def _closed_act(name: str, z: float) -> float:
    """Closed-form activations written independently of the engine."""
    if name == "sigmoid":
        return 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))
    if name == "tanh":
        return math.tanh(z)
    if name == "relu":
        return max(z, 0.0)
    if name == "gelu":
        return ml_ref.mp_gelu(z)
    raise ValueError(name)


def _np_act(name: str, z):
    z = np.asarray(z, dtype=float)
    if name == "sigmoid":
        return 0.5 * (1.0 + np.tanh(0.5 * z))  # identity sigma(z) = (1 + tanh(z/2)) / 2
    if name == "tanh":
        return np.tanh(z)
    if name == "relu":
        return np.where(z > 0, z, 0.0)
    raise ValueError(name)


def _subsample(n: int, k: int) -> list[int]:
    if n <= k:
        return list(range(n))
    return sorted(set(int(round(i * (n - 1) / (k - 1))) for i in range(k)))


def _clip_line(w, b, xr, yr):
    """Endpoints of the line w·p + b = 0 inside the box, or None (display geometry only)."""
    w = np.asarray(w, dtype=float)
    nrm = float(w @ w)
    if nrm < 1e-12:
        return None
    foot = -b * w / nrm
    d = np.array([-w[1], w[0]]) / math.sqrt(nrm)
    lo_t, hi_t = -1e9, 1e9
    for k, (lo, hi) in enumerate((xr, yr)):
        if abs(d[k]) < 1e-12:
            if not lo <= foot[k] <= hi:
                return None
            continue
        t1, t2 = sorted(((lo - foot[k]) / d[k], (hi - foot[k]) / d[k]))
        lo_t, hi_t = max(lo_t, t1), min(hi_t, t2)
    if hi_t - lo_t < 1e-6:
        return None
    p, q = foot + lo_t * d, foot + hi_t * d
    shrink = 0.999
    mid = 0.5 * (p + q)
    return tuple(mid + shrink * (p - mid)), tuple(mid + shrink * (q - mid))

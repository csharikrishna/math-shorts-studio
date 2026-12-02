"""Conventions shared by every mathcore engine.

* Engines are pure functions over NumPy arrays / Python floats. No I/O, no globals.
* Every size is bounded (``check_size``) so lessons stay cheap on a 4 GB GPU / 16 GB RAM box.
* Randomness is always explicit: callers pass ``seed`` and engines use ``rng(seed)``.
* Iterative algorithms return their intermediate states so animations show real computation.
* Domain failures raise ``EngineError`` (a ``ValueError``) with an actionable message.
* ``jsonable`` converts results to finite JSON (used for plan evidence and hashing).
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
import math
from typing import Any

import numpy as np

MAX_DIM = 12            # matrices / vectors in lessons
MAX_SAMPLES = 20_000    # sampled demonstrations
MAX_GRID = 401          # 1D samples per axis
MAX_ITER = 2_000        # iterative algorithms


class EngineError(ValueError):
    """Mathematically unsupported input (singular, divergent, out of bounded domain)."""


def rng(seed: int) -> np.random.Generator:
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise EngineError("seed must be an integer in [0, 2^32)")
    return np.random.default_rng(seed)


def as_matrix(a: Any, *, square: bool = False, max_dim: int = MAX_DIM, name: str = "matrix") -> np.ndarray:
    m = np.asarray(a, dtype=float)
    if m.ndim != 2 or m.shape[0] < 1 or m.shape[1] < 1:
        raise EngineError(f"{name} must be a non-empty 2D array")
    if m.shape[0] > max_dim or m.shape[1] > max_dim:
        raise EngineError(f"{name} exceeds the bounded size {max_dim}x{max_dim}")
    if square and m.shape[0] != m.shape[1]:
        raise EngineError(f"{name} must be square")
    if not np.all(np.isfinite(m)):
        raise EngineError(f"{name} contains non-finite values")
    return m


def as_vector(v: Any, *, max_len: int = MAX_DIM, name: str = "vector") -> np.ndarray:
    x = np.asarray(v, dtype=float).reshape(-1)
    if x.size < 1 or x.size > max_len:
        raise EngineError(f"{name} must have 1 to {max_len} entries")
    if not np.all(np.isfinite(x)):
        raise EngineError(f"{name} contains non-finite values")
    return x


def check_size(n: int, limit: int, name: str) -> int:
    if type(n) is not int or not 1 <= n <= limit:
        raise EngineError(f"{name} must be an integer in [1, {limit}]")
    return n


def require_finite(x: Any, name: str = "result") -> None:
    arr = np.asarray(x, dtype=complex if np.iscomplexobj(x) else float)
    if not np.all(np.isfinite(arr)):
        raise EngineError(f"{name} became non-finite (diverged or overflowed)")


def sign_normalize(v: np.ndarray) -> np.ndarray:
    """Deterministic sign: the largest-magnitude component is positive."""
    idx = int(np.argmax(np.abs(v)))
    return -v if v[idx] < 0 else v


def jsonable(obj: Any, *, digits: int = 12) -> Any:
    """Finite, JSON-serializable copy (floats rounded to ``digits`` significant digits)."""
    if is_dataclass(obj) and not isinstance(obj, type):
        return jsonable(asdict(obj), digits=digits)
    if isinstance(obj, dict):
        return {str(k): jsonable(v, digits=digits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v, digits=digits) for v in obj]
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist(), digits=digits)
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (complex, np.complexfloating)):
        return {"re": jsonable(float(obj.real), digits=digits), "im": jsonable(float(obj.imag), digits=digits)}
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        if not math.isfinite(f):
            raise EngineError("non-finite value cannot be recorded as evidence")
        return 0.0 if f == 0 else float(f"{f:.{digits}g}")
    if obj is None or isinstance(obj, str):
        return obj
    raise TypeError(f"cannot serialize {type(obj).__name__}")

"""Linear algebra capabilities: thin teaching layers over ``studio.mathcore.linalg``.

No algorithm is implemented here. ``compute`` calls the engine, ``oracle`` calls the
independent exact reference (``studio.mathcore.reference.linalg_ref``) or checks an
invariant directly, and ``teach`` turns the verified numbers into beats and visuals."""

from __future__ import annotations

from studio.engineering_math.linear_algebra.spaces_and_systems import (
    VECTORS,
    DOT,
    SPAN,
    MATMUL,
    TRANSFORM,
    ELIM,
    RANK,
    LU,
)
from studio.engineering_math.linear_algebra.decompositions import (
    EIGEN,
    DIAG,
    ORTH,
    QR,
    SVD,
    PINV,
    QUAD,
    COND,
)

CAPABILITIES = (
    VECTORS,
    DOT,
    SPAN,
    MATMUL,
    TRANSFORM,
    ELIM,
    RANK,
    LU,
    EIGEN,
    DIAG,
    ORTH,
    QR,
    SVD,
    PINV,
    QUAD,
    COND,
)

__all__ = [
    "VECTORS",
    "DOT",
    "SPAN",
    "MATMUL",
    "TRANSFORM",
    "ELIM",
    "RANK",
    "LU",
    "EIGEN",
    "DIAG",
    "ORTH",
    "QR",
    "SVD",
    "PINV",
    "QUAD",
    "COND",
    "CAPABILITIES",
]

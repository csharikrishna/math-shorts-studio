"""Transforms and signals capabilities: thin teaching layers over ``studio.mathcore.signals``.

No algorithm is implemented here. ``compute`` arranges inputs and calls the engine, ``oracle``
re-derives the key facts with ``studio.mathcore.reference.signals_ref`` (numpy.fft, exact SymPy
integrals, closed-form transform pairs, an independent filter realization) or with a direct
invariant, and ``teach`` turns the verified numbers into beats and visuals.

Laplace / Z results contain SymPy objects; only their string forms and numeric evaluations are
stored as evidence."""

from __future__ import annotations

from studio.engineering_math.transforms.fourier import (
    FOURIER_SERIES,
    GIBBS,
    FOURIER_TRANSFORM,
    DFT,
    FFT,
)
from studio.engineering_math.transforms.filtering import (
    CONVOLUTION,
    CORRELATION,
    SAMPLING,
    FILTERS,
)
from studio.engineering_math.transforms.laplace_z import (
    LAPLACE_TRANSFORMS,
    TRANSFER_POLES_ZEROS,
    Z_TRANSFORM,
    TIME_FREQUENCY,
)

CAPABILITIES = (
    FOURIER_SERIES,
    GIBBS,
    FOURIER_TRANSFORM,
    DFT,
    FFT,
    CONVOLUTION,
    CORRELATION,
    SAMPLING,
    FILTERS,
    LAPLACE_TRANSFORMS,
    TRANSFER_POLES_ZEROS,
    Z_TRANSFORM,
    TIME_FREQUENCY,
)

__all__ = [
    "FOURIER_SERIES",
    "GIBBS",
    "FOURIER_TRANSFORM",
    "DFT",
    "FFT",
    "CONVOLUTION",
    "CORRELATION",
    "SAMPLING",
    "FILTERS",
    "LAPLACE_TRANSFORMS",
    "TRANSFER_POLES_ZEROS",
    "Z_TRANSFORM",
    "TIME_FREQUENCY",
    "CAPABILITIES",
]

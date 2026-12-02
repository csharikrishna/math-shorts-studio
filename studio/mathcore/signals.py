"""Signals & systems engine: Fourier series/transforms, DFT/FFT, convolution, sampling,
filters, Laplace / Z transforms and short-time spectra, with recorded intermediate states.

Conventions
-----------
* Time-domain expressions are parsed only by ``studio.ai.expr.compile_expr`` (numeric) and
  ``studio.ai.math_truth.ast_to_sympy`` (symbolic). Nothing is passed to ``eval``.
* Real Fourier series: ``f(x) ~ a0/2 + sum_n a_n cos(n w0 x) + b_n sin(n w0 x)``, ``w0 = 2 pi / P``;
  complex form ``c_n = (a_n - i b_n)/2``, ``c_0 = a0/2``.
* Continuous Fourier transform uses ordinary frequency: ``X(f) = int x(t) e^{-i 2 pi f t} dt``.
* DFT: ``X[k] = sum_n x[n] e^{-2 pi i k n / N}`` (same sign/scale as ``numpy.fft.fft``).
* Polynomial coefficient lists are highest power first for Laplace transfer functions
  (``numpy.roots`` convention) and in powers of ``z^{-1}`` for discrete systems
  (``b0 + b1 z^-1 + ...``, the difference-equation convention).
* Every size is bounded; failures raise ``EngineError``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Sequence

import mpmath
import numpy as np
import sympy as sp

from studio.ai.expr import ExprError, compile_expr
from studio.ai.linked_models import find_spectral_peaks
from studio.ai.math_truth import ast_to_sympy, fourier_partial_sum_terms
from studio.mathcore._util import EngineError, check_size, require_finite

MAX_N = 4096             # samples in a 1D signal
MAX_DFT = 1024           # explicit O(N^2) DFT matrix / FFT length
MAX_HARMONICS = 200      # Fourier series harmonics
MAX_QUAD = 20_001        # quadrature nodes
MAX_FREQS = 1_001        # frequencies evaluated in a transform / response
MAX_TAPS = 255           # FIR length
MAX_POLY_DEG = 10        # transfer-function degree
MAX_COMPONENTS = 8       # sinusoids in a sampling demo
MAX_FRAMES = 512         # STFT frames
GIBBS_LIMIT = float(mpmath.si(mpmath.pi) / mpmath.pi - 0.5)  # (Si(pi)/pi - 1/2) ~ 0.0894899


# ----------------------------------------------------------------------------- helpers


def _signal(x: Any, *, max_len: int = MAX_N, name: str = "signal", allow_complex: bool = True) -> np.ndarray:
    arr = np.asarray(x)
    if arr.dtype == object:
        raise EngineError(f"{name} must be numeric")
    arr = arr.astype(complex if (allow_complex and np.iscomplexobj(arr)) else float).reshape(-1)
    if arr.size < 1 or arr.size > max_len:
        raise EngineError(f"{name} must have 1 to {max_len} samples")
    if not np.all(np.isfinite(arr)):
        raise EngineError(f"{name} contains non-finite values")
    return arr


def _positive(value: Any, name: str) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError) as exc:
        raise EngineError(f"{name} must be a number") from exc
    if not math.isfinite(v) or v <= 0:
        raise EngineError(f"{name} must be a positive finite number")
    return v


def _finite(value: Any, name: str) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError) as exc:
        raise EngineError(f"{name} must be a number") from exc
    if not math.isfinite(v):
        raise EngineError(f"{name} must be finite")
    return v


def _compile(source: str, var: str):
    if not isinstance(source, str) or not source.strip():
        raise EngineError("expression must be a non-empty string")
    try:
        fn = compile_expr(source, (var,))
    except ExprError as exc:
        raise EngineError(str(exc)) from exc

    def call(values: np.ndarray) -> np.ndarray:
        out = fn(**{var: values})
        if not np.all(np.isfinite(out)):
            raise EngineError(f"{source!r} is not finite on the sampled domain")
        return out

    return call


def _is_pow2(n: int) -> bool:
    return n >= 1 and (n & (n - 1)) == 0


def _trapezoid(y: np.ndarray, x: np.ndarray) -> Any:
    dx = np.diff(x)
    return np.sum(0.5 * (y[..., 1:] + y[..., :-1]) * dx, axis=-1)


# ----------------------------------------------------------------------------- Fourier series


@dataclass
class FourierCoefficients:
    period: float
    start: float
    omega0: float
    a0: float                      # series uses a0/2
    a: np.ndarray                  # a[n-1] = a_n, n = 1..N
    b: np.ndarray
    method: str

    @property
    def n_harmonics(self) -> int:
        return int(self.a.size)

    def complex_coefficients(self) -> dict[int, complex]:
        """c_n for n = -N..N with c_n = (a_n - i b_n)/2, c_-n = conj(c_n) for real f."""
        out = {0: complex(self.a0 / 2.0)}
        for n in range(1, self.n_harmonics + 1):
            c = complex(self.a[n - 1], -self.b[n - 1]) / 2.0
            out[n] = c
            out[-n] = c.conjugate()
        return out


def fourier_coefficients(expr: str, *, period: float = 2 * math.pi, n_harmonics: int = 10,
                         var: str = "x", start: float | None = None, n_grid: int = 4096) -> FourierCoefficients:
    """a_n, b_n of a P-periodic function over [start, start+P] by the midpoint rule.

    The midpoint rule on a full period is spectrally accurate for smooth periodic functions
    and O(h^2) for piecewise-smooth ones whose jumps lie on grid edges.
    """
    p = _positive(period, "period")
    check_size(n_harmonics, MAX_HARMONICS, "n_harmonics")
    check_size(n_grid, MAX_QUAD, "n_grid")
    if n_grid < 4 * n_harmonics:
        raise EngineError("n_grid must be at least 4 * n_harmonics to resolve the highest harmonic")
    s = -p / 2.0 if start is None else _finite(start, "start")
    fn = _compile(expr, var)
    h = p / n_grid
    xs = s + (np.arange(n_grid) + 0.5) * h
    ys = fn(xs)
    w0 = 2.0 * math.pi / p
    n = np.arange(1, n_harmonics + 1)[:, None]
    a = (2.0 / p) * np.sum(ys * np.cos(n * w0 * xs), axis=1) * h
    b = (2.0 / p) * np.sum(ys * np.sin(n * w0 * xs), axis=1) * h
    a0 = (2.0 / p) * float(np.sum(ys)) * h
    return FourierCoefficients(p, s, w0, a0, a, b, f"midpoint rule, {n_grid} nodes")


def fourier_partial_sum(coeffs: FourierCoefficients, x: Any, n_terms: int | None = None) -> np.ndarray:
    """S_N(x) = a0/2 + sum_{n<=N} a_n cos(n w0 x) + b_n sin(n w0 x)."""
    xs = _signal(x, max_len=MAX_N * 4, name="x", allow_complex=False)
    n_max = coeffs.n_harmonics if n_terms is None else n_terms
    if type(n_max) is not int or not 0 <= n_max <= coeffs.n_harmonics:
        raise EngineError(f"n_terms must be an integer in [0, {coeffs.n_harmonics}]")
    total = np.full_like(xs, coeffs.a0 / 2.0)
    for k in range(1, n_max + 1):
        total += coeffs.a[k - 1] * np.cos(k * coeffs.omega0 * xs) + coeffs.b[k - 1] * np.sin(k * coeffs.omega0 * xs)
    return total


def fourier_partial_sums(expr: str, *, period: float = 2 * math.pi, orders: Sequence[int] = (1, 3, 5, 9),
                         var: str = "x", n_points: int = 401, start: float | None = None) -> dict:
    """Samples of f and of S_N for each N in ``orders`` over one period, with RMS errors."""
    if not orders or len(orders) > 12:
        raise EngineError("orders must list 1 to 12 harmonic counts")
    n_top = max(orders)
    check_size(n_points, MAX_N, "n_points")
    coeffs = fourier_coefficients(expr, period=period, n_harmonics=n_top, var=var, start=start,
                                  n_grid=max(4096, 8 * n_top))
    xs = np.linspace(coeffs.start, coeffs.start + coeffs.period, n_points)
    f = _compile(expr, var)(xs)
    sums, errors = {}, {}
    for n in orders:
        if type(n) is not int or n < 0:
            raise EngineError("orders must be non-negative integers")
        s = fourier_partial_sum(coeffs, xs, n)
        sums[n] = s
        errors[n] = float(np.sqrt(np.mean((s - f) ** 2)))
    return {"x": xs, "f": f, "partial_sums": sums, "rms_error": errors, "coefficients": coeffs}


def fourier_partial_sum_expression(expr: str, *, period: float = 2 * math.pi, n_harmonics: int = 5,
                                   var: str = "x") -> str:
    """Renderable partial-sum expression string (shared projection in ``studio.ai.math_truth``)."""
    _positive(period, "period")
    check_size(n_harmonics, 40, "n_harmonics")
    _compile(expr, var)
    try:
        return str(fourier_partial_sum_terms(expr, float(period), n_harmonics, var)["expr"])
    except (ExprError, ValueError) as exc:
        raise EngineError(str(exc)) from exc


_WAVE_EXPRESSIONS = {
    "square": "{A}*sign(sin({w}*{v}))",
    "sawtooth": "{A}*2/{P}*(mod({v} + {P}/2, {P}) - {P}/2)",
    "triangle": "{A}*(1 - 4*abs(mod({v} + {P}/2, {P}) - {P}/2)/{P})",
}


def standard_wave(kind: str, *, n_harmonics: int = 10, amplitude: float = 1.0,
                  period: float = 2 * math.pi, var: str = "x") -> dict:
    """Closed-form coefficients of the zero-mean square, sawtooth and triangle waves.

    square:   A sign(sin w0 x)                         b_n = 4A/(n pi), n odd
    sawtooth: A * x/(P/2) on (-P/2, P/2), repeated      b_n = 2A(-1)^{n+1}/(n pi)
    triangle: A (1 - 4|x|/P) on [-P/2, P/2], repeated   a_n = 8A/(n^2 pi^2), n odd
    """
    if kind not in _WAVE_EXPRESSIONS:
        raise EngineError(f"kind must be one of {sorted(_WAVE_EXPRESSIONS)}")
    amp = _finite(amplitude, "amplitude")
    p = _positive(period, "period")
    check_size(n_harmonics, MAX_HARMONICS, "n_harmonics")
    n = np.arange(1, n_harmonics + 1, dtype=float)
    odd = (np.arange(1, n_harmonics + 1) % 2) == 1
    a = np.zeros(n_harmonics)
    b = np.zeros(n_harmonics)
    if kind == "square":
        b[odd] = 4 * amp / (n[odd] * math.pi)
    elif kind == "sawtooth":
        b = 2 * amp * (-1.0) ** (n + 1) / (n * math.pi)
    else:
        a[odd] = 8 * amp / (n[odd] ** 2 * math.pi ** 2)
    coeffs = FourierCoefficients(p, -p / 2, 2 * math.pi / p, 0.0, a, b, "closed form")
    expression = _WAVE_EXPRESSIONS[kind].format(A=repr(amp), w=repr(2 * math.pi / p), P=repr(p), v=var)
    return {"kind": kind, "coefficients": coeffs, "expression": expression}


def gibbs_overshoot(orders: Sequence[int] = (5, 11, 21, 51, 101), *, amplitude: float = 1.0) -> dict:
    """Peak overshoot of the square-wave partial sum next to the jump, as a fraction of the jump.

    For S_N = (4A/pi) sum_{odd k<=N} sin(kx)/k the first maximum sits near x = pi/(N+1); the
    overshoot fraction tends to Si(pi)/pi - 1/2 ~ 0.0895 and does NOT vanish as N grows.
    """
    amp = _positive(amplitude, "amplitude")
    if not orders or len(orders) > 12:
        raise EngineError("orders must list 1 to 12 harmonic counts")
    rows = []
    for n_max in orders:
        if type(n_max) is not int or not 1 <= n_max <= 2 * MAX_HARMONICS:
            raise EngineError(f"each order must be an integer in [1, {2 * MAX_HARMONICS}]")
        ks = np.arange(1, n_max + 1, 2, dtype=float)
        xs = np.linspace(1e-6, 3 * math.pi / (n_max + 1), 3001)
        s = (4 * amp / math.pi) * np.sum(np.sin(ks[:, None] * xs) / ks[:, None], axis=0)
        i = int(np.argmax(s))
        if 0 < i < xs.size - 1:  # parabolic refinement of the discrete maximum
            y0, y1, y2 = s[i - 1], s[i], s[i + 1]
            den = y0 - 2 * y1 + y2
            shift = 0.5 * (y0 - y2) / den if den != 0 else 0.0
            x_peak = xs[i] + shift * (xs[1] - xs[0])
            peak = float((4 * amp / math.pi) * np.sum(np.sin(ks * x_peak) / ks))
        else:
            x_peak, peak = xs[i], float(s[i])
        rows.append({"n_max": n_max, "x_peak": float(x_peak), "peak": peak,
                     "overshoot_fraction": (peak - amp) / (2 * amp)})
    return {"rows": rows, "limit_fraction": GIBBS_LIMIT,
            "note": "overshoot narrows toward the jump but its height tends to ~8.95% of the jump"}


# ----------------------------------------------------------------------------- continuous FT


def continuous_fourier_transform(expr: str, freqs: Any, *, window: tuple[float, float] = (-10.0, 10.0),
                                 var: str = "t", n_grid: int = 8001) -> dict:
    """X(f) = int_window x(t) e^{-i 2 pi f t} dt by the composite trapezoid rule.

    Only valid when x(t) is negligible outside ``window`` (pulses); the window truncation is
    part of the answer, not hidden.
    """
    t0, t1 = _finite(window[0], "window start"), _finite(window[1], "window end")
    if t1 <= t0:
        raise EngineError("window must satisfy start < end")
    check_size(n_grid, MAX_QUAD, "n_grid")
    if n_grid < 16:
        raise EngineError("n_grid must be at least 16")
    fs = _signal(freqs, max_len=MAX_FREQS, name="freqs", allow_complex=False)
    t = np.linspace(t0, t1, n_grid)
    x = _compile(expr, var)(t)
    dt = t[1] - t[0]
    if float(np.max(np.abs(fs))) * dt > 0.25:
        raise EngineError("frequency too high for the quadrature grid (need |f| * dt <= 0.25)")
    kernel = np.exp(-2j * math.pi * fs[:, None] * t[None, :])
    X = _trapezoid(x[None, :] * kernel, t)
    edge = max(abs(float(x[0])), abs(float(x[-1])))
    return {"freqs": fs, "X": X, "magnitude": np.abs(X), "phase": np.angle(X),
            "t": t, "x": x, "edge_value": edge, "method": f"trapezoid, {n_grid} nodes on [{t0}, {t1}]"}


# ----------------------------------------------------------------------------- DFT / FFT


def dft_matrix(n: int) -> np.ndarray:
    """W[k, m] = exp(-2 pi i k m / n)."""
    check_size(n, MAX_DFT, "n")
    k = np.arange(n)
    return np.exp(-2j * math.pi * np.outer(k, k) / n)


def dft(x: Any) -> np.ndarray:
    """Explicit O(N^2) DFT X = W x."""
    a = _signal(x, max_len=MAX_DFT)
    return dft_matrix(a.size) @ a


def idft(X: Any) -> np.ndarray:
    a = _signal(X, max_len=MAX_DFT, name="spectrum")
    return np.conj(dft_matrix(a.size)) @ a / a.size


@dataclass
class FFTResult:
    spectrum: np.ndarray
    bit_reversed_order: np.ndarray
    stages: list[np.ndarray] = field(default_factory=list)      # array after bit reversal, then after each stage
    butterflies: list[dict] = field(default_factory=list)       # per stage: top/bottom indices and twiddle exponents


def _bit_reverse_indices(n: int) -> np.ndarray:
    bits = n.bit_length() - 1
    idx = np.arange(n)
    rev = np.zeros(n, dtype=int)
    for b in range(bits):
        rev |= ((idx >> b) & 1) << (bits - 1 - b)
    return rev


def fft_radix2(x: Any, *, record: bool = True) -> FFTResult:
    """Iterative decimation-in-time radix-2 Cooley-Tukey FFT recording each butterfly stage."""
    a = _signal(x, max_len=MAX_DFT).astype(complex)
    n = a.size
    if not _is_pow2(n):
        raise EngineError(f"radix-2 FFT needs a power-of-two length (got {n})")
    rev = _bit_reverse_indices(n)
    a = a[rev]
    result = FFTResult(a, rev)
    if record:
        result.stages.append(a.copy())
    size = 2
    while size <= n:
        half = size // 2
        k = np.arange(half)
        tw = np.exp(-2j * math.pi * k / size)
        starts = np.arange(0, n, size)[:, None]
        top = (starts + k[None, :]).reshape(-1)
        bot = top + half
        twk = np.tile(tw, n // size)
        t = a[bot] * twk
        u = a[top].copy()
        a[top] = u + t
        a[bot] = u - t
        if record:
            result.stages.append(a.copy())
            result.butterflies.append({"size": size, "top": top, "bottom": bot,
                                       "twiddle_exponent": np.tile(k, n // size)})  # W_size^k
        size *= 2
    result.spectrum = a
    return result


def _transform(x: np.ndarray) -> np.ndarray:
    return fft_radix2(x, record=False).spectrum if _is_pow2(x.size) else dft(x)


def _inverse_transform(X: np.ndarray) -> np.ndarray:
    return np.conj(_transform(np.conj(X))) / X.size


def frequency_bins(n: int, fs: float, *, one_sided: bool = True) -> np.ndarray:
    check_size(n, MAX_N, "n")
    rate = _positive(fs, "fs")
    if one_sided:
        return np.arange(n // 2 + 1) * rate / n
    k = np.arange(n)
    return np.where(k <= (n - 1) // 2, k, k - n) * rate / n


def spectrum(x: Any, fs: float = 1.0) -> dict:
    """One-sided amplitude/phase spectrum of a real signal (amplitude of each sinusoid)."""
    a = _signal(x, max_len=MAX_DFT, allow_complex=False)
    n = a.size
    X = _transform(a)
    k = n // 2 + 1
    amp = np.abs(X[:k]) / n
    amp[1:] *= 2.0
    if n % 2 == 0 and n > 1:
        amp[-1] /= 2.0
    phase = np.angle(X[:k])
    phase[np.abs(X[:k]) < 1e-9 * max(1.0, float(np.max(np.abs(X))))] = 0.0
    return {"freqs": frequency_bins(n, fs), "X": X, "amplitude": amp, "magnitude": np.abs(X[:k]),
            "phase": phase, "method": "radix-2 FFT" if _is_pow2(n) else "explicit DFT"}


def harmonic_decomposition(x: Any, fs: float = 1.0, *, top_k: int = 3, min_rel_height: float = 0.12) -> dict:
    """Top-k spectral peaks (frequency, amplitude, phase) using the shared peak detector."""
    check_size(top_k, 32, "top_k")
    spec = spectrum(x, fs)
    peaks = find_spectral_peaks(spec["freqs"], spec["amplitude"], min_rel_height=min_rel_height)
    peaks.sort(key=lambda p: p["amplitude"], reverse=True)
    comps = []
    for p in peaks[:top_k]:
        i = int(np.argmin(np.abs(spec["freqs"] - p["freq"])))
        comps.append({"bin": i, "freq": float(spec["freqs"][i]), "amplitude": float(spec["amplitude"][i]),
                      "phase": float(spec["phase"][i])})
    return {"components": comps, "spectrum": spec}


def parseval_energy(x: Any) -> dict:
    """sum |x[n]|^2 = (1/N) sum |X[k]|^2."""
    a = _signal(x, max_len=MAX_DFT)
    X = _transform(a)
    et = float(np.sum(np.abs(a) ** 2))
    ef = float(np.sum(np.abs(X) ** 2) / a.size)
    return {"time_energy": et, "frequency_energy": ef, "relative_error": abs(et - ef) / max(et, 1e-300)}


# ----------------------------------------------------------------------------- convolution


def _slice_mode(full: np.ndarray, m: int, n: int, mode: str) -> tuple[np.ndarray, int]:
    if mode == "full":
        return full, 0
    if mode == "same":
        s = (min(m, n) - 1) // 2
        return full[s:s + max(m, n)], s
    if mode == "valid":
        s = min(m, n) - 1
        return full[s:max(m, n)], s
    raise EngineError("mode must be 'full', 'same' or 'valid'")


def convolve(x: Any, h: Any, mode: str = "full") -> np.ndarray:
    """Linear convolution y[n] = sum_k x[k] h[n-k] by direct shift-and-add."""
    a, b = _signal(x, name="x"), _signal(h, name="h")
    if mode not in ("full", "same", "valid"):
        raise EngineError("mode must be 'full', 'same' or 'valid'")
    dtype = complex if (np.iscomplexobj(a) or np.iscomplexobj(b)) else float
    full = np.zeros(a.size + b.size - 1, dtype=dtype)
    short, long_ = (a, b) if a.size <= b.size else (b, a)
    for k, coef in enumerate(short):
        full[k:k + long_.size] += coef * long_
    return _slice_mode(full, a.size, b.size, mode)[0]


def cross_correlate(x: Any, y: Any, mode: str = "full") -> dict:
    """r[k] = sum_n x[n+k] conj(y[n]) (numpy.correlate convention), with the lag of each output."""
    a, b = _signal(x, name="x"), _signal(y, name="y")
    full = convolve(a, np.conj(b[::-1]), "full")
    vals, s = _slice_mode(full, a.size, b.size, mode)
    lags = np.arange(s, s + vals.size) - (b.size - 1)
    return {"values": vals, "lags": lags, "peak_lag": int(lags[int(np.argmax(np.abs(vals)))])}


def circular_convolution(x: Any, h: Any, n: int | None = None) -> dict:
    """Circular convolution via the convolution theorem (DFT product) and by the direct modular sum."""
    a, b = _signal(x, max_len=MAX_DFT, name="x"), _signal(h, max_len=MAX_DFT, name="h")
    size = max(a.size, b.size) if n is None else n
    check_size(size, MAX_DFT, "n")
    if size < max(a.size, b.size):
        raise EngineError("n must be at least the longer input length")
    xa = np.zeros(size, complex); xa[:a.size] = a
    hb = np.zeros(size, complex); hb[:b.size] = b
    X, H = _transform(xa), _transform(hb)
    via = _inverse_transform(X * H)
    m = np.arange(size)
    direct = np.array([np.sum(xa * hb[(k - m) % size]) for k in range(size)])
    if not (np.iscomplexobj(x) or np.iscomplexobj(h)):
        via, direct = via.real, direct.real
    return {"via_dft": via, "direct": direct, "X": X, "H": H,
            "max_difference": float(np.max(np.abs(via - direct)))}


# ----------------------------------------------------------------------------- sampling


def _components(components: Any) -> list[tuple[float, float, float]]:
    if not isinstance(components, (list, tuple)) or not 1 <= len(components) <= MAX_COMPONENTS:
        raise EngineError(f"components must list 1 to {MAX_COMPONENTS} (amplitude, freq_hz, phase) triples")
    out = []
    for c in components:
        if not isinstance(c, (list, tuple)) or len(c) not in (2, 3):
            raise EngineError("each component is (amplitude, freq_hz[, phase_rad])")
        amp, f = _finite(c[0], "amplitude"), _finite(c[1], "frequency")
        if f < 0:
            raise EngineError("frequencies must be non-negative")
        out.append((amp, f, _finite(c[2], "phase") if len(c) == 3 else 0.0))
    return out


def sum_of_sinusoids(components: Any, t: Any) -> np.ndarray:
    ts = _signal(t, max_len=MAX_N * 4, name="t", allow_complex=False)
    return sum(a * np.cos(2 * math.pi * f * ts + ph) for a, f, ph in _components(components))


def alias_frequency(f: float, fs: float) -> float:
    """Apparent frequency of a sampled cosine: |f - fs * round(f / fs)| in [0, fs/2]."""
    freq = _finite(f, "f")
    rate = _positive(fs, "fs")
    return abs(abs(freq) - rate * round(abs(freq) / rate))


def sinc_reconstruct(samples: Any, fs: float, t: Any, *, t_start: float = 0.0) -> np.ndarray:
    """Whittaker-Shannon interpolation x(t) = sum_n x[n] sinc((t - t_n) fs) over the finite record."""
    xs = _signal(samples, allow_complex=False, name="samples")
    rate = _positive(fs, "fs")
    ts = _signal(t, max_len=MAX_N, name="t", allow_complex=False)
    if xs.size * ts.size > 4_000_000:
        raise EngineError("reconstruction too large (samples * evaluation points > 4e6)")
    tn = _finite(t_start, "t_start") + np.arange(xs.size) / rate
    return np.sinc((ts[:, None] - tn[None, :]) * rate) @ xs


def sampling_demo(components: Any, fs: float, *, duration: float = 4.0, n_eval: int = 401) -> dict:
    """Sample a sum of cosines at fs, report alias frequencies and the interior reconstruction error.

    The truncated sinc series is only trusted away from the record edges, so errors are
    measured on the middle half of the record.
    """
    comps = _components(components)
    rate = _positive(fs, "fs")
    dur = _positive(duration, "duration")
    n = int(math.floor(dur * rate))
    check_size(n, MAX_N, "number of samples (duration * fs)")
    check_size(n_eval, MAX_N, "n_eval")
    tn = np.arange(n) / rate
    xn = sum_of_sinusoids(comps, tn)
    te = np.linspace(0.25 * dur, 0.75 * dur, n_eval)
    rec = sinc_reconstruct(xn, rate, te)
    true = sum_of_sinusoids(comps, te)
    fmax = max(f for _, f, _ in comps)
    return {"t_samples": tn, "samples": xn, "t_eval": te, "reconstruction": rec, "true": true,
            "max_error": float(np.max(np.abs(rec - true))),
            "rms_error": float(np.sqrt(np.mean((rec - true) ** 2))),
            "nyquist_rate": 2 * fmax, "nyquist_satisfied": rate > 2 * fmax,
            "aliases": [{"freq": f, "alias": alias_frequency(f, rate), "aliased": alias_frequency(f, rate) != f}
                        for _, f, _ in comps]}


# ----------------------------------------------------------------------------- FIR / IIR filters


def window(kind: str, n: int) -> np.ndarray:
    check_size(n, MAX_TAPS, "window length")
    if n == 1:
        return np.ones(1)
    m = np.arange(n)
    if kind == "hamming":
        return 0.54 - 0.46 * np.cos(2 * math.pi * m / (n - 1))
    if kind == "hann":
        return 0.5 - 0.5 * np.cos(2 * math.pi * m / (n - 1))
    if kind == "rectangular":
        return np.ones(n)
    raise EngineError("window must be 'hamming', 'hann' or 'rectangular'")


def _lowpass_taps(num_taps: int, fc: float, fs: float, win: np.ndarray) -> np.ndarray:
    m = np.arange(num_taps) - (num_taps - 1) / 2.0
    h = 2 * fc / fs * np.sinc(2 * fc / fs * m) * win
    return h / np.sum(h)


def fir_design(num_taps: int, cutoff: float | Sequence[float], fs: float, *, kind: str = "lowpass",
               window_kind: str = "hamming") -> dict:
    """Windowed-sinc linear-phase FIR. High-pass by spectral inversion (odd length); band-pass
    as the difference of two low-passes, normalized to unit gain at the band centre."""
    check_size(num_taps, MAX_TAPS, "num_taps")
    if num_taps % 2 == 0:
        raise EngineError("num_taps must be odd (type-I linear phase)")
    rate = _positive(fs, "fs")
    win = window(window_kind, num_taps)
    nyq = rate / 2
    if kind in ("lowpass", "highpass"):
        fc = _positive(cutoff, "cutoff")
        if fc >= nyq:
            raise EngineError("cutoff must be below fs/2")
        h = _lowpass_taps(num_taps, fc, rate, win)
        if kind == "highpass":
            h = -h
            h[(num_taps - 1) // 2] += 1.0
        edges = [fc]
    elif kind == "bandpass":
        if not isinstance(cutoff, (list, tuple)) or len(cutoff) != 2:
            raise EngineError("band-pass needs cutoff=(f_low, f_high)")
        f1, f2 = _positive(cutoff[0], "f_low"), _positive(cutoff[1], "f_high")
        if not f1 < f2 < nyq:
            raise EngineError("band-pass needs 0 < f_low < f_high < fs/2")
        h = _lowpass_taps(num_taps, f2, rate, win) - _lowpass_taps(num_taps, f1, rate, win)
        wc = 2 * math.pi * (f1 + f2) / 2 / rate
        h = h / abs(np.sum(h * np.exp(-1j * wc * np.arange(num_taps))))
        edges = [f1, f2]
    else:
        raise EngineError("kind must be 'lowpass', 'highpass' or 'bandpass'")
    return {"taps": h, "kind": kind, "cutoff_hz": edges, "fs": rate, "window": window_kind,
            "group_delay_samples": (num_taps - 1) / 2}


def frequency_response(b: Any, a: Any = (1.0,), *, n_points: int = 512, fs: float | None = None) -> dict:
    """H(e^{jw}) = sum b_k e^{-jwk} / sum a_k e^{-jwk} on w in [0, pi]."""
    bb = _signal(b, max_len=MAX_N, name="b")
    aa = _signal(a, max_len=MAX_TAPS, name="a")
    if aa[0] == 0:
        raise EngineError("a[0] must be non-zero")
    check_size(n_points, MAX_N, "n_points")
    w = np.linspace(0, math.pi, n_points)
    num = np.exp(-1j * np.outer(w, np.arange(bb.size))) @ bb
    den = np.exp(-1j * np.outer(w, np.arange(aa.size))) @ aa
    if np.any(np.abs(den) < 1e-14):
        raise EngineError("denominator vanishes on the unit circle (pole on |z| = 1)")
    H = num / den
    mag = np.abs(H)
    out = {"w": w, "H": H, "magnitude": mag, "magnitude_db": 20 * np.log10(np.maximum(mag, 1e-12)),
           "phase": np.unwrap(np.angle(H))}
    if fs is not None:
        out["freqs_hz"] = w * _positive(fs, "fs") / (2 * math.pi)
    return out


def apply_filter(b: Any, a: Any, x: Any) -> np.ndarray:
    """Difference equation a0 y[n] = sum_k b_k x[n-k] - sum_{k>=1} a_k y[n-k] (direct form I)."""
    bb = _signal(b, max_len=MAX_N, name="b", allow_complex=False)
    aa = _signal(a, max_len=MAX_TAPS, name="a", allow_complex=False)
    xs = _signal(x, allow_complex=False, name="x")
    if aa[0] == 0:
        raise EngineError("a[0] must be non-zero")
    y = np.zeros(xs.size)
    for n in range(xs.size):
        kb = min(bb.size, n + 1)
        acc = float(bb[:kb] @ xs[n - np.arange(kb)])
        ka = min(aa.size, n + 1)
        if ka > 1:
            acc -= float(aa[1:ka] @ y[n - np.arange(1, ka)])
        y[n] = acc / aa[0]
    require_finite(y, "filter output")
    return y


def first_order_lowpass(cutoff: float, fs: float) -> dict:
    """y[n] = y[n-1] + alpha (x[n] - y[n-1]),  alpha = 1 - exp(-2 pi fc / fs)  (pole at 1 - alpha)."""
    fc, rate = _positive(cutoff, "cutoff"), _positive(fs, "fs")
    if fc >= rate / 2:
        raise EngineError("cutoff must be below fs/2")
    alpha = 1 - math.exp(-2 * math.pi * fc / rate)
    return {"b": np.array([alpha]), "a": np.array([1.0, -(1 - alpha)]), "alpha": alpha,
            "pole": 1 - alpha, "time_constant_s": 1 / (2 * math.pi * fc)}


# ----------------------------------------------------------------------------- Laplace


_T = sp.Symbol("t", positive=True)
_S = sp.Symbol("s")
_Z = sp.Symbol("z")
_NN = sp.Symbol("n", integer=True, nonnegative=True)


def _sympy_of(expr: str, var: str, target: sp.Symbol) -> sp.Expr:
    if not isinstance(expr, str) or not expr.strip() or len(expr) > 400:
        raise EngineError("expression must be a non-empty string of at most 400 characters")
    try:
        f = ast_to_sympy(expr, var)
    except (ValueError, SyntaxError, TypeError) as exc:
        raise EngineError(f"cannot parse {expr!r}: {exc}") from exc
    return f.subs({s: target for s in f.free_symbols if s.name == var})


def laplace_transform(expr: str, *, var: str = "t") -> dict:
    """F(s) = int_0^inf f(t) e^{-st} dt (one-sided; f is taken as f(t) u(t))."""
    f = _sympy_of(expr, var, _T)
    try:
        F, abscissa, _cond = sp.laplace_transform(f, _T, _S)
    except Exception as exc:  # sympy raises assorted errors for unsupported inputs
        raise EngineError(f"no closed-form Laplace transform for {expr!r}: {exc}") from exc
    if F.has(sp.LaplaceTransform):
        raise EngineError(f"no closed-form Laplace transform for {expr!r}")
    F = sp.simplify(F)
    return {"F": F, "expression": str(F), "latex": sp.latex(F),
            "convergence_abscissa": float(abscissa) if abscissa.is_number else str(abscissa),
            "region": f"Re(s) > {abscissa}"}


def inverse_laplace(expr: str, *, var: str = "s") -> dict:
    """f(t) for t > 0 from a rational F(s) by partial fractions + table inversion."""
    F = _sympy_of(expr, var, _S)
    if not F.is_rational_function(_S):
        raise EngineError("inverse Laplace is supported for rational F(s) only")
    num, den = sp.fraction(sp.together(F))
    if sp.degree(den, _S) > MAX_POLY_DEG:
        raise EngineError(f"denominator degree exceeds {MAX_POLY_DEG}")
    if sp.degree(num, _S) >= sp.degree(den, _S):
        raise EngineError("F(s) must be strictly proper (deg num < deg den) for an ordinary function f(t)")
    parts = sp.apart(F, _S)
    terms = sp.Add.make_args(parts)
    f = sp.Integer(0)
    for term in terms:
        g = sp.inverse_laplace_transform(term, _S, _T)
        if g.has(sp.InverseLaplaceTransform):
            raise EngineError(f"cannot invert term {term}")
        f += g
    f = sp.simplify(f.subs(sp.Heaviside(_T), 1))
    return {"f": f, "expression": str(f), "latex": sp.latex(f), "partial_fractions": [str(t) for t in terms]}


def _poly(c: Any, name: str) -> np.ndarray:
    arr = _signal(c, max_len=MAX_POLY_DEG + 1, name=name, allow_complex=False)
    nz = np.flatnonzero(arr)
    if nz.size == 0:
        raise EngineError(f"{name} must not be identically zero")
    return arr[nz[0]:]


def transfer_function(num: Any, den: Any, *, tol: float = 1e-9) -> dict:
    """Poles, zeros, gain and stability of H(s) = num(s)/den(s) (coefficients highest power first)."""
    b, a = _poly(num, "numerator"), _poly(den, "denominator")
    if b.size > a.size:
        raise EngineError("H(s) must be proper (deg num <= deg den)")
    if a.size < 2:
        raise EngineError("denominator must have degree >= 1")
    poles = np.roots(a)
    zeros = np.roots(b) if b.size > 1 else np.zeros(0, complex)
    re = poles.real
    if np.all(re < -tol):
        verdict = "stable"
    elif np.any(re > tol):
        verdict = "unstable"
    else:
        on_axis = poles[np.abs(re) <= tol]
        repeated = any(np.sum(np.abs(on_axis - p) < 1e-6) > 1 for p in on_axis)
        verdict = "unstable" if repeated else "marginally stable"
    dc = float(b[-1] / a[-1]) if abs(a[-1]) > tol else None
    return {"poles": poles, "zeros": zeros, "gain": float(b[0] / a[0]), "stability": verdict,
            "stable": verdict == "stable", "dc_gain": dc, "order": a.size - 1, "num": b, "den": a}


def _expm(m: np.ndarray) -> np.ndarray:
    """Matrix exponential by scaling and squaring of a degree-20 Taylor series."""
    norm = float(np.max(np.sum(np.abs(m), axis=1))) if m.size else 0.0
    s = max(0, int(math.ceil(math.log2(norm))) + 1) if norm > 0.5 else 0
    a = m / (2 ** s)
    term = np.eye(m.shape[0])
    total = term.copy()
    for k in range(1, 21):
        term = term @ a / k
        total = total + term
    for _ in range(s):
        total = total @ total
    return total


def _state_space(b: np.ndarray, a: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Controllable canonical form of a proper H(s)."""
    an = a / a[0]
    n = an.size - 1
    bn = np.concatenate([np.zeros(n + 1 - b.size), b]) / a[0]
    d = float(bn[0])
    beta = bn[1:] - an[1:] * d              # beta_1..beta_n
    A = np.zeros((n, n))
    if n > 1:
        A[:-1, 1:] = np.eye(n - 1)
    A[-1, :] = -an[1:][::-1]
    B = np.zeros(n); B[-1] = 1.0
    C = beta[::-1].copy()
    return A, B, C, d


def time_response(num: Any, den: Any, *, kind: str = "step", t_end: float = 10.0, n_points: int = 401) -> dict:
    """Step or impulse response by exact zero-order-hold discretization of the state-space model."""
    tf = transfer_function(num, den)
    if kind not in ("step", "impulse"):
        raise EngineError("kind must be 'step' or 'impulse'")
    te = _positive(t_end, "t_end")
    check_size(n_points, MAX_N, "n_points")
    if n_points < 2:
        raise EngineError("n_points must be at least 2")
    A, B, C, d = _state_space(tf["num"], tf["den"])
    n = A.shape[0]
    t = np.linspace(0, te, n_points)
    dt = t[1] - t[0]
    aug = np.zeros((n + 1, n + 1))
    aug[:n, :n] = A
    aug[:n, n] = B
    e = _expm(aug * dt)
    phi, gamma = e[:n, :n], e[:n, n]
    y = np.zeros(n_points)
    x = np.zeros(n) if kind == "step" else B.copy()
    for k in range(n_points):
        y[k] = C @ x + (d if kind == "step" else 0.0)
        x = phi @ x + (gamma if kind == "step" else 0.0)
    require_finite(y, "time response")
    out = {"t": t, "y": y, "kind": kind, "stability": tf["stability"], "poles": tf["poles"]}
    if kind == "impulse":
        out["impulse_weight"] = d  # H(s) = d + strictly proper part: d * delta(t) is not sampled
    if kind == "step" and tf["stable"]:
        out["final_value"] = tf["dc_gain"]
    return out


def bode(num: Any, den: Any, *, w_min: float = 0.01, w_max: float = 100.0, n_points: int = 200) -> dict:
    """|H(jw)| in dB and unwrapped phase in degrees on a log-spaced grid."""
    tf = transfer_function(num, den)
    lo, hi = _positive(w_min, "w_min"), _positive(w_max, "w_max")
    if hi <= lo:
        raise EngineError("w_max must exceed w_min")
    check_size(n_points, MAX_FREQS, "n_points")
    w = np.logspace(math.log10(lo), math.log10(hi), n_points)
    H = np.polyval(tf["num"], 1j * w) / np.polyval(tf["den"], 1j * w)
    return {"w": w, "H": H, "magnitude_db": 20 * np.log10(np.maximum(np.abs(H), 1e-300)),
            "phase_deg": np.degrees(np.unwrap(np.angle(H)))}


# ----------------------------------------------------------------------------- Z-transform


def z_transform_sequence(x: Any, z: Any) -> dict:
    """X(z) = sum_{n=0}^{N-1} x[n] z^{-n} for a finite causal sequence (converges for z != 0)."""
    seq = _signal(x, max_len=64, name="sequence", allow_complex=False)
    zz = _signal(z, max_len=MAX_FREQS, name="z")
    if np.any(zz == 0):
        raise EngineError("X(z) of a causal finite sequence is undefined at z = 0 when N > 1")
    vals = np.array([np.sum(seq * zv ** (-np.arange(seq.size, dtype=float))) for zv in zz])
    expr = sum((sp.nsimplify(float(v)) * _Z ** (-k) for k, v in enumerate(seq) if v != 0), sp.Integer(0))
    return {"values": vals, "expression": str(expr), "latex": sp.latex(expr)}


def z_transform(expr: str, *, var: str = "n") -> dict:
    """Symbolic one-sided Z-transform X(z) = sum_{n>=0} x[n] z^{-n} with its convergence condition."""
    f = sp.nsimplify(_sympy_of(expr, var, _NN), rational=True)  # 0.5**n -> (1/2)**n so the sum closes
    try:
        X = sp.summation(f * _Z ** (-_NN), (_NN, 0, sp.oo))
    except Exception as exc:
        raise EngineError(f"cannot sum the Z-transform of {expr!r}: {exc}") from exc
    cond = "all z with the series convergent"
    X = sp.piecewise_fold(X)
    if isinstance(X, sp.Piecewise):
        X, cond = X.args[0].expr, str(X.args[0].cond)
    if X.has(sp.Sum):
        raise EngineError(f"no closed-form Z-transform for {expr!r}")
    X = sp.simplify(X)
    return {"X": X, "expression": str(X), "latex": sp.latex(X), "convergence": cond}


def discrete_system(b: Any, a: Any = (1.0,), *, tol: float = 1e-9) -> dict:
    """Poles/zeros in the z-plane of H(z) = (sum b_k z^-k)/(sum a_k z^-k); BIBO-stable iff all |p| < 1."""
    bb = _signal(b, max_len=MAX_TAPS, name="b", allow_complex=False)
    aa = _signal(a, max_len=MAX_POLY_DEG + 1, name="a", allow_complex=False)
    if aa[0] == 0:
        raise EngineError("a[0] must be non-zero")
    L = max(bb.size, aa.size)
    num = np.concatenate([bb, np.zeros(L - bb.size)])
    den = np.concatenate([aa, np.zeros(L - aa.size)])
    nzb = np.flatnonzero(num)
    if nzb.size == 0:
        raise EngineError("b must not be identically zero")
    zeros = np.roots(num[nzb[0]:]) if L > 1 else np.zeros(0, complex)
    poles = np.roots(den) if L > 1 else np.zeros(0, complex)
    radius = float(np.max(np.abs(poles))) if poles.size else 0.0
    return {"poles": poles, "zeros": zeros, "spectral_radius": radius,
            "stable": radius < 1 - tol, "b": bb, "a": aa}


def difference_equation_response(b: Any, a: Any, *, n_samples: int = 64, kind: str = "impulse") -> dict:
    check_size(n_samples, MAX_N, "n_samples")
    if kind == "impulse":
        x = np.zeros(n_samples); x[0] = 1.0
    elif kind == "step":
        x = np.ones(n_samples)
    else:
        raise EngineError("kind must be 'impulse' or 'step'")
    sys_ = discrete_system(b, a)
    return {"n": np.arange(n_samples), "x": x, "y": apply_filter(b, a, x), "stable": sys_["stable"],
            "poles": sys_["poles"]}


# ----------------------------------------------------------------------------- time-frequency


def linear_chirp(f0: float, f1: float, *, duration: float = 1.0, fs: float = 1000.0) -> dict:
    """x(t) = cos(2 pi (f0 t + (f1 - f0) t^2 / (2T))), instantaneous frequency f0 + (f1 - f0) t / T."""
    a, b = _finite(f0, "f0"), _finite(f1, "f1")
    dur, rate = _positive(duration, "duration"), _positive(fs, "fs")
    if min(a, b) < 0 or max(a, b) >= rate / 2:
        raise EngineError("chirp frequencies must lie in [0, fs/2)")
    n = int(math.floor(dur * rate))
    check_size(n, MAX_N, "number of samples")
    t = np.arange(n) / rate
    return {"t": t, "x": np.cos(2 * math.pi * (a * t + (b - a) * t ** 2 / (2 * dur))),
            "instantaneous_freq": a + (b - a) * t / dur, "fs": rate}


def stft(x: Any, fs: float, *, frame_len: int = 128, hop: int | None = None, window_kind: str = "hann") -> dict:
    """Magnitude spectrogram |X(frame, f)| from windowed radix-2 FFT frames."""
    xs = _signal(x, allow_complex=False)
    rate = _positive(fs, "fs")
    check_size(frame_len, 512, "frame_len")
    if not _is_pow2(frame_len) or frame_len < 8:
        raise EngineError("frame_len must be a power of two in [8, 512]")
    step = frame_len // 2 if hop is None else hop
    check_size(step, frame_len, "hop")
    if xs.size < frame_len:
        raise EngineError("signal is shorter than one frame")
    n_frames = 1 + (xs.size - frame_len) // step
    if n_frames > MAX_FRAMES:
        raise EngineError(f"too many frames ({n_frames} > {MAX_FRAMES}); increase hop")
    if window_kind not in ("hann", "hamming", "rectangular"):
        raise EngineError("window must be 'hamming', 'hann' or 'rectangular'")
    m = np.arange(frame_len)
    w = {"hann": 0.5 - 0.5 * np.cos(2 * math.pi * m / frame_len),          # periodic windows for spectra
         "hamming": 0.54 - 0.46 * np.cos(2 * math.pi * m / frame_len),
         "rectangular": np.ones(frame_len)}[window_kind]
    bins = frame_len // 2 + 1
    mag = np.zeros((n_frames, bins))
    for i in range(n_frames):
        seg = xs[i * step:i * step + frame_len] * w
        mag[i] = np.abs(fft_radix2(seg, record=False).spectrum[:bins])
    freqs = np.arange(bins) * rate / frame_len
    times = (np.arange(n_frames) * step + frame_len / 2) / rate
    return {"times": times, "freqs": freqs, "magnitude": mag, "ridge_freqs": freqs[np.argmax(mag, axis=1)],
            "frame_len": frame_len, "hop": step, "freq_resolution": rate / frame_len}

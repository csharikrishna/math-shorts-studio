"""Independent signals oracles: numpy.fft (only for DFT/FFT checks), exact SymPy integrals,
closed-form transform pairs and a transposed direct-form-II filter recursion.

Nothing here calls ``studio.mathcore.signals``.
"""

from __future__ import annotations

import math

import numpy as np
import sympy as sp


def fft_oracle(x) -> np.ndarray:
    return np.fft.fft(np.asarray(x))


def exact_fourier_coefficients(f: sp.Expr, x: sp.Symbol, start, period, n_max: int) -> dict:
    """a0, a_n, b_n by exact symbolic integration over [start, start + P]."""
    s, p = sp.nsimplify(start), sp.nsimplify(period)
    w0 = 2 * sp.pi / p
    a0 = 2 / p * sp.integrate(f, (x, s, s + p))
    a = [2 / p * sp.integrate(f * sp.cos(n * w0 * x), (x, s, s + p)) for n in range(1, n_max + 1)]
    b = [2 / p * sp.integrate(f * sp.sin(n * w0 * x), (x, s, s + p)) for n in range(1, n_max + 1)]
    return {"a0": float(a0), "a": [float(v) for v in a], "b": [float(v) for v in b]}


def gibbs_limit_exact() -> float:
    return float(sp.Si(sp.pi) / sp.pi - sp.Rational(1, 2))


def gaussian_ft(a: float, f) -> np.ndarray:
    """F{exp(-a t^2)}(f) = sqrt(pi/a) exp(-pi^2 f^2 / a)."""
    f = np.asarray(f, dtype=float)
    return math.sqrt(math.pi / a) * np.exp(-(math.pi ** 2) * f ** 2 / a)


def rect_ft(width: float, f) -> np.ndarray:
    """F{rect(t / T)}(f) = T sinc(f T) (normalized sinc)."""
    f = np.asarray(f, dtype=float)
    return width * np.sinc(f * width)


def one_sided_exp_ft(a: float, f) -> np.ndarray:
    """F{e^{-a t} u(t)}(f) = 1 / (a + i 2 pi f)."""
    f = np.asarray(f, dtype=float)
    return 1.0 / (a + 2j * math.pi * f)


def convolve_oracle(x, h, mode="full") -> np.ndarray:
    return np.convolve(np.asarray(x), np.asarray(h), mode)


def correlate_oracle(x, y, mode="full") -> np.ndarray:
    return np.correlate(np.asarray(x), np.asarray(y), mode)


def filter_oracle(b, a, x) -> np.ndarray:
    """Transposed direct-form II state recursion (a different realization of the same filter)."""
    b = np.asarray(b, dtype=float)
    a = np.asarray(a, dtype=float)
    n = max(b.size, a.size)
    b = np.concatenate([b, np.zeros(n - b.size)]) / a[0]
    a = np.concatenate([a, np.zeros(n - a.size)]) / a[0]
    state = np.zeros(n)
    out = []
    for xn in np.asarray(x, dtype=float):
        yn = b[0] * xn + state[0]
        for k in range(1, n):
            state[k - 1] = b[k] * xn - a[k] * yn + (state[k] if k < n - 1 else 0.0)
        out.append(yn)
    return np.array(out)


def dtft_oracle(b, a, n_points: int) -> np.ndarray:
    """H(e^{jw}) on w = linspace(0, pi, n_points) from zero-padded numpy FFTs."""
    m = 2 * (n_points - 1)
    return (np.fft.fft(np.asarray(b, float), m) / np.fft.fft(np.asarray(a, float), m))[:n_points]


def alias_by_spectrum(f: float, fs: float, n: int) -> float:
    """Peak frequency (one-sided) of the sampled cosine cos(2 pi f n / fs) found with numpy.fft."""
    x = np.cos(2 * math.pi * f * np.arange(n) / fs)
    mag = np.abs(np.fft.rfft(x))
    return float(np.fft.rfftfreq(n, 1 / fs)[int(np.argmax(mag))])


_t = sp.Symbol("t", positive=True)
_s = sp.Symbol("s")


def laplace_table(kind: str, s, **p) -> complex:
    """Closed-form Laplace pairs evaluated at s (complex)."""
    if kind == "exp":            # e^{a t}
        return 1 / (s - p["a"])
    if kind == "sin":            # sin(b t)
        return p["b"] / (s ** 2 + p["b"] ** 2)
    if kind == "cos":
        return s / (s ** 2 + p["b"] ** 2)
    if kind == "t_pow_exp":      # t^n e^{a t}
        return math.factorial(p["n"]) / (s - p["a"]) ** (p["n"] + 1)
    if kind == "damped_sin":     # e^{a t} sin(b t)
        return p["b"] / ((s - p["a"]) ** 2 + p["b"] ** 2)
    raise ValueError(kind)


def inverse_laplace_values(num, den, ts, kind: str = "impulse") -> np.ndarray:
    """Impulse/step response samples from SymPy's inverse Laplace transform of H(s) (or H(s)/s)."""
    H = sp.Poly([sp.nsimplify(c) for c in num], _s).as_expr() / sp.Poly([sp.nsimplify(c) for c in den], _s).as_expr()
    if kind == "step":
        H = H / _s
    f = sp.inverse_laplace_transform(sp.apart(sp.cancel(H), _s), _s, _t)
    f = f.subs(sp.Heaviside(_t), 1)
    return np.array([float(sp.re(f.subs(_t, sp.Float(tv)).evalf())) if tv > 0 else float("nan") for tv in ts])


def geometric_z_transform(a: float, z) -> complex:
    """Z{a^n u[n]} = z / (z - a) for |z| > |a|."""
    return z / (z - a)


def ramp_geometric_z_transform(a: float, z) -> complex:
    """Z{n a^n u[n]} = a z / (z - a)^2 for |z| > |a|."""
    return a * z / (z - a) ** 2

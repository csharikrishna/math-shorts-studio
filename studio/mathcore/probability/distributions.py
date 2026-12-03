"""Probability scalar guards, special functions, and bounded distributions."""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence
import mpmath
import numpy as np
from studio.mathcore._util import MAX_SAMPLES, EngineError, as_vector, check_size, rng


PROB_TOL = 1e-9             # tolerance for "probabilities sum to one"
QUANTILE_TOL = 1e-12        # discrete quantile: smallest k with F(k) >= q - tol
MAX_TRIALS = 10_000         # binomial n, discrete-uniform width, walk steps
MAX_POISSON_MEAN = 1_000.0
MAX_SUPPORT = 200           # finite discrete random variables
MAX_BINS = 200
MAX_TOTAL_DRAWS = 2_000_000  # repetitions x sample size in simulations
MAX_PATH_POINTS = 200_000    # paths x (steps + 1)
MAX_KEEP = 200               # intervals / points echoed back for animation
ALTERNATIVES = ("two-sided", "greater", "less")

_erfc = np.vectorize(math.erfc, otypes=[float])


# ----------------------------------------------------------------------------- scalar checks


def _real(x: Any, name: str) -> float:
    if isinstance(x, bool):
        raise EngineError(f"{name} must be a real number")
    try:
        v = float(x)
    except (TypeError, ValueError) as exc:
        raise EngineError(f"{name} must be a real number") from exc
    if not math.isfinite(v):
        raise EngineError(f"{name} must be finite")
    return v


def _prob(p: Any, name: str, *, open_low: bool = False, open_high: bool = False) -> float:
    v = _real(p, name)
    lo_ok = v > 0 if open_low else v >= 0
    hi_ok = v < 1 if open_high else v <= 1
    if not (lo_ok and hi_ok):
        raise EngineError(f"{name} must be a probability in {'(' if open_low else '['}0, 1{')' if open_high else ']'}, got {v}")
    return v


def _positive(x: Any, name: str) -> float:
    v = _real(x, name)
    if v <= 0:
        raise EngineError(f"{name} must be positive")
    return v


def _level(confidence: Any) -> float:
    return _prob(confidence, "confidence", open_low=True, open_high=True)


def _alternative(alt: str) -> str:
    if alt not in ALTERNATIVES:
        raise EngineError(f"alternative must be one of {ALTERNATIVES}")
    return alt


def _scalar_or_array(arr: np.ndarray, scalar: bool):
    return float(arr.reshape(-1)[0]) if scalar else arr


def _points(x) -> tuple[np.ndarray, bool]:
    arr = np.asarray(x, dtype=float)
    if arr.size > MAX_SAMPLES:
        raise EngineError(f"at most {MAX_SAMPLES} evaluation points")
    if not np.all(np.isfinite(arr)):
        raise EngineError("evaluation points must be finite")
    return arr.reshape(-1), arr.ndim == 0


# ----------------------------------------------------------------------------- special functions


def normal_cdf(z) -> Any:
    """Standard normal CDF Φ(z) = ½·erfc(−z/√2)."""
    arr, scalar = _points(z)
    return _scalar_or_array(0.5 * _erfc(-arr / math.sqrt(2.0)), scalar)


def normal_pdf(z) -> Any:
    arr, scalar = _points(z)
    return _scalar_or_array(np.exp(-0.5 * arr * arr) / math.sqrt(2.0 * math.pi), scalar)


def normal_quantile(q: float) -> float:
    """Φ⁻¹(q) = √2·erfinv(2q − 1), evaluated at 30 digits so tails stay accurate."""
    q = _prob(q, "q", open_low=True, open_high=True)
    with mpmath.workdps(30):
        return float(mpmath.sqrt(2) * mpmath.erfinv(2 * mpmath.mpf(q) - 1))


def _check_df(df: Any) -> float:
    d = _positive(df, "degrees of freedom")
    if d > 1e7:
        raise EngineError("degrees of freedom must be at most 1e7")
    return d


def student_t_pdf(t, df: float) -> Any:
    """Student's t density Γ((ν+1)/2) / (√(νπ) Γ(ν/2)) · (1 + t²/ν)^(−(ν+1)/2)."""
    arr, scalar = _points(t)
    nu = _check_df(df)
    logc = math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2) - 0.5 * math.log(nu * math.pi)
    return _scalar_or_array(np.exp(logc - (nu + 1) / 2 * np.log1p(arr * arr / nu)), scalar)


def student_t_cdf(t: float, df: float) -> float:
    """P(T <= t) for Student's t via the regularized incomplete beta I_x(ν/2, ½), x = ν/(ν+t²)."""
    t, df = _real(t, "t"), _check_df(df)
    with mpmath.workdps(30):
        x = mpmath.mpf(df) / (df + mpmath.mpf(t) ** 2)
        tail = mpmath.betainc(mpmath.mpf(df) / 2, mpmath.mpf(1) / 2, 0, x, regularized=True) / 2
        return float(1 - tail) if t > 0 else float(tail)


def student_t_two_sided_p(t: float, df: float) -> float:
    """P(|T| >= |t|) = I_x(ν/2, ½) directly (no cancellation for large |t|)."""
    t, df = _real(t, "t"), _check_df(df)
    with mpmath.workdps(30):
        x = mpmath.mpf(df) / (df + mpmath.mpf(t) ** 2)
        return float(mpmath.betainc(mpmath.mpf(df) / 2, mpmath.mpf(1) / 2, 0, x, regularized=True))


def student_t_quantile(q: float, df: float) -> float:
    """Inverse of ``student_t_cdf`` by bracketing + bisection (monotone CDF)."""
    q, df = _prob(q, "q", open_low=True, open_high=True), _check_df(df)
    if q == 0.5:
        return 0.0
    if q < 0.5:
        return -student_t_quantile(1.0 - q, df)
    hi = 1.0
    while student_t_cdf(hi, df) < q:
        hi *= 2.0
        if hi > 1e12:
            raise EngineError("t quantile out of the representable range")
    lo = 0.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if student_t_cdf(mid, df) < q:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-13 * max(1.0, hi):
            break
    return 0.5 * (lo + hi)


# ----------------------------------------------------------------------------- distributions


class Distribution:
    """Common interface. Discrete distributions expose ``pmf``; continuous ones ``pdf``."""

    name = "distribution"
    discrete = False

    def params(self) -> dict:
        raise NotImplementedError

    def mean(self) -> float:
        raise NotImplementedError

    def variance(self) -> float:
        raise NotImplementedError

    def sd(self) -> float:
        return math.sqrt(self.variance())

    def density(self, x):
        return self.pmf(x) if self.discrete else self.pdf(x)  # type: ignore[attr-defined]

    def cdf(self, x):
        raise NotImplementedError

    def quantile(self, q: float) -> float:
        raise NotImplementedError

    def draw(self, g: np.random.Generator, size) -> np.ndarray:
        raise NotImplementedError

    def sample(self, n: int, seed: int) -> np.ndarray:
        check_size(n, MAX_SAMPLES, "n")
        return self.draw(rng(seed), n)

    def plot_range(self) -> tuple[float, float]:
        """Interval holding all but ~1e-6 of the mass (for axes)."""
        return self.quantile(1e-6), self.quantile(1 - 1e-6)

    def describe(self) -> dict:
        lo, hi = self.plot_range()
        return {"name": self.name, "discrete": self.discrete, "params": self.params(),
                "mean": self.mean(), "variance": self.variance(), "sd": self.sd(), "plot_range": [lo, hi]}


class _DiscreteTable(Distribution):
    """Integer-valued distribution whose CDF is a cumulative table over [k_min, k_max]."""

    discrete = True
    k_min = 0
    k_max = 0

    def _log_pmf_int(self, k: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def pmf(self, k):
        arr, scalar = _points(k)
        out = np.zeros_like(arr)
        ok = (arr == np.floor(arr)) & (arr >= self.k_min) & (arr <= self.k_max)
        if np.any(ok):
            out[ok] = np.exp(self._log_pmf_int(arr[ok]))
        return _scalar_or_array(out, scalar)

    def _table(self) -> tuple[np.ndarray, np.ndarray]:
        if not hasattr(self, "_cache"):
            ks = np.arange(self.k_min, self.k_max + 1, dtype=float)
            cdf = np.minimum(np.cumsum(np.exp(self._log_pmf_int(ks))), 1.0)
            self._cache = (ks, cdf)
        return self._cache

    def cdf(self, x):
        arr, scalar = _points(x)
        ks, table = self._table()
        idx = np.searchsorted(ks, np.floor(arr), side="right") - 1
        out = np.where(idx < 0, 0.0, table[np.clip(idx, 0, ks.size - 1)])
        return _scalar_or_array(out, scalar)

    def quantile(self, q: float) -> float:
        q = _prob(q, "q", open_low=True, open_high=True)
        ks, table = self._table()
        i = int(np.searchsorted(table, q - QUANTILE_TOL, side="left"))
        return float(ks[min(i, ks.size - 1)])

    def support_points(self) -> np.ndarray:
        """Integers carrying visible mass (bounded to MAX_TRIALS + 1 points)."""
        lo, hi = self.plot_range()
        return np.arange(lo, hi + 1, dtype=float)


def _log_comb(n: float, k: np.ndarray) -> np.ndarray:
    lg = np.vectorize(math.lgamma, otypes=[float])
    return math.lgamma(n + 1) - lg(k + 1) - lg(n - k + 1)


def _xlogy(x: np.ndarray, y: float) -> np.ndarray:
    """x·log(y) with the convention 0·log(0) = 0."""
    if y > 0:
        return x * math.log(y)
    return np.where(x == 0, 0.0, -np.inf)


class Binomial(_DiscreteTable):
    name = "binomial"

    def __init__(self, n: int, p: float):
        self.n = check_size(n, MAX_TRIALS, "n (trials)")
        self.p = _prob(p, "p")
        self.k_min, self.k_max = 0, self.n

    def params(self) -> dict:
        return {"n": self.n, "p": self.p}

    def _log_pmf_int(self, k):
        return _log_comb(self.n, k) + _xlogy(k, self.p) + _xlogy(self.n - k, 1.0 - self.p)

    def mean(self) -> float:
        return self.n * self.p

    def variance(self) -> float:
        return self.n * self.p * (1.0 - self.p)

    def draw(self, g, size):
        return g.binomial(self.n, self.p, size=size).astype(float)


class Bernoulli(Binomial):
    name = "bernoulli"

    def __init__(self, p: float):
        super().__init__(1, p)

    def params(self) -> dict:
        return {"p": self.p}


class Poisson(_DiscreteTable):
    name = "poisson"

    def __init__(self, lam: float):
        self.lam = _positive(lam, "lambda")
        if self.lam > MAX_POISSON_MEAN:
            raise EngineError(f"lambda must be at most {MAX_POISSON_MEAN:g}")
        self.k_min, self.k_max = 0, int(math.ceil(self.lam + 15.0 * math.sqrt(self.lam) + 40.0))

    def params(self) -> dict:
        return {"lambda": self.lam}

    def _log_pmf_int(self, k):
        lg = np.vectorize(math.lgamma, otypes=[float])
        return -self.lam + k * math.log(self.lam) - lg(k + 1)

    def pmf(self, k):  # unbounded support: evaluate beyond the CDF table too
        arr, scalar = _points(k)
        ok = (arr == np.floor(arr)) & (arr >= 0)
        out = np.zeros_like(arr)
        if np.any(ok):
            out[ok] = np.exp(self._log_pmf_int(arr[ok]))
        return _scalar_or_array(out, scalar)

    def mean(self) -> float:
        return self.lam

    def variance(self) -> float:
        return self.lam

    def draw(self, g, size):
        return g.poisson(self.lam, size=size).astype(float)


class Geometric(_DiscreteTable):
    """Number of Bernoulli(p) trials up to and including the first success (support 1, 2, ...)."""

    name = "geometric"

    def __init__(self, p: float):
        self.p = _prob(p, "p", open_low=True)
        self.k_min = 1
        self.k_max = 1 if self.p == 1 else int(math.ceil(math.log(1e-17) / math.log1p(-self.p))) + 1
        if self.k_max > 10 * MAX_TRIALS:
            raise EngineError("p is too small for a bounded geometric lesson (needs p >= ~4e-4)")

    def params(self) -> dict:
        return {"p": self.p}

    def _log_pmf_int(self, k):
        return _xlogy(k - 1, 1.0 - self.p) + math.log(self.p)

    def pmf(self, k):
        arr, scalar = _points(k)
        ok = (arr == np.floor(arr)) & (arr >= 1)
        out = np.zeros_like(arr)
        if np.any(ok):
            out[ok] = np.exp(self._log_pmf_int(arr[ok]))
        return _scalar_or_array(out, scalar)

    def cdf(self, x):
        arr, scalar = _points(x)
        k = np.floor(arr)
        out = np.where(k < 1, 0.0, 1.0 if self.p == 1 else -np.expm1(np.maximum(k, 0) * math.log1p(-self.p)))
        return _scalar_or_array(out, scalar)

    def quantile(self, q: float) -> float:
        q = _prob(q, "q", open_low=True, open_high=True)
        if self.p == 1:
            return 1.0
        k = max(1.0, math.ceil(math.log1p(-q) / math.log1p(-self.p) - 1e-9))
        while self.cdf(k) < q - QUANTILE_TOL:   # guard float rounding at boundaries
            k += 1
        while k > 1 and self.cdf(k - 1) >= q - QUANTILE_TOL:
            k -= 1
        return float(k)

    def mean(self) -> float:
        return 1.0 / self.p

    def variance(self) -> float:
        return (1.0 - self.p) / self.p ** 2

    def draw(self, g, size):
        return g.geometric(self.p, size=size).astype(float)


class DiscreteUniform(_DiscreteTable):
    name = "discrete_uniform"

    def __init__(self, a: int, b: int):
        if type(a) is not int or type(b) is not int or b < a or b - a > MAX_TRIALS:
            raise EngineError(f"discrete uniform needs integers a <= b with b - a <= {MAX_TRIALS}")
        self.a, self.b = a, b
        self.k_min, self.k_max = a, b

    def params(self) -> dict:
        return {"a": self.a, "b": self.b}

    def _log_pmf_int(self, k):
        return np.full(np.shape(k), -math.log(self.b - self.a + 1))

    def mean(self) -> float:
        return (self.a + self.b) / 2.0

    def variance(self) -> float:
        return ((self.b - self.a + 1) ** 2 - 1) / 12.0

    def plot_range(self):
        return float(self.a), float(self.b)

    def draw(self, g, size):
        return g.integers(self.a, self.b + 1, size=size).astype(float)


class FiniteDiscrete(Distribution):
    """A random variable given by its values and probabilities (the classroom table)."""

    name = "finite_discrete"
    discrete = True

    def __init__(self, support: Sequence[float], probs: Sequence[float]):
        x = as_vector(support, max_len=MAX_SUPPORT, name="support")
        p = as_vector(probs, max_len=MAX_SUPPORT, name="probabilities")
        if x.size != p.size:
            raise EngineError("support and probabilities must have equal length")
        if np.any(p < 0):
            raise EngineError("probabilities must be non-negative")
        if abs(float(p.sum()) - 1.0) > PROB_TOL:
            raise EngineError(f"probabilities must sum to 1 (got {float(p.sum()):.12g})")
        if np.unique(x).size != x.size:
            raise EngineError("support values must be distinct")
        order = np.argsort(x)
        self.values, self.probs = x[order], p[order] / p.sum()

    def params(self) -> dict:
        return {"support": self.values.tolist(), "probs": self.probs.tolist()}

    def pmf(self, x):
        arr, scalar = _points(x)
        out = np.array([float(self.probs[self.values == v].sum()) for v in arr])
        return _scalar_or_array(out, scalar)

    def cdf(self, x):
        arr, scalar = _points(x)
        cum = np.minimum(np.cumsum(self.probs), 1.0)
        idx = np.searchsorted(self.values, arr, side="right") - 1
        return _scalar_or_array(np.where(idx < 0, 0.0, cum[np.clip(idx, 0, cum.size - 1)]), scalar)

    def quantile(self, q: float) -> float:
        q = _prob(q, "q", open_low=True, open_high=True)
        cum = np.cumsum(self.probs)
        return float(self.values[min(int(np.searchsorted(cum, q - QUANTILE_TOL)), cum.size - 1)])

    def expectation_of(self, values: Sequence[float]) -> float:
        """E[g(X)] for g given by its value at each support point (in sorted order)."""
        g = as_vector(values, max_len=MAX_SUPPORT, name="g values")
        if g.size != self.values.size:
            raise EngineError("one g value per support point")
        return float(g @ self.probs)

    def mean(self) -> float:
        return float(self.values @ self.probs)

    def variance(self) -> float:
        mu = self.mean()
        return float(((self.values - mu) ** 2) @ self.probs)

    def plot_range(self):
        return float(self.values[0]), float(self.values[-1])

    def support_points(self) -> np.ndarray:
        return self.values.copy()

    def table(self) -> dict:
        """Rows of the expectation table: x, p, x·p, (x−μ)²·p, running CDF."""
        mu = self.mean()
        return {"x": self.values, "p": self.probs, "xp": self.values * self.probs,
                "sq_dev_p": (self.values - mu) ** 2 * self.probs, "cdf": np.cumsum(self.probs),
                "mean": mu, "variance": self.variance()}

    def draw(self, g, size):
        u = g.random(size)
        idx = np.searchsorted(np.cumsum(self.probs), u, side="right")
        return self.values[np.clip(idx, 0, self.values.size - 1)]


class Normal(Distribution):
    name = "normal"

    def __init__(self, mu: float = 0.0, sigma: float = 1.0):
        self.mu, self.sigma = _real(mu, "mu"), _positive(sigma, "sigma")

    def params(self) -> dict:
        return {"mu": self.mu, "sigma": self.sigma}

    def pdf(self, x):
        arr, scalar = _points(x)
        z = (arr - self.mu) / self.sigma
        return _scalar_or_array(np.exp(-0.5 * z * z) / (self.sigma * math.sqrt(2 * math.pi)), scalar)

    def cdf(self, x):
        arr, scalar = _points(x)
        return _scalar_or_array(0.5 * _erfc(-(arr - self.mu) / (self.sigma * math.sqrt(2.0))), scalar)

    def quantile(self, q: float) -> float:
        return self.mu + self.sigma * normal_quantile(q)

    def mean(self) -> float:
        return self.mu

    def variance(self) -> float:
        return self.sigma ** 2

    def draw(self, g, size):
        return g.normal(self.mu, self.sigma, size=size)


class Exponential(Distribution):
    name = "exponential"

    def __init__(self, rate: float):
        self.rate = _positive(rate, "rate")

    def params(self) -> dict:
        return {"rate": self.rate}

    def pdf(self, x):
        arr, scalar = _points(x)
        return _scalar_or_array(np.where(arr < 0, 0.0, self.rate * np.exp(-self.rate * np.maximum(arr, 0))), scalar)

    def cdf(self, x):
        arr, scalar = _points(x)
        return _scalar_or_array(np.where(arr < 0, 0.0, -np.expm1(-self.rate * np.maximum(arr, 0))), scalar)

    def quantile(self, q: float) -> float:
        q = _prob(q, "q", open_low=True, open_high=True)
        return -math.log1p(-q) / self.rate

    def mean(self) -> float:
        return 1.0 / self.rate

    def variance(self) -> float:
        return 1.0 / self.rate ** 2

    def draw(self, g, size):
        return g.exponential(1.0 / self.rate, size=size)


class Uniform(Distribution):
    name = "uniform"

    def __init__(self, a: float, b: float):
        self.a, self.b = _real(a, "a"), _real(b, "b")
        if not self.b > self.a:
            raise EngineError("uniform needs a < b")

    def params(self) -> dict:
        return {"a": self.a, "b": self.b}

    def pdf(self, x):
        arr, scalar = _points(x)
        return _scalar_or_array(np.where((arr >= self.a) & (arr <= self.b), 1.0 / (self.b - self.a), 0.0), scalar)

    def cdf(self, x):
        arr, scalar = _points(x)
        return _scalar_or_array(np.clip((arr - self.a) / (self.b - self.a), 0.0, 1.0), scalar)

    def quantile(self, q: float) -> float:
        q = _prob(q, "q", open_low=True, open_high=True)
        return self.a + q * (self.b - self.a)

    def mean(self) -> float:
        return (self.a + self.b) / 2.0

    def variance(self) -> float:
        return (self.b - self.a) ** 2 / 12.0

    def plot_range(self):
        return self.a, self.b

    def draw(self, g, size):
        return g.uniform(self.a, self.b, size=size)


_FACTORY: dict[str, Callable[..., Distribution]] = {
    "bernoulli": Bernoulli, "binomial": Binomial, "poisson": Poisson, "geometric": Geometric,
    "discrete_uniform": DiscreteUniform, "normal": Normal, "exponential": Exponential,
    "uniform": Uniform, "finite_discrete": FiniteDiscrete,
}


def make_distribution(name: str, **params) -> Distribution:
    """``make_distribution("binomial", n=10, p=0.3)``; unknown names/params raise EngineError."""
    if name not in _FACTORY:
        raise EngineError(f"unknown distribution {name!r} (choose from {sorted(_FACTORY)})")
    try:
        return _FACTORY[name](**params)
    except TypeError as exc:
        raise EngineError(f"bad parameters for {name}: {exc}") from exc


def _as_dist(d: Distribution) -> Distribution:
    if not isinstance(d, Distribution):
        raise EngineError("expected a Distribution (use make_distribution)")
    return d

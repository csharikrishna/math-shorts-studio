"""Probability and statistics engine: distributions, sampling, inference, Markov chains, processes.

Every random demonstration takes an explicit ``seed`` (``rng(seed)``) and returns the
intermediate states a lesson animates (running means, interval sequences, n-step
distributions, sample paths).  Special functions avoid SciPy: the normal CDF uses
``math.erfc``, the normal quantile ``mpmath.erfinv``, and Student's t the regularized
incomplete beta ``mpmath.betainc`` (quantiles by bisection on that CDF).
Independent oracles live in ``studio.mathcore.reference.probability_ref``.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import mpmath
import numpy as np

from studio.ai.expr import ExprError, compile_expr
from studio.mathcore._util import MAX_ITER, MAX_SAMPLES, EngineError, as_matrix, as_vector, check_size, rng
from studio.mathcore import linalg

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


# ----------------------------------------------------------------------------- joint tables & moments


def joint_distribution(table, x_values: Sequence[float], y_values: Sequence[float]) -> dict:
    """Marginals, moments, covariance, correlation and independence of a joint pmf table P(X=x_i, Y=y_j)."""
    p = as_matrix(table, name="joint table")
    x = as_vector(x_values, name="x values")
    y = as_vector(y_values, name="y values")
    if p.shape != (x.size, y.size):
        raise EngineError("joint table must have one row per x value and one column per y value")
    if np.any(p < 0) or abs(float(p.sum()) - 1.0) > PROB_TOL:
        raise EngineError("joint table entries must be non-negative and sum to 1")
    if np.unique(x).size != x.size or np.unique(y).size != y.size:
        raise EngineError("x and y values must be distinct")
    px, py = p.sum(axis=1), p.sum(axis=0)
    ex, ey = float(x @ px), float(y @ py)
    vx, vy = float(((x - ex) ** 2) @ px), float(((y - ey) ** 2) @ py)
    exy = float(x @ p @ y)
    cov = exy - ex * ey
    corr = cov / math.sqrt(vx * vy) if vx > 0 and vy > 0 else None
    product = np.outer(px, py)
    return {"px": px, "py": py, "E_X": ex, "E_Y": ey, "Var_X": vx, "Var_Y": vy, "E_XY": exy,
            "cov": cov, "corr": corr, "product_of_marginals": product,
            "max_independence_gap": float(np.max(np.abs(p - product))),
            "independent": bool(np.allclose(p, product, atol=1e-12, rtol=0))}


def joint_from_counts(counts) -> np.ndarray:
    """Contingency counts -> joint probability table."""
    c = as_matrix(counts, name="count table")
    if np.any(c < 0) or np.any(c != np.floor(c)):
        raise EngineError("counts must be non-negative integers")
    total = float(c.sum())
    if total <= 0:
        raise EngineError("count table is empty")
    return c / total


def conditional_distribution(table, *, given: str, index: int) -> dict:
    """P(X | Y = y_index) (given="y") or P(Y | X = x_index) (given="x") from a joint table."""
    p = as_matrix(table, name="joint table")
    if np.any(p < 0) or abs(float(p.sum()) - 1.0) > PROB_TOL:
        raise EngineError("joint table entries must be non-negative and sum to 1")
    if given not in ("x", "y"):
        raise EngineError('given must be "x" or "y"')
    if type(index) is not int or not 0 <= index < (p.shape[1] if given == "y" else p.shape[0]):
        raise EngineError("conditioning index out of range")
    line = p[:, index] if given == "y" else p[index, :]
    denom = float(line.sum())
    if denom <= 0:
        raise EngineError("cannot condition on an event of probability zero")
    return {"conditioning_probability": denom, "joint_slice": line, "conditional": line / denom}


def linear_combination_moments(table, x_values, y_values, a: float, b: float, c: float = 0.0) -> dict:
    """Z = aX + bY + c: moments by enumerating the joint table vs. the linearity/variance formulas."""
    a, b, c = _real(a, "a"), _real(b, "b"), _real(c, "c")
    j = joint_distribution(table, x_values, y_values)
    p = np.asarray(table, dtype=float)
    x, y = np.asarray(x_values, dtype=float), np.asarray(y_values, dtype=float)
    z = a * x[:, None] + b * y[None, :] + c
    ez = float((z * p).sum())
    vz = float((((z - ez) ** 2) * p).sum())
    ef = a * j["E_X"] + b * j["E_Y"] + c
    vf = a * a * j["Var_X"] + b * b * j["Var_Y"] + 2 * a * b * j["cov"]
    scale = max(1.0, abs(ez), abs(vz))
    return {"E_direct": ez, "Var_direct": vz, "E_formula": ef, "Var_formula": vf,
            "agrees": abs(ez - ef) <= 1e-9 * scale and abs(vz - vf) <= 1e-9 * scale}


def affine_moments(dist: Distribution, a: float, b: float) -> dict:
    """E[aX+b] = aE[X]+b and Var(aX+b) = a²Var(X); checked by enumeration for finite variables."""
    d = _as_dist(dist)
    a, b = _real(a, "a"), _real(b, "b")
    out = {"E": a * d.mean() + b, "Var": a * a * d.variance()}
    if isinstance(d, FiniteDiscrete):
        z = a * d.values + b
        out["E_direct"] = float(z @ d.probs)
        out["Var_direct"] = float(((z - out["E_direct"]) ** 2) @ d.probs)
    return out


def sample_covariance(x, y) -> dict:
    """Sample covariance (n−1 denominator) and Pearson correlation."""
    a = as_vector(x, max_len=MAX_SAMPLES, name="x sample")
    b = as_vector(y, max_len=MAX_SAMPLES, name="y sample")
    if a.size != b.size or a.size < 2:
        raise EngineError("paired samples of equal length >= 2 are required")
    da, db = a - a.mean(), b - b.mean()
    cov = float(da @ db) / (a.size - 1)
    sa, sb = float(np.sqrt(da @ da / (a.size - 1))), float(np.sqrt(db @ db / (a.size - 1)))
    return {"n": int(a.size), "mean_x": float(a.mean()), "mean_y": float(b.mean()), "cov": cov,
            "sd_x": sa, "sd_y": sb, "corr": cov / (sa * sb) if sa > 0 and sb > 0 else None}


# ----------------------------------------------------------------------------- Bayes


def bayes_theorem(prior: float, sensitivity: float, false_positive_rate: float, *, population: int | None = None) -> dict:
    """Posterior P(H | +) from prior P(H), P(+ | H) and P(+ | not H), with natural frequencies.

    ``population`` (optional, <= 1e9) turns the probabilities into expected counts, the
    tree a lesson draws: affected -> true positives / false negatives, unaffected ->
    false positives / true negatives.
    """
    pr = _prob(prior, "prior")
    se = _prob(sensitivity, "sensitivity")
    fpr = _prob(false_positive_rate, "false positive rate")
    tp, fp = pr * se, (1 - pr) * fpr
    fn, tn = pr * (1 - se), (1 - pr) * (1 - fpr)
    p_pos = tp + fp
    if p_pos <= 0:
        raise EngineError("P(positive) is zero: the posterior is undefined")
    out = {"prior": pr, "sensitivity": se, "false_positive_rate": fpr, "specificity": 1 - fpr,
           "p_positive": p_pos, "posterior": tp / p_pos,
           "negative_predictive_value": tn / (fn + tn) if fn + tn > 0 else None,
           "likelihood_ratio": se / fpr if fpr > 0 else None,
           "joint": {"true_positive": tp, "false_positive": fp, "false_negative": fn, "true_negative": tn}}
    if population is not None:
        if type(population) is not int or not 1 <= population <= 10**9:
            raise EngineError("population must be an integer in [1, 1e9]")
        affected = round(population * pr)
        n_tp = round(affected * se)
        n_fp = round((population - affected) * fpr)
        out["natural_frequencies"] = {
            "population": population, "affected": affected, "unaffected": population - affected,
            "true_positive": n_tp, "false_negative": affected - n_tp,
            "false_positive": n_fp, "true_negative": population - affected - n_fp,
            "expected": {k: population * v for k, v in out["joint"].items()},
            "posterior_from_counts": n_tp / (n_tp + n_fp) if n_tp + n_fp > 0 else None}
    return out


def bayes_update_sequence(prior: float, sensitivity: float, false_positive_rate: float, results: Sequence[bool]) -> list[float]:
    """Posterior after each test result in turn (conditionally independent tests)."""
    if len(results) > 50:
        raise EngineError("at most 50 sequential updates")
    p = _prob(prior, "prior")
    se, fpr = _prob(sensitivity, "sensitivity"), _prob(false_positive_rate, "false positive rate")
    seq = [p]
    for r in results:
        lh, lnh = (se, fpr) if r else (1 - se, 1 - fpr)
        den = p * lh + (1 - p) * lnh
        if den <= 0:
            raise EngineError("observed result has probability zero under both hypotheses")
        p = p * lh / den
        seq.append(p)
    return seq


# ----------------------------------------------------------------------------- sampling, LLN, CLT


def histogram(samples, *, bins: int = 30, value_range: tuple[float, float] | None = None, discrete: bool = False) -> dict:
    """Counts and density per bin. ``discrete`` uses unit bins centered on integers."""
    s = as_vector(samples, max_len=MAX_TOTAL_DRAWS, name="samples")
    if discrete:
        lo, hi = (math.floor(s.min()), math.ceil(s.max())) if value_range is None else value_range
        if hi - lo + 1 > MAX_TRIALS + 1:
            raise EngineError("too many integer bins")
        edges = np.arange(lo - 0.5, hi + 1.5, 1.0)
    else:
        check_size(bins, MAX_BINS, "bins")
        lo, hi = (float(s.min()), float(s.max())) if value_range is None else (float(value_range[0]), float(value_range[1]))
        if not hi > lo:
            hi = lo + 1.0
        edges = np.linspace(lo, hi, bins + 1)
    counts, _ = np.histogram(s, bins=edges)
    widths = np.diff(edges)
    return {"edges": edges, "centers": 0.5 * (edges[:-1] + edges[1:]), "counts": counts,
            "relative": counts / s.size, "density": counts / (s.size * widths), "n": int(s.size),
            "outside": int(s.size - counts.sum())}


def sample_summary(dist: Distribution, n: int, seed: int, *, bins: int = 30) -> dict:
    """Seeded draw with empirical vs. theoretical mean/variance and a histogram against the model."""
    d = _as_dist(dist)
    x = d.sample(n, seed)
    lo, hi = d.plot_range()
    if d.discrete:
        h = histogram(x, discrete=True, value_range=(int(min(lo, x.min())), int(max(hi, x.max()))))
        model = d.pmf(h["centers"])
    else:
        h = histogram(x, bins=bins, value_range=(min(lo, float(x.min())), max(hi, float(x.max()))))
        model = np.diff(d.cdf(h["edges"])) / np.diff(h["edges"])
    return {"samples": x, "sample_mean": float(x.mean()), "sample_variance": float(x.var(ddof=1)) if n > 1 else 0.0,
            "mean": d.mean(), "variance": d.variance(), "histogram": h, "model_density": model}


def law_of_large_numbers(dist: Distribution, n: int, seed: int, *, delta: float = 0.05) -> dict:
    """Running mean X̄_k for k = 1..n with Chebyshev and CLT bands at miss-probability ``delta``.

    Chebyshev: P(|X̄_k − μ| >= σ/√(δk)) <= δ for each k.  CLT: half-width z_{1−δ/2}·σ/√k.
    """
    d = _as_dist(dist)
    delta = _prob(delta, "delta", open_low=True, open_high=True)
    x = d.sample(n, seed)
    k = np.arange(1, n + 1, dtype=float)
    running = np.cumsum(x) / k
    mu, sigma = d.mean(), d.sd()
    cheb = sigma / np.sqrt(delta * k)
    clt = normal_quantile(1 - delta / 2) * sigma / np.sqrt(k)
    err = np.abs(running - mu)
    return {"samples": x, "running_mean": running, "mean": mu, "sd": sigma, "abs_error": err,
            "chebyshev_halfwidth": cheb, "clt_halfwidth": clt,
            "fraction_inside_chebyshev": float(np.mean(err <= cheb)),
            "fraction_inside_clt": float(np.mean(err <= clt)), "final_mean": float(running[-1])}


def central_limit(dist: Distribution, sample_size: int, repetitions: int, seed: int, *, bins: int = 30) -> dict:
    """Distribution of sample means; standardized Z = (X̄ − μ)/(σ/√m) compared to N(0,1)."""
    d = _as_dist(dist)
    check_size(sample_size, 1_000, "sample_size")
    check_size(repetitions, MAX_SAMPLES, "repetitions")
    if sample_size * repetitions > MAX_TOTAL_DRAWS:
        raise EngineError(f"sample_size x repetitions must be at most {MAX_TOTAL_DRAWS}")
    sd = d.sd()
    if sd <= 0:
        raise EngineError("the base distribution is degenerate (zero variance)")
    draws = d.draw(rng(seed), (repetitions, sample_size))
    means = draws.mean(axis=1)
    se = sd / math.sqrt(sample_size)
    z = (means - d.mean()) / se
    h = histogram(z, bins=bins, value_range=(-4.0, 4.0))
    model = np.diff(normal_cdf(h["edges"])) / np.diff(h["edges"])
    return {"means": means, "standardized": z, "mean": d.mean(), "standard_error": se,
            "mean_of_means": float(means.mean()), "sd_of_means": float(means.std(ddof=1)) if repetitions > 1 else 0.0,
            "histogram": h, "normal_density": model, "normal_pdf_at_centers": normal_pdf(h["centers"]),
            "max_density_gap": float(np.max(np.abs(h["density"] - model))),
            "skewness_of_means": float(np.mean(z ** 3)) if repetitions > 1 else 0.0}


# ----------------------------------------------------------------------------- confidence intervals


def z_interval(mean: float, sigma: float, n: int, confidence: float = 0.95) -> dict:
    """x̄ ± z*·σ/√n (σ known)."""
    m, s = _real(mean, "mean"), _positive(sigma, "sigma")
    check_size(n, 10**9, "n")
    lvl = _level(confidence)
    z = normal_quantile(1 - (1 - lvl) / 2)
    se = s / math.sqrt(n)
    return {"method": "z", "low": m - z * se, "high": m + z * se, "critical": z, "standard_error": se,
            "margin": z * se, "confidence": lvl}


def t_interval(mean: float, sd: float, n: int, confidence: float = 0.95) -> dict:
    """x̄ ± t*_{n−1}·s/√n (σ unknown)."""
    m, s = _real(mean, "mean"), _positive(sd, "sd")
    check_size(n, 10**9, "n")
    if n < 2:
        raise EngineError("a t interval needs n >= 2")
    lvl = _level(confidence)
    t = student_t_quantile(1 - (1 - lvl) / 2, n - 1)
    se = s / math.sqrt(n)
    return {"method": "t", "low": m - t * se, "high": m + t * se, "critical": t, "df": n - 1,
            "standard_error": se, "margin": t * se, "confidence": lvl}


def mean_interval_from_samples(samples, confidence: float = 0.95, *, sigma: float | None = None) -> dict:
    x = as_vector(samples, max_len=MAX_SAMPLES, name="samples")
    if sigma is not None:
        return {**z_interval(float(x.mean()), sigma, int(x.size), confidence), "n": int(x.size)}
    if x.size < 2:
        raise EngineError("need at least 2 observations")
    return {**t_interval(float(x.mean()), float(x.std(ddof=1)), int(x.size), confidence), "n": int(x.size)}


def proportion_interval(successes: int, n: int, confidence: float = 0.95, *, method: str = "wilson") -> dict:
    """Wald p̂ ± z√(p̂(1−p̂)/n) or Wilson score interval (clipped to [0, 1] only for Wald)."""
    check_size(n, 10**9, "n")
    if type(successes) is not int or not 0 <= successes <= n:
        raise EngineError("successes must be an integer in [0, n]")
    lvl = _level(confidence)
    z = normal_quantile(1 - (1 - lvl) / 2)
    return {**_proportion_bounds(np.array([successes], dtype=float), n, z, method),
            "p_hat": successes / n, "critical": z, "confidence": lvl, "method": method}


def _proportion_bounds(x: np.ndarray, n: int, z: float, method: str) -> dict:
    ph = x / n
    if method == "wald":
        half = z * np.sqrt(ph * (1 - ph) / n)
        lo, hi = np.maximum(ph - half, 0.0), np.minimum(ph + half, 1.0)
    elif method == "wilson":
        den = n + z * z
        center = (x + z * z / 2) / den
        half = z / den * np.sqrt(x * (n - x) / n + z * z / 4)
        lo, hi = center - half, center + half
    else:
        raise EngineError('proportion method must be "wald" or "wilson"')
    if x.size == 1:
        return {"low": float(lo[0]), "high": float(hi[0])}
    return {"low": lo, "high": hi}


def coverage_simulation(method: str, dist: Distribution, sample_size: int, repetitions: int, seed: int,
                        *, confidence: float = 0.95, keep: int = 50) -> dict:
    """Fraction of seeded intervals containing the true parameter.

    ``method``: "z" (σ known) / "t" (σ estimated) cover the mean of ``dist``;
    "wald" / "wilson" cover p of a ``Bernoulli`` ``dist``.
    The first ``keep`` intervals are returned for the classic stacked-interval animation.
    """
    d = _as_dist(dist)
    check_size(sample_size, 10_000, "sample_size")
    check_size(repetitions, MAX_SAMPLES, "repetitions")
    check_size(keep, MAX_KEEP, "keep")
    if sample_size * repetitions > MAX_TOTAL_DRAWS:
        raise EngineError(f"sample_size x repetitions must be at most {MAX_TOTAL_DRAWS}")
    lvl = _level(confidence)
    g = rng(seed)
    if method in ("wald", "wilson"):
        if not isinstance(d, Binomial) or d.n != 1:
            raise EngineError("proportion coverage needs a Bernoulli distribution")
        truth = d.p
        x = g.binomial(sample_size, d.p, size=repetitions).astype(float)
        z = normal_quantile(1 - (1 - lvl) / 2)
        b = _proportion_bounds(x, sample_size, z, method)
        lo, hi, est = np.asarray(b["low"]), np.asarray(b["high"]), x / sample_size
        crit = z
    elif method in ("z", "t"):
        truth = d.mean()
        if method == "t" and sample_size < 2:
            raise EngineError("t intervals need sample_size >= 2")
        data = d.draw(g, (repetitions, sample_size))
        est = data.mean(axis=1)
        if method == "z":
            crit = normal_quantile(1 - (1 - lvl) / 2)
            half = crit * d.sd() / math.sqrt(sample_size)
        else:
            crit = student_t_quantile(1 - (1 - lvl) / 2, sample_size - 1)
            half = crit * data.std(axis=1, ddof=1) / math.sqrt(sample_size)
        lo, hi = est - half, est + half
    else:
        raise EngineError('method must be "z", "t", "wald" or "wilson"')
    covered = (lo <= truth) & (truth <= hi)
    rate = float(covered.mean())
    k = min(keep, repetitions)
    return {"method": method, "truth": truth, "confidence": lvl, "critical": crit, "coverage": rate,
            "monte_carlo_se": math.sqrt(lvl * (1 - lvl) / repetitions), "repetitions": repetitions,
            "intervals": [{"estimate": float(est[i]), "low": float(lo[i]), "high": float(hi[i]), "covered": bool(covered[i])}
                          for i in range(k)],
            "running_coverage": np.cumsum(covered) / np.arange(1, repetitions + 1)}


# ----------------------------------------------------------------------------- hypothesis tests


def _normal_p(z: float, alt: str) -> float:
    if alt == "two-sided":
        return float(math.erfc(abs(z) / math.sqrt(2.0)))
    return float(0.5 * math.erfc(z / math.sqrt(2.0))) if alt == "greater" else float(0.5 * math.erfc(-z / math.sqrt(2.0)))


def z_test(sample_mean: float, mu0: float, sigma: float, n: int, *, alternative: str = "two-sided", alpha: float = 0.05) -> dict:
    """One-sample z test of H0: μ = μ0 with known σ."""
    xb, m0, s = _real(sample_mean, "sample mean"), _real(mu0, "mu0"), _positive(sigma, "sigma")
    check_size(n, 10**9, "n")
    alt, a = _alternative(alternative), _prob(alpha, "alpha", open_low=True, open_high=True)
    se = s / math.sqrt(n)
    z = (xb - m0) / se
    p = _normal_p(z, alt)
    crit = normal_quantile(1 - a / 2) if alt == "two-sided" else normal_quantile(1 - a)
    return {"test": "z", "statistic": z, "p_value": p, "alpha": a, "alternative": alt, "standard_error": se,
            "critical": crit if alt != "less" else -crit, "reject": p <= a}


def t_test(sample_mean: float, sd: float, n: int, mu0: float, *, alternative: str = "two-sided", alpha: float = 0.05) -> dict:
    """One-sample t test of H0: μ = μ0 with σ estimated by s (df = n − 1)."""
    xb, s, m0 = _real(sample_mean, "sample mean"), _positive(sd, "sd"), _real(mu0, "mu0")
    check_size(n, 10**9, "n")
    if n < 2:
        raise EngineError("a t test needs n >= 2")
    alt, a = _alternative(alternative), _prob(alpha, "alpha", open_low=True, open_high=True)
    df = n - 1
    se = s / math.sqrt(n)
    t = (xb - m0) / se
    if alt == "two-sided":
        p = student_t_two_sided_p(t, df)
        crit = student_t_quantile(1 - a / 2, df)
    else:
        upper = 1 - student_t_cdf(t, df) if t <= 0 else student_t_two_sided_p(t, df) / 2
        p = upper if alt == "greater" else 1 - upper
        crit = student_t_quantile(1 - a, df) * (1 if alt == "greater" else -1)
    return {"test": "t", "statistic": t, "df": df, "p_value": float(p), "alpha": a, "alternative": alt,
            "standard_error": se, "critical": crit, "reject": p <= a}


def one_sample_test(samples, mu0: float, *, sigma: float | None = None, alternative: str = "two-sided", alpha: float = 0.05) -> dict:
    x = as_vector(samples, max_len=MAX_SAMPLES, name="samples")
    if sigma is not None:
        return z_test(float(x.mean()), mu0, sigma, int(x.size), alternative=alternative, alpha=alpha)
    if x.size < 2:
        raise EngineError("need at least 2 observations")
    return t_test(float(x.mean()), float(x.std(ddof=1)), int(x.size), mu0, alternative=alternative, alpha=alpha)


def type_one_error_simulation(test: str, dist: Distribution, sample_size: int, repetitions: int, seed: int,
                              *, alpha: float = 0.05, alternative: str = "two-sided") -> dict:
    """Rejection rate when H0 is true (μ0 = mean of ``dist``); should be close to α."""
    d = _as_dist(dist)
    check_size(sample_size, 10_000, "sample_size")
    check_size(repetitions, MAX_SAMPLES, "repetitions")
    if sample_size * repetitions > MAX_TOTAL_DRAWS:
        raise EngineError(f"sample_size x repetitions must be at most {MAX_TOTAL_DRAWS}")
    alt, a = _alternative(alternative), _prob(alpha, "alpha", open_low=True, open_high=True)
    data = d.draw(rng(seed), (repetitions, sample_size))
    mu0 = d.mean()
    xb = data.mean(axis=1)
    if test == "z":
        stat = (xb - mu0) / (d.sd() / math.sqrt(sample_size))
        crit = normal_quantile(1 - a / 2) if alt == "two-sided" else normal_quantile(1 - a)
    elif test == "t":
        if sample_size < 2:
            raise EngineError("t test needs sample_size >= 2")
        s = data.std(axis=1, ddof=1)
        if np.any(s == 0):
            raise EngineError("a simulated sample had zero spread (use a continuous or wider distribution)")
        stat = (xb - mu0) / (s / math.sqrt(sample_size))
        crit = student_t_quantile(1 - a / 2, sample_size - 1) if alt == "two-sided" else student_t_quantile(1 - a, sample_size - 1)
    else:
        raise EngineError('test must be "z" or "t"')
    reject = np.abs(stat) >= crit if alt == "two-sided" else (stat >= crit if alt == "greater" else stat <= -crit)
    return {"test": test, "alpha": a, "alternative": alt, "critical": crit, "rejection_rate": float(reject.mean()),
            "monte_carlo_se": math.sqrt(a * (1 - a) / repetitions), "statistics": stat,
            "running_rate": np.cumsum(reject) / np.arange(1, repetitions + 1)}


# ----------------------------------------------------------------------------- Monte Carlo


_MC_VARS = ("x", "y")


def _compile(expr: str, variables: tuple[str, ...]):
    try:
        return compile_expr(expr, variables)
    except ExprError as exc:
        raise EngineError(str(exc)) from exc


def _bounds(bounds) -> list[tuple[float, float]]:
    if not isinstance(bounds, (list, tuple)) or not 1 <= len(bounds) <= 2:
        raise EngineError("bounds must list 1 or 2 (low, high) intervals (variables x, y)")
    out = []
    for lo, hi in bounds:
        lo, hi = _real(lo, "lower bound"), _real(hi, "upper bound")
        if not hi > lo:
            raise EngineError("each bound needs low < high")
        out.append((lo, hi))
    return out


def _mc_values(f, box, n: int, g: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    pts = np.column_stack([g.uniform(lo, hi, size=n) for lo, hi in box])
    vals = f(**{v: pts[:, i] for i, v in enumerate(_MC_VARS[:len(box)])})
    if not np.all(np.isfinite(vals)):
        raise EngineError("integrand is not finite on the whole region")
    return pts, vals


def monte_carlo_integral(expr: str, bounds, n: int, seed: int, *, keep: int = 2000) -> dict:
    """∫ f over a box (1D in x, 2D in x,y) as volume·mean(f), with SE and a 95% band.

    An indicator such as ``"x**2 + y**2 <= 1"`` estimates an area; the hits are returned
    for the dart-throwing picture.
    """
    box = _bounds(bounds)
    check_size(n, MAX_SAMPLES * 10, "n")
    check_size(keep, MAX_SAMPLES, "keep")
    f = _compile(expr, _MC_VARS[:len(box)])
    pts, vals = _mc_values(f, box, n, rng(seed))
    vol = float(np.prod([hi - lo for lo, hi in box]))
    est = vol * float(vals.mean())
    se = vol * float(vals.std(ddof=1)) / math.sqrt(n) if n > 1 else float("inf")
    z = normal_quantile(0.975)
    k = np.arange(1, n + 1)
    return {"estimate": est, "standard_error": se, "band_95": [est - z * se, est + z * se], "volume": vol,
            "running_estimate": vol * np.cumsum(vals) / k, "points": pts[:keep], "values": vals[:keep], "n": n}


def monte_carlo_probability(expr: str, dists: dict[str, Distribution], n: int, seed: int) -> dict:
    """P(event) for independent variables, e.g. ``{"x": Normal(), "y": Uniform(0, 1)}`` and ``"x > y"``."""
    if not isinstance(dists, dict) or not 1 <= len(dists) <= 4:
        raise EngineError("give 1 to 4 named variables")
    check_size(n, MAX_SAMPLES * 10, "n")
    names = tuple(sorted(dists))
    f = _compile(expr, names)
    g = rng(seed)
    vals = f(**{v: _as_dist(dists[v]).draw(g, n) for v in names})
    if not np.all((vals == 0) | (vals == 1)):
        raise EngineError("event expression must be an indicator (a comparison returning 0/1)")
    p = float(vals.mean())
    se = math.sqrt(p * (1 - p) / n)
    z = normal_quantile(0.975)
    return {"estimate": p, "standard_error": se, "band_95": [p - z * se, p + z * se],
            "running_estimate": np.cumsum(vals) / np.arange(1, n + 1), "n": n}


def monte_carlo_error_study(expr: str, bounds, exact: float, sizes: Sequence[int], repetitions: int, seed: int) -> dict:
    """RMSE of the Monte Carlo integral for each n; the log-log slope should be about −1/2."""
    box = _bounds(bounds)
    exact = _real(exact, "exact value")
    if not 2 <= len(sizes) <= 12:
        raise EngineError("give 2 to 12 sample sizes")
    for s in sizes:
        check_size(s, MAX_SAMPLES * 10, "sample size")
    check_size(repetitions, 1_000, "repetitions")
    if sum(sizes) * repetitions > MAX_TOTAL_DRAWS:
        raise EngineError(f"total draws must be at most {MAX_TOTAL_DRAWS}")
    f = _compile(expr, _MC_VARS[:len(box)])
    vol = float(np.prod([hi - lo for lo, hi in box]))
    g = rng(seed)
    rmse = []
    for s in sizes:
        errs = [vol * float(_mc_values(f, box, s, g)[1].mean()) - exact for _ in range(repetitions)]
        rmse.append(math.sqrt(float(np.mean(np.square(errs)))))
    ln_n, ln_e = np.log(np.asarray(sizes, dtype=float)), np.log(np.maximum(rmse, 1e-300))
    slope = float(np.polyfit(ln_n, ln_e, 1)[0])
    return {"sizes": list(sizes), "rmse": rmse, "log_log_slope": slope, "rmse_times_sqrt_n": [e * math.sqrt(s) for e, s in zip(rmse, sizes)]}


# ----------------------------------------------------------------------------- Markov chains


def validate_transition_matrix(P, *, tol: float = PROB_TOL) -> np.ndarray:
    """Square, non-negative, every row sums to 1 (with a hint for column-stochastic input)."""
    m = as_matrix(P, square=True, name="transition matrix")
    if np.any(m < 0):
        raise EngineError("transition probabilities must be non-negative")
    rows = m.sum(axis=1)
    if np.any(np.abs(rows - 1) > tol):
        hint = " (columns sum to 1: transpose to row-stochastic form)" if np.all(np.abs(m.sum(axis=0) - 1) <= tol) else ""
        raise EngineError(f"each row must sum to 1, got {np.round(rows, 6).tolist()}{hint}")
    return m / rows[:, None]


def _initial(p0, k: int) -> np.ndarray:
    p = as_vector(p0, name="initial distribution")
    if p.size != k or np.any(p < 0) or abs(float(p.sum()) - 1) > PROB_TOL:
        raise EngineError("initial distribution must be non-negative, sum to 1 and match the state count")
    return p / p.sum()


def markov_evolution(P, p0, steps: int) -> dict:
    """p_{t+1} = p_t P for t = 0..steps (every state is returned for animation)."""
    m = validate_transition_matrix(P)
    p = _initial(p0, m.shape[0])
    check_size(steps, MAX_ITER, "steps")
    states = [p]
    for _ in range(steps):
        states.append(states[-1] @ m)
    return {"distributions": np.vstack(states), "final": states[-1]}


def n_step_matrix(P, n: int) -> np.ndarray:
    m = validate_transition_matrix(P)
    check_size(n, MAX_ITER, "n")
    return np.linalg.matrix_power(m, n)


def stationary_distribution(P) -> dict:
    """π with πP = π, Σπ = 1: the null space of (Pᵀ − I) via ``linalg.null_space``; must be unique."""
    m = validate_transition_matrix(P)
    k = m.shape[0]
    ns = linalg.null_space(m.T - np.eye(k), tol=1e-9)
    if ns.shape[1] != 1:
        raise EngineError(f"stationary distribution is not unique ({ns.shape[1]} closed classes): chain is reducible")
    v = ns[:, 0]
    pi = v / v.sum()
    if np.any(pi < -1e-10):
        raise EngineError("stationary vector has negative entries (numerical failure)")
    pi = np.clip(pi, 0, None)
    pi = pi / pi.sum()
    return {"pi": pi, "residual": float(np.max(np.abs(pi @ m - pi))),
            "expected_return_times": [1 / float(v) if v > 0 else None for v in pi]}


def absorbing_chain(P) -> dict:
    """Canonical form: absorbing states (P_ii = 1); N = (I − Q)⁻¹, B = N R, t = N·1."""
    m = validate_transition_matrix(P)
    k = m.shape[0]
    absorbing = [i for i in range(k) if m[i, i] == 1.0]
    transient = [i for i in range(k) if i not in absorbing]
    if not absorbing or not transient:
        raise EngineError("need at least one absorbing and one transient state")
    Q = m[np.ix_(transient, transient)]
    R = m[np.ix_(transient, absorbing)]
    A = np.eye(len(transient)) - Q
    if np.linalg.cond(A) > 1e12:
        raise EngineError("some transient state never reaches an absorbing state")
    N = np.linalg.solve(A, np.eye(len(transient)))
    return {"absorbing": absorbing, "transient": transient, "Q": Q, "R": R, "fundamental": N,
            "absorption_probabilities": N @ R, "expected_steps": N @ np.ones(len(transient))}


def markov_sample_path(P, start: int, steps: int, seed: int) -> dict:
    """Seeded trajectory X_0 = start, X_{t+1} ~ row X_t; visit frequencies included."""
    m = validate_transition_matrix(P)
    if type(start) is not int or not 0 <= start < m.shape[0]:
        raise EngineError("start must be a valid state index")
    check_size(steps, MAX_SAMPLES, "steps")
    u = rng(seed).random(steps)
    cum = np.cumsum(m, axis=1)
    path = [start]
    for t in range(steps):
        row = cum[path[-1]]
        path.append(int(min(np.searchsorted(row, u[t], side="right"), m.shape[0] - 1)))
    arr = np.asarray(path)
    return {"path": arr, "visit_frequency": np.bincount(arr, minlength=m.shape[0]) / arr.size}


# ----------------------------------------------------------------------------- random walks


def random_walk_1d(steps: int, seed: int, *, p: float = 0.5, paths: int = 1) -> dict:
    """±1 walks from 0 with P(+1) = p; positions has shape (paths, steps + 1)."""
    check_size(steps, MAX_TRIALS, "steps")
    check_size(paths, MAX_SAMPLES, "paths")
    p = _prob(p, "p")
    if paths * (steps + 1) > MAX_PATH_POINTS:
        raise EngineError(f"paths x (steps + 1) must be at most {MAX_PATH_POINTS}")
    jumps = np.where(rng(seed).random((paths, steps)) < p, 1, -1)
    pos = np.concatenate([np.zeros((paths, 1), dtype=int), np.cumsum(jumps, axis=1)], axis=1)
    return {"positions": pos, "final": pos[:, -1], "p": p}


def walk_position_distribution(steps: int, *, p: float = 0.5) -> dict:
    """Exact law of S_n: S_n = 2B − n with B ~ Binomial(n, p)."""
    b = Binomial(steps, p)
    k = np.arange(steps + 1, dtype=float)
    return {"positions": 2 * k - steps, "probs": b.pmf(k), "mean": steps * (2 * b.p - 1),
            "variance": 4 * steps * b.p * (1 - b.p)}


def walk_moment_growth(steps: int, paths: int, seed: int, *, p: float = 0.5) -> dict:
    """Empirical E[S_t], Var(S_t) across paths vs. t(2p − 1) and 4tp(1 − p)."""
    if paths < 2:
        raise EngineError("need at least 2 paths")
    w = random_walk_1d(steps, seed, p=p, paths=paths)
    pos = w["positions"].astype(float)
    t = np.arange(steps + 1, dtype=float)
    return {"t": t, "empirical_mean": pos.mean(axis=0), "empirical_variance": pos.var(axis=0, ddof=1),
            "mean": t * (2 * w["p"] - 1), "variance": 4 * t * w["p"] * (1 - w["p"]),
            "empirical_mean_square": (pos ** 2).mean(axis=0)}


def random_walk_2d(steps: int, seed: int) -> dict:
    """Lattice walk: each step is one of (±1, 0), (0, ±1) with probability 1/4. E|S_n|² = n."""
    check_size(steps, MAX_TRIALS, "steps")
    moves = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])
    pts = np.vstack([[0, 0], np.cumsum(moves[rng(seed).integers(0, 4, size=steps)], axis=0)])
    return {"points": pts, "final": pts[-1], "squared_distance": int(pts[-1] @ pts[-1]), "expected_squared_distance": steps}


# ----------------------------------------------------------------------------- stochastic processes


def poisson_process(rate: float, horizon: float, seed: int, *, grid_points: int = 201) -> dict:
    """Arrival times on [0, horizon] from i.i.d. Exponential(rate) gaps; N(t) on a grid."""
    r, T = _positive(rate, "rate"), _positive(horizon, "horizon")
    if r * T > 5_000:
        raise EngineError("rate x horizon must be at most 5000 expected arrivals")
    check_size(grid_points, 401, "grid_points")
    g = rng(seed)
    gaps = g.exponential(1 / r, size=int(r * T + 10 * math.sqrt(r * T) + 20))
    while gaps.sum() <= T:
        gaps = np.concatenate([gaps, g.exponential(1 / r, size=gaps.size)])
    times = np.cumsum(gaps)
    arrivals = times[times <= T]
    grid = np.linspace(0, T, grid_points)
    return {"arrivals": arrivals, "gaps": gaps[:arrivals.size], "count": int(arrivals.size), "grid": grid,
            "counting_process": np.searchsorted(arrivals, grid, side="right"), "expected_count": r * T}


def poisson_process_counts(rate: float, horizon: float, repetitions: int, seed: int) -> dict:
    """N(horizon) across seeded repetitions (built from exponential gaps) vs. the Poisson(rate·T) pmf."""
    r, T = _positive(rate, "rate"), _positive(horizon, "horizon")
    lam = r * T
    if lam > 500:
        raise EngineError("rate x horizon must be at most 500")
    check_size(repetitions, MAX_SAMPLES, "repetitions")
    width = int(lam + 10 * math.sqrt(lam) + 20)
    if width * repetitions > MAX_TOTAL_DRAWS * 2:
        raise EngineError("too many simulated gaps; reduce repetitions or rate x horizon")
    g = rng(seed)
    total = np.cumsum(g.exponential(1 / r, size=(repetitions, width)), axis=1)
    while np.any(total[:, -1] <= T):
        more = np.cumsum(g.exponential(1 / r, size=(repetitions, width)), axis=1) + total[:, -1:]
        total = np.concatenate([total, more], axis=1)
    counts = (total <= T).sum(axis=1)
    model = Poisson(lam)
    ks = np.arange(0, int(counts.max()) + 1)
    freq = np.bincount(counts, minlength=ks.size) / repetitions
    return {"counts": counts, "k": ks, "empirical_pmf": freq, "poisson_pmf": model.pmf(ks.astype(float)),
            "mean": float(counts.mean()), "variance": float(counts.var(ddof=1)) if repetitions > 1 else 0.0, "lambda": lam}


def brownian_motion(horizon: float, n_steps: int, paths: int, seed: int, *, drift: float = 0.0, sigma: float = 1.0) -> dict:
    """Discretized W: increments N(drift·dt, σ²dt); returns paths and the theoretical mean/variance curves."""
    T = _positive(horizon, "horizon")
    check_size(n_steps, MAX_TRIALS, "n_steps")
    check_size(paths, MAX_SAMPLES, "paths")
    mu, s = _real(drift, "drift"), _positive(sigma, "sigma")
    if paths * (n_steps + 1) > MAX_PATH_POINTS:
        raise EngineError(f"paths x (n_steps + 1) must be at most {MAX_PATH_POINTS}")
    dt = T / n_steps
    inc = rng(seed).normal(mu * dt, s * math.sqrt(dt), size=(paths, n_steps))
    w = np.concatenate([np.zeros((paths, 1)), np.cumsum(inc, axis=1)], axis=1)
    t = np.linspace(0, T, n_steps + 1)
    return {"t": t, "paths": w, "dt": dt, "mean": mu * t, "variance": s * s * t,
            "empirical_mean": w.mean(axis=0), "empirical_variance": w.var(axis=0, ddof=1) if paths > 1 else np.zeros_like(t)}


def gaussian_random_walk(steps: int, paths: int, seed: int, *, step_sd: float = 1.0) -> dict:
    """S_t = Σ Z_i with Z_i ~ N(0, step_sd²): Brownian motion sampled at integer times."""
    return brownian_motion(float(steps), steps, paths, seed, sigma=_positive(step_sd, "step_sd"))


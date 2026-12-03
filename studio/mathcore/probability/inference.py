"""Joint distributions, Bayes updates, sampling laws, intervals, and tests."""

from __future__ import annotations

import math
from typing import Sequence
import numpy as np
from studio.mathcore._util import (
    MAX_SAMPLES,
    EngineError,
    as_matrix,
    as_vector,
    check_size,
    rng,
)
from studio.mathcore.probability.distributions import (
    PROB_TOL,
    MAX_TRIALS,
    MAX_BINS,
    MAX_TOTAL_DRAWS,
    MAX_KEEP,
    _real,
    _prob,
    _positive,
    _level,
    _alternative,
    normal_cdf,
    normal_pdf,
    normal_quantile,
    student_t_cdf,
    student_t_two_sided_p,
    student_t_quantile,
    Distribution,
    Binomial,
    FiniteDiscrete,
    _as_dist,
)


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

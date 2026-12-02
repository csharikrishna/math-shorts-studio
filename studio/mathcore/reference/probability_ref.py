"""Independent probability oracles: exact Fractions, SymPy integration, mpmath quadrature, brute force.

Nothing here imports ``studio.mathcore.probability``.  Where the engine uses a closed form
or a special function, the oracle uses a different route (exact rational sums, symbolic
integrals of the density, numerical quadrature of the density, enumeration of outcomes,
exact linear solves).
"""

from __future__ import annotations

from fractions import Fraction
from itertools import product
import math

import mpmath
import sympy as sp


def _q(x) -> Fraction:
    """Exact rational from a short decimal input (lesson parameters are short decimals)."""
    if isinstance(x, Fraction):
        return x
    return Fraction(repr(float(x))).limit_denominator(10**12) if not isinstance(x, int) else Fraction(x)


# ----------------------------------------------------------------------------- discrete, exact


def binomial_pmf_exact(n: int, k: int, p) -> Fraction:
    p = _q(p)
    if not 0 <= k <= n:
        return Fraction(0)
    return math.comb(n, k) * p ** k * (1 - p) ** (n - k)


def binomial_cdf_exact(n: int, k: int, p) -> Fraction:
    return sum((binomial_pmf_exact(n, j, p) for j in range(0, min(k, n) + 1)), Fraction(0))


def poisson_pmf_mp(lam, k: int, dps: int = 50) -> float:
    with mpmath.workdps(dps):
        lam = mpmath.mpf(_q(lam).numerator) / _q(lam).denominator
        return float(mpmath.exp(-lam) * lam ** k / mpmath.factorial(k))


def poisson_cdf_mp(lam, k: int, dps: int = 50) -> float:
    """Σ_{j<=k} e^{−λ} λ^j / j! term by term at ``dps`` digits."""
    with mpmath.workdps(dps):
        l = mpmath.mpf(_q(lam).numerator) / _q(lam).denominator
        term, total = mpmath.exp(-l), mpmath.mpf(0)
        for j in range(k + 1):
            total += term
            term = term * l / (j + 1)
        return float(total)


def geometric_cdf_exact(p, k: int) -> Fraction:
    p = _q(p)
    return sum((p * (1 - p) ** (j - 1) for j in range(1, k + 1)), Fraction(0))


def discrete_quantile_bruteforce(pmf: dict, q) -> float:
    """Smallest support value whose exact cumulative probability reaches q."""
    q, acc = _q(q), Fraction(0)
    for x in sorted(pmf):
        acc += pmf[x]
        if acc >= q:
            return x
    return max(pmf)


def finite_moments_exact(support, probs) -> tuple[Fraction, Fraction]:
    xs, ps = [_q(x) for x in support], [_q(p) for p in probs]
    mu = sum((x * p for x, p in zip(xs, ps)), Fraction(0))
    return mu, sum(((x - mu) ** 2 * p for x, p in zip(xs, ps)), Fraction(0))


def two_dice_sum() -> dict:
    """P(sum = s) for two fair dice by enumerating all 36 outcomes."""
    out: dict[int, Fraction] = {}
    for a, b in product(range(1, 7), repeat=2):
        out[a + b] = out.get(a + b, Fraction(0)) + Fraction(1, 36)
    return out


def joint_moments_bruteforce(table, xs, ys) -> dict:
    """Enumerate cells: E[X], E[Y], Cov, marginals, all exact."""
    p = [[_q(v) for v in row] for row in table]
    X, Y = [_q(v) for v in xs], [_q(v) for v in ys]
    cells = [(X[i], Y[j], p[i][j]) for i in range(len(X)) for j in range(len(Y))]
    ex = sum((x * w for x, _, w in cells), Fraction(0))
    ey = sum((y * w for _, y, w in cells), Fraction(0))
    cov = sum(((x - ex) * (y - ey) * w for x, y, w in cells), Fraction(0))
    vx = sum(((x - ex) ** 2 * w for x, _, w in cells), Fraction(0))
    vy = sum(((y - ey) ** 2 * w for _, y, w in cells), Fraction(0))
    return {"E_X": ex, "E_Y": ey, "cov": cov, "Var_X": vx, "Var_Y": vy,
            "px": [sum(r, Fraction(0)) for r in p], "py": [sum((p[i][j] for i in range(len(X))), Fraction(0)) for j in range(len(Y))]}


def combination_moments_bruteforce(table, xs, ys, a, b, c) -> tuple[Fraction, Fraction]:
    """Distribution of Z = aX + bY + c built cell by cell, then its mean and variance."""
    p = [[_q(v) for v in row] for row in table]
    a, b, c = _q(a), _q(b), _q(c)
    law: dict[Fraction, Fraction] = {}
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            z = a * _q(x) + b * _q(y) + c
            law[z] = law.get(z, Fraction(0)) + p[i][j]
    return finite_moments_exact(list(law), list(law.values()))


def bayes_by_population(prior, sensitivity, fpr, population: int = 10**6) -> dict:
    """Exact posterior by counting a (fractional) population through the test tree."""
    pr, se, fp = _q(prior), _q(sensitivity), _q(fpr)
    pop = Fraction(population)
    sick, well = pop * pr, pop * (1 - pr)
    tp, fpos, fn, tn = sick * se, well * fp, sick * (1 - se), well * (1 - fp)
    return {"posterior": tp / (tp + fpos), "p_positive": (tp + fpos) / pop,
            "npv": tn / (tn + fn) if tn + fn else None, "tp": tp, "fp": fpos}


# ----------------------------------------------------------------------------- continuous, symbolic / quadrature


def continuous_moments_symbolic(name: str, **params) -> tuple[float, float]:
    """Mean and variance by symbolic integration of x·f(x) and x²·f(x) over the support."""
    x = sp.Symbol("x", real=True)
    R = {k: sp.Rational(str(v)) for k, v in params.items()}
    if name == "normal":
        f = sp.exp(-(x - R["mu"]) ** 2 / (2 * R["sigma"] ** 2)) / (R["sigma"] * sp.sqrt(2 * sp.pi))
        lo, hi = -sp.oo, sp.oo
    elif name == "exponential":
        f, lo, hi = R["rate"] * sp.exp(-R["rate"] * x), 0, sp.oo
    elif name == "uniform":
        f, lo, hi = 1 / (R["b"] - R["a"]), R["a"], R["b"]
    else:
        raise ValueError(name)
    total = sp.integrate(f, (x, lo, hi))
    m1 = sp.integrate(x * f, (x, lo, hi))
    m2 = sp.integrate(x ** 2 * f, (x, lo, hi))
    if sp.simplify(total - 1) != 0:
        raise AssertionError("density does not integrate to one")
    return float(m1), float(sp.simplify(m2 - m1 ** 2))


def continuous_cdf_symbolic(name: str, value, **params) -> float:
    x, t = sp.Symbol("x", real=True), sp.Rational(str(value))
    R = {k: sp.Rational(str(v)) for k, v in params.items()}
    if name == "exponential":
        return float(sp.integrate(R["rate"] * sp.exp(-R["rate"] * x), (x, 0, sp.Max(t, 0))))
    if name == "uniform":
        if t <= R["a"]:
            return 0.0
        return float(sp.integrate(1 / (R["b"] - R["a"]), (x, R["a"], sp.Min(t, R["b"]))))
    raise ValueError(name)


def normal_cdf_quad(z, dps: int = 30) -> float:
    """Φ(z) by quadrature of the density (not erfc)."""
    with mpmath.workdps(dps):
        f = lambda u: mpmath.exp(-u * u / 2) / mpmath.sqrt(2 * mpmath.pi)
        return float(mpmath.mpf(1) / 2 + mpmath.quad(f, [0, z])) if z >= 0 else float(mpmath.quad(f, [-mpmath.inf, z]))


def normal_quantile_root(q, dps: int = 30) -> float:
    with mpmath.workdps(dps):
        return float(mpmath.findroot(lambda z: mpmath.ncdf(z) - mpmath.mpf(q), 0))


def _t_density(df):
    nu = mpmath.mpf(df)
    c = mpmath.gamma((nu + 1) / 2) / (mpmath.sqrt(nu * mpmath.pi) * mpmath.gamma(nu / 2))
    return lambda u: c * (1 + u * u / nu) ** (-(nu + 1) / 2)


def t_cdf_quad(t, df, dps: int = 30) -> float:
    """P(T <= t) = ½ + ∫₀ᵗ f_ν (symmetry + quadrature of the density)."""
    with mpmath.workdps(dps):
        return float(mpmath.mpf(1) / 2 + mpmath.quad(_t_density(df), [0, t]))


def t_upper_tail_quad(t, df, dps: int = 30) -> float:
    """P(T >= t) for t >= 0 by integrating the density to infinity (accurate in the tail)."""
    with mpmath.workdps(dps):
        return float(mpmath.quad(_t_density(df), [t, mpmath.inf]))


def t_quantile_root(q, df, dps: int = 30) -> float:
    with mpmath.workdps(dps):
        f = _t_density(df)
        target = mpmath.mpf(q) - mpmath.mpf(1) / 2
        return float(mpmath.findroot(lambda z: mpmath.quad(f, [0, z]) - target, mpmath.sqrt(2) * mpmath.erfinv(2 * mpmath.mpf(q) - 1)))


# ----------------------------------------------------------------------------- inference oracles


def proportion_coverage_exact(n: int, p, confidence, method: str) -> float:
    """Exact coverage Σ_k P(K = k)·[p ∈ CI(k)] over all k (no simulation)."""
    z = normal_quantile_root(1 - (1 - confidence) / 2)
    pf = float(p)
    cover = Fraction(0)
    for k in range(n + 1):
        ph = k / n
        if method == "wald":
            h = z * math.sqrt(ph * (1 - ph) / n)
            lo, hi = max(ph - h, 0.0), min(ph + h, 1.0)
        else:
            den = n + z * z
            ctr = (k + z * z / 2) / den
            h = z / den * math.sqrt(k * (n - k) / n + z * z / 4)
            lo, hi = ctr - h, ctr + h
        if lo <= pf <= hi:
            cover += binomial_pmf_exact(n, k, p)
    return float(cover)


def z_pvalue_quad(z, alternative: str) -> float:
    if alternative == "two-sided":
        return 2 * (1 - normal_cdf_quad(abs(z))) if abs(z) < 5 else 2 * normal_cdf_quad(-abs(z))
    return 1 - normal_cdf_quad(z) if alternative == "greater" else normal_cdf_quad(z)


def t_pvalue_quad(t, df, alternative: str) -> float:
    upper = t_upper_tail_quad(abs(t), df)
    if alternative == "two-sided":
        return 2 * upper
    p_greater = upper if t >= 0 else 1 - upper
    return p_greater if alternative == "greater" else 1 - p_greater


# ----------------------------------------------------------------------------- Markov / walks, exact


def stationary_exact(P) -> list[float]:
    """Solve πP = π, Σπ = 1 exactly with SymPy rationals (unique solution required)."""
    M = sp.Matrix([[sp.Rational(str(v)) for v in row] for row in P])
    k = M.rows
    pi = sp.symbols(f"p0:{k}")
    eqs = [sp.Eq(sum(pi[i] * M[i, j] for i in range(k)), pi[j]) for j in range(k)] + [sp.Eq(sum(pi), 1)]
    sol = sp.solve(eqs, pi, dict=True)
    if len(sol) != 1 or any(sym not in sol[0] for sym in pi):
        raise ValueError("stationary distribution not unique")
    return [float(sol[0][s]) for s in pi]


def n_step_exact(P, n: int) -> list[list[float]]:
    M = sp.Matrix([[sp.Rational(str(v)) for v in row] for row in P]) ** n
    return [[float(M[i, j]) for j in range(M.cols)] for i in range(M.rows)]


def absorption_exact(P) -> dict:
    """First-step analysis solved symbolically: h_i(a) = Σ_j P_ij h_j(a), t_i = 1 + Σ_{j transient} P_ij t_j."""
    M = [[sp.Rational(str(v)) for v in row] for row in P]
    k = len(M)
    absorbing = [i for i in range(k) if M[i][i] == 1]
    transient = [i for i in range(k) if i not in absorbing]
    probs = {}
    for a in absorbing:
        h = {i: sp.Symbol(f"h{i}") for i in transient}
        val = lambda j: h[j] if j in h else (sp.Integer(1) if j == a else sp.Integer(0))
        sol = sp.solve([sp.Eq(h[i], sum(M[i][j] * val(j) for j in range(k))) for i in transient], list(h.values()), dict=True)[0]
        probs[a] = [float(sol[h[i]]) for i in transient]
    tsym = {i: sp.Symbol(f"t{i}") for i in transient}
    sol = sp.solve([sp.Eq(tsym[i], 1 + sum(M[i][j] * tsym[j] for j in transient)) for i in transient], list(tsym.values()), dict=True)[0]
    return {"absorbing": absorbing, "transient": transient,
            "B": [[probs[a][r] for a in absorbing] for r in range(len(transient))],
            "steps": [float(sol[tsym[i]]) for i in transient]}


def walk_distribution_bruteforce(n: int, p) -> dict:
    """Law of S_n by enumerating all 2^n step sequences (n <= 16)."""
    if n > 16:
        raise ValueError("brute force limited to n <= 16")
    p = _q(p)
    law: dict[int, Fraction] = {}
    for seq in product((1, -1), repeat=n):
        ups = seq.count(1)
        law[sum(seq)] = law.get(sum(seq), Fraction(0)) + p ** ups * (1 - p) ** (n - ups)
    return law


def integral_exact(build, bounds) -> float:
    """Exact integral over a box of ``build(x, y)`` (a SymPy expression built in code, never parsed)."""
    x, y = sp.symbols("x y", real=True)
    f = build(x, y)
    for s, (lo, hi) in zip((x, y)[:len(bounds)], bounds):
        f = sp.integrate(f, (s, sp.Rational(str(lo)), sp.Rational(str(hi))))
    return float(f)

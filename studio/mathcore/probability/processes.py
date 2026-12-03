"""Monte Carlo integration, Markov chains, random walks, and stochastic processes."""

from __future__ import annotations

import math
from typing import Sequence
import numpy as np
from studio.ai.expr import ExprError, compile_expr
from studio.mathcore._util import (
    MAX_ITER,
    MAX_SAMPLES,
    EngineError,
    as_matrix,
    as_vector,
    check_size,
    rng,
)
from studio.mathcore import linalg
from studio.mathcore.probability.distributions import (
    PROB_TOL,
    MAX_TRIALS,
    MAX_TOTAL_DRAWS,
    MAX_PATH_POINTS,
    _real,
    _prob,
    _positive,
    normal_quantile,
    Distribution,
    Binomial,
    Poisson,
    _as_dist,
)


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

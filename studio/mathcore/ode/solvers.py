"""ODE systems, fixed/adaptive step solvers, accuracy studies, and stability regions."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any, Callable, Sequence
import numpy as np
from studio.ai.expr import ExprError, MathExpr, compile_expr
from studio.mathcore._util import MAX_DIM, EngineError, as_vector, check_size, require_finite


MAX_STEPS = 5_000          # time steps / iterations of one run
MAX_GRID_POINTS = 201      # PDE grid points per axis
MAX_SNAPSHOTS = 60         # frames returned for animation
MAX_SEEDS = 24             # phase-portrait trajectories
MAX_SAMPLES = 2_001        # closed-form sample points
MAX_PARAMS = 16
MAX_FIELD = 41             # direction-field arrows per axis
DIVERGENCE_BOUND = 1e8     # |state| beyond this is reported as divergence

_IDENT = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,15}$")
_RESERVED = {"t", "pi", "e", "tau", "phi", "inf", "sum", "E", "I"}

RhsLike = Callable[[float, np.ndarray], np.ndarray]


# ----------------------------------------------------------------------------- input helpers


def _finite(v: Any, name: str) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError) as exc:
        raise EngineError(f"{name} must be a real number") from exc
    if not math.isfinite(f):
        raise EngineError(f"{name} must be finite")
    return f


def _positive(v: Any, name: str) -> float:
    f = _finite(v, name)
    if f <= 0:
        raise EngineError(f"{name} must be positive")
    return f


def _span(t_span: Sequence[float], *, allow_reverse: bool = False) -> tuple[float, float]:
    if len(t_span) != 2:
        raise EngineError("t_span must be (t0, t1)")
    t0, t1 = _finite(t_span[0], "t0"), _finite(t_span[1], "t1")
    if t1 == t0 or (t1 < t0 and not allow_reverse):
        raise EngineError("t_span must satisfy t1 > t0")
    if abs(t1 - t0) > 1e4:
        raise EngineError("time span exceeds the bounded length 1e4")
    return t0, t1


def _fmt(v: float) -> str:
    """Exact float literal accepted by compile_expr (parenthesized so signs compose)."""
    return f"({float(v)!r})"


def _snapshot_indices(total: int, count: int) -> list[int]:
    check_size(count, MAX_SNAPSHOTS, "snapshots")
    return sorted({int(round(v)) for v in np.linspace(0, total, min(count, total + 1))})


def _compile(source: str, variables: tuple[str, ...], what: str) -> MathExpr:
    if not isinstance(source, str) or not source.strip() or len(source) > 400:
        raise EngineError(f"{what} must be a non-empty expression of at most 400 characters")
    try:
        return compile_expr(source, variables)
    except ExprError as exc:
        raise EngineError(f"{what}: {exc}") from exc


def _profile(initial: Any, var: str, grid: np.ndarray, what: str) -> np.ndarray:
    """Initial / boundary data from a safe expression in ``var`` or an explicit array."""
    if isinstance(initial, (int, float)):
        return np.full(grid.shape, _finite(initial, what))
    if isinstance(initial, str):
        vals = _compile(initial, (var,), what)(**{var: grid})
    else:
        vals = np.asarray(initial, dtype=float).reshape(-1)
        if vals.shape != grid.shape:
            raise EngineError(f"{what} array must have {grid.size} entries")
    if not np.all(np.isfinite(vals)):
        raise EngineError(f"{what} is not finite on the grid")
    return np.asarray(vals, dtype=float)


# ----------------------------------------------------------------------------- systems


@dataclass(frozen=True)
class OdeSystem:
    """dx/dt = f(t, x) compiled from safe expressions over named state variables and parameters.

    Calling ``system(t, x)`` accepts ``x`` of shape ``(n,)`` or ``(n, ...)`` (vectorized grids).
    """

    state_vars: tuple[str, ...]
    rhs_exprs: tuple[str, ...]
    params: dict[str, float]
    _fns: tuple[MathExpr, ...] = field(repr=False, compare=False)

    @property
    def dim(self) -> int:
        return len(self.state_vars)

    def __call__(self, t: float, x: Any) -> np.ndarray:
        arr = np.asarray(x, dtype=float)
        env: dict[str, Any] = dict(self.params)
        env["t"] = t
        for i, name in enumerate(self.state_vars):
            env[name] = arr[i]
        shape = arr.shape[1:]
        return np.stack([np.broadcast_to(fn(**env), shape) for fn in self._fns]).astype(float)


def make_system(state_vars: Sequence[str], rhs_exprs: Sequence[str], params: dict[str, float] | None = None) -> OdeSystem:
    """Compile a vector RHS. Expressions may use the state names, ``t`` and the parameter names."""
    names = tuple(str(v).strip() for v in state_vars)
    exprs = tuple(str(e) for e in rhs_exprs)
    if not 1 <= len(names) <= MAX_DIM or len(names) != len(exprs):
        raise EngineError(f"need 1 to {MAX_DIM} state variables with one right-hand side each")
    p = {str(k).strip(): _finite(v, f"parameter {k}") for k, v in (params or {}).items()}
    if len(p) > MAX_PARAMS:
        raise EngineError(f"at most {MAX_PARAMS} parameters")
    all_names = (*names, *p)
    for nm in all_names:
        if not _IDENT.match(nm) or nm in _RESERVED:
            raise EngineError(f"invalid or reserved name {nm!r}")
    if len(set(all_names)) != len(all_names):
        raise EngineError("state and parameter names must be distinct")
    variables = (*names, "t", *p)
    fns = tuple(_compile(e, variables, f"d{names[i]}/dt") for i, e in enumerate(exprs))
    return OdeSystem(names, exprs, p, fns)


def _dim_of(system: OdeSystem | RhsLike, x0: np.ndarray) -> None:
    if isinstance(system, OdeSystem) and system.dim != x0.size:
        raise EngineError(f"initial state needs {system.dim} entries ({', '.join(system.state_vars)})")


# ----------------------------------------------------------------------------- fixed-step solvers


def _euler(f: RhsLike, t: float, x: np.ndarray, h: float) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    k1 = f(t, x)
    return x + h * k1, (k1,)


def _heun(f: RhsLike, t: float, x: np.ndarray, h: float) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    k1 = f(t, x)
    k2 = f(t + h, x + h * k1)
    return x + 0.5 * h * (k1 + k2), (k1, k2)


def _rk4(f: RhsLike, t: float, x: np.ndarray, h: float) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    k1 = f(t, x)
    k2 = f(t + 0.5 * h, x + 0.5 * h * k1)
    k3 = f(t + 0.5 * h, x + 0.5 * h * k2)
    k4 = f(t + h, x + h * k3)
    return x + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), (k1, k2, k3, k4)


# name -> (step, order, stages, label)
METHODS: dict[str, tuple[Callable, int, int, str]] = {
    "euler": (_euler, 1, 1, "forward Euler"),
    "heun": (_heun, 2, 2, "improved Euler (Heun)"),
    "rk4": (_rk4, 4, 4, "classical Runge-Kutta 4"),
}


def _method(name: str) -> tuple[Callable, int, int, str]:
    if name not in METHODS:
        raise EngineError(f"unknown method {name!r}; choose from {sorted(METHODS)}")
    return METHODS[name]


@dataclass
class Trajectory:
    method: str
    state_vars: tuple[str, ...]
    t: np.ndarray            # (N+1,)
    x: np.ndarray            # (N+1, n)
    h: float
    order: int
    evaluations: int
    diverged: bool = False
    stages: list[dict] = field(default_factory=list)   # first steps' slopes, for animation

    @property
    def final(self) -> np.ndarray:
        return self.x[-1]


def solve_fixed(system: OdeSystem | RhsLike, x0, t_span: Sequence[float], steps: int, method: str = "rk4", *,
                on_divergence: str = "raise", bound: float = DIVERGENCE_BOUND, record_stages: int = 0) -> Trajectory:
    """Integrate with a fixed step h = (t1 - t0)/steps using one of METHODS.

    ``on_divergence="stop"`` truncates the run and flags ``diverged`` instead of raising
    (used to *show* instability); the default raises ``EngineError``.
    """
    step, order, n_stages, _ = _method(method)
    check_size(steps, MAX_STEPS, "steps")
    check_size(record_stages + 1, 51, "record_stages + 1")
    if on_divergence not in ("raise", "stop"):
        raise EngineError("on_divergence must be 'raise' or 'stop'")
    t0, t1 = _span(t_span, allow_reverse=True)
    x = as_vector(x0, name="initial state")
    _dim_of(system, x)
    names = system.state_vars if isinstance(system, OdeSystem) else tuple(f"x{i + 1}" for i in range(x.size))
    h = (t1 - t0) / steps
    ts = [t0]
    xs = [x.copy()]
    stages: list[dict] = []
    diverged = False
    evals = 0
    for i in range(steps):
        t = t0 + i * h
        with np.errstate(all="ignore"):
            x_new, ks = step(system, t, x, h)
        evals += n_stages
        if not np.all(np.isfinite(x_new)) or float(np.max(np.abs(x_new))) > bound:
            if on_divergence == "raise":
                raise EngineError(f"{method} solution diverged (|x| > {bound:g}) near t = {t + h:.6g}; "
                                  "reduce the step size or check the model")
            diverged = True
            break
        if i < record_stages:
            stages.append({"t": t, "x": x.copy(), "slopes": [np.asarray(k, dtype=float).copy() for k in ks],
                           "x_next": x_new.copy()})
        x = x_new
        ts.append(t0 + (i + 1) * h)
        xs.append(x.copy())
    return Trajectory(method, names, np.asarray(ts), np.vstack(xs), h, order, evals, diverged, stages)


def adaptive_solve(system: OdeSystem, x0, t_span: Sequence[float], *, samples: int = 200,
                   rtol: float = 1e-8, atol: float = 1e-10) -> Trajectory:
    """High-accuracy reference path: the shared Cash-Karp RK4(5) integrator from studio.ai.simulation.

    Its output states are rounded to 6 decimals, so it resolves solutions to about 1e-6.
    """
    from studio.ai.simulation import integrate_ode_system

    if not isinstance(system, OdeSystem):
        raise EngineError("adaptive_solve needs a compiled OdeSystem")
    check_size(samples, 2000, "samples")
    t0, t1 = _span(t_span)
    x = as_vector(x0, name="initial state")
    _dim_of(system, x)
    try:
        sim = integrate_ode_system(state_vars=system.state_vars, rhs_exprs=system.rhs_exprs, initial_state=x.tolist(),
                                   t_range=(t0, t1), params=system.params, steps=samples, method="rk45",
                                   rtol=_positive(rtol, "rtol"), atol=_positive(atol, "atol"),
                                   max_steps=2000, max_abs_state=DIVERGENCE_BOUND)
    except ValueError as exc:
        raise EngineError(f"adaptive integration failed: {exc}") from exc
    ts = np.asarray(sim.t_axis, dtype=float)
    return Trajectory("cash_karp_rk45", system.state_vars, ts, np.asarray(sim.states, dtype=float),
                      float(ts[1] - ts[0]), 5, 0)


# ----------------------------------------------------------------------------- accuracy & stability


def _exact_fn(exact: Sequence[str] | Callable[[float], Any], system: OdeSystem | RhsLike) -> Callable[[float], np.ndarray]:
    if callable(exact):
        return lambda t: np.asarray(exact(t), dtype=float).reshape(-1)
    params = system.params if isinstance(system, OdeSystem) else {}
    fns = [_compile(e, ("t", *params), "exact solution") for e in exact]
    return lambda t: np.array([float(fn(t=t, **params)) for fn in fns])


def convergence_study(system: OdeSystem | RhsLike, x0, t_span: Sequence[float], *,
                      exact: Sequence[str] | Callable[[float], Any] | None = None,
                      methods: Sequence[str] = ("euler", "heun", "rk4"),
                      step_counts: Sequence[int] = (8, 16, 32, 64, 128)) -> dict:
    """Global error at T versus h for each method, with pairwise and least-squares observed orders.

    ``exact`` gives x(t) (expressions in ``t`` and the parameters, or a callable). Without it the
    reference is RK4 at the maximum step count (a self-convergence study; reported as such).
    """
    counts = [check_size(int(n), MAX_STEPS, "step count") for n in step_counts]
    if not 2 <= len(counts) <= 8 or any(b <= a for a, b in zip(counts, counts[1:])):
        raise EngineError("step_counts needs 2 to 8 strictly increasing entries")
    t0, t1 = _span(t_span)
    x = as_vector(x0, name="initial state")
    if exact is not None:
        x_ref = _exact_fn(exact, system)(t1)
        if x_ref.size != x.size:
            raise EngineError("exact solution must give one value per state variable")
        reference = "exact solution"
    else:
        x_ref = solve_fixed(system, x, (t0, t1), MAX_STEPS, "rk4").final
        reference = f"rk4 with {MAX_STEPS} steps (self-convergence)"
    require_finite(x_ref, "reference solution")
    results = {}
    for m in methods:
        _, order, _, label = _method(m)
        hs, errs = [], []
        for n in counts:
            traj = solve_fixed(system, x, (t0, t1), n, m)
            hs.append((t1 - t0) / n)
            errs.append(float(np.max(np.abs(traj.final - x_ref))))
        hs_a, errs_a = np.asarray(hs), np.asarray(errs)
        floor = 1e-13 * max(1.0, float(np.max(np.abs(x_ref))))
        usable = errs_a > floor
        pairwise = [math.log(errs[i] / errs[i + 1]) / math.log(hs[i] / hs[i + 1])
                    if usable[i] and usable[i + 1] else None for i in range(len(hs) - 1)]
        slope = float(np.polyfit(np.log(hs_a[usable]), np.log(errs_a[usable]), 1)[0]) if usable.sum() >= 2 else None
        results[m] = {"label": label, "expected_order": order, "h": hs_a, "error": errs_a,
                      "pairwise_order": pairwise, "observed_order": slope,
                      "matches_expected": slope is not None and abs(slope - order) < 0.35}
    return {"reference": reference, "T": t1, "x_reference": x_ref, "methods": results}


def amplification_factor(method: str, z: complex) -> complex:
    """Stability function R(z) of the explicit method on y' = λy with z = hλ (y_{n+1} = R(z) y_n).

    For these methods R is the degree-p Taylor polynomial of e^z.
    """
    _, order, _, _ = _method(method)
    z = complex(z)
    if not (math.isfinite(z.real) and math.isfinite(z.imag)):
        raise EngineError("z must be finite")
    total, term = 0j, 1 + 0j
    for k in range(order + 1):
        total += term
        term *= z / (k + 1)
    return total


def dahlquist_test(method: str, lam: complex, h: float, *, steps: int = 20) -> dict:
    """Behaviour of the method on y' = λy, y(0) = 1: |R(hλ)| verdict plus the actual iterates."""
    hh = _positive(h, "h")
    lam_c = complex(lam)
    check_size(steps, MAX_STEPS, "steps")
    z = hh * lam_c
    r = amplification_factor(method, z)
    ys = [1 + 0j]
    for _ in range(steps):
        ys.append(ys[-1] * r)
        if abs(ys[-1]) > DIVERGENCE_BOUND:
            break
    return {"z": z, "R": r, "abs_R": abs(r), "stable": abs(r) <= 1 + 1e-12,
            "exact_factor": complex(np.exp(z)), "iterates": np.array(ys),
            "exact": np.exp(lam_c * hh * np.arange(len(ys)))}



def real_axis_stability_limit(method: str) -> float:
    """Largest s with |R(-s)| <= 1 on [0, s]: explicit methods need h|λ| <= s for real λ < 0."""
    lo, hi = 1.0, 3.0   # |R(-1)| < 1 < |R(-3)| for all three methods
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if abs(amplification_factor(method, -mid)) <= 1.0:
            lo = mid
        else:
            hi = mid
    return lo


def stability_region_boundary(method: str, points: int = 180) -> np.ndarray:
    """Points on |R(z)| = 1 (roots of R(z) = e^{iθ}), for drawing the stability region."""
    _, order, _, _ = _method(method)
    check_size(points, 720, "points")
    coeffs = [1.0 / math.factorial(k) for k in range(order, -1, -1)]   # highest degree first
    out = []
    for theta in np.linspace(0.0, 2 * math.pi, points, endpoint=False):
        c = np.array(coeffs, dtype=complex)
        c[-1] -= np.exp(1j * theta)
        out.extend(np.roots(c))
    return np.array(out)


def stiffness_demo(lam: float = -50.0, *, t_end: float = 1.0, step_counts: Sequence[int] = (10, 20, 40, 100),
                   methods: Sequence[str] = ("euler", "heun", "rk4")) -> dict:
    """y' = λ(y - cos t) - sin t, y(0) = 1 (exact y = cos t) with a large negative λ.

    The solution is smooth, yet explicit methods blow up unless h|λ| is inside their stability
    interval; backward Euler (implicit, solved exactly per step because the model is linear)
    stays stable for every h.
    """
    lam = _finite(lam, "lambda")
    if lam >= 0:
        raise EngineError("stiffness needs lambda < 0")
    t1 = _positive(t_end, "t_end")
    f = lambda t, y: lam * (y - np.cos(t)) - np.sin(t)  # noqa: E731 - fixed model, no user input
    runs = []
    for n in step_counts:
        check_size(int(n), MAX_STEPS, "step count")
        h = t1 / n
        for m in methods:
            r = abs(amplification_factor(m, h * lam))
            traj = solve_fixed(f, [1.0], (0.0, t1), int(n), m, on_divergence="stop")
            err = float(np.max(np.abs(traj.x[:, 0] - np.cos(traj.t))))
            runs.append({"method": m, "steps": int(n), "h": h, "h_lambda": h * lam, "abs_R": r,
                         "predicted_stable": r <= 1.0, "diverged": traj.diverged, "max_error": err,
                         "t": traj.t, "y": traj.x[:, 0]})
        y, ys = 1.0, [1.0]
        for i in range(int(n)):
            tn = (i + 1) * h
            y = (y + h * (-lam * math.cos(tn) - math.sin(tn))) / (1.0 - h * lam)
            ys.append(y)
        tt = np.linspace(0.0, t1, int(n) + 1)
        runs.append({"method": "backward_euler", "steps": int(n), "h": h, "h_lambda": h * lam,
                     "abs_R": abs(1.0 / (1.0 - h * lam)), "predicted_stable": True, "diverged": False,
                     "max_error": float(np.max(np.abs(np.asarray(ys) - np.cos(tt)))), "t": tt, "y": np.asarray(ys)})
    limits = {m: real_axis_stability_limit(m) for m in methods}
    return {"lambda": lam, "t_end": t1, "runs": runs, "stability_limit_h_lambda": limits,
            "min_stable_steps": {m: math.ceil(abs(lam) * t1 / s) for m, s in limits.items()}}

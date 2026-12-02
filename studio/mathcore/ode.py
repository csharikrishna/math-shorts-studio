"""Differential-equation engine: ODE solvers, oscillators, phase planes and grid PDEs.

Every result carries the states a lesson animates (trajectories, Newton paths, PDE
snapshots, residual histories).  User formulas are compiled only through
``studio.ai.expr.compile_expr`` (numeric) and ``studio.ai.math_truth`` (symbolic); nothing
is ever passed to ``eval``.  The adaptive high-accuracy solver is the existing Cash-Karp
integrator ``studio.ai.simulation.integrate_ode_system``; eigen-analysis reuses
``studio.mathcore.linalg.eigen``.  Independent oracles live in
``studio.mathcore.reference.ode_ref``.

Conventions (see ``_util``): bounded sizes (steps <= 5000, grid <= 201 points per axis,
snapshots <= 60), explicit inputs only, ``EngineError`` for unsupported / divergent input.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any, Callable, Sequence

import numpy as np

from studio.ai.expr import ExprError, MathExpr, compile_expr
from studio.mathcore import linalg
from studio.mathcore._util import MAX_DIM, EngineError, as_matrix, as_vector, check_size, require_finite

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


# ----------------------------------------------------------------------------- scalar first order


def solve_first_order_symbolic(rhs: str, *, y0: float | None = None, t0: float = 0.0,
                               params: dict[str, float] | None = None, method: str = "auto",
                               t_span: Sequence[float] | None = None, samples: int = 101) -> dict:
    """Closed form of y' = f(t, y) by SymPy dsolve when the equation is separable or first-order linear.

    Returns the classification, general and particular solutions (strings and LaTeX) and
    whether ``checkodesol`` verified them. Other equation types raise ``EngineError``.
    """
    import sympy as sp
    from studio.ai.math_truth import safe_sympy_from_expr

    hints = {"auto": ("1st_linear", "separable"), "linear": ("1st_linear",), "separable": ("separable",)}
    if method not in hints:
        raise EngineError("method must be 'auto', 'linear' or 'separable'")
    p = {str(k): _finite(v, f"parameter {k}") for k, v in (params or {}).items()}
    for nm in p:
        if not _IDENT.match(nm) or nm in _RESERVED or nm == "y":
            raise EngineError(f"invalid parameter name {nm!r}")
    if not isinstance(rhs, str) or not rhs.strip() or len(rhs) > 200:
        raise EngineError("rhs must be a non-empty expression of at most 200 characters")
    try:
        expr = safe_sympy_from_expr(rhs.replace("^", "**"), ("t", "y", *p))
    except (ValueError, SyntaxError) as exc:
        raise EngineError(f"cannot parse rhs: {exc}") from exc
    t, y = sp.Symbol("t", real=True), sp.Symbol("y", real=True)
    expr = sp.nsimplify(expr.subs({sp.Symbol(k, real=True): sp.nsimplify(v, rational=True) for k, v in p.items()}),
                        rational=True)
    Y = sp.Function("y")
    eq = sp.Eq(Y(t).diff(t), expr.subs(y, Y(t)))
    classes = sp.classify_ode(eq, Y(t))
    applicable = [h for h in ("separable", "1st_linear") if h in classes]
    hint = next((h for h in hints[method] if h in classes), None)
    if hint is None:
        raise EngineError(f"equation is not {('separable or first-order linear' if method == 'auto' else method)}; "
                          f"closed form not offered (classes: {', '.join(c for c in classes[:4]) or 'none'})")
    sol = sp.dsolve(eq, Y(t), hint=hint)
    sols = sol if isinstance(sol, list) else [sol]
    explicit = all(s.lhs == Y(t) for s in sols)
    verified = all(bool(sp.checkodesol(eq, s)[0]) for s in sols)
    out: dict[str, Any] = {
        "equation": f"y' = {sp.sstr(expr)}", "classes": applicable, "method": hint, "explicit": explicit,
        "general_solution": [sp.sstr(s.rhs if explicit else s) for s in sols],
        "general_latex": [sp.latex(s) for s in sols], "verified": verified, "particular_solution": None,
    }
    if y0 is None:
        return out
    yy0, tt0 = sp.nsimplify(_finite(y0, "y0"), rational=True), sp.nsimplify(_finite(t0, "t0"), rational=True)
    particular = None
    if sp.simplify(expr.subs(y, yy0)) == 0:
        particular = yy0                       # starts at an equilibrium: y stays constant
    elif explicit:
        c1 = sp.Symbol("C1")
        for s in sols:
            for cval in sp.solve(sp.Eq(s.rhs.subs(t, tt0), yy0), c1):
                cand = sp.simplify(s.rhs.subs(c1, cval))
                if sp.simplify(cand.subs(t, tt0) - yy0) == 0:
                    particular = cand
                    break
            if particular is not None:
                break
    if particular is None:
        raise EngineError("could not fit the initial condition to an explicit solution")
    out["particular_solution"] = sp.sstr(particular)
    out["particular_latex"] = sp.latex(sp.Eq(sp.Symbol("y"), particular))
    out["verified"] = verified and sp.simplify(sp.diff(particular, t) - expr.subs(y, particular)) == 0
    if t_span is not None:
        a, b = _span(t_span)
        check_size(samples, 201, "samples")
        ts = np.linspace(a, b, samples)
        vals = []
        for tv in ts:
            v = complex(sp.N(particular.subs(t, sp.Float(tv, 30)), 20))
            if abs(v.imag) > 1e-12 or not math.isfinite(v.real):
                raise EngineError(f"solution is not real/finite at t = {tv:.6g} (e.g. blow-up)")
            vals.append(v.real)
        out["t"], out["y"] = ts, np.asarray(vals)
    return out


def _samples(t_span: Sequence[float], samples: int) -> np.ndarray:
    a, b = _span(t_span)
    check_size(samples, MAX_SAMPLES, "samples")
    return np.linspace(a, b, samples)


def _eval_expr(source: str, ts: np.ndarray, what: str) -> np.ndarray:
    vals = _compile(source, ("t",), what)(t=ts)
    require_finite(vals, what)
    return vals


def exponential_model(k: float, y0: float, *, t_span: Sequence[float] = (0.0, 10.0), samples: int = 101) -> dict:
    """y' = k y: y = y0 e^{kt}, with doubling time (k > 0) or half-life (k < 0)."""
    k, y0 = _finite(k, "k"), _finite(y0, "y0")
    ts = _samples(t_span, samples)
    expr = f"{_fmt(y0)}*exp({_fmt(k)}*t)"
    kind = "growth" if k > 0 else ("decay" if k < 0 else "constant")
    return {"expression": expr, "kind": kind, "t": ts, "y": _eval_expr(expr, ts, "exponential model"),
            "doubling_time": math.log(2) / k if k > 0 else None, "half_life": math.log(2) / -k if k < 0 else None}


def logistic_model(r: float, K: float, y0: float, *, t_span: Sequence[float] = (0.0, 10.0), samples: int = 101,
                   method: str = "rk4", steps: int = 200) -> dict:
    """y' = r y (1 - y/K): closed form y = K y0 e^{rt} / (K + y0 (e^{rt} - 1)) beside a numeric solve."""
    r, K, y0 = _finite(r, "r"), _positive(K, "K"), _finite(y0, "y0")
    if y0 < 0:
        raise EngineError("logistic population y0 must be >= 0")
    a, b = _span(t_span)
    tau = f"(t - {_fmt(a)})"
    shifted = f"{_fmt(K)}*{_fmt(y0)}*exp({_fmt(r)}*{tau})/({_fmt(K)} + {_fmt(y0)}*(exp({_fmt(r)}*{tau}) - 1))"
    ts = _samples((a, b), samples)
    closed = _eval_expr(shifted, ts, "logistic closed form")
    sys_ = make_system(["y"], ["r*y*(1 - y/K)"], {"r": r, "K": K})
    traj = solve_fixed(sys_, [y0], (a, b), steps, method)
    exact_on_grid = _eval_expr(shifted, traj.t, "logistic closed form")
    infl = math.log((K - y0) / y0) / r + a if r > 0 and 0 < y0 < K / 2 else None
    return {"expression": shifted, "t": ts, "y": closed, "numeric": traj,
            "numeric_max_error": float(np.max(np.abs(traj.x[:, 0] - exact_on_grid))),
            "inflection_time": infl,
            "equilibria": [{"y": 0.0, "stable": r < 0}, {"y": K, "stable": r > 0}]}


# ----------------------------------------------------------------------------- second order


def second_order_homogeneous(a: float, b: float, c: float, x0: float, v0: float, *,
                             t_span: Sequence[float] = (0.0, 10.0), samples: int = 201) -> dict:
    """a x'' + b x' + c x = 0, x(0)=x0, x'(0)=v0: characteristic roots, regime and closed form."""
    a, b, c = _finite(a, "a"), _finite(b, "b"), _finite(c, "c")
    x0, v0 = _finite(x0, "x0"), _finite(v0, "v0")
    if a == 0:
        raise EngineError("a must be nonzero for a second-order equation")
    if a < 0:
        a, b, c = -a, -b, -c
    disc = b * b - 4 * a * c
    tol = 1e-12 * max(b * b, 4 * abs(a * c), 1e-300)
    if abs(disc) <= tol:
        r = -b / (2 * a)
        roots = [complex(r), complex(r)]
        c1, c2 = x0, v0 - r * x0
        form = "repeated"
        expr = f"({_fmt(c1)} + {_fmt(c2)}*t)*exp({_fmt(r)}*t)"
        coeffs = {"C1": c1, "C2": c2, "r": r}
    elif disc > 0:
        sq = math.sqrt(disc)
        r1, r2 = (-b + sq) / (2 * a), (-b - sq) / (2 * a)
        roots = [complex(r1), complex(r2)]
        c2 = (v0 - r1 * x0) / (r2 - r1)
        c1 = x0 - c2
        form = "real distinct"
        expr = f"{_fmt(c1)}*exp({_fmt(r1)}*t) + {_fmt(c2)}*exp({_fmt(r2)}*t)"
        coeffs = {"C1": c1, "C2": c2, "r1": r1, "r2": r2}
    else:
        alpha, beta = -b / (2 * a), math.sqrt(-disc) / (2 * a)
        roots = [complex(alpha, beta), complex(alpha, -beta)]
        c1, c2 = x0, (v0 - alpha * x0) / beta
        form = "complex conjugate"
        expr = f"exp({_fmt(alpha)}*t)*({_fmt(c1)}*cos({_fmt(beta)}*t) + {_fmt(c2)}*sin({_fmt(beta)}*t))"
        coeffs = {"C1": c1, "C2": c2, "alpha": alpha, "beta": beta}
    oscillator = c / a > 0
    zeta = b / (2 * math.sqrt(a * c)) if oscillator else None
    if not oscillator:
        regime = "non-oscillator (c/a <= 0)"
    elif b == 0:
        regime = "undamped"
    elif form == "repeated":
        regime = "critically damped"
    elif form == "real distinct":
        regime = "overdamped"
    else:
        regime = "underdamped"
    max_re = max(z.real for z in roots)
    stability = ("asymptotically stable" if max_re < 0 else
                 "marginally stable" if max_re == 0 and not (form == "repeated" and roots[0] == 0) else "unstable")
    ts = _samples(t_span, samples)
    return {"a": a, "b": b, "c": c, "discriminant": disc, "roots": roots, "form": form, "regime": regime,
            "damping_ratio": zeta, "negatively_damped": b < 0, "stability": stability,
            "coefficients": coeffs, "expression": expr, "t": ts, "x": _eval_expr(expr, ts, "solution")}


def simple_harmonic_motion(m: float, k: float, x0: float, v0: float, *, t_span: Sequence[float] = (0.0, 10.0),
                           samples: int = 201) -> dict:
    """m x'' + k x = 0: x = A cos(ωt - φ), with constant total energy."""
    m, k = _positive(m, "m"), _positive(k, "k")
    base = second_order_homogeneous(m, 0.0, k, x0, v0, t_span=t_span, samples=samples)
    w = math.sqrt(k / m)
    amp = math.hypot(base["coefficients"]["C1"], base["coefficients"]["C2"])
    phase = math.atan2(v0 / w, x0)
    ts = base["t"]
    v = -amp * w * np.sin(w * ts - phase)
    ke, pe = 0.5 * m * v ** 2, 0.5 * k * base["x"] ** 2
    return {**base, "omega": w, "period": 2 * math.pi / w, "frequency": w / (2 * math.pi), "amplitude": amp,
            "phase": phase, "amplitude_form": f"{_fmt(amp)}*cos({_fmt(w)}*t - {_fmt(phase)})", "v": v,
            "kinetic": ke, "potential": pe, "energy": 0.5 * m * v0 ** 2 + 0.5 * k * x0 ** 2}


def damped_oscillator(m: float, c: float, k: float, x0: float, v0: float, *, t_span: Sequence[float] = (0.0, 10.0),
                      samples: int = 401) -> dict:
    """m x'' + c x' + k x = 0 with c >= 0: regime, ζ, ω0, ωd and the decaying energy E(t)."""
    m, k = _positive(m, "m"), _positive(k, "k")
    c = _finite(c, "c")
    if c < 0:
        raise EngineError("damping c must be >= 0 (use second_order_homogeneous for negative damping)")
    base = second_order_homogeneous(m, c, k, x0, v0, t_span=t_span, samples=samples)
    w0 = math.sqrt(k / m)
    zeta = c / (2 * math.sqrt(m * k))
    ts = base["t"]
    v = _velocity(base, ts)
    energy = 0.5 * m * v ** 2 + 0.5 * k * base["x"] ** 2
    return {**base, "omega0": w0, "zeta": zeta, "omega_d": w0 * math.sqrt(1 - zeta ** 2) if zeta < 1 else None,
            "quality_factor": 1 / (2 * zeta) if zeta > 0 else None, "v": v, "energy": energy,
            "energy_dissipation_rate": -c * v ** 2,
            "energy_non_increasing": bool(np.all(np.diff(energy) <= 1e-10 * max(1.0, float(energy[0]))))}


def _velocity(sol: dict, ts: np.ndarray) -> np.ndarray:
    """Exact derivative of a second_order_homogeneous closed form."""
    co = sol["coefficients"]
    if sol["form"] == "repeated":
        r = co["r"]
        return np.exp(r * ts) * (co["C2"] + r * (co["C1"] + co["C2"] * ts))
    if sol["form"] == "real distinct":
        return co["C1"] * co["r1"] * np.exp(co["r1"] * ts) + co["C2"] * co["r2"] * np.exp(co["r2"] * ts)
    al, be = co["alpha"], co["beta"]
    cs, sn = np.cos(be * ts), np.sin(be * ts)
    return np.exp(al * ts) * ((al * co["C1"] + be * co["C2"]) * cs + (al * co["C2"] - be * co["C1"]) * sn)


def forced_steady_state(m: float, c: float, k: float, F0: float, omega: float) -> dict:
    """Steady state of m x'' + c x' + k x = F0 cos(ωt): x = X cos(ωt - δ), δ in [0, π] is the lag."""
    m, k, c = _positive(m, "m"), _positive(k, "k"), _finite(c, "c")
    F0, w = _finite(F0, "F0"), _finite(omega, "omega")
    if c < 0 or w < 0:
        raise EngineError("need c >= 0 and omega >= 0")
    re_, im_ = k - m * w * w, c * w
    den = math.hypot(re_, im_)
    if den <= 1e-14 * k:
        raise EngineError("undamped drive exactly at resonance: no bounded steady state (amplitude grows like t)")
    return {"amplitude": abs(F0) / den, "phase_lag": math.atan2(im_, re_), "static_deflection": abs(F0) / k,
            "gain": k / den}


def frequency_response(m: float, c: float, k: float, F0: float = 1.0, *, omega_range: Sequence[float] | None = None,
                       points: int = 200) -> dict:
    """Amplitude and phase versus driving frequency, and the resonance peak *only if it exists*.

    A peak above the static response exists iff ζ < 1/√2, at ω_r = ω0 √(1 - 2ζ²) with amplitude
    F0 / (k · 2ζ √(1 - ζ²)). With c = 0 the response is unbounded at ω0 (reported, not plotted).
    """
    m, k, c = _positive(m, "m"), _positive(k, "k"), _finite(c, "c")
    if c < 0:
        raise EngineError("damping c must be >= 0")
    F0 = _finite(F0, "F0")
    check_size(points, MAX_SAMPLES, "points")
    w0 = math.sqrt(k / m)
    zeta = c / (2 * math.sqrt(m * k))
    lo, hi = (0.0, 3.0 * w0) if omega_range is None else (_finite(omega_range[0], "omega min"), _finite(omega_range[1], "omega max"))
    if lo < 0 or hi <= lo:
        raise EngineError("omega_range must satisfy 0 <= min < max")
    ws = np.linspace(lo, hi, points)
    if c == 0:
        ws = ws[np.abs(ws - w0) > 1e-3 * w0]
    den = np.hypot(k - m * ws ** 2, c * ws)
    amp, phase = np.abs(F0) / den, np.arctan2(c * ws, k - m * ws ** 2)
    if c == 0:
        res = {"exists": True, "unbounded": True, "omega": w0, "amplitude": None,
               "note": "undamped: amplitude grows without bound as omega -> omega0"}
    elif zeta < 1 / math.sqrt(2):
        res = {"exists": True, "unbounded": False, "omega": w0 * math.sqrt(1 - 2 * zeta ** 2),
               "amplitude": abs(F0) / (k * 2 * zeta * math.sqrt(1 - zeta ** 2)),
               "note": "peak exceeds the static deflection because zeta < 1/sqrt(2)"}
    else:
        res = {"exists": False, "unbounded": False, "omega": None, "amplitude": None,
               "note": "zeta >= 1/sqrt(2): amplitude decreases monotonically from the static deflection F0/k"}
    return {"omega0": w0, "zeta": zeta, "omega": ws, "amplitude": amp, "phase_lag": phase,
            "static_deflection": abs(F0) / k, "resonance": res}


def forced_oscillator_solution(a: float, b: float, c: float, forcing: dict, x0: float, v0: float, *,
                               t_span: Sequence[float] = (0.0, 10.0), samples: int = 201) -> dict:
    """a x'' + b x' + c x = F(t) split as x = x_h + x_p (undetermined coefficients).

    ``forcing`` is ``{"kind": "sinusoid", "F0": .., "G0": .., "omega": ..}`` meaning
    F0 cos ωt + G0 sin ωt, or ``{"kind": "polynomial", "coefficients": [q0, q1, ...]}`` (degree <= 4).
    """
    a, b, c = _finite(a, "a"), _finite(b, "b"), _finite(c, "c")
    if a == 0:
        raise EngineError("a must be nonzero")
    kind = forcing.get("kind") if isinstance(forcing, dict) else None
    resonant = False
    if kind == "sinusoid":
        F0, G0, w = _finite(forcing.get("F0", 0.0), "F0"), _finite(forcing.get("G0", 0.0), "G0"), _positive(forcing.get("omega"), "omega")
        D, E = c - a * w * w, b * w
        if math.hypot(D, E) <= 1e-12 * max(abs(c), a * w * w, 1e-300):
            resonant = True                                   # b = 0 and c = a ω²: x_p = t (A cos + B sin)
            A, B = -G0 / (2 * a * w), F0 / (2 * a * w)
            xp_expr = f"t*({_fmt(A)}*cos({_fmt(w)}*t) + {_fmt(B)}*sin({_fmt(w)}*t))"
            xp0, vp0 = 0.0, A
        else:
            A, B = np.linalg.solve(np.array([[D, E], [-E, D]]), np.array([F0, G0]))
            A, B = float(A), float(B)
            xp_expr = f"{_fmt(A)}*cos({_fmt(w)}*t) + {_fmt(B)}*sin({_fmt(w)}*t)"
            xp0, vp0 = A, B * w
        forcing_expr = f"{_fmt(F0)}*cos({_fmt(w)}*t) + {_fmt(G0)}*sin({_fmt(w)}*t)"
        particular = {"A": A, "B": B, "omega": w, "amplitude": math.hypot(A, B)}
    elif kind == "polynomial":
        q = as_vector(forcing.get("coefficients"), max_len=5, name="polynomial coefficients")
        n = q.size - 1
        s = 0 if c != 0 else (1 if b != 0 else 2)             # resonance with the r = 0 root multiplies by t^s
        M = np.zeros((n + 1, n + 1))
        for j in range(n + 1):                                 # L[t^m] = a m(m-1) t^{m-2} + b m t^{m-1} + c t^m
            mpow = j + s
            for coef, pw in ((a * mpow * (mpow - 1), mpow - 2), (b * mpow, mpow - 1), (c, mpow)):
                if coef != 0 and 0 <= pw <= n:
                    M[pw, j] += coef
        d = np.linalg.solve(M, q)
        resonant = s > 0
        xp_expr = " + ".join(f"{_fmt(dj)}*t**{j + s}" for j, dj in enumerate(d))
        powers = {j + s: float(dj) for j, dj in enumerate(d)}
        xp0, vp0 = powers.get(0, 0.0), powers.get(1, 0.0)
        forcing_expr = " + ".join(f"{_fmt(qj)}*t**{j}" for j, qj in enumerate(q))
        particular = {"coefficients_by_power": powers, "shift_power": s}
    else:
        raise EngineError("forcing kind must be 'sinusoid' or 'polynomial'")
    hom = second_order_homogeneous(a, b, c, _finite(x0, "x0") - xp0, _finite(v0, "v0") - vp0,
                                   t_span=t_span, samples=samples)
    ts = hom["t"]
    xp = _eval_expr(xp_expr, ts, "particular solution")
    return {"forcing_expression": forcing_expr, "resonant_forcing": resonant, "particular": particular,
            "particular_expression": xp_expr, "homogeneous_expression": hom["expression"],
            "expression": f"{hom['expression']} + {xp_expr}", "homogeneous": hom, "t": ts,
            "x_h": hom["x"], "x_p": xp, "x": hom["x"] + xp}


# ----------------------------------------------------------------------------- linear systems & phase plane


def classify_linear_2d(A) -> dict:
    """Equilibrium type of x' = A x (2x2) from trace τ and determinant Δ."""
    m = as_matrix(A, square=True)
    if m.shape != (2, 2):
        raise EngineError("trace-determinant classification is for 2x2 systems")
    tr, det = float(np.trace(m)), float(np.linalg.det(m))
    disc = tr * tr - 4 * det
    scale = max(1.0, float(np.max(np.abs(m)))) ** 2
    tol = 1e-10 * scale
    stab = "stable" if tr < -tol else "unstable"
    if abs(det) <= tol:
        kind = "degenerate (non-isolated equilibria)"
    elif det < 0:
        kind = "saddle"
    elif abs(disc) <= tol:
        star = abs(m[0, 1]) <= tol and abs(m[1, 0]) <= tol
        kind = f"{stab} {'star' if star else 'degenerate node'}"
    elif disc > 0:
        kind = f"{stab} node"
    elif abs(tr) <= tol:
        kind = "center"
    else:
        kind = f"{stab} spiral"
    return {"trace": tr, "determinant": det, "discriminant": disc, "type": kind}


def linear_system_solution(A, x0, *, t_span: Sequence[float] = (0.0, 10.0), samples: int = 201) -> dict:
    """x' = A x by eigen-decomposition x(t) = V e^{Λt} V^{-1} x0 (repeated 2x2 eigenvalue: e^{λt}(I + t(A - λI)))."""
    m = as_matrix(A, square=True)
    x = as_vector(x0, max_len=m.shape[0], name="initial state")
    if x.size != m.shape[0]:
        raise EngineError("initial state dimension must match A")
    ts = _samples(t_span, samples)
    e = linalg.eigen(m)
    V = e.vectors.astype(complex)
    cond = float(np.linalg.cond(V))
    if math.isfinite(cond) and cond < 1e8:
        coef = np.linalg.solve(V, x.astype(complex))
        with np.errstate(over="raise"):
            try:
                xs = (V @ (coef[:, None] * np.exp(np.outer(e.values, ts)))).T.real
            except FloatingPointError as exc:
                raise EngineError("solution overflows on this time span") from exc
        method = "eigen decomposition"
    elif m.shape == (2, 2):
        lam = float(np.trace(m)) / 2
        N = m - lam * np.eye(2)
        xs = np.array([math.exp(lam * t) * (x + t * (N @ x)) for t in ts])
        coef, method = None, "repeated eigenvalue (defective): e^{lambda t}(I + t N)"
    else:
        raise EngineError("defective matrix larger than 2x2: Jordan-form solution not supported")
    require_finite(xs, "linear system solution")
    return {"eigenvalues": e.values, "eigenvectors": e.vectors, "modal_coefficients": coef, "method": method,
            "t": ts, "x": xs, "classification": classify_linear_2d(m) if m.shape == (2, 2) else None}


def direction_field(system: OdeSystem, x_range: Sequence[float], y_range: Sequence[float], *, nx: int = 15,
                    ny: int = 15, t: float = 0.0) -> dict:
    """Slope arrows of a 2D system on a grid (raw and unit vectors; zero vectors marked)."""
    if not isinstance(system, OdeSystem) or system.dim != 2:
        raise EngineError("direction field needs a 2D OdeSystem")
    check_size(nx, MAX_FIELD, "nx")
    check_size(ny, MAX_FIELD, "ny")
    (x0, x1), (y0, y1) = _span(x_range), _span(y_range)
    X, Y = np.meshgrid(np.linspace(x0, x1, nx), np.linspace(y0, y1, ny))
    U, Vv = system(_finite(t, "t"), np.stack([X, Y]))
    mag = np.hypot(U, Vv)
    ok = np.isfinite(mag)
    safe = np.where(ok & (mag > 0), mag, 1.0)
    return {"x": X, "y": Y, "u": np.where(ok, U, 0.0), "v": np.where(ok, Vv, 0.0), "magnitude": np.where(ok, mag, 0.0),
            "unit_u": np.where(ok, U / safe, 0.0), "unit_v": np.where(ok, Vv / safe, 0.0), "defined": ok}


def seed_grid(x_range: Sequence[float], y_range: Sequence[float], n: int = 4) -> np.ndarray:
    """n x n evenly spaced interior seeds (n <= 4 keeps phase portraits within MAX_SEEDS)."""
    check_size(n, 4, "n")
    (x0, x1), (y0, y1) = _span(x_range), _span(y_range)
    xs = x0 + (np.arange(n) + 0.5) * (x1 - x0) / n
    ys = y0 + (np.arange(n) + 0.5) * (y1 - y0) / n
    return np.array([[a, b] for a in xs for b in ys])


def phase_portrait(system: OdeSystem, seeds, *, t_span: Sequence[float] = (0.0, 10.0), steps: int = 400,
                   method: str = "rk4", x_range: Sequence[float] = (-3.0, 3.0), y_range: Sequence[float] = (-3.0, 3.0),
                   field_n: int = 15, backward: bool = False) -> dict:
    """Trajectories from seed initial conditions plus direction-field samples for a 2D system.

    Trajectories that leave a window three times the plot box are truncated (``left_window``).
    """
    if not isinstance(system, OdeSystem) or system.dim != 2:
        raise EngineError("phase portrait needs a 2D OdeSystem")
    pts = np.asarray(seeds, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2 or not 1 <= pts.shape[0] <= MAX_SEEDS:
        raise EngineError(f"seeds must be 1 to {MAX_SEEDS} points (x, y)")
    (xa, xb), (ya, yb) = _span(x_range), _span(y_range)
    cx, cy, wx, wy = (xa + xb) / 2, (ya + yb) / 2, 1.5 * (xb - xa), 1.5 * (yb - ya)
    t0, t1 = _span(t_span)
    spans = [(t0, t1)] + ([(t0, 2 * t0 - t1)] if backward else [])
    trajs = []
    for p in pts:
        for span in spans:
            tr = solve_fixed(system, p, span, steps, method, on_divergence="stop")
            outside = (np.abs(tr.x[:, 0] - cx) > wx) | (np.abs(tr.x[:, 1] - cy) > wy)
            cut = int(np.argmax(outside)) if outside.any() else len(tr.t)
            trajs.append({"seed": p, "direction": "forward" if span[1] > span[0] else "backward",
                          "t": tr.t[:max(cut, 1)], "x": tr.x[:max(cut, 1)], "left_window": bool(outside.any()),
                          "diverged": tr.diverged})
    return {"trajectories": trajs, "field": direction_field(system, (xa, xb), (ya, yb), nx=field_n, ny=field_n)}


def _jacobian(f: Callable[[np.ndarray], np.ndarray], x: np.ndarray) -> np.ndarray:
    """Central differences with one Richardson extrapolation (error ~ h^4)."""
    n = x.size
    J = np.zeros((n, n))
    for j in range(n):
        h = 1e-3 * max(1.0, abs(x[j]))
        e = np.zeros(n)
        e[j] = 1.0
        d1 = (f(x + h * e) - f(x - h * e)) / (2 * h)
        d2 = (f(x + 0.5 * h * e) - f(x - 0.5 * h * e)) / h
        J[:, j] = (4 * d2 - d1) / 3
    return J


def classify_equilibrium(J) -> dict:
    """Linearized stability of an equilibrium from its Jacobian (eigenvalues via linalg.eigen)."""
    m = as_matrix(J, square=True)
    vals = linalg.eigen(m).values
    re = np.real(vals)
    tol = 1e-8 * max(1.0, float(np.max(np.abs(vals))))
    hyperbolic = bool(np.all(np.abs(re) > tol))
    if m.shape == (2, 2):
        kind = classify_linear_2d(m)["type"]
        if not hyperbolic:
            kind += " (linearization inconclusive)"
    elif not hyperbolic:
        kind = "non-hyperbolic (linearization inconclusive)"
    elif np.all(re < 0):
        kind = "asymptotically stable"
    elif np.all(re > 0):
        kind = "unstable (source)"
    else:
        kind = "saddle"
    stability = ("asymptotically stable" if hyperbolic and np.all(re < 0) else
                 "unstable" if np.any(re > tol) else "undetermined by linearization")
    return {"jacobian": m, "eigenvalues": vals, "hyperbolic": hyperbolic, "type": kind, "stability": stability}


def find_equilibria(system: OdeSystem, ranges: Sequence[Sequence[float]], *, seeds_per_axis: int = 6,
                    tol: float = 1e-10, max_newton: int = 50, t: float = 0.0) -> list[dict]:
    """Equilibria of an autonomous system inside a box: Newton from a seed grid, deduplicated, classified."""
    if not isinstance(system, OdeSystem):
        raise EngineError("find_equilibria needs a compiled OdeSystem")
    n = system.dim
    if len(ranges) != n:
        raise EngineError("one (min, max) range per state variable")
    box = np.array([_span(r) for r in ranges])
    check_size(seeds_per_axis, 20, "seeds_per_axis")
    if seeds_per_axis ** n > 400:
        raise EngineError("seed grid exceeds 400 points; lower seeds_per_axis")
    check_size(max_newton, 200, "max_newton")
    tt = _finite(t, "t")
    f = lambda x: system(tt, x)  # noqa: E731
    axes = [np.linspace(lo, hi, seeds_per_axis) for lo, hi in box]
    seeds = np.array(np.meshgrid(*axes, indexing="ij")).reshape(n, -1).T
    width = box[:, 1] - box[:, 0]
    found: list[dict] = []
    for s in seeds:
        x, path = s.copy(), [s.copy()]
        ok = False
        with np.errstate(all="ignore"):
            for _ in range(max_newton):
                fx = f(x)
                if not np.all(np.isfinite(fx)):
                    break
                J = _jacobian(f, x)
                try:
                    dx = np.linalg.solve(J, -fx)
                except np.linalg.LinAlgError:
                    break
                x = x + dx
                path.append(x.copy())
                if not np.all(np.isfinite(x)) or np.any(np.abs(x - box.mean(axis=1)) > 10 * width):
                    break
                if float(np.max(np.abs(dx))) <= tol * (1 + float(np.max(np.abs(x)))) and \
                        float(np.max(np.abs(f(x)))) <= 1e-9:
                    ok = True
                    break
        if not ok or np.any(x < box[:, 0] - 1e-9 * width) or np.any(x > box[:, 1] + 1e-9 * width):
            continue
        if any(float(np.max(np.abs(x - q["point"]))) <= 1e-6 * (1 + float(np.max(np.abs(x)))) for q in found):
            continue
        found.append({"point": x, "seed": s, "newton_path": np.array(path), "residual": float(np.max(np.abs(f(x))))})
    for q in found:
        q.update(classify_equilibrium(_jacobian(f, q["point"])))
    found.sort(key=lambda q: tuple(np.round(q["point"], 9)))
    return found


def lotka_volterra(alpha: float, beta: float, delta: float, gamma: float, x0: float, y0: float, *,
                   t_end: float = 30.0, steps: int = 3000, method: str = "rk4") -> dict:
    """Prey x' = αx - βxy, predator y' = δxy - γy with conserved V = δx - γ ln x + βy - α ln y."""
    al, be, de, ga = (_positive(v, n) for v, n in ((alpha, "alpha"), (beta, "beta"), (delta, "delta"), (gamma, "gamma")))
    x0, y0 = _positive(x0, "x0"), _positive(y0, "y0")
    sys_ = make_system(["x", "y"], ["alpha*x - beta*x*y", "delta*x*y - gamma*y"],
                       {"alpha": al, "beta": be, "delta": de, "gamma": ga})
    tr = solve_fixed(sys_, [x0, y0], (0.0, _positive(t_end, "t_end")), steps, method)
    xs, ys = tr.x[:, 0], tr.x[:, 1]
    if np.any(xs <= 0) or np.any(ys <= 0):
        raise EngineError("populations left the positive quadrant: step size too large")
    inv = de * xs - ga * np.log(xs) + be * ys - al * np.log(ys)
    xe = ga / de
    up = np.nonzero((xs[:-1] < xe) & (xs[1:] >= xe))[0]
    cross = [tr.t[i] + (xe - xs[i]) / (xs[i + 1] - xs[i]) * (tr.t[i + 1] - tr.t[i]) for i in up]
    return {"system": {"state_vars": sys_.state_vars, "rhs": sys_.rhs_exprs, "params": sys_.params}, "trajectory": tr, "invariant": inv,
            "invariant_drift": float(np.max(np.abs(inv - inv[0])) / max(1.0, abs(float(inv[0])))),
            "equilibria": [{"point": np.array([0.0, 0.0]), **classify_linear_2d([[al, 0.0], [0.0, -ga]])},
                           {"point": np.array([xe, al / be]), **classify_linear_2d([[0.0, -be * xe], [de * al / be, 0.0]])}],
            "period_estimate": float(np.mean(np.diff(cross))) if len(cross) >= 2 else None,
            "small_oscillation_period": 2 * math.pi / math.sqrt(al * ga)}


def damped_pendulum(g_over_l: float, damping: float, theta0: float, omega0: float, *, t_end: float = 20.0,
                    steps: int = 2000, method: str = "rk4") -> dict:
    """θ'' + b θ' + (g/L) sin θ = 0 through the generic RHS path, with energy and small-angle comparison."""
    k, b = _positive(g_over_l, "g_over_l"), _finite(damping, "damping")
    if b < 0:
        raise EngineError("damping must be >= 0")
    sys_ = make_system(["theta", "omega"], ["omega", "-b*omega - k*sin(theta)"], {"b": b, "k": k})
    tr = solve_fixed(sys_, [theta0, omega0], (0.0, _positive(t_end, "t_end")), steps, method)
    th, om = tr.x[:, 0], tr.x[:, 1]
    energy = 0.5 * om ** 2 + k * (1 - np.cos(th))
    lin = second_order_homogeneous(1.0, b, k, theta0, omega0, t_span=(0.0, tr.t[-1]), samples=len(tr.t))
    return {"system": {"state_vars": sys_.state_vars, "rhs": sys_.rhs_exprs, "params": sys_.params}, "trajectory": tr, "energy": energy,
            "energy_non_increasing": bool(np.all(np.diff(energy) <= 1e-9 * max(1.0, float(energy[0])))),
            "small_angle_solution": lin["expression"],
            "small_angle_max_difference": float(np.max(np.abs(lin["x"] - th))),
            "equilibria": find_equilibria(sys_, [(-4.0, 4.0), (-1.0, 1.0)], seeds_per_axis=9)}


# ----------------------------------------------------------------------------- PDEs on bounded grids


def _grid(length: float, nx: int) -> tuple[np.ndarray, float]:
    L = _positive(length, "length")
    check_size(nx, MAX_GRID_POINTS, "nx")
    if nx < 3:
        raise EngineError("need at least 3 grid points")
    return np.linspace(0.0, L, nx), L / (nx - 1)


def _time_steps(dt: float, t_end: float) -> int:
    dt, t_end = _positive(dt, "dt"), _positive(t_end, "t_end")
    n = int(math.ceil(t_end / dt - 1e-9))
    if n > MAX_STEPS:
        raise EngineError(f"t_end/dt = {n} steps exceeds the bounded {MAX_STEPS}")
    return max(n, 1)


def heat_equation_ftcs(alpha: float, length: float, nx: int, dt: float, t_end: float, initial: Any, *,
                       left: float = 0.0, right: float = 0.0, snapshots: int = 30,
                       allow_unstable: bool = False) -> dict:
    """u_t = α u_xx on [0, L] with Dirichlet ends by explicit FTCS.

    Stability requires r = α dt/dx² <= 1/2. Violations raise unless ``allow_unstable`` (then the
    run is shown and blow-up is detected and reported instead of returning garbage).
    """
    a = _positive(alpha, "alpha")
    xg, dx = _grid(length, nx)
    steps = _time_steps(dt, t_end)
    r = a * dt / dx ** 2
    stable = r <= 0.5 + 1e-12
    if not stable and not allow_unstable:
        raise EngineError(f"FTCS unstable: r = alpha*dt/dx^2 = {r:.4g} > 1/2; use dt <= {0.5 * dx * dx / a:.4g}")
    left, right = _finite(left, "left"), _finite(right, "right")
    u = _profile(initial, "x", xg, "initial condition")
    u[0], u[-1] = left, right
    scale = max(1.0, float(np.max(np.abs(u))))
    keep = set(_snapshot_indices(steps, snapshots))
    snaps_t, snaps_u, amp = [0.0], [u.copy()], [float(np.max(np.abs(u)))]
    blew_up, done = False, 0
    for n in range(1, steps + 1):
        with np.errstate(all="ignore"):
            u[1:-1] = u[1:-1] + r * (u[2:] - 2 * u[1:-1] + u[:-2])
        m = float(np.max(np.abs(u)))
        if not math.isfinite(m) or m > 1e6 * scale:
            if not allow_unstable:
                raise EngineError("FTCS solution became non-finite")
            blew_up = True
            break
        amp.append(m)
        done = n
        if n in keep:
            snaps_t.append(n * dt)
            snaps_u.append(u.copy())
    return {"x": xg, "dx": dx, "dt": float(dt), "r": r, "stability_limit": 0.5, "stable": stable,
            "steps": done, "t_final": done * dt, "blew_up": blew_up, "blow_up_step": done + 1 if blew_up else None,
            "max_amplitude": np.asarray(amp), "snapshot_t": np.asarray(snaps_t), "snapshots": np.asarray(snaps_u),
            "final": u.copy() if not blew_up else None,
            "max_principle_ok": bool(max(amp) <= max(abs(left), abs(right), amp[0]) * (1 + 1e-12) + 1e-15)}


def wave_equation_leapfrog(c: float, length: float, nx: int, dt: float, t_end: float, displacement: Any,
                           velocity: Any = 0.0, *, snapshots: int = 30, allow_unstable: bool = False) -> dict:
    """u_tt = c² u_xx on [0, L] with fixed ends u = 0, centered leapfrog; CFL C = c dt/dx <= 1."""
    cc = _positive(c, "c")
    xg, dx = _grid(length, nx)
    steps = _time_steps(dt, t_end)
    C = cc * dt / dx
    stable = C <= 1 + 1e-12
    if not stable and not allow_unstable:
        raise EngineError(f"leapfrog violates CFL: C = c*dt/dx = {C:.4g} > 1; use dt <= {dx / cc:.4g}")
    u0 = _profile(displacement, "x", xg, "initial displacement")
    v0 = _profile(velocity, "x", xg, "initial velocity")
    u0[0] = u0[-1] = 0.0
    v0[0] = v0[-1] = 0.0
    c2 = C * C
    u1 = u0.copy()
    u1[1:-1] = u0[1:-1] + dt * v0[1:-1] + 0.5 * c2 * (u0[2:] - 2 * u0[1:-1] + u0[:-2])   # Taylor start
    scale = max(1.0, float(np.max(np.abs(u0))), float(np.max(np.abs(v0))) * float(t_end))
    keep = set(_snapshot_indices(steps, snapshots))
    snaps_t, snaps_u = [0.0], [u0.copy()]
    if 1 in keep:
        snaps_t.append(dt)
        snaps_u.append(u1.copy())
    amp = [float(np.max(np.abs(u0))), float(np.max(np.abs(u1)))]
    prev, cur = u0, u1
    blew_up, done = False, 1
    for n in range(2, steps + 1):
        nxt = np.zeros_like(cur)
        with np.errstate(all="ignore"):
            nxt[1:-1] = 2 * cur[1:-1] - prev[1:-1] + c2 * (cur[2:] - 2 * cur[1:-1] + cur[:-2])
        m = float(np.max(np.abs(nxt)))
        if not math.isfinite(m) or m > 1e6 * scale:
            if not allow_unstable:
                raise EngineError("wave solution became non-finite")
            blew_up = True
            break
        prev, cur = cur, nxt
        amp.append(m)
        done = n
        if n in keep:
            snaps_t.append(n * dt)
            snaps_u.append(cur.copy())
    return {"x": xg, "dx": dx, "dt": float(dt), "courant": C, "stable": stable, "steps": done,
            "t_final": done * dt, "blew_up": blew_up, "max_amplitude": np.asarray(amp),
            "snapshot_t": np.asarray(snaps_t), "snapshots": np.asarray(snaps_u),
            "final": cur.copy() if not blew_up else None}


def laplace_2d(nx: int, ny: int, *, lx: float = 1.0, ly: float = 1.0, bottom: Any = 0.0, top: Any = 0.0,
               left: Any = 0.0, right: Any = 0.0, method: str = "gauss_seidel", omega: float = 1.0,
               tol: float = 1e-8, max_iter: int = MAX_STEPS, snapshots: int = 20) -> dict:
    """∇²u = 0 on [0,lx]x[0,ly] with Dirichlet data (bottom/top in x, left/right in y).

    ``jacobi`` updates from the previous iterate; ``gauss_seidel`` uses red-black ordering
    (with over-relaxation when ``omega`` > 1). ``residual_history`` is the max point update
    per iteration; ``laplacian_residual`` the max discrete-Laplacian magnitude at the end.
    Snapshots are taken at iterations 0, 1, 2, 4, 8, ... and at the last iteration.
    """
    if method not in ("jacobi", "gauss_seidel"):
        raise EngineError("method must be 'jacobi' or 'gauss_seidel'")
    xg, dx = _grid(lx, nx)
    yg, dy = _grid(ly, ny)
    w = _finite(omega, "omega")
    if not 0 < w < 2 or (method == "jacobi" and w != 1.0):
        raise EngineError("omega must be in (0, 2) and equal 1 for Jacobi")
    check_size(max_iter, MAX_STEPS, "max_iter")
    tol = _positive(tol, "tol")
    check_size(snapshots, MAX_SNAPSHOTS, "snapshots")
    u = np.zeros((ny, nx))
    u[:, 0] = _profile(left, "y", yg, "left boundary")
    u[:, -1] = _profile(right, "y", yg, "right boundary")
    u[0, :] = _profile(bottom, "x", xg, "bottom boundary")
    u[-1, :] = _profile(top, "x", xg, "top boundary")
    wx, wy = dy * dy / (2 * (dx * dx + dy * dy)), dx * dx / (2 * (dx * dx + dy * dy))
    jj, ii = np.meshgrid(np.arange(1, ny - 1), np.arange(1, nx - 1), indexing="ij")
    colors = [(jj + ii) % 2 == 0, (jj + ii) % 2 == 1]

    def avg(v: np.ndarray) -> np.ndarray:
        return wx * (v[1:-1, 2:] + v[1:-1, :-2]) + wy * (v[2:, 1:-1] + v[:-2, 1:-1])

    snap_iters = {0} | {2 ** k for k in range(13)}
    snaps_i, snaps_u, hist = [0], [u.copy()], []
    converged, it = False, 0
    for it in range(1, max_iter + 1):
        old = u[1:-1, 1:-1].copy()
        if method == "jacobi":
            u[1:-1, 1:-1] = avg(u)
        else:
            for mask in colors:
                inner = u[1:-1, 1:-1]
                inner[mask] = inner[mask] + w * (avg(u)[mask] - inner[mask])
        change = float(np.max(np.abs(u[1:-1, 1:-1] - old))) if old.size else 0.0
        if not math.isfinite(change):
            raise EngineError("Laplace iteration became non-finite")
        hist.append(change)
        if it in snap_iters and len(snaps_i) < snapshots:
            snaps_i.append(it)
            snaps_u.append(u.copy())
        if change <= tol:
            converged = True
            break
    if snaps_i[-1] != it:
        if len(snaps_i) >= snapshots:
            snaps_i.pop()
            snaps_u.pop()
        snaps_i.append(it)
        snaps_u.append(u.copy())
    lap = ((u[1:-1, 2:] - 2 * u[1:-1, 1:-1] + u[1:-1, :-2]) / dx ** 2 +
           (u[2:, 1:-1] - 2 * u[1:-1, 1:-1] + u[:-2, 1:-1]) / dy ** 2)
    return {"x": xg, "y": yg, "u": u, "method": method, "omega": w, "iterations": it, "converged": converged,
            "residual_history": np.asarray(hist), "laplacian_residual": float(np.max(np.abs(lap))) if lap.size else 0.0,
            "snapshot_iterations": snaps_i, "snapshots": np.asarray(snaps_u)}

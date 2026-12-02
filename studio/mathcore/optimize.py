"""Optimization engine shared by calculus and ML lessons, with fully traced paths.

Every optimizer minimizes ``f(theta)`` given *callables* for the value and the gradient
(Python functions over NumPy arrays; nothing is parsed or evaluated from text). Each run
returns an :class:`OptimizationTrace` with the parameters, loss, gradient norm and learning
rate at every step, so a lesson animates the real iterates.

Update rules (``g`` = gradient, ``eta`` = learning rate of the step):

* ``gd``        theta <- theta - eta g
* ``momentum``  v <- beta v - eta g;  theta <- theta + v                       (heavy ball)
* ``nesterov``  v <- beta v - eta g(theta + beta v);  theta <- theta + v       (look-ahead)
* ``rmsprop``   s <- rho s + (1-rho) g^2;  theta <- theta - eta g / (sqrt(s) + eps)
* ``adam``      bias-corrected first/second moments (Kingma & Ba)
* ``adamw``     Adam with *decoupled* weight decay theta <- theta - eta wd theta

For every method except ``adamw`` a nonzero ``weight_decay`` is the coupled L2 penalty
(``wd * theta`` added to the gradient), which is exactly the contrast AdamW lessons draw.

Divergence (non-finite or exploding loss/parameters) either raises :class:`EngineError`
(``divergence="raise"``, the default) or stops early and sets ``diverged=True``
(``divergence="flag"``) so a lesson can show a too-large learning rate blowing up.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Callable

import numpy as np

from studio.mathcore import linalg as la
from studio.mathcore._util import MAX_ITER, EngineError, as_matrix, as_vector, check_size, rng

MAX_PARAMS = 4096          # flattened parameter vector (small MLPs fit comfortably)
MAX_SUM_TERMS = 400        # samples in a sum-of-losses objective
DIVERGENCE_LOSS = 1e12
DIVERGENCE_PARAM = 1e12
METHODS = ("gd", "momentum", "nesterov", "rmsprop", "adam", "adamw")
SCHEDULES = ("constant", "step", "exponential", "cosine", "warmup_cosine")


@dataclass
class OptimizationTrace:
    """Recorded optimization path.

    ``params[t]``, ``loss[t]`` and ``grad_norm[t]`` describe iterate ``t`` (``t = 0`` is the
    start); ``lr[t]`` is the learning rate used to go from iterate ``t`` to ``t + 1``.
    Stochastic runs also record each step's mini-batch indices and mini-batch loss, while
    ``loss`` is always the full objective.
    """

    method: str
    schedule: str
    params: list[np.ndarray]
    loss: list[float]
    grad_norm: list[float]
    lr: list[float]
    converged: bool
    diverged: bool
    reason: str
    batch_loss: list[float] = field(default_factory=list)
    batches: list[np.ndarray] = field(default_factory=list)

    @property
    def final(self) -> np.ndarray:
        return self.params[-1]

    @property
    def final_loss(self) -> float:
        return self.loss[-1]

    @property
    def steps(self) -> int:
        return len(self.lr)


# ----------------------------------------------------------------------------- validation


def _param_vector(theta0) -> np.ndarray:
    return as_vector(theta0, max_len=MAX_PARAMS, name="initial parameters").copy()


def _real(value, name: str, *, low: float | None = None, high: float | None = None,
          low_open: bool = False, high_open: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise EngineError(f"{name} must be a real number")
    v = float(value)
    if not math.isfinite(v):
        raise EngineError(f"{name} must be finite")
    if low is not None and (v < low or (low_open and v == low)):
        raise EngineError(f"{name} must be {'>' if low_open else '>='} {low}")
    if high is not None and (v > high or (high_open and v == high)):
        raise EngineError(f"{name} must be {'<' if high_open else '<='} {high}")
    return v


def _divergence_mode(mode: str) -> str:
    if mode not in ("raise", "flag"):
        raise EngineError("divergence must be 'raise' or 'flag'")
    return mode


# ----------------------------------------------------------------------------- schedules


def learning_rates(base_lr: float, steps: int, schedule: str = "constant", *, step_size: int = 10,
                   gamma: float = 0.5, warmup_steps: int = 0, min_lr: float = 0.0) -> np.ndarray:
    """Learning rate for each of ``steps`` updates.

    * constant: ``base``
    * step: ``base * gamma ** (t // step_size)``
    * exponential: ``base * gamma ** t``
    * cosine: ``min + (base - min) (1 + cos(pi t / (T - 1))) / 2``
    * warmup_cosine: linear warmup ``base (t + 1) / W`` then cosine over the remaining steps
    """
    base = _real(base_lr, "learning rate", low=0.0, low_open=True, high=1e3)
    check_size(steps, MAX_ITER, "steps")
    if schedule not in SCHEDULES:
        raise EngineError(f"schedule must be one of {', '.join(SCHEDULES)}")
    lo = _real(min_lr, "min_lr", low=0.0, high=base)
    t = np.arange(steps, dtype=float)
    if schedule == "constant":
        return np.full(steps, base)
    if schedule in ("step", "exponential"):
        g = _real(gamma, "gamma", low=0.0, low_open=True, high=1.0)
        if schedule == "step":
            check_size(step_size, MAX_ITER, "step_size")
            return base * g ** np.floor(t / step_size)
        return base * g ** t

    def cosine(k: np.ndarray, total: int) -> np.ndarray:
        frac = k / max(total - 1, 1)
        return lo + 0.5 * (base - lo) * (1.0 + np.cos(math.pi * frac))

    if schedule == "cosine":
        return cosine(t, steps)
    if type(warmup_steps) is not int or not 1 <= warmup_steps < steps:
        raise EngineError("warmup_steps must be an integer in [1, steps)")
    warm = base * (np.arange(warmup_steps, dtype=float) + 1.0) / warmup_steps
    rest = cosine(np.arange(steps - warmup_steps, dtype=float), steps - warmup_steps)
    return np.concatenate([warm, rest])


# ----------------------------------------------------------------------------- update rules


class _Stepper:
    """Stateful update rule shared by full-batch and mini-batch drivers."""

    def __init__(self, method: str, n: int, *, beta: float, beta1: float, beta2: float, rho: float,
                 eps: float, weight_decay: float):
        if method not in METHODS:
            raise EngineError(f"method must be one of {', '.join(METHODS)}")
        self.method = method
        self.beta = _real(beta, "beta (momentum)", low=0.0, high=1.0, high_open=True)
        self.beta1 = _real(beta1, "beta1", low=0.0, high=1.0, high_open=True)
        self.beta2 = _real(beta2, "beta2", low=0.0, high=1.0, high_open=True)
        self.rho = _real(rho, "rho", low=0.0, high=1.0, high_open=True)
        self.eps = _real(eps, "eps", low=0.0, low_open=True, high=1.0)
        self.wd = _real(weight_decay, "weight_decay", low=0.0, high=10.0)
        self.v = np.zeros(n)
        self.s = np.zeros(n)
        self.t = 0

    def gradient(self, grad_fn: Callable[[np.ndarray], np.ndarray], theta: np.ndarray) -> np.ndarray:
        g = grad_fn(theta)
        if self.wd and self.method != "adamw":
            g = g + self.wd * theta
        return g

    def step(self, theta: np.ndarray, g: np.ndarray, lr: float,
             grad_fn: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
        self.t += 1
        m = self.method
        if m == "gd":
            return theta - lr * g
        if m == "momentum":
            self.v = self.beta * self.v - lr * g
            return theta + self.v
        if m == "nesterov":
            g_ahead = self.gradient(grad_fn, theta + self.beta * self.v)
            self.v = self.beta * self.v - lr * g_ahead
            return theta + self.v
        if m == "rmsprop":
            self.s = self.rho * self.s + (1.0 - self.rho) * g * g
            return theta - lr * g / (np.sqrt(self.s) + self.eps)
        self.v = self.beta1 * self.v + (1.0 - self.beta1) * g
        self.s = self.beta2 * self.s + (1.0 - self.beta2) * g * g
        vhat = self.v / (1.0 - self.beta1 ** self.t)
        shat = self.s / (1.0 - self.beta2 ** self.t)
        new = theta - lr * vhat / (np.sqrt(shat) + self.eps)
        if m == "adamw" and self.wd:
            new = new - lr * self.wd * theta
        return new


def _checked_value(value: Callable, theta: np.ndarray) -> float:
    f = value(theta)
    arr = np.asarray(f, dtype=float)
    if arr.size != 1:
        raise EngineError("objective must return a scalar")
    return float(arr.reshape(-1)[0])


def _checked_grad(grad: Callable, theta: np.ndarray) -> np.ndarray:
    g = np.asarray(grad(theta), dtype=float).reshape(-1)
    if g.shape != theta.shape:
        raise EngineError(f"gradient has {g.size} entries, parameters have {theta.size}")
    return g


def _bad(theta: np.ndarray, f: float, g: np.ndarray | None, max_loss: float) -> str:
    if not np.all(np.isfinite(theta)) or float(np.max(np.abs(theta))) > DIVERGENCE_PARAM:
        return "parameters diverged"
    if not math.isfinite(f) or abs(f) > max_loss:
        return "loss diverged"
    if g is not None and not np.all(np.isfinite(g)):
        return "gradient became non-finite"
    return ""


def minimize(value: Callable[[np.ndarray], float], grad: Callable[[np.ndarray], np.ndarray], theta0, *,
             method: str = "gd", lr: float = 0.1, steps: int = 100, schedule: str = "constant",
             step_size: int = 10, gamma: float = 0.5, warmup_steps: int = 0, min_lr: float = 0.0,
             beta: float = 0.9, beta1: float = 0.9, beta2: float = 0.999, rho: float = 0.9, eps: float = 1e-8,
             weight_decay: float = 0.0, tol: float = 0.0, divergence: str = "raise",
             max_loss: float = DIVERGENCE_LOSS) -> OptimizationTrace:
    """Full-batch minimization with a recorded path. Stops early when ``||g|| <= tol``."""
    mode = _divergence_mode(divergence)
    theta = _param_vector(theta0)
    tol = _real(tol, "tol", low=0.0)
    lrs = learning_rates(lr, steps, schedule, step_size=step_size, gamma=gamma,
                         warmup_steps=warmup_steps, min_lr=min_lr)
    stepper = _Stepper(method, theta.size, beta=beta, beta1=beta1, beta2=beta2, rho=rho, eps=eps,
                       weight_decay=weight_decay)
    grad_fn = lambda th: _checked_grad(grad, th)  # noqa: E731
    f = _checked_value(value, theta)
    g = stepper.gradient(grad_fn, theta)
    why = _bad(theta, f, g, max_loss)
    if why:
        raise EngineError(f"invalid starting point: {why}")
    trace = OptimizationTrace(method, schedule, [theta.copy()], [f], [float(np.linalg.norm(g))], [],
                              False, False, "max steps")
    for t in range(steps):
        if trace.grad_norm[-1] <= tol:
            trace.converged, trace.reason = True, "gradient norm below tolerance"
            break
        with np.errstate(over="ignore", invalid="ignore"):
            new = stepper.step(theta, g, float(lrs[t]), grad_fn)
            f_new = _checked_value(value, new) if np.all(np.isfinite(new)) else math.nan
            g_new = stepper.gradient(grad_fn, new) if math.isfinite(f_new) else None
        why = _bad(new, f_new, g_new, max_loss)
        if why:
            if mode == "raise":
                raise EngineError(f"{method} {why} at step {t + 1} (lr={lrs[t]:.4g}); lower the learning rate")
            trace.diverged, trace.reason = True, why
            break
        theta, f, g = new, f_new, g_new
        trace.params.append(theta.copy())
        trace.loss.append(f)
        trace.grad_norm.append(float(np.linalg.norm(g)))
        trace.lr.append(float(lrs[t]))
    else:
        if trace.grad_norm[-1] <= tol:
            trace.converged, trace.reason = True, "gradient norm below tolerance"
    return trace


def stochastic_minimize(sample_value: Callable[[np.ndarray, np.ndarray], float],
                        sample_grad: Callable[[np.ndarray, np.ndarray], np.ndarray], theta0, n_samples: int, *,
                        batch_size: int, epochs: int, seed: int, method: str = "gd", lr: float = 0.1,
                        schedule: str = "constant", step_size: int = 10, gamma: float = 0.5,
                        warmup_steps: int = 0, min_lr: float = 0.0, beta: float = 0.9, beta1: float = 0.9,
                        beta2: float = 0.999, rho: float = 0.9, eps: float = 1e-8, weight_decay: float = 0.0,
                        divergence: str = "raise", max_loss: float = DIVERGENCE_LOSS) -> OptimizationTrace:
    """Mini-batch SGD (or any ``METHODS`` rule) on ``F(theta) = mean_i loss_i(theta)``.

    ``sample_value(theta, idx)`` / ``sample_grad(theta, idx)`` return the mean loss / gradient
    over the sample indices ``idx``. Each epoch visits a fresh permutation drawn from
    ``rng(seed)``; ``batch_size == n_samples`` with ``method="gd"`` is full-batch descent.
    """
    mode = _divergence_mode(divergence)
    gen = rng(seed)
    theta = _param_vector(theta0)
    check_size(n_samples, MAX_SUM_TERMS, "n_samples")
    check_size(batch_size, n_samples, "batch_size")
    check_size(epochs, MAX_ITER, "epochs")
    per_epoch = -(-n_samples // batch_size)
    total = epochs * per_epoch
    if total > MAX_ITER:
        raise EngineError(f"epochs x batches = {total} exceeds the bounded {MAX_ITER} steps")
    lrs = learning_rates(lr, total, schedule, step_size=step_size, gamma=gamma,
                         warmup_steps=warmup_steps, min_lr=min_lr)
    stepper = _Stepper(method, theta.size, beta=beta, beta1=beta1, beta2=beta2, rho=rho, eps=eps,
                       weight_decay=weight_decay)
    everything = np.arange(n_samples)
    full_value = lambda th: _checked_value(lambda x: sample_value(x, everything), th)  # noqa: E731
    f = full_value(theta)
    g_full = stepper.gradient(lambda th: _checked_grad(lambda x: sample_grad(x, everything), th), theta)
    why = _bad(theta, f, g_full, max_loss)
    if why:
        raise EngineError(f"invalid starting point: {why}")
    trace = OptimizationTrace(method, schedule, [theta.copy()], [f], [float(np.linalg.norm(g_full))], [],
                              False, False, "max epochs")
    t = 0
    for _ in range(epochs):
        order = gen.permutation(n_samples)
        for start in range(0, n_samples, batch_size):
            idx = np.sort(order[start:start + batch_size])
            grad_fn = lambda th, idx=idx: _checked_grad(lambda x: sample_grad(x, idx), th)  # noqa: E731
            with np.errstate(over="ignore", invalid="ignore"):
                g = stepper.gradient(grad_fn, theta)
                batch_f = _checked_value(lambda x: sample_value(x, idx), theta)
                new = stepper.step(theta, g, float(lrs[t]), grad_fn)
                f_new = full_value(new) if np.all(np.isfinite(new)) else math.nan
                g_new = (stepper.gradient(lambda th: _checked_grad(lambda x: sample_grad(x, everything), th), new)
                         if math.isfinite(f_new) else None)
            why = _bad(new, f_new, g_new, max_loss) or ("" if np.all(np.isfinite(g)) else "gradient became non-finite")
            if why:
                if mode == "raise":
                    raise EngineError(f"{method} {why} at step {t + 1} (lr={lrs[t]:.4g}); lower the learning rate")
                trace.diverged, trace.reason = True, why
                return trace
            theta = new
            trace.params.append(theta.copy())
            trace.loss.append(f_new)
            trace.grad_norm.append(float(np.linalg.norm(g_new)))
            trace.lr.append(float(lrs[t]))
            trace.batch_loss.append(batch_f)
            trace.batches.append(idx)
            t += 1
    return trace


def _named(method: str):
    def run(value, grad, theta0, **kwargs) -> OptimizationTrace:
        return minimize(value, grad, theta0, method=method, **kwargs)
    run.__name__ = {"gd": "gradient_descent"}.get(method, method)
    run.__doc__ = f"``minimize(..., method='{method}')``."
    return run


gradient_descent = _named("gd")
momentum = _named("momentum")
nesterov = _named("nesterov")
rmsprop = _named("rmsprop")
adam = _named("adam")
adamw = _named("adamw")


# ----------------------------------------------------------------------------- quadratic bowls


@dataclass
class QuadraticBowl:
    """``f(x) = 1/2 x^T A x - b^T x + c`` with symmetric positive definite ``A``."""

    A: np.ndarray
    b: np.ndarray
    c: float
    eigenvalues: np.ndarray        # descending
    eigenvectors: np.ndarray       # columns
    minimizer: np.ndarray
    min_value: float
    condition: float

    def value(self, x) -> float:
        v = np.asarray(x, dtype=float).reshape(-1)
        return float(0.5 * v @ self.A @ v - self.b @ v + self.c)

    def grad(self, x) -> np.ndarray:
        return self.A @ np.asarray(x, dtype=float).reshape(-1) - self.b

    @property
    def max_stable_lr(self) -> float:
        """Gradient descent converges iff ``0 < lr < 2 / lambda_max``."""
        return 2.0 / float(self.eigenvalues[0])

    @property
    def optimal_lr(self) -> float:
        """``2 / (lambda_min + lambda_max)`` minimizes the worst-case contraction."""
        return 2.0 / float(self.eigenvalues[0] + self.eigenvalues[-1])

    @property
    def contraction(self) -> float:
        """Error contraction per GD step at ``optimal_lr``: ``(kappa - 1) / (kappa + 1)``."""
        return (self.condition - 1.0) / (self.condition + 1.0)

    def gd_contraction(self, lr: float) -> float:
        """Spectral radius of ``I - lr A`` (per-step error factor of plain GD)."""
        return float(np.max(np.abs(1.0 - lr * self.eigenvalues)))


def quadratic_bowl(a, b=None, c: float = 0.0) -> QuadraticBowl:
    m = as_matrix(a, square=True, name="A")
    if not np.allclose(m, m.T, atol=1e-12):
        raise EngineError("A must be symmetric")
    e = la.eigen(m)
    if float(e.values[-1]) <= 1e-12 * max(1.0, float(e.values[0])):
        raise EngineError("A must be positive definite for a bowl with a unique minimum")
    bv = np.zeros(m.shape[0]) if b is None else as_vector(b, max_len=m.shape[0], name="b")
    if bv.size != m.shape[0]:
        raise EngineError("b must match the size of A")
    cc = _real(c, "c")
    xstar = np.linalg.solve(m, bv)
    fmin = float(-0.5 * bv @ xstar + cc)
    return QuadraticBowl(m, bv, cc, e.values, e.vectors, xstar, fmin, float(la.condition_number(m)["condition"]))


def bowl_2d(kappa: float, *, scale: float = 1.0, angle: float = 0.0, center=(0.0, 0.0)) -> QuadraticBowl:
    """2D bowl with eigenvalues ``scale`` and ``scale * kappa``, axes rotated by ``angle``."""
    k = _real(kappa, "condition number", low=1.0, high=1e4)
    s = _real(scale, "scale", low=1e-3, high=1e3)
    r = la.rotation_2d(_real(angle, "angle", low=-10.0, high=10.0))
    a = r @ np.diag([s, s * k]) @ r.T
    a = 0.5 * (a + a.T)
    ctr = as_vector(center, max_len=2, name="center")
    if ctr.size != 2:
        raise EngineError("center must be a 2D point")
    return quadratic_bowl(a, a @ ctr, 0.5 * float(ctr @ a @ ctr))


def steps_to_tolerance(trace: OptimizationTrace, min_value: float, tol: float = 1e-6) -> int | None:
    """First step where ``f - f* <= tol (f_0 - f*)``; ``None`` if never reached."""
    gap0 = trace.loss[0] - min_value
    for i, f in enumerate(trace.loss):
        if f - min_value <= tol * max(gap0, 1e-300):
            return i
    return None


def condition_number_study(kappas, *, x0=(1.0, 1.0), steps: int = 400, tol: float = 1e-6,
                           lr_rule: str = "optimal", method: str = "gd", angle: float = 0.0) -> list[dict]:
    """GD on ``bowl_2d(kappa)`` for each kappa: iterations needed grow roughly like kappa."""
    ks = as_vector(kappas, max_len=12, name="kappas")
    if lr_rule not in ("optimal", "inverse_lipschitz"):
        raise EngineError("lr_rule must be 'optimal' or 'inverse_lipschitz'")
    out = []
    for k in ks:
        bowl = bowl_2d(float(k), angle=angle)
        lr = bowl.optimal_lr if lr_rule == "optimal" else 1.0 / float(bowl.eigenvalues[0])
        tr = minimize(bowl.value, bowl.grad, x0, method=method, lr=lr, steps=steps)
        out.append({"kappa": float(k), "lr": lr, "steps_to_tolerance": steps_to_tolerance(tr, bowl.min_value, tol),
                    "predicted_contraction": bowl.gd_contraction(lr), "loss": tr.loss, "path": tr.params})
    return out


def rosenbrock(a: float = 1.0, b: float = 100.0) -> tuple[Callable, Callable]:
    """Value and gradient of ``(a - x)^2 + b (y - x^2)^2`` (minimum at ``(a, a^2)``)."""
    a = _real(a, "a", low=-10.0, high=10.0)
    b = _real(b, "b", low=0.0, low_open=True, high=1e4)

    def value(p) -> float:
        x, y = np.asarray(p, dtype=float).reshape(-1)[:2]
        return float((a - x) ** 2 + b * (y - x * x) ** 2)

    def grad(p) -> np.ndarray:
        x, y = np.asarray(p, dtype=float).reshape(-1)[:2]
        return np.array([-2.0 * (a - x) - 4.0 * b * x * (y - x * x), 2.0 * b * (y - x * x)])

    return value, grad

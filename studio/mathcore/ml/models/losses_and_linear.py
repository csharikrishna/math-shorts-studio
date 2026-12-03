"""ML input guards, differentiable losses, linear/polynomial/ridge/lasso/logistic models."""

from __future__ import annotations

import math
from typing import Callable
import numpy as np
from studio.mathcore import optimize as opt
from studio.mathcore._util import EngineError, as_vector, check_size


MAX_POINTS = 400
MAX_FEATURES = 12
MAX_CLASSES = 10
MAX_DEGREE = 12
MAX_TREE_DEPTH = 10
MAX_TREES = 50
MAX_ROUNDS = 50
MAX_GRID_RESOLUTION = 101
MAX_QUERY = MAX_GRID_RESOLUTION ** 2


# ----------------------------------------------------------------------------- validation


def as_features(X, *, max_n: int = MAX_POINTS, max_d: int = MAX_FEATURES, name: str = "X") -> np.ndarray:
    m = np.asarray(X, dtype=float)
    if m.ndim == 1:
        m = m[:, None]
    if m.ndim != 2 or m.shape[0] < 1 or m.shape[1] < 1:
        raise EngineError(f"{name} must be a non-empty (n, d) array")
    if m.shape[0] > max_n or m.shape[1] > max_d:
        raise EngineError(f"{name} exceeds the bounded size {max_n} samples x {max_d} features")
    if not np.all(np.isfinite(m)):
        raise EngineError(f"{name} contains non-finite values")
    return m


def as_targets(y, n: int, name: str = "y") -> np.ndarray:
    v = np.asarray(y, dtype=float).reshape(-1)
    if v.size != n:
        raise EngineError(f"{name} has {v.size} entries but X has {n} rows")
    if not np.all(np.isfinite(v)):
        raise EngineError(f"{name} contains non-finite values")
    return v


def as_labels(y, n: int, name: str = "labels") -> np.ndarray:
    raw = np.asarray(y)
    if raw.ndim != 1 or raw.size != n:
        raise EngineError(f"{name} must be a 1D array with {n} entries")
    f = raw.astype(float)
    if not np.all(np.isfinite(f)) or not np.all(f == np.round(f)):
        raise EngineError(f"{name} must be integers")
    lab = f.astype(int)
    if np.unique(lab).size > MAX_CLASSES:
        raise EngineError(f"at most {MAX_CLASSES} classes are supported")
    return lab


def as_binary(y, n: int) -> np.ndarray:
    """Labels in {0, 1} (float)."""
    lab = as_labels(y, n)
    if not np.all((lab == 0) | (lab == 1)):
        raise EngineError("binary labels must be 0 or 1")
    return lab.astype(float)


def as_signed(y, n: int) -> np.ndarray:
    """Labels in {-1, +1}; {0, 1} is mapped 0 -> -1. Both classes must be present."""
    lab = as_labels(y, n)
    vals = set(np.unique(lab).tolist())
    if vals <= {0, 1}:
        lab = 2 * lab - 1
    elif not vals <= {-1, 1}:
        raise EngineError("labels must be {0, 1} or {-1, +1}")
    if np.unique(lab).size != 2:
        raise EngineError("both classes must be present")
    return lab.astype(float)


def _num(v, name: str, low: float, high: float, *, low_open: bool = False) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)) or not math.isfinite(float(v)):
        raise EngineError(f"{name} must be a finite number")
    x = float(v)
    if x < low or x > high or (low_open and x == low):
        raise EngineError(f"{name} must lie in {'(' if low_open else '['}{low}, {high}]")
    return x


def logsumexp(z, axis: int = -1) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    m = np.max(z, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(z - m), axis=axis, keepdims=True))).squeeze(axis)


# ----------------------------------------------------------------------------- losses


def _pair(y, yhat) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(y, dtype=float).reshape(-1)
    b = np.asarray(yhat, dtype=float).reshape(-1)
    if a.size != b.size or a.size == 0:
        raise EngineError("targets and predictions must have the same nonzero length")
    if a.size > MAX_QUERY or not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise EngineError("targets/predictions must be finite and bounded in size")
    return a, b


def mse(y, yhat) -> float:
    a, b = _pair(y, yhat)
    return float(np.mean((b - a) ** 2))


def mse_grad(y, yhat) -> np.ndarray:
    """d MSE / d yhat."""
    a, b = _pair(y, yhat)
    return 2.0 * (b - a) / a.size


def mae(y, yhat) -> float:
    a, b = _pair(y, yhat)
    return float(np.mean(np.abs(b - a)))


def mae_grad(y, yhat) -> np.ndarray:
    """Subgradient ``sign(yhat - y) / n`` (0 where the residual is exactly 0)."""
    a, b = _pair(y, yhat)
    return np.sign(b - a) / a.size


def huber(y, yhat, delta: float = 1.0) -> float:
    a, b = _pair(y, yhat)
    d = _num(delta, "delta", 0.0, 1e6, low_open=True)
    r = np.abs(b - a)
    return float(np.mean(np.where(r <= d, 0.5 * r * r, d * (r - 0.5 * d))))


def huber_grad(y, yhat, delta: float = 1.0) -> np.ndarray:
    a, b = _pair(y, yhat)
    d = _num(delta, "delta", 0.0, 1e6, low_open=True)
    return np.clip(b - a, -d, d) / a.size


def binary_cross_entropy(y, p, eps: float = 1e-12) -> float:
    """``-mean(y log p + (1-y) log(1-p))`` with ``p`` clipped to ``[eps, 1-eps]``."""
    a, q = _pair(y, p)
    if np.any((q < 0) | (q > 1)) or np.any((a < 0) | (a > 1)):
        raise EngineError("probabilities and targets must lie in [0, 1]")
    q = np.clip(q, eps, 1 - eps)
    return float(-np.mean(a * np.log(q) + (1 - a) * np.log1p(-q)))


def binary_cross_entropy_grad(y, p, eps: float = 1e-12) -> np.ndarray:
    a, q = _pair(y, p)
    q = np.clip(q, eps, 1 - eps)
    return (q - a) / (q * (1 - q)) / a.size


def bce_with_logits(y, z) -> float:
    """Stable ``mean(log(1 + e^z) - y z)`` computed from logits."""
    a, s = _pair(y, z)
    return float(np.mean(np.logaddexp(0.0, s) - a * s))


def bce_with_logits_grad(y, z) -> np.ndarray:
    from studio.mathcore.ml.neural import sigmoid

    a, s = _pair(y, z)
    return (sigmoid(s) - a) / a.size


def _onehot(labels: np.ndarray, c: int) -> np.ndarray:
    out = np.zeros((labels.size, c))
    out[np.arange(labels.size), labels] = 1.0
    return out


def _logits_and_targets(y, logits) -> tuple[np.ndarray, np.ndarray]:
    z = np.asarray(logits, dtype=float)
    if z.ndim != 2 or z.shape[1] < 2 or z.shape[0] < 1 or z.size > MAX_QUERY or not np.all(np.isfinite(z)):
        raise EngineError("logits must be a finite (n, classes) array with at least 2 classes")
    t = np.asarray(y, dtype=float)
    if t.ndim == 1:
        lab = as_labels(t, z.shape[0])
        if lab.min() < 0 or lab.max() >= z.shape[1]:
            raise EngineError("labels must index the logit columns")
        t = _onehot(lab, z.shape[1])
    if t.shape != z.shape or not np.all(np.isfinite(t)) or np.any(t < 0) or not np.allclose(t.sum(axis=1), 1.0):
        raise EngineError("targets must be labels or probability rows matching the logits")
    return t, z


def categorical_cross_entropy(y, logits) -> float:
    """``mean_i(logsumexp(z_i) - sum_c t_ic z_ic)`` for integer labels or one-hot/probability rows."""
    t, z = _logits_and_targets(y, logits)
    return float(np.mean(logsumexp(z, axis=1) - np.sum(t * z, axis=1)))


def categorical_cross_entropy_grad(y, logits) -> np.ndarray:
    """d CE / d logits = (softmax(z) - t) / n."""
    from studio.mathcore.ml.neural import softmax

    t, z = _logits_and_targets(y, logits)
    return (softmax(z, axis=1) - t) / z.shape[0]


LOSSES: dict[str, tuple[Callable, Callable]] = {
    "mse": (mse, mse_grad), "mae": (mae, mae_grad), "huber": (huber, huber_grad),
    "bce": (binary_cross_entropy, binary_cross_entropy_grad), "bce_logits": (bce_with_logits, bce_with_logits_grad),
    "cross_entropy": (categorical_cross_entropy, categorical_cross_entropy_grad),
}


# ----------------------------------------------------------------------------- linear models


def _design(X: np.ndarray, fit_intercept: bool) -> np.ndarray:
    return np.column_stack([np.ones(X.shape[0]), X]) if fit_intercept else X


def _r2(y: np.ndarray, pred: np.ndarray) -> float:
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    if ss_tot == 0:
        return 1.0 if ss_res == 0 else 0.0
    return 1.0 - ss_res / ss_tot


def linear_regression(X, y, *, fit_intercept: bool = True) -> dict:
    """Least squares via ``lstsq`` (handles one or many features: simple and multiple regression).

    Returns the normal-equation ingredients ``X^T X`` and ``X^T y`` (with the intercept column)
    for display; ``unique`` is False when the design is rank deficient (minimum-norm solution).
    """
    Xm = as_features(X)
    yv = as_targets(y, Xm.shape[0])
    D = _design(Xm, fit_intercept)
    coef, _, rank, _ = np.linalg.lstsq(D, yv, rcond=None)
    pred = D @ coef
    return {"weights": coef[1:] if fit_intercept else coef, "bias": float(coef[0]) if fit_intercept else 0.0,
            "predictions": pred, "residuals": yv - pred, "mse": float(np.mean((yv - pred) ** 2)),
            "r2": _r2(yv, pred), "rank": int(rank), "unique": int(rank) == D.shape[1],
            "XtX": D.T @ D, "Xty": D.T @ yv}


multiple_regression = linear_regression


def linear_regression_gd(X, y, *, method: str = "gd", lr: float = 0.1, steps: int = 200,
                         fit_intercept: bool = True, theta0=None, batch_size: int | None = None,
                         seed: int = 0, **opt_kwargs) -> dict:
    """Fit by minimizing MSE with ``optimize``; ``batch_size`` switches to mini-batch SGD
    (then ``steps`` counts epochs). ``theta = [bias, w...]``. Includes the closed form."""
    Xm = as_features(X)
    yv = as_targets(y, Xm.shape[0])
    D = _design(Xm, fit_intercept)
    n = D.shape[0]
    start = np.zeros(D.shape[1]) if theta0 is None else as_vector(theta0, max_len=D.shape[1] + 1)
    if start.size != D.shape[1]:
        raise EngineError(f"theta0 must have {D.shape[1]} entries")

    def val(th, idx=None):
        Di, yi = (D, yv) if idx is None else (D[idx], yv[idx])
        return float(np.mean((Di @ th - yi) ** 2))

    def grad(th, idx=None):
        Di, yi = (D, yv) if idx is None else (D[idx], yv[idx])
        return 2.0 * Di.T @ (Di @ th - yi) / Di.shape[0]

    if batch_size is None:
        trace = opt.minimize(val, grad, start, method=method, lr=lr, steps=steps, **opt_kwargs)
    else:
        trace = opt.stochastic_minimize(val, grad, start, n, batch_size=batch_size, epochs=steps, seed=seed,
                                        method=method, lr=lr, **opt_kwargs)
    th = trace.final
    return {"weights": th[1:] if fit_intercept else th, "bias": float(th[0]) if fit_intercept else 0.0,
            "trace": trace, "closed_form": linear_regression(Xm, yv, fit_intercept=fit_intercept)}


def polynomial_features(x, degree: int, *, include_bias: bool = False) -> np.ndarray:
    """Columns ``x, x^2, ..., x^degree`` (plus a leading 1 when ``include_bias``)."""
    xv = as_features(x, max_d=1, name="x")[:, 0]
    check_size(degree, MAX_DEGREE, "degree")
    start = 0 if include_bias else 1
    return np.column_stack([xv ** k for k in range(start, degree + 1)])


def polynomial_regression(x, y, degree: int) -> dict:
    """Least-squares polynomial; ``coefficients`` ascending ``c0..c_degree``."""
    V = polynomial_features(x, degree, include_bias=True)
    yv = as_targets(y, V.shape[0])
    if V.shape[0] < degree + 1:
        raise EngineError("need at least degree + 1 points")
    coef, _, rank, _ = np.linalg.lstsq(V, yv, rcond=None)
    pred = V @ coef
    return {"coefficients": coef, "predictions": pred, "mse": float(np.mean((pred - yv) ** 2)), "rank": int(rank)}


def polynomial_eval(coefficients, x) -> np.ndarray:
    c = as_vector(coefficients, max_len=MAX_DEGREE + 1, name="coefficients")
    xv = np.asarray(x, dtype=float).reshape(-1)
    if xv.size > MAX_QUERY or not np.all(np.isfinite(xv)):
        raise EngineError("x must be finite and bounded in size")
    return np.polynomial.polynomial.polyval(xv, c)


def degree_sweep(x_train, y_train, x_test, y_test, degrees) -> dict:
    """Train/test MSE per polynomial degree: underfitting (both high) to overfitting (test rises)."""
    ds = [int(d) for d in as_vector(degrees, max_len=MAX_DEGREE, name="degrees")]
    xt = as_features(x_test, max_d=1, name="x_test")[:, 0]
    yt = as_targets(y_test, xt.size, "y_test")
    train, test, fits = [], [], []
    for d in ds:
        r = polynomial_regression(x_train, y_train, d)
        fits.append(r["coefficients"])
        train.append(r["mse"])
        test.append(float(np.mean((polynomial_eval(r["coefficients"], xt) - yt) ** 2)))
    return {"degrees": ds, "train_mse": train, "test_mse": test, "coefficients": fits,
            "best_degree": ds[int(np.argmin(test))]}


def ridge(X, y, lam: float, *, fit_intercept: bool = True) -> dict:
    """Closed form ``w = (Xc^T Xc + lam I)^-1 Xc^T yc`` on centered data; ``b = y_mean - x_mean . w``."""
    Xm = as_features(X)
    yv = as_targets(y, Xm.shape[0])
    lm = _num(lam, "lambda", 0.0, 1e8)
    xm = Xm.mean(axis=0) if fit_intercept else np.zeros(Xm.shape[1])
    ym = float(yv.mean()) if fit_intercept else 0.0
    Xc, yc = Xm - xm, yv - ym
    A = Xc.T @ Xc + lm * np.eye(Xm.shape[1])
    if np.linalg.cond(A) > 1e12:
        raise EngineError("X^T X + lambda I is singular; increase lambda")
    w = np.linalg.solve(A, Xc.T @ yc)
    b = ym - float(xm @ w)
    pred = Xm @ w + b
    return {"weights": w, "bias": b, "lambda": lm, "predictions": pred, "mse": float(np.mean((pred - yv) ** 2))}


def soft_threshold(z: float, t: float) -> float:
    return math.copysign(max(abs(z) - t, 0.0), z)


def lasso(X, y, lam: float, *, fit_intercept: bool = True, max_iter: int = 1000, tol: float = 1e-10,
          w0=None) -> dict:
    """Cyclic coordinate descent with soft-thresholding; records the objective per sweep."""
    Xm = as_features(X)
    yv = as_targets(y, Xm.shape[0])
    lm = _num(lam, "lambda", 0.0, 1e8)
    check_size(max_iter, 20_000, "max_iter")
    n, d = Xm.shape
    xm = Xm.mean(axis=0) if fit_intercept else np.zeros(d)
    ym = float(yv.mean()) if fit_intercept else 0.0
    Xc, yc = Xm - xm, yv - ym
    w = np.zeros(d) if w0 is None else as_vector(w0, max_len=d).copy()
    if w.size != d:
        raise EngineError("w0 must have one entry per feature")
    z = np.sum(Xc * Xc, axis=0) / n
    r = yc - Xc @ w

    def objective() -> float:
        return float(0.5 * np.mean(r * r) + lm * np.sum(np.abs(w)))

    history, converged, it = [objective()], False, 0
    for it in range(1, max_iter + 1):
        max_change = 0.0
        for j in range(d):
            if z[j] == 0:
                new = 0.0
            else:
                rho = float(Xc[:, j] @ r) / n + z[j] * w[j]
                new = soft_threshold(rho, lm) / z[j]
            if new != w[j]:
                r -= Xc[:, j] * (new - w[j])
                max_change = max(max_change, abs(new - w[j]))
                w[j] = new
        history.append(objective())
        if max_change <= tol:
            converged = True
            break
    b = ym - float(xm @ w)
    pred = Xm @ w + b
    return {"weights": w, "bias": b, "lambda": lm, "iterations": it, "objective": history, "converged": converged,
            "predictions": pred, "mse": float(np.mean((pred - yv) ** 2)), "active": np.flatnonzero(w != 0)}


def regularization_path(X, y, lambdas, *, kind: str = "ridge") -> dict:
    """Coefficients for each lambda (lasso is warm-started from large to small lambda)."""
    lams = as_vector(lambdas, max_len=60, name="lambdas")
    if np.any(lams < 0):
        raise EngineError("lambdas must be non-negative")
    if kind not in ("ridge", "lasso"):
        raise EngineError("kind must be 'ridge' or 'lasso'")
    Xm = as_features(X)
    coefs = np.zeros((lams.size, Xm.shape[1]))
    bias = np.zeros(lams.size)
    w = None
    for i in np.argsort(-lams, kind="stable"):
        r = ridge(Xm, y, float(lams[i])) if kind == "ridge" else lasso(Xm, y, float(lams[i]), w0=w)
        coefs[i], bias[i] = r["weights"], r["bias"]
        w = r["weights"]
    return {"kind": kind, "lambdas": lams, "coefficients": coefs, "bias": bias}


def logistic_regression(X, y, *, lr: float = 0.5, steps: int = 500, method: str = "gd", l2: float = 0.0,
                        **opt_kwargs) -> dict:
    """Binary logistic regression trained with ``optimize`` on the stable log-loss
    ``mean(log(1 + e^z) - y z) + l2/2 ||w||^2`` (bias unpenalized). ``theta = [b, w...]``."""
    from studio.mathcore.ml.neural import sigmoid

    Xm = as_features(X)
    yv = as_binary(y, Xm.shape[0])
    reg = _num(l2, "l2", 0.0, 1e4)
    D = _design(Xm, True)
    mask = np.ones(D.shape[1])
    mask[0] = 0.0

    def val(th):
        z = D @ th
        return float(np.mean(np.logaddexp(0.0, z) - yv * z) + 0.5 * reg * np.sum((th * mask) ** 2))

    def grad(th):
        return D.T @ (sigmoid(D @ th) - yv) / D.shape[0] + reg * th * mask

    trace = opt.minimize(val, grad, np.zeros(D.shape[1]), method=method, lr=lr, steps=steps, **opt_kwargs)
    th = trace.final
    p = sigmoid(D @ th)
    pred = (p >= 0.5).astype(int)
    return {"weights": th[1:], "bias": float(th[0]), "trace": trace, "probabilities": p, "predictions": pred,
            "accuracy": float(np.mean(pred == yv)), "loss": trace.final_loss}


def logistic_predict_proba(weights, bias: float, X) -> np.ndarray:
    from studio.mathcore.ml.neural import sigmoid

    Xm = as_features(X, max_n=MAX_QUERY)
    w = as_vector(weights, max_len=MAX_FEATURES)
    if w.size != Xm.shape[1]:
        raise EngineError("weights must match the feature count")
    return sigmoid(Xm @ w + float(bias))

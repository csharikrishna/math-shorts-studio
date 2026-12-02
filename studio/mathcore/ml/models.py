"""Supervised-learning engine: regression, classifiers, losses, validation and metrics.

All models are small educational implementations on at most ``MAX_POINTS`` samples with at
most ``MAX_FEATURES`` features. They return the intermediate records lessons animate
(gradient paths, coefficient paths, split records, boosting weights, votes). Randomness is
explicit (``seed``). Conventions worth stating on screen:

* Ridge minimizes ``||y - Xw - b||^2 + lam ||w||^2`` (sum of squares, intercept unpenalized).
* Lasso minimizes ``1/(2n) ||y - Xw - b||^2 + lam ||w||_1`` (scikit-learn scaling).
* Linear SVM minimizes ``lam/2 ||w~||^2 + mean(hinge)`` with the bias folded into ``w~``
  (Pegasos convention: the bias is lightly regularized too).
* Decision-tree splits send ``x[feature] <= threshold`` to the left child.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Callable

import numpy as np

from studio.mathcore import optimize as opt
from studio.mathcore._util import EngineError, as_vector, check_size, rng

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


def sigmoid(z) -> np.ndarray:
    """Numerically stable logistic function."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def logsumexp(z, axis: int = -1) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    m = np.max(z, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(z - m), axis=axis, keepdims=True))).squeeze(axis)


def softmax(z, axis: int = -1) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    e = np.exp(z - np.max(z, axis=axis, keepdims=True))
    return e / np.sum(e, axis=axis, keepdims=True)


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
    Xm = as_features(X, max_n=MAX_QUERY)
    w = as_vector(weights, max_len=MAX_FEATURES)
    if w.size != Xm.shape[1]:
        raise EngineError("weights must match the feature count")
    return sigmoid(Xm @ w + float(bias))


# ----------------------------------------------------------------------------- nearest neighbours


def pairwise_distances(A, B, *, metric: str = "euclidean") -> np.ndarray:
    """(m, n) distance matrix computed by direct differences (chunked for decision grids)."""
    a = as_features(A, max_n=MAX_QUERY, name="A")
    b = as_features(B, max_n=MAX_QUERY, name="B")
    if a.shape[1] != b.shape[1]:
        raise EngineError("A and B must have the same number of features")
    if metric not in ("euclidean", "manhattan"):
        raise EngineError("metric must be 'euclidean' or 'manhattan'")
    if a.shape[0] * b.shape[0] > 4_200_000:
        raise EngineError("distance matrix too large")
    out = np.empty((a.shape[0], b.shape[0]))
    for s in range(0, a.shape[0], 512):
        diff = a[s:s + 512, None, :] - b[None, :, :]
        out[s:s + 512] = np.sqrt(np.sum(diff * diff, axis=2)) if metric == "euclidean" else np.sum(np.abs(diff), axis=2)
    return out


def knn_classify(X_train, y_train, X_query, k: int = 3, *, metric: str = "euclidean") -> dict:
    """Majority vote of the ``k`` nearest neighbours.

    Distance ties are broken by training index; vote ties by the tied class whose member
    appears first in the neighbour ranking (i.e. the nearest one).
    """
    Xt = as_features(X_train)
    yt = as_labels(y_train, Xt.shape[0])
    check_size(k, Xt.shape[0], "k")
    dist = pairwise_distances(X_query, Xt, metric=metric)
    classes = np.unique(yt)
    cls_idx = np.searchsorted(classes, yt)
    order = np.argsort(dist, axis=1, kind="stable")[:, :k]
    nd = np.take_along_axis(dist, order, axis=1)
    votes = np.zeros((dist.shape[0], classes.size), dtype=int)
    nbr_cls = cls_idx[order]
    for c in range(classes.size):
        votes[:, c] = np.sum(nbr_cls == c, axis=1)
    pred = np.empty(dist.shape[0], dtype=int)
    top = votes.max(axis=1)
    for i in range(dist.shape[0]):
        tied = votes[i] == top[i]
        for c in nbr_cls[i]:
            if tied[c]:
                pred[i] = classes[c]
                break
    return {"predictions": pred, "neighbors": order, "distances": nd, "votes": votes, "classes": classes}


def decision_grid(predict: Callable[[np.ndarray], np.ndarray], x_range, y_range, resolution: int = 51) -> dict:
    """Evaluate ``predict`` on a ``resolution x resolution`` grid (rows follow y, columns x)."""
    check_size(resolution, MAX_GRID_RESOLUTION, "resolution")
    if resolution < 2:
        raise EngineError("resolution must be at least 2")
    rx, ry = as_vector(x_range, max_len=2), as_vector(y_range, max_len=2)
    if rx.size != 2 or ry.size != 2 or not (rx[0] < rx[1] and ry[0] < ry[1]):
        raise EngineError("ranges must be (low, high) with low < high")
    xs, ys = np.linspace(rx[0], rx[1], resolution), np.linspace(ry[0], ry[1], resolution)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    out = np.asarray(predict(pts), dtype=float).reshape(-1)
    if out.size != pts.shape[0] or not np.all(np.isfinite(out)):
        raise EngineError("predict must return one finite value per grid point")
    return {"xs": xs, "ys": ys, "values": out.reshape(resolution, resolution)}


def linear_boundary_geometry(weights, bias: float, x_range, y_range) -> dict:
    """Display geometry of the 2D linear classifier ``w . x + b`` inside a plot box.

    Returns the boundary segment ``w . x + b = 0`` clipped to the box (``None`` when the line
    misses it) and the polygon ``{w . x + b >= 0}`` clipped to the box (counter-clockwise;
    empty when the positive side misses the box).
    """
    w = as_vector(weights, max_len=2, name="weights")
    if w.size != 2 or float(np.hypot(*w)) < 1e-12:
        raise EngineError("weights must be a nonzero 2D vector")
    b = _num(bias, "bias", -1e6, 1e6)
    rx, ry = as_vector(x_range, max_len=2), as_vector(y_range, max_len=2)
    if rx.size != 2 or ry.size != 2 or not (rx[0] < rx[1] and ry[0] < ry[1]):
        raise EngineError("ranges must be (low, high) with low < high")
    box = [(rx[0], ry[0]), (rx[1], ry[0]), (rx[1], ry[1]), (rx[0], ry[1])]
    f = [float(w @ np.array(p) + b) for p in box]
    poly, cuts = [], []
    for i in range(4):
        p, q, fp, fq = box[i], box[(i + 1) % 4], f[i], f[(i + 1) % 4]
        if fp >= 0:
            poly.append((float(p[0]), float(p[1])))
        if (fp >= 0) != (fq >= 0):
            t = fp / (fp - fq)
            c = (float(p[0] + t * (q[0] - p[0])), float(p[1] + t * (q[1] - p[1])))
            poly.append(c)
            cuts.append(c)
    segment = (cuts[0], cuts[1]) if len(cuts) == 2 and cuts[0] != cuts[1] else None
    return {"segment": segment, "positive_polygon": poly}


# ----------------------------------------------------------------------------- decision trees


def gini(counts) -> float:
    c = np.asarray(counts, dtype=float)
    n = c.sum()
    return 0.0 if n == 0 else float(1.0 - np.sum((c / n) ** 2))


def entropy(counts) -> float:
    """Shannon entropy in bits."""
    c = np.asarray(counts, dtype=float)
    n = c.sum()
    if n == 0:
        return 0.0
    p = c[c > 0] / n
    return float(-np.sum(p * np.log2(p)))


_CRITERIA = {"gini": gini, "entropy": entropy}


def _impurity_rows(counts: np.ndarray, criterion: str) -> np.ndarray:
    n = counts.sum(axis=1, keepdims=True)
    p = counts / np.maximum(n, 1)
    if criterion == "gini":
        return 1.0 - np.sum(p * p, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        logs = np.where(p > 0, np.log2(np.where(p > 0, p, 1.0)), 0.0)
    return -np.sum(p * logs, axis=1)


def _best_split(X: np.ndarray, yi: np.ndarray, n_classes: int, criterion: str, features,
                min_samples_leaf: int) -> dict | None:
    n = yi.size
    parent_counts = np.bincount(yi, minlength=n_classes)
    parent = _CRITERIA[criterion](parent_counts)
    best = None
    onehot = _onehot(yi, n_classes)
    for f in features:
        order = np.argsort(X[:, f], kind="stable")
        xs = X[order, f]
        left = np.cumsum(onehot[order], axis=0)[:-1]          # left counts for split after position i
        right = parent_counts - left
        nl = np.arange(1, n)
        valid = (xs[:-1] < xs[1:]) & (nl >= min_samples_leaf) & (n - nl >= min_samples_leaf)
        if not np.any(valid):
            continue
        weighted = (nl * _impurity_rows(left, criterion) + (n - nl) * _impurity_rows(right, criterion)) / n
        gain = parent - weighted
        gain[~valid] = -np.inf
        i = int(np.argmax(gain))
        if best is None or gain[i] > best["gain"] + 1e-12:
            best = {"feature": int(f), "threshold": float(0.5 * (xs[i] + xs[i + 1])), "gain": float(gain[i]),
                    "impurity": parent, "weighted_child_impurity": float(weighted[i]),
                    "left_counts": left[i].astype(int), "right_counts": right[i].astype(int)}
    return best


def best_split(X, y, *, criterion: str = "gini", min_samples_leaf: int = 1) -> dict | None:
    """Best axis-aligned threshold over all features (midpoints between distinct values)."""
    Xm = as_features(X)
    lab = as_labels(y, Xm.shape[0])
    if criterion not in _CRITERIA:
        raise EngineError("criterion must be 'gini' or 'entropy'")
    classes, yi = np.unique(lab, return_inverse=True)
    r = _best_split(Xm, yi, classes.size, criterion, range(Xm.shape[1]), min_samples_leaf)
    return r


@dataclass
class TreeNode:
    id: int
    depth: int
    n_samples: int
    class_counts: np.ndarray
    impurity: float
    prediction: int                 # class label (majority, ties -> smallest label)
    feature: int | None = None
    threshold: float | None = None
    gain: float = 0.0
    left: int | None = None
    right: int | None = None


@dataclass
class DecisionTree:
    nodes: list[TreeNode]
    classes: np.ndarray
    criterion: str
    max_depth: int

    def _leaf_ids(self, X) -> np.ndarray:
        Xm = as_features(X, max_n=MAX_QUERY)
        out = np.empty(Xm.shape[0], dtype=int)
        for i, row in enumerate(Xm):
            node = self.nodes[0]
            while node.feature is not None:
                node = self.nodes[node.left if row[node.feature] <= node.threshold else node.right]
            out[i] = node.id
        return out

    def predict(self, X) -> np.ndarray:
        return np.array([self.nodes[i].prediction for i in self._leaf_ids(X)], dtype=int)

    def predict_counts(self, X) -> np.ndarray:
        return np.array([self.nodes[i].class_counts for i in self._leaf_ids(X)])

    @property
    def splits(self) -> list[dict]:
        return [{"node": n.id, "depth": n.depth, "feature": n.feature, "threshold": n.threshold, "gain": n.gain,
                 "n_samples": n.n_samples} for n in self.nodes if n.feature is not None]

    @property
    def depth(self) -> int:
        return max(n.depth for n in self.nodes)

    def leaf_boxes(self, x_range, y_range) -> list[dict]:
        """Axis-aligned leaf cells of a two-feature tree inside a plot box (they tile the box).

        Each entry: ``node``, ``box = (x0, x1, y0, y1)``, ``prediction`` and ``counts``."""
        rx, ry = as_vector(x_range, max_len=2), as_vector(y_range, max_len=2)
        if rx.size != 2 or ry.size != 2 or not (rx[0] < rx[1] and ry[0] < ry[1]):
            raise EngineError("ranges must be (low, high) with low < high")
        if any(n.feature is not None and n.feature > 1 for n in self.nodes):
            raise EngineError("leaf boxes are defined for trees on two features")
        out: list[dict] = []
        stack = [(0, [float(rx[0]), float(rx[1]), float(ry[0]), float(ry[1])])]
        while stack:
            nid, box = stack.pop()
            node = self.nodes[nid]
            if node.feature is None:
                out.append({"node": nid, "box": tuple(box), "prediction": node.prediction,
                            "counts": node.class_counts.copy()})
                continue
            lo_i, hi_i = (0, 1) if node.feature == 0 else (2, 3)
            t = min(max(node.threshold, box[lo_i]), box[hi_i])
            left, right = list(box), list(box)
            left[hi_i], right[lo_i] = t, t
            stack.append((node.right, right))
            stack.append((node.left, left))
        return sorted(out, key=lambda r: r["node"])


def _grow(X, yi, classes, *, criterion, max_depth, min_samples_split, min_samples_leaf, max_features,
          gen) -> DecisionTree:
    nodes: list[TreeNode] = []
    k = classes.size

    def build(idx: np.ndarray, depth: int) -> int:
        counts = np.bincount(yi[idx], minlength=k)
        node = TreeNode(len(nodes), depth, int(idx.size), counts, _CRITERIA[criterion](counts),
                        int(classes[int(np.argmax(counts))]))
        nodes.append(node)
        if depth >= max_depth or idx.size < min_samples_split or np.count_nonzero(counts) <= 1:
            return node.id
        d = X.shape[1]
        feats = range(d) if max_features is None else np.sort(gen.choice(d, max_features, replace=False))
        split = _best_split(X[idx], yi[idx], k, criterion, feats, min_samples_leaf)
        if split is None or split["gain"] <= 1e-12:
            return node.id
        node.feature, node.threshold, node.gain = split["feature"], split["threshold"], split["gain"]
        go_left = X[idx, node.feature] <= node.threshold
        node.left = build(idx[go_left], depth + 1)
        node.right = build(idx[~go_left], depth + 1)
        return node.id

    build(np.arange(yi.size), 0)
    return DecisionTree(nodes, classes, criterion, max_depth)


def decision_tree(X, y, *, max_depth: int = 3, criterion: str = "gini", min_samples_split: int = 2,
                  min_samples_leaf: int = 1, max_features: int | None = None, seed: int | None = None) -> DecisionTree:
    """CART classifier (depth-limited, greedy, pre-order node ids). ``max_features`` needs ``seed``."""
    Xm = as_features(X)
    lab = as_labels(y, Xm.shape[0])
    if criterion not in _CRITERIA:
        raise EngineError("criterion must be 'gini' or 'entropy'")
    check_size(max_depth, MAX_TREE_DEPTH, "max_depth")
    check_size(min_samples_split, MAX_POINTS, "min_samples_split")
    check_size(min_samples_leaf, MAX_POINTS, "min_samples_leaf")
    gen = None
    if max_features is not None:
        check_size(max_features, Xm.shape[1], "max_features")
        if seed is None:
            raise EngineError("feature subsampling needs an explicit seed")
        gen = rng(seed)
    classes, yi = np.unique(lab, return_inverse=True)
    return _grow(Xm, yi, classes, criterion=criterion, max_depth=max_depth, min_samples_split=min_samples_split,
                 min_samples_leaf=min_samples_leaf, max_features=max_features, gen=gen)


@dataclass
class RandomForest:
    trees: list[DecisionTree]
    bootstrap_indices: list[np.ndarray]
    classes: np.ndarray
    oob_accuracy: float | None

    def votes(self, X) -> np.ndarray:
        preds = np.array([t.predict(X) for t in self.trees])          # (trees, m)
        return np.stack([np.sum(preds == c, axis=0) for c in self.classes], axis=1)

    def predict(self, X) -> np.ndarray:
        return self.classes[np.argmax(self.votes(X), axis=1)]          # ties -> smallest label


def random_forest(X, y, *, n_trees: int = 10, max_depth: int = 3, max_features="sqrt", criterion: str = "gini",
                  seed: int = 0) -> RandomForest:
    """Bagged CART trees with per-node feature subsampling; majority vote."""
    gen = rng(seed)
    Xm = as_features(X)
    lab = as_labels(y, Xm.shape[0])
    check_size(n_trees, MAX_TREES, "n_trees")
    d = Xm.shape[1]
    if max_features == "sqrt":
        mf = max(1, int(math.isqrt(d)))
    elif max_features is None:
        mf = d
    else:
        mf = check_size(max_features, d, "max_features")
    classes = np.unique(lab)
    yi = np.searchsorted(classes, lab)
    n = Xm.shape[0]
    trees, boots = [], []
    oob_votes = np.zeros((n, classes.size), dtype=int)
    for _ in range(n_trees):
        boot = gen.integers(0, n, n)
        tree = _grow(Xm[boot], yi[boot], classes, criterion=criterion, max_depth=check_size(max_depth, MAX_TREE_DEPTH, "max_depth"),
                     min_samples_split=2, min_samples_leaf=1, max_features=mf,
                     gen=rng(int(gen.integers(0, 2**32))))
        oob = np.setdiff1d(np.arange(n), boot)
        if oob.size:
            p = np.searchsorted(classes, tree.predict(Xm[oob]))
            oob_votes[oob, p] += 1
        trees.append(tree)
        boots.append(boot)
    seen = oob_votes.sum(axis=1) > 0
    oob_acc = float(np.mean(np.argmax(oob_votes[seen], axis=1) == yi[seen])) if np.any(seen) else None
    return RandomForest(trees, boots, classes, oob_acc)


# ----------------------------------------------------------------------------- SVM and kernels


def svm_objective(weights, bias: float, X, y, lam: float) -> float:
    """``lam/2 (||w||^2 + b^2) + mean(max(0, 1 - y (w.x + b)))`` (the objective ``linear_svm`` minimizes)."""
    Xm = as_features(X)
    ys = as_signed(y, Xm.shape[0])
    w = np.r_[as_vector(weights, max_len=MAX_FEATURES), float(bias)]
    D = np.column_stack([Xm, np.ones(Xm.shape[0])])
    if w.size != D.shape[1]:
        raise EngineError("weights must match the feature count")
    return float(0.5 * lam * w @ w + np.mean(np.maximum(0.0, 1.0 - ys * (D @ w))))


def linear_svm(X, y, *, lam: float = 0.01, epochs: int = 30, seed: int = 0, sv_tol: float = 0.05) -> dict:
    """Soft-margin linear SVM by Pegasos (stochastic subgradient, step ``1/(lam t)``, projection
    onto the ball ``||w|| <= 1/sqrt(lam)``). Returns the suffix-averaged iterate (second half),
    the objective per epoch, margin ``2/||w||`` and support vectors (``y f(x) <= 1 + sv_tol``)."""
    gen = rng(seed)
    Xm = as_features(X)
    ys = as_signed(y, Xm.shape[0])
    lm = _num(lam, "lambda", 1e-6, 1e3)
    check_size(epochs, 200, "epochs")
    D = np.column_stack([Xm, np.ones(Xm.shape[0])])
    n, p = D.shape
    if epochs * n > 40_000:
        raise EngineError("epochs x samples exceeds the bounded 40000 Pegasos steps")
    w = np.zeros(p)
    avg = np.zeros(p)
    n_avg = 0
    total = epochs * n
    history, objective = [], []
    t = 0
    for _ in range(epochs):
        for i in gen.permutation(n):
            t += 1
            eta = 1.0 / (lm * t)
            violated = ys[i] * (D[i] @ w) < 1.0
            w = (1.0 - eta * lm) * w + (eta * ys[i] * D[i] if violated else 0.0)
            norm = float(np.linalg.norm(w))
            if norm > 1.0 / math.sqrt(lm):
                w *= (1.0 / math.sqrt(lm)) / norm
            if t > total // 2:
                n_avg += 1
                avg += (w - avg) / n_avg
        cur = avg if n_avg else w
        history.append(cur.copy())
        objective.append(float(0.5 * lm * cur @ cur + np.mean(np.maximum(0.0, 1.0 - ys * (D @ cur)))))
    wf = avg if n_avg else w
    scores = D @ wf
    margins = ys * scores
    wn = float(np.linalg.norm(wf[:-1]))
    return {"weights": wf[:-1], "bias": float(wf[-1]), "objective": objective, "history": history,
            "scores": scores, "functional_margins": margins, "support_vectors": np.flatnonzero(margins <= 1.0 + sv_tol),
            "margin_width": 2.0 / wn if wn > 0 else math.inf, "accuracy": float(np.mean(np.sign(scores) == ys)),
            "lambda": lm}


KERNELS = ("linear", "polynomial", "rbf")


def kernel_matrix(A, B=None, *, kind: str = "rbf", gamma: float = 1.0, degree: int = 3, coef0: float = 1.0) -> np.ndarray:
    """``K_ij = k(a_i, b_j)``: linear ``a.b``, polynomial ``(gamma a.b + coef0)^degree``,
    RBF ``exp(-gamma ||a - b||^2)``."""
    a = as_features(A, max_n=MAX_QUERY, name="A")
    b = a if B is None else as_features(B, max_n=MAX_QUERY, name="B")
    if a.shape[1] != b.shape[1]:
        raise EngineError("A and B must have the same number of features")
    if kind not in KERNELS:
        raise EngineError(f"kernel must be one of {', '.join(KERNELS)}")
    g = _num(gamma, "gamma", 0.0, 1e3, low_open=True)
    if kind == "linear":
        return a @ b.T
    if kind == "polynomial":
        check_size(degree, 10, "degree")
        return (g * (a @ b.T) + _num(coef0, "coef0", -1e3, 1e3)) ** degree
    d = pairwise_distances(a, b)
    return np.exp(-g * d * d)


@dataclass
class KernelModel:
    X: np.ndarray
    alpha: np.ndarray
    kind: str
    gamma: float
    degree: int
    coef0: float
    bias: float = 0.0
    history: list = field(default_factory=list)

    def decision_function(self, Q) -> np.ndarray:
        K = kernel_matrix(Q, self.X, kind=self.kind, gamma=self.gamma, degree=self.degree, coef0=self.coef0)
        return K @ self.alpha + self.bias

    def predict(self, Q) -> np.ndarray:
        return np.where(self.decision_function(Q) >= 0, 1, -1)


def kernel_ridge(X, y, *, lam: float = 0.1, kind: str = "rbf", gamma: float = 1.0, degree: int = 3,
                 coef0: float = 1.0) -> KernelModel:
    """``alpha = (K + lam I)^-1 y``; ``f(q) = sum_i alpha_i k(q, x_i)``. Use ``y in {-1, +1}`` to classify."""
    Xm = as_features(X)
    yv = as_targets(y, Xm.shape[0])
    lm = _num(lam, "lambda", 0.0, 1e6, low_open=True)
    K = kernel_matrix(Xm, kind=kind, gamma=gamma, degree=degree, coef0=coef0)
    alpha = np.linalg.solve(K + lm * np.eye(K.shape[0]), yv)
    return KernelModel(Xm, alpha, kind, float(gamma), int(degree), float(coef0))


def kernel_perceptron(X, y, *, epochs: int = 20, kind: str = "rbf", gamma: float = 1.0, degree: int = 3,
                      coef0: float = 1.0, seed: int | None = None) -> KernelModel:
    """Dual perceptron: ``alpha_i += y_i`` on each mistake. ``history`` holds mistakes per epoch.
    Samples are visited in index order, or a seeded permutation per epoch when ``seed`` is given."""
    Xm = as_features(X)
    ys = as_signed(y, Xm.shape[0])
    check_size(epochs, 200, "epochs")
    K = kernel_matrix(Xm, kind=kind, gamma=gamma, degree=degree, coef0=coef0)
    gen = rng(seed) if seed is not None else None
    n = Xm.shape[0]
    alpha = np.zeros(n)
    mistakes = []
    for _ in range(epochs):
        m = 0
        for i in (gen.permutation(n) if gen is not None else range(n)):
            if ys[i] * (K[i] @ alpha) <= 0:
                alpha[i] += ys[i]
                m += 1
        mistakes.append(m)
        if m == 0:
            break
    return KernelModel(Xm, alpha, kind, float(gamma), int(degree), float(coef0), 0.0, mistakes)


# ----------------------------------------------------------------------------- naive Bayes


@dataclass
class GaussianNB:
    classes: np.ndarray
    priors: np.ndarray
    means: np.ndarray            # (classes, d)
    variances: np.ndarray        # (classes, d)

    def log_joint(self, X) -> np.ndarray:
        Xm = as_features(X, max_n=MAX_QUERY)
        if Xm.shape[1] != self.means.shape[1]:
            raise EngineError("feature count mismatch")
        diff = Xm[:, None, :] - self.means[None]
        ll = -0.5 * np.sum(np.log(2 * np.pi * self.variances)[None] + diff * diff / self.variances[None], axis=2)
        return ll + np.log(self.priors)[None]

    def predict_proba(self, X) -> np.ndarray:
        return softmax(self.log_joint(X), axis=1)

    def predict(self, X) -> np.ndarray:
        return self.classes[np.argmax(self.log_joint(X), axis=1)]


def gaussian_naive_bayes(X, y, *, var_smoothing: float = 1e-9) -> GaussianNB:
    """Per-class feature means and (population) variances, plus ``var_smoothing * max variance``."""
    Xm = as_features(X)
    lab = as_labels(y, Xm.shape[0])
    vs = _num(var_smoothing, "var_smoothing", 0.0, 1.0)
    classes = np.unique(lab)
    eps = vs * float(np.max(np.var(Xm, axis=0))) + 1e-300
    means = np.array([Xm[lab == c].mean(axis=0) for c in classes])
    var = np.array([Xm[lab == c].var(axis=0) for c in classes]) + eps
    if np.any(var <= 1e-300):
        raise EngineError("a class has zero variance in some feature; increase var_smoothing")
    priors = np.array([np.mean(lab == c) for c in classes])
    return GaussianNB(classes, priors, means, var)


# ----------------------------------------------------------------------------- AdaBoost


def stump_predict(stump: dict, X) -> np.ndarray:
    """``polarity`` where ``x[feature] <= threshold`` else ``-polarity``."""
    Xm = as_features(X, max_n=MAX_QUERY)
    return np.where(Xm[:, stump["feature"]] <= stump["threshold"], stump["polarity"], -stump["polarity"]).astype(float)


def weighted_stump(X, y, weights) -> dict:
    """Decision stump minimizing the weighted error (thresholds: below-min and midpoints)."""
    Xm = as_features(X)
    ys = as_signed(y, Xm.shape[0])
    w = as_targets(weights, Xm.shape[0], "weights")
    if np.any(w < 0) or w.sum() <= 0:
        raise EngineError("weights must be non-negative with a positive sum")
    w = w / w.sum()
    best = None
    pos_total = float(np.sum(w[ys > 0]))
    for f in range(Xm.shape[1]):
        order = np.argsort(Xm[:, f], kind="stable")
        xs, yo, wo = Xm[order, f], ys[order], w[order]
        thr = np.concatenate([[xs[0] - 1.0], 0.5 * (xs[:-1] + xs[1:])])
        valid = np.concatenate([[True], xs[:-1] < xs[1:]])
        left_neg = np.concatenate([[0.0], np.cumsum(wo * (yo < 0))[:-1]])
        left_pos = np.concatenate([[0.0], np.cumsum(wo * (yo > 0))[:-1]])
        err_plus = left_neg + (pos_total - left_pos)      # predict +1 on the left
        err_minus = 1.0 - err_plus
        for errs, pol in ((err_plus, 1), (err_minus, -1)):
            e = np.where(valid, errs, np.inf)
            i = int(np.argmin(e))
            if best is None or e[i] < best["error"] - 1e-12:
                best = {"feature": f, "threshold": float(thr[i]), "polarity": pol, "error": float(max(e[i], 0.0))}
    return best


@dataclass
class AdaBoost:
    stumps: list[dict]
    alphas: list[float]
    errors: list[float]
    sample_weights: list[np.ndarray]     # weights used to fit each round's stump
    train_accuracy: list[float]
    stopped: str

    def decision_function(self, X) -> np.ndarray:
        return sum(a * stump_predict(s, X) for a, s in zip(self.alphas, self.stumps))

    def predict(self, X) -> np.ndarray:
        return np.where(self.decision_function(X) >= 0, 1, -1)


def adaboost(X, y, *, rounds: int = 10) -> AdaBoost:
    """Discrete AdaBoost with stumps: ``alpha = 1/2 ln((1-e)/e)``, ``w <- w exp(-alpha y h)``."""
    Xm = as_features(X)
    ys = as_signed(y, Xm.shape[0])
    check_size(rounds, MAX_ROUNDS, "rounds")
    w = np.full(ys.size, 1.0 / ys.size)
    model = AdaBoost([], [], [], [], [], "rounds")
    for _ in range(rounds):
        s = weighted_stump(Xm, ys, w)
        e = s["error"]
        if e >= 0.5 - 1e-12:
            model.stopped = "weak learner no better than chance"
            break
        ec = min(max(e, 1e-10), 1 - 1e-10)
        alpha = 0.5 * math.log((1 - ec) / ec)
        h = stump_predict(s, Xm)
        model.stumps.append(s)
        model.alphas.append(alpha)
        model.errors.append(e)
        model.sample_weights.append(w.copy())
        w = w * np.exp(-alpha * ys * h)
        w /= w.sum()
        model.train_accuracy.append(float(np.mean(model.predict(Xm) == ys)))
        if e <= 1e-12:
            model.stopped = "perfect stump"
            break
    if not model.stumps:
        raise EngineError("no stump beats chance on this data")
    return model


# ----------------------------------------------------------------------------- validation


def kfold_indices(n: int, k: int, *, seed: int | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
    """Balanced folds (sizes differ by at most one); shuffled by ``rng(seed)`` when given."""
    check_size(n, MAX_POINTS, "n")
    if type(k) is not int or not 2 <= k <= n:
        raise EngineError("k must be an integer in [2, n]")
    idx = rng(seed).permutation(n) if seed is not None else np.arange(n)
    folds, start = [], 0
    for i in range(k):
        size = n // k + (1 if i < n % k else 0)
        test = np.sort(idx[start:start + size])
        start += size
        folds.append((np.setdiff1d(np.arange(n), test), test))
    return folds


def cross_validate(fit_predict: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray], X, y, *, k: int = 5,
                   seed: int = 0, metric: str = "accuracy") -> dict:
    """``fit_predict(X_train, y_train, X_test) -> predictions``; scores each held-out fold."""
    Xm = as_features(X)
    yv = np.asarray(y)
    if yv.ndim != 1 or yv.size != Xm.shape[0]:
        raise EngineError("y must have one entry per row of X")
    if metric not in ("accuracy", "mse"):
        raise EngineError("metric must be 'accuracy' or 'mse'")
    folds = []
    for tr, te in kfold_indices(Xm.shape[0], k, seed=seed):
        pred = np.asarray(fit_predict(Xm[tr], yv[tr], Xm[te])).reshape(-1)
        if pred.size != te.size:
            raise EngineError("fit_predict must return one prediction per test row")
        score = float(np.mean(pred == yv[te])) if metric == "accuracy" else float(np.mean((pred - yv[te]) ** 2))
        folds.append({"train": tr, "test": te, "score": score})
    scores = np.array([f["score"] for f in folds])
    return {"folds": folds, "scores": scores, "mean": float(scores.mean()), "std": float(scores.std())}


def bias_variance_decomposition(f_true: Callable[[np.ndarray], np.ndarray], degree: int, *, n_train: int = 30,
                                rounds: int = 100, noise: float = 0.3, x_range=(-1.0, 1.0), n_test: int = 50,
                                seed: int = 0) -> dict:
    """Refit a degree-``degree`` polynomial on ``rounds`` fresh noisy training sets.

    ``bias_sq = mean_x (mean_r f_r(x) - f(x))^2``, ``variance = mean_x var_r f_r(x)``; the identity
    ``mean_{r,x} (f_r(x) - f(x))^2 = bias_sq + variance`` holds exactly, and the expected error on
    fresh noisy targets is approximately ``bias_sq + variance + noise^2``.
    """
    gen = rng(seed)
    check_size(degree, MAX_DEGREE, "degree")
    check_size(n_train, MAX_POINTS, "n_train")
    check_size(rounds, 500, "rounds")
    check_size(n_test, MAX_GRID_RESOLUTION, "n_test")
    if n_train < degree + 1:
        raise EngineError("n_train must exceed the degree")
    sd = _num(noise, "noise", 0.0, 10.0)
    r = as_vector(x_range, max_len=2)
    if r.size != 2 or not r[0] < r[1]:
        raise EngineError("x_range must be (low, high)")
    xt = np.linspace(r[0], r[1], n_test)
    ft = np.asarray(f_true(xt), dtype=float).reshape(-1)
    if ft.size != n_test or not np.all(np.isfinite(ft)):
        raise EngineError("f_true must return finite values")
    preds = np.empty((rounds, n_test))
    test_err = np.empty(rounds)
    for i in range(rounds):
        x = gen.uniform(r[0], r[1], n_train)
        y = np.asarray(f_true(x), dtype=float).reshape(-1) + sd * gen.standard_normal(n_train)
        coef = polynomial_regression(x, y, degree)["coefficients"]
        preds[i] = polynomial_eval(coef, xt)
        test_err[i] = float(np.mean((preds[i] - (ft + sd * gen.standard_normal(n_test))) ** 2))
    mean_pred = preds.mean(axis=0)
    bias_sq = float(np.mean((mean_pred - ft) ** 2))
    variance = float(np.mean(preds.var(axis=0)))
    return {"degree": degree, "x_test": xt, "f_test": ft, "predictions": preds, "mean_prediction": mean_pred,
            "bias_sq": bias_sq, "variance": variance, "noise_var": sd * sd,
            "mse_vs_truth": float(np.mean((preds - ft) ** 2)), "expected_test_mse": float(test_err.mean())}


# ----------------------------------------------------------------------------- metrics


def confusion_matrix(y_true, y_pred, labels=None) -> dict:
    """Rows: true class, columns: predicted class."""
    yt = np.asarray(y_true).reshape(-1)
    yp = np.asarray(y_pred).reshape(-1)
    if yt.size != yp.size or yt.size == 0 or yt.size > MAX_QUERY:
        raise EngineError("y_true and y_pred must have the same nonzero length")
    yt, yp = as_labels(yt, yt.size, "y_true"), as_labels(yp, yp.size, "y_pred")
    labs = np.unique(np.concatenate([yt, yp])) if labels is None else as_labels(np.asarray(labels), len(labels))
    pos = {int(c): i for i, c in enumerate(labs)}
    m = np.zeros((labs.size, labs.size), dtype=int)
    for a, b in zip(yt, yp):
        if int(a) not in pos or int(b) not in pos:
            raise EngineError("labels must cover every observed class")
        m[pos[int(a)], pos[int(b)]] += 1
    return {"labels": labs, "matrix": m}


def classification_metrics(y_true, y_pred, labels=None) -> dict:
    """Accuracy and per-class precision/recall/F1 (0 when undefined), with macro averages."""
    cm = confusion_matrix(y_true, y_pred, labels)
    m = cm["matrix"].astype(float)
    tp = np.diag(m)
    pred_tot, true_tot = m.sum(axis=0), m.sum(axis=1)
    prec = np.divide(tp, pred_tot, out=np.zeros_like(tp), where=pred_tot > 0)
    rec = np.divide(tp, true_tot, out=np.zeros_like(tp), where=true_tot > 0)
    den = prec + rec
    f1 = np.divide(2 * prec * rec, den, out=np.zeros_like(tp), where=den > 0)
    return {"labels": cm["labels"], "confusion": cm["matrix"], "accuracy": float(tp.sum() / m.sum()),
            "precision": prec, "recall": rec, "f1": f1, "macro_precision": float(prec.mean()),
            "macro_recall": float(rec.mean()), "macro_f1": float(f1.mean())}


def roc_curve(y_true, scores) -> dict:
    """ROC points for thresholds at each distinct score (predict positive when ``score >= t``).
    The first point (0, 0) uses threshold ``max(score) + 1``."""
    s = as_targets(scores, np.asarray(scores).size, "scores")
    if s.size > MAX_QUERY:
        raise EngineError("too many scores")
    y = as_binary(y_true, s.size)
    P, N = float(y.sum()), float((1 - y).sum())
    if P == 0 or N == 0:
        raise EngineError("ROC needs both positive and negative examples")
    order = np.argsort(-s, kind="stable")
    ss, yy = s[order], y[order]
    tp, fp = np.cumsum(yy), np.cumsum(1 - yy)
    last = np.r_[np.flatnonzero(ss[:-1] != ss[1:]), ss.size - 1]      # end of each tie group
    fpr = np.r_[0.0, fp[last] / N]
    tpr = np.r_[0.0, tp[last] / P]
    return {"fpr": fpr, "tpr": tpr, "thresholds": np.r_[ss[0] + 1.0, ss[last]]}


def auc_trapezoid(fpr, tpr) -> float:
    x, yv = as_vector(fpr, max_len=MAX_QUERY + 1), as_vector(tpr, max_len=MAX_QUERY + 1)
    if x.size != yv.size or np.any(np.diff(x) < 0):
        raise EngineError("fpr must be non-decreasing and match tpr")
    return float(np.sum(np.diff(x) * (yv[1:] + yv[:-1]) / 2.0))


def roc_auc(y_true, scores) -> dict:
    r = roc_curve(y_true, scores)
    r["auc"] = auc_trapezoid(r["fpr"], r["tpr"])
    return r

"""K-fold cross-validation, bias-variance decomposition, confusion matrices, and ROC/AUC."""

from __future__ import annotations

from typing import Callable
import numpy as np
from studio.mathcore._util import EngineError, as_vector, check_size, rng
from studio.mathcore.ml.models.losses_and_linear import (
    MAX_POINTS,
    MAX_DEGREE,
    MAX_GRID_RESOLUTION,
    MAX_QUERY,
    as_features,
    as_targets,
    as_labels,
    as_binary,
    _num,
    polynomial_regression,
    polynomial_eval,
)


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

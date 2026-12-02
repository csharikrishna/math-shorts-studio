"""Independent oracles for the optimization and ML engines.

Nothing here imports ``studio.mathcore.optimize`` or ``studio.mathcore.ml``. Each oracle uses
a different method from the engine it checks: exact rational algebra (SymPy), central finite
differences, brute-force search with plain Python loops, pairwise rank counting, Newton's
method, dual coordinate descent, high-precision ``mpmath`` densities, and direct monotonicity
checks.
"""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
from itertools import combinations
import math

import mpmath as mp
import numpy as np
import sympy as sp


def _rat(v) -> sp.Rational:
    return sp.Rational(Fraction(repr(float(v))).limit_denominator(10**12))


# ----------------------------------------------------------------------------- calculus / gradients


def central_gradient(f, x, h: float = 1e-6) -> np.ndarray:
    """Central differences ``(f(x + h e_i) - f(x - h e_i)) / 2h`` for every entry of ``x`` (any shape)."""
    x = np.array(x, dtype=float)
    g = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = x[i]
        x[i] = old + h
        fp = float(f(x))
        x[i] = old - h
        fm = float(f(x))
        x[i] = old
        g[i] = (fp - fm) / (2 * h)
    return g


def central_derivative(f, z, h: float = 1e-6) -> np.ndarray:
    """Elementwise derivative of an elementwise function."""
    z = np.asarray(z, dtype=float)
    return (np.asarray(f(z + h)) - np.asarray(f(z - h))) / (2 * h)


def relative_error(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.max(np.abs(a - b)) / max(1e-8, float(np.max(np.abs(a)) + np.max(np.abs(b)))))


# ----------------------------------------------------------------------------- exact linear models


def exact_ols(X, y) -> list[float]:
    """``[b, w...] = (D^T D)^-1 D^T y`` with an explicit exact rational inverse (tiny cases)."""
    D = sp.Matrix([[1] + [_rat(v) for v in row] for row in np.atleast_2d(X)])
    Y = sp.Matrix([_rat(v) for v in y])
    G = D.T * D
    if G.det() == 0:
        raise ValueError("singular design")
    return [float(v) for v in G.inv() * D.T * Y]


def exact_ridge(X, y, lam) -> list[float]:
    """Ridge on centered data with an exact rational inverse; returns ``[b, w...]``."""
    X = [[_rat(v) for v in row] for row in np.atleast_2d(X)]
    Y = [_rat(v) for v in y]
    n, d = len(X), len(X[0])
    xm = [sum(r[j] for r in X) / n for j in range(d)]
    ym = sum(Y) / n
    Xc = sp.Matrix([[r[j] - xm[j] for j in range(d)] for r in X])
    yc = sp.Matrix([v - ym for v in Y])
    w = (Xc.T * Xc + _rat(lam) * sp.eye(d)).inv() * Xc.T * yc
    b = ym - sum(xm[j] * w[j] for j in range(d))
    return [float(b)] + [float(v) for v in w]


def lasso_kkt_violation(X, y, w, b, lam) -> float:
    """Max violation of the lasso optimality (subgradient) conditions for
    ``1/(2n)||y - Xw - b||^2 + lam||w||_1``: ``|g_j| <= lam`` if ``w_j = 0`` else ``g_j = lam sign(w_j)``,
    where ``g_j = x_j^T r / n``."""
    X, y, w = np.atleast_2d(X), np.asarray(y, float), np.asarray(w, float)
    n = len(y)
    worst = 0.0
    r = [y[i] - b - sum(X[i][j] * w[j] for j in range(len(w))) for i in range(n)]
    worst = max(worst, abs(sum(r)) / n)              # intercept stationarity
    for j in range(len(w)):
        g = sum(X[i][j] * r[i] for i in range(n)) / n
        worst = max(worst, max(0.0, abs(g) - lam) if w[j] == 0 else abs(g - lam * math.copysign(1, w[j])))
    return worst


def newton_logistic(X, y, l2: float, iters: int = 50) -> np.ndarray:
    """Newton/IRLS for ``mean(log(1+e^z) - y z) + l2/2 ||w||^2`` (bias unpenalized); ``[b, w...]``."""
    D = np.column_stack([np.ones(len(y)), np.atleast_2d(X)])
    y = np.asarray(y, float)
    th = np.zeros(D.shape[1])
    R = l2 * np.eye(D.shape[1])
    R[0, 0] = 0.0
    for _ in range(iters):
        p = np.array([1 / (1 + math.exp(-z)) for z in D @ th])
        g = D.T @ (p - y) / len(y) + R @ th
        H = (D.T * (p * (1 - p))) @ D / len(y) + R
        th = th - np.linalg.solve(H, g)
    return th


def exact_quadratic_minimizer(A, b) -> list[float]:
    """Solve ``A x = b`` exactly (the unique minimizer of ``1/2 x^T A x - b^T x``)."""
    M = sp.Matrix([[_rat(v) for v in row] for row in A])
    v = sp.Matrix([_rat(t) for t in b])
    return [float(t) for t in M.LUsolve(v)]


# ----------------------------------------------------------------------------- losses (mpmath)


def mp_bce_logits(y, z) -> float:
    mp.mp.dps = 40
    return float(sum(mp.log(1 + mp.e ** mp.mpf(zi)) - yi * mp.mpf(zi) for yi, zi in zip(y, z)) / len(y))


def mp_cross_entropy(labels, logits) -> float:
    mp.mp.dps = 40
    total = mp.mpf(0)
    for lab, row in zip(labels, logits):
        total += -mp.log(mp.e ** mp.mpf(row[lab]) / sum(mp.e ** mp.mpf(v) for v in row))
    return float(total / len(labels))


def mp_gelu(x: float) -> float:
    mp.mp.dps = 40
    return float(mp.mpf(x) * mp.ncdf(mp.mpf(x)))


# ----------------------------------------------------------------------------- brute-force searches


def brute_knn(X_train, y_train, q, k) -> tuple[list[int], int]:
    """Neighbour indices (sorted by distance then index) and the vote winner (nearest tied class)."""
    d = sorted((math.dist(q, x), i) for i, x in enumerate(X_train))
    idx = [i for _, i in d[:k]]
    votes = Counter(int(y_train[i]) for i in idx)
    top = max(votes.values())
    for i in idx:
        if votes[int(y_train[i])] == top:
            return idx, int(y_train[i])
    raise AssertionError


def _impurity(labels, criterion) -> float:
    n = len(labels)
    if n == 0:
        return 0.0
    ps = [c / n for c in Counter(labels).values()]
    if criterion == "gini":
        return 1 - sum(p * p for p in ps)
    return -sum(p * math.log2(p) for p in ps if p > 0)


def brute_best_split(X, y, criterion="gini") -> dict:
    """Try every feature and every midpoint with plain loops; returns the max gain found."""
    X = np.atleast_2d(X)
    y = [int(v) for v in y]
    parent = _impurity(y, criterion)
    best = {"gain": -1.0}
    for f in range(X.shape[1]):
        vals = sorted(set(float(v) for v in X[:, f]))
        for a, b in zip(vals, vals[1:]):
            t = (a + b) / 2
            left = [y[i] for i in range(len(y)) if X[i, f] <= t]
            right = [y[i] for i in range(len(y)) if X[i, f] > t]
            g = parent - (len(left) * _impurity(left, criterion) + len(right) * _impurity(right, criterion)) / len(y)
            if g > best["gain"] + 1e-12:
                best = {"feature": f, "threshold": t, "gain": g}
    return best


def brute_weighted_stump_error(X, y_signed, w) -> float:
    """Minimum weighted error over every feature, threshold and polarity (loops)."""
    X = np.atleast_2d(X)
    w = [v / sum(w) for v in w]
    best = math.inf
    for f in range(X.shape[1]):
        vals = sorted(set(float(v) for v in X[:, f]))
        cands = [vals[0] - 1] + [(a + b) / 2 for a, b in zip(vals, vals[1:])]
        for t in cands:
            for pol in (1, -1):
                err = sum(wi for xi, yi, wi in zip(X[:, f], y_signed, w) if (pol if xi <= t else -pol) != yi)
                best = min(best, err)
    return best


def brute_linkage_distance(A, B, linkage) -> float:
    d = [math.dist(a, b) for a in A for b in B]
    return {"single": min(d), "complete": max(d), "average": sum(d) / len(d)}[linkage]


def brute_dbscan_core(X, eps, min_samples) -> list[bool]:
    return [sum(1 for q in X if math.dist(p, q) <= eps) >= min_samples for p in X]


# ----------------------------------------------------------------------------- SVM dual


def svm_dual_coordinate_descent(X, y_signed, lam, epochs: int = 2000) -> np.ndarray:
    """Hsieh et al. dual CD for ``1/2||w||^2 + C sum hinge`` with ``C = 1/(lam n)`` and the bias as a
    constant feature, i.e. the same optimum as ``lam/2||w~||^2 + mean(hinge)``. Returns ``[w..., b]``."""
    D = np.column_stack([np.atleast_2d(X), np.ones(len(y_signed))])
    y = np.asarray(y_signed, float)
    n = len(y)
    C = 1.0 / (lam * n)
    a = np.zeros(n)
    w = np.zeros(D.shape[1])
    Q = np.sum(D * D, axis=1)
    for _ in range(epochs):
        change = 0.0
        for i in range(n):
            G = y[i] * (w @ D[i]) - 1
            new = min(max(a[i] - G / Q[i], 0.0), C)
            if new != a[i]:
                w += (new - a[i]) * y[i] * D[i]
                change = max(change, abs(new - a[i]))
                a[i] = new
        if change < 1e-12:
            break
    return w


# ----------------------------------------------------------------------------- metrics and PCA


def mann_whitney_auc(y, scores) -> float:
    """P(score_pos > score_neg) + 1/2 P(tie), by counting every positive/negative pair."""
    pos = [s for s, t in zip(scores, y) if t == 1]
    neg = [s for s, t in zip(scores, y) if t == 0]
    wins = sum(1.0 if p > q else 0.5 if p == q else 0.0 for p in pos for q in neg)
    return wins / (len(pos) * len(neg))


def counted_confusion(y_true, y_pred, labels) -> list[list[int]]:
    return [[sum(1 for a, b in zip(y_true, y_pred) if a == r and b == c) for c in labels] for r in labels]


def exact_pca_2d(X) -> dict:
    """Eigenvalues of the 2x2 sample covariance from its characteristic polynomial (exact)."""
    rows = [[_rat(v) for v in r] for r in X]
    n = len(rows)
    mx = [sum(r[j] for r in rows) / n for j in range(2)]
    c = [[sum((r[i] - mx[i]) * (r[j] - mx[j]) for r in rows) / (n - 1) for j in range(2)] for i in range(2)]
    lam = sp.Symbol("lam")
    poly = sp.expand((c[0][0] - lam) * (c[1][1] - lam) - c[0][1] * c[1][0])
    roots = sorted((float(sp.re(sp.N(r, 30))) for r in sp.solve(poly, lam)), reverse=True)
    top = roots[0]
    v = np.array([float(c[0][1]), top - float(c[0][0])])
    if np.linalg.norm(v) < 1e-14:
        v = np.array([top - float(c[1][1]), float(c[1][0])])
    if np.linalg.norm(v) < 1e-14:
        v = np.array([1.0, 0.0])
    return {"eigenvalues": roots, "top_direction": v / np.linalg.norm(v)}


# ----------------------------------------------------------------------------- objectives


def kmeans_objective(X, centroids, labels) -> float:
    return sum(sum((a - b) ** 2 for a, b in zip(x, centroids[l])) for x, l in zip(np.asarray(X).tolist(), labels))


def is_non_increasing(seq, tol: float = 1e-9) -> bool:
    return all(b <= a + tol * max(1.0, abs(a)) for a, b in zip(seq, seq[1:]))


def is_non_decreasing(seq, tol: float = 1e-9) -> bool:
    return all(b >= a - tol * max(1.0, abs(a)) for a, b in zip(seq, seq[1:]))


def mp_gmm_log_likelihood(X, weights, means, covs) -> float:
    """Mixture log-likelihood with mpmath determinants/inverses at 30 digits."""
    mp.mp.dps = 30
    d = len(means[0])
    comps = []
    for w, m, c in zip(weights, means, covs):
        C = mp.matrix([[mp.mpf(float(v)) for v in row] for row in c])
        comps.append((mp.mpf(float(w)), [mp.mpf(float(v)) for v in m], C ** -1, mp.det(C)))
    total = mp.mpf(0)
    for x in np.asarray(X).tolist():
        s = mp.mpf(0)
        for w, m, Ci, det in comps:
            diff = mp.matrix([mp.mpf(a) - b for a, b in zip(x, m)])
            q = (diff.T * Ci * diff)[0]
            s += w * mp.e ** (-q / 2) / mp.sqrt((2 * mp.pi) ** d * det)
        total += mp.log(s)
    return float(total)


def gnb_log_posterior(X_train, y_train, x, var_eps) -> dict:
    """Gaussian naive Bayes posterior for one point from per-class formulas (plain Python)."""
    out = {}
    classes = sorted(set(int(v) for v in y_train))
    rows = np.asarray(X_train).tolist()
    for c in classes:
        pts = [r for r, t in zip(rows, y_train) if int(t) == c]
        lp = math.log(len(pts) / len(rows))
        for j in range(len(x)):
            vals = [p[j] for p in pts]
            mu = sum(vals) / len(vals)
            var = sum((v - mu) ** 2 for v in vals) / len(vals) + var_eps
            lp += -0.5 * math.log(2 * math.pi * var) - (x[j] - mu) ** 2 / (2 * var)
        out[c] = lp
    m = max(out.values())
    z = m + math.log(sum(math.exp(v - m) for v in out.values()))
    return {c: math.exp(v - z) for c, v in out.items()}


def merge_pairs_brute(X, linkage, steps) -> list[float]:
    """Naive agglomeration recomputing cluster distances from points each step; merge heights."""
    clusters = [[tuple(p)] for p in np.asarray(X).tolist()]
    heights = []
    for _ in range(steps):
        best = None
        for i, j in combinations(range(len(clusters)), 2):
            d = brute_linkage_distance(clusters[i], clusters[j], linkage)
            if best is None or d < best[0] - 1e-12:
                best = (d, i, j)
        d, i, j = best
        heights.append(d)
        clusters[i] = clusters[i] + clusters[j]
        del clusters[j]
    return heights

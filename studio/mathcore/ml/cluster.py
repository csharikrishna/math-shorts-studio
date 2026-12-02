"""Unsupervised-learning engine: clustering, mixtures, PCA, anomaly scores and t-SNE.

Iterative algorithms record every iteration (assignments, centroids, responsibilities,
log-likelihoods, embeddings) for animation. Randomness is explicit (``seed``).

Not implemented (deliberately): UMAP. Its fuzzy-simplicial-set construction and
approximate nearest-neighbour graph are beyond a small verified engine; lessons should use
the exact t-SNE here or describe UMAP qualitatively.
"""

from __future__ import annotations

import math

import numpy as np

from studio.mathcore import linalg as la
from studio.mathcore._util import MAX_ITER, EngineError, check_size, rng
from studio.mathcore.ml.models import as_features, logsumexp, pairwise_distances

NOT_IMPLEMENTED = ("umap",)
MAX_CLUSTERS = 10
MAX_MIXTURE = 6
MAX_TSNE_POINTS = 120
LINKAGES = ("single", "complete", "average")


def _sq_dists(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    diff = X[:, None, :] - C[None, :, :]
    return np.sum(diff * diff, axis=2)


# ----------------------------------------------------------------------------- k-means


def kmeans_plus_plus(X, k: int, *, seed: int) -> dict:
    """k-means++ seeding: each new center drawn with probability proportional to D(x)^2."""
    gen = rng(seed)
    Xm = as_features(X)
    check_size(k, min(MAX_CLUSTERS, Xm.shape[0]), "k")
    chosen = [int(gen.integers(Xm.shape[0]))]
    probs = []
    for _ in range(1, k):
        d2 = np.min(_sq_dists(Xm, Xm[chosen]), axis=1)
        total = float(d2.sum())
        p = d2 / total if total > 0 else np.full(Xm.shape[0], 1.0 / Xm.shape[0])
        probs.append(p)
        chosen.append(int(gen.choice(Xm.shape[0], p=p)))
    return {"indices": chosen, "centers": Xm[chosen].copy(), "probabilities": probs}


def kmeans(X, k: int, *, seed: int = 0, init="k-means++", max_iter: int = 100) -> dict:
    """Lloyd's algorithm. ``history[t]`` = centroids used, resulting assignments and inertia;
    inertia is non-increasing. Empty clusters keep their previous centroid."""
    Xm = as_features(X)
    check_size(max_iter, MAX_ITER, "max_iter")
    if isinstance(init, str):
        if init == "k-means++":
            C = kmeans_plus_plus(Xm, k, seed=seed)["centers"]
        elif init == "random":
            check_size(k, min(MAX_CLUSTERS, Xm.shape[0]), "k")
            C = Xm[np.sort(rng(seed).choice(Xm.shape[0], k, replace=False))].copy()
        else:
            raise EngineError("init must be 'k-means++', 'random' or an array of centers")
    else:
        C = as_features(init, max_n=MAX_CLUSTERS, name="initial centers").copy()
        if C.shape != (k, Xm.shape[1]):
            raise EngineError("initial centers must be (k, d)")
    history, prev, converged = [], None, False
    for _ in range(max_iter):
        d2 = _sq_dists(Xm, C)
        labels = np.argmin(d2, axis=1)
        inertia = float(np.sum(d2[np.arange(Xm.shape[0]), labels]))
        history.append({"centroids": C.copy(), "assignments": labels, "inertia": inertia})
        if prev is not None and np.array_equal(prev, labels):
            converged = True
            break
        prev = labels
        newC = C.copy()
        for j in range(k):
            members = Xm[labels == j]
            if members.shape[0]:
                newC[j] = members.mean(axis=0)
        C = newC
    last = history[-1]
    return {"centroids": last["centroids"], "labels": last["assignments"], "inertia": last["inertia"],
            "history": history, "iterations": len(history), "converged": converged}


# ----------------------------------------------------------------------------- hierarchical


def agglomerative(X, *, linkage: str = "average", n_clusters: int | None = None) -> dict:
    """Agglomerative clustering with Lance-Williams distance updates.

    ``merges`` rows follow SciPy's linkage layout ``[id_a, id_b, distance, size]`` with
    original points ``0..n-1`` and the cluster formed at merge ``t`` numbered ``n + t``.
    Ties pick the first pair in row-major order. ``labels`` (when ``n_clusters``) are numbered
    by the smallest point index in each cluster.
    """
    Xm = as_features(X)
    if linkage not in LINKAGES:
        raise EngineError(f"linkage must be one of {', '.join(LINKAGES)}")
    n = Xm.shape[0]
    if n < 2:
        raise EngineError("need at least two points")
    if n_clusters is not None:
        check_size(n_clusters, n, "n_clusters")
    D = pairwise_distances(Xm, Xm)
    np.fill_diagonal(D, np.inf)
    ids = list(range(n))
    sizes = np.ones(n)
    active = np.ones(n, dtype=bool)
    members = {i: [i] for i in range(n)}
    merges, labels = [], None
    if n_clusters == n:
        labels = np.arange(n)
    for t in range(n - 1):
        flat = int(np.argmin(D))
        i, j = divmod(flat, n)
        if i > j:
            i, j = j, i
        dist = float(D[i, j])
        a, b = sorted((ids[i], ids[j]))
        merges.append([a, b, dist, int(sizes[i] + sizes[j])])
        if linkage == "single":
            new = np.minimum(D[i], D[j])
        elif linkage == "complete":
            new = np.maximum(D[i], D[j])
        else:
            new = (sizes[i] * D[i] + sizes[j] * D[j]) / (sizes[i] + sizes[j])
        new[~active] = np.inf
        new[i] = new[j] = np.inf
        D[i, :], D[:, i] = new, new
        D[j, :], D[:, j] = np.inf, np.inf
        active[j] = False
        sizes[i] += sizes[j]
        members[n + t] = members.pop(ids[i]) + members.pop(ids[j])
        ids[i] = n + t
        if n_clusters is not None and int(active.sum()) == n_clusters:
            groups = sorted((sorted(m) for m in members.values()), key=lambda m: m[0])
            labels = np.empty(n, dtype=int)
            for c, m in enumerate(groups):
                labels[m] = c
    return {"merges": np.array(merges), "heights": np.array([m[2] for m in merges]), "labels": labels,
            "linkage": linkage}


def dendrogram_layout(merges) -> dict:
    """Plot coordinates for a dendrogram from ``agglomerative`` merges.

    Leaves sit at ``x = 0..n-1`` in an order that keeps every cluster contiguous; each merge
    contributes three segments (two vertical legs and one horizontal bar at its height).
    ``segments[t]`` are the segments of merge ``t``."""
    Z = np.asarray(merges, dtype=float)
    if Z.ndim != 2 or Z.shape[1] != 4 or Z.shape[0] < 1:
        raise EngineError("merges must be an (n-1, 4) linkage array")
    n = Z.shape[0] + 1
    check_size(n, MAX_ITER, "number of leaves")
    children = {n + t: (int(Z[t, 0]), int(Z[t, 1])) for t in range(n - 1)}
    order: list[int] = []
    stack = [2 * n - 2]
    while stack:
        c = stack.pop()
        if c < n:
            order.append(c)
        else:
            a, b = children[c]
            stack.extend((b, a))
    x = {leaf: float(i) for i, leaf in enumerate(order)}
    h = {leaf: 0.0 for leaf in range(n)}
    segments = []
    for t in range(n - 1):
        a, b, height = int(Z[t, 0]), int(Z[t, 1]), float(Z[t, 2])
        segments.append([((x[a], h[a]), (x[a], height)), ((x[b], h[b]), (x[b], height)),
                         ((x[a], height), (x[b], height))])
        x[n + t], h[n + t] = 0.5 * (x[a] + x[b]), height
    return {"order": order, "segments": segments, "leaf_x": [x[i] for i in range(n)]}


# ----------------------------------------------------------------------------- DBSCAN


def dbscan(X, *, eps: float, min_samples: int) -> dict:
    """Density clustering. A point is *core* when its ``eps``-ball (including itself) holds at
    least ``min_samples`` points; *border* points join the first cluster that reaches them
    (clusters grow in index order); the rest are *noise* (label -1)."""
    Xm = as_features(X)
    if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not 0 < float(eps) < 1e6:
        raise EngineError("eps must be a positive finite number")
    check_size(min_samples, Xm.shape[0], "min_samples")
    D = pairwise_distances(Xm, Xm)
    nbrs = [np.flatnonzero(row <= eps) for row in D]
    core = np.array([nb.size >= min_samples for nb in nbrs])
    labels = np.full(Xm.shape[0], -1)
    cluster = 0
    for p in range(Xm.shape[0]):
        if not core[p] or labels[p] != -1:
            continue
        labels[p] = cluster
        queue = [p]
        while queue:
            q = queue.pop(0)
            for r in nbrs[q]:
                if labels[r] == -1:
                    labels[r] = cluster
                    if core[r]:
                        queue.append(int(r))
        cluster += 1
    kind = np.where(core, "core", np.where(labels >= 0, "border", "noise"))
    return {"labels": labels, "kind": kind.tolist(), "core": core, "n_clusters": cluster,
            "neighbor_counts": np.array([nb.size for nb in nbrs])}


# ----------------------------------------------------------------------------- Gaussian mixture


def gaussian_log_density(X: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    try:
        L = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError as exc:
        raise EngineError("covariance is not positive definite; increase reg_covar") from exc
    sol = np.linalg.solve(L, (X - mean).T)
    d = X.shape[1]
    return -0.5 * (np.sum(sol * sol, axis=0) + d * math.log(2 * math.pi)) - np.sum(np.log(np.diag(L)))


def gmm_em(X, k: int, *, seed: int = 0, max_iter: int = 100, tol: float = 1e-8, reg_covar: float = 1e-6,
           record_responsibilities: bool = True) -> dict:
    """EM for a full-covariance Gaussian mixture.

    Init: k-means++ means, shared data covariance, uniform weights. ``history[t]`` holds the
    parameters at iteration ``t``, their responsibilities (E-step) and the data log-likelihood,
    which is non-decreasing (up to the tiny ``reg_covar`` ridge). Stops when the gain < ``tol``.
    """
    Xm = as_features(X)
    n, d = Xm.shape
    check_size(k, MAX_MIXTURE, "k")
    check_size(max_iter, 500, "max_iter")
    if not (isinstance(reg_covar, (int, float)) and 0 <= reg_covar <= 1):
        raise EngineError("reg_covar must lie in [0, 1]")
    if n < 2 * k:
        raise EngineError("need at least two points per component")
    means = kmeans_plus_plus(Xm, k, seed=seed)["centers"]
    base = np.atleast_2d(np.cov(Xm.T, bias=True)) + reg_covar * np.eye(d)
    covs = np.array([base.copy() for _ in range(k)])
    weights = np.full(k, 1.0 / k)
    history, converged = [], False
    prev_ll = -math.inf
    for _ in range(max_iter):
        logp = np.column_stack([np.log(weights[j]) + gaussian_log_density(Xm, means[j], covs[j]) for j in range(k)])
        norm = logsumexp(logp, axis=1)
        ll = float(np.sum(norm))
        resp = np.exp(logp - norm[:, None])
        history.append({"weights": weights.copy(), "means": means.copy(), "covariances": covs.copy(),
                        "log_likelihood": ll, "responsibilities": resp if record_responsibilities else None})
        if ll - prev_ll < tol:
            converged = True
            break
        prev_ll = ll
        Nk = resp.sum(axis=0)
        if np.any(Nk < 1e-10):
            raise EngineError("a component lost all its points; try another seed or fewer components")
        weights = Nk / n
        means = (resp.T @ Xm) / Nk[:, None]
        for j in range(k):
            diff = Xm - means[j]
            covs[j] = (resp[:, j, None] * diff).T @ diff / Nk[j] + reg_covar * np.eye(d)
    last = history[-1]
    return {"weights": last["weights"], "means": last["means"], "covariances": last["covariances"],
            "responsibilities": resp, "labels": np.argmax(resp, axis=1), "log_likelihood": last["log_likelihood"],
            "history": history, "iterations": len(history), "converged": converged}


def covariance_ellipse(mean, cov, *, radius: float = 1.0, n_points: int = 48) -> np.ndarray:
    """Closed polyline of ``{x : (x - mean)^T cov^-1 (x - mean) = radius^2}`` for a 2x2 SPD ``cov``
    (axes along the eigenvectors, half-lengths ``radius * sqrt(eigenvalue)``)."""
    m = np.asarray(mean, dtype=float).reshape(-1)
    S = np.asarray(cov, dtype=float)
    if m.shape != (2,) or S.shape != (2, 2) or not (np.all(np.isfinite(m)) and np.all(np.isfinite(S))):
        raise EngineError("mean must be 2D and cov 2x2, all finite")
    if not np.allclose(S, S.T, atol=1e-12):
        raise EngineError("cov must be symmetric")
    if isinstance(radius, bool) or not isinstance(radius, (int, float)) or not 0 < radius <= 100:
        raise EngineError("radius must lie in (0, 100]")
    check_size(n_points, 400, "n_points")
    e = la.eigen(S)
    if float(e.values[-1]) <= 0:
        raise EngineError("cov must be positive definite")
    t = np.linspace(0.0, 2 * np.pi, n_points + 1)
    circle = np.column_stack([np.cos(t), np.sin(t)])
    return m + radius * circle @ (np.asarray(e.vectors) * np.sqrt(np.asarray(e.values, dtype=float))).T


# ----------------------------------------------------------------------------- PCA


def pca(X, n_components: int | None = None) -> dict:
    """PCA from the SVD of the sample covariance (``linalg.svd``; symmetric PSD so U = V and the
    singular values are the variances). Components are sign-normalized rows."""
    Xm = as_features(X)
    n, d = Xm.shape
    if n < 2:
        raise EngineError("PCA needs at least two samples")
    k = d if n_components is None else check_size(n_components, d, "n_components")
    mean = Xm.mean(axis=0)
    Xc = Xm - mean
    cov = Xc.T @ Xc / (n - 1)
    r = la.svd(cov)
    variances = np.clip(r.S, 0.0, None)
    comps = r.Vt[:k]
    proj = Xc @ comps.T
    recon = proj @ comps + mean
    total = float(variances.sum())
    ratio = variances / total if total > 0 else np.zeros(d)
    return {"mean": mean, "components": comps, "explained_variance": variances[:k],
            "explained_variance_ratio": ratio[:k], "cumulative_ratio": np.cumsum(ratio)[:k],
            "all_variances": variances, "projections": proj, "reconstruction": recon,
            "reconstruction_mse": float(np.mean(np.sum((Xm - recon) ** 2, axis=1))), "covariance": cov}


# ----------------------------------------------------------------------------- anomalies


def zscore_anomalies(X, *, threshold: float = 3.0) -> dict:
    """Per-feature z-scores (population std); score = max |z| over features."""
    Xm = as_features(X)
    if not isinstance(threshold, (int, float)) or not 0 < threshold < 100:
        raise EngineError("threshold must lie in (0, 100)")
    sd = Xm.std(axis=0)
    if np.any(sd == 0):
        raise EngineError("a feature is constant; z-scores are undefined")
    z = (Xm - Xm.mean(axis=0)) / sd
    score = np.max(np.abs(z), axis=1)
    return {"z": z, "score": score, "flags": score > threshold, "anomalies": np.flatnonzero(score > threshold)}


def mahalanobis_anomalies(X, *, threshold: float = 3.0) -> dict:
    """``sqrt((x - mu)^T S^-1 (x - mu))`` with the sample covariance ``S`` (ddof 1)."""
    Xm = as_features(X)
    if not isinstance(threshold, (int, float)) or not 0 < threshold < 100:
        raise EngineError("threshold must lie in (0, 100)")
    if Xm.shape[0] <= Xm.shape[1]:
        raise EngineError("need more samples than features")
    mu = Xm.mean(axis=0)
    S = np.atleast_2d(np.cov(Xm.T))
    if np.linalg.cond(S) > 1e12:
        raise EngineError("covariance is singular; features are collinear")
    diff = Xm - mu
    d2 = np.sum(diff * np.linalg.solve(S, diff.T).T, axis=1)
    score = np.sqrt(np.clip(d2, 0, None))
    return {"mean": mu, "covariance": S, "score": score, "flags": score > threshold,
            "anomalies": np.flatnonzero(score > threshold)}


# ----------------------------------------------------------------------------- t-SNE


def tsne_affinities(X, perplexity: float = 10.0, *, tol: float = 1e-6) -> dict:
    """Symmetric input affinities ``P = (P_cond + P_cond^T) / 2n``; each row's Gaussian precision
    is found by bisection so that ``exp(H(P_i)) = perplexity`` (natural log)."""
    Xm = as_features(X, max_n=MAX_TSNE_POINTS)
    n = Xm.shape[0]
    if n < 4:
        raise EngineError("t-SNE needs at least 4 points")
    if not isinstance(perplexity, (int, float)) or not 1.0 <= perplexity <= (n - 1) / 3.0:
        raise EngineError(f"perplexity must lie in [1, (n-1)/3] = [1, {(n - 1) / 3:.3g}]")
    D2 = _sq_dists(Xm, Xm)
    target = math.log(perplexity)
    Pc = np.zeros((n, n))
    betas = np.ones(n)
    for i in range(n):
        d = np.delete(D2[i], i)
        d = d - d.min()
        lo, hi, beta = 0.0, math.inf, 1.0
        for _ in range(200):
            w = np.exp(-d * beta)
            s = w.sum()
            p = w / s
            H = float(-np.sum(p[p > 0] * np.log(p[p > 0])))
            if abs(H - target) < tol:
                break
            if H > target:
                lo, beta = beta, beta * 2 if hi == math.inf else 0.5 * (beta + hi)
            else:
                hi, beta = beta, 0.5 * (beta + lo)
        betas[i] = beta
        Pc[i, np.arange(n) != i] = p
    P = np.maximum((Pc + Pc.T) / (2.0 * n), 1e-12) * (1 - np.eye(n))
    return {"P": P / P.sum(), "conditional": Pc, "betas": betas}


def tsne_kl_and_gradient(P: np.ndarray, Y: np.ndarray) -> tuple[float, np.ndarray]:
    """``KL(P || Q)`` with Student-t ``Q`` and its exact gradient
    ``4 sum_j (p_ij - q_ij)(y_i - y_j) / (1 + ||y_i - y_j||^2)``."""
    n = Y.shape[0]
    num = 1.0 / (1.0 + _sq_dists(Y, Y))
    np.fill_diagonal(num, 0.0)
    Q = np.maximum(num / num.sum(), 1e-300)
    mask = ~np.eye(n, dtype=bool)
    kl = float(np.sum(P[mask] * np.log(P[mask] / Q[mask])))
    W = (P - Q) * num
    np.fill_diagonal(W, 0.0)
    grad = 4.0 * (W.sum(axis=1)[:, None] * Y - W @ Y)
    return kl, grad


def tsne(X, *, n_components: int = 2, perplexity: float = 10.0, n_iter: int = 500, learning_rate: float = 100.0,
         early_exaggeration: float = 4.0, exaggeration_iters: int = 100, record_every: int = 25,
         seed: int = 0) -> dict:
    """Exact t-SNE (no Barnes-Hut) for tiny n, with momentum and per-coordinate gains.

    ``frames`` holds centered embeddings every ``record_every`` iterations; ``kl`` is evaluated
    against the true (non-exaggerated) affinities.
    """
    gen = rng(seed)
    Xm = as_features(X, max_n=MAX_TSNE_POINTS)
    check_size(n_components, 3, "n_components")
    check_size(n_iter, 1000, "n_iter")
    check_size(record_every, n_iter, "record_every")
    if not isinstance(learning_rate, (int, float)) or not 0 < learning_rate <= 1000:
        raise EngineError("learning_rate must lie in (0, 1000]")
    if not isinstance(early_exaggeration, (int, float)) or not 1 <= early_exaggeration <= 50:
        raise EngineError("early_exaggeration must lie in [1, 50]")
    if type(exaggeration_iters) is not int or not 0 <= exaggeration_iters <= n_iter:
        raise EngineError("exaggeration_iters must be an integer in [0, n_iter]")
    P = tsne_affinities(Xm, perplexity)["P"]
    n = Xm.shape[0]
    Y = 1e-4 * gen.standard_normal((n, n_components))
    vel = np.zeros_like(Y)
    gains = np.ones_like(Y)
    frames, kls, iters = [], [], []
    for it in range(n_iter):
        ex = early_exaggeration if it < exaggeration_iters else 1.0
        _, g = tsne_kl_and_gradient(ex * P, Y)
        mom = 0.5 if it < 250 else 0.8
        gains = np.where(np.sign(g) != np.sign(vel), gains + 0.2, gains * 0.8)
        gains = np.maximum(gains, 0.01)
        vel = mom * vel - learning_rate * gains * g
        Y = Y + vel
        Y = Y - Y.mean(axis=0)
        if not np.all(np.isfinite(Y)):
            raise EngineError("t-SNE diverged; lower the learning rate")
        if (it + 1) % record_every == 0 or it == n_iter - 1:
            frames.append(Y.copy())
            kls.append(tsne_kl_and_gradient(P, Y)[0])
            iters.append(it + 1)
    return {"embedding": Y, "frames": frames, "kl": kls, "iterations": iters, "P": P}

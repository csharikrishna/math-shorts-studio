"""k-NN, decision trees, random forests, SVMs, kernel methods, naive Bayes, and AdaBoost."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Callable
import numpy as np
from studio.mathcore._util import EngineError, as_vector, check_size, rng
from studio.mathcore.ml.models.losses_and_linear import (
    MAX_POINTS,
    MAX_FEATURES,
    MAX_TREE_DEPTH,
    MAX_TREES,
    MAX_ROUNDS,
    MAX_GRID_RESOLUTION,
    MAX_QUERY,
    as_features,
    as_targets,
    as_labels,
    as_signed,
    _num,
    _onehot,
)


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
        from studio.mathcore.ml.neural import softmax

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

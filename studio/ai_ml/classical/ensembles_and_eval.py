"""Boosting, SVM, kernels, naive Bayes, cross-validation, metrics, and ROC/AUC."""

from __future__ import annotations

import math
import numpy as np
from studio.advanced.capability import (
    Capability,
    Practice,
    Step,
    Teaching,
    all_close,
    close,
    fmt,
    holds,
    p_choice,
    p_float,
    p_int,
    p_vector,
)
from studio.advanced.visuals import (
    BarsView,
    Beat,
    Curve,
    HeatmapView,
    Marker,
    Mover,
    PlotView,
    Region,
    Segment,
    TableView,
)
from studio.mathcore.ml import cluster as cl
from studio.mathcore.ml import datasets as ds
from studio.mathcore.ml import models as M
from studio.mathcore.reference import ml_ref as ref
from studio.ai_ml.classical.common import (
    CAT,
    CLASS_ROLES,
    _vec,
    _box,
    _scatter,
    _ids,
    _classes,
)


# ============================================================================ Boosting (AdaBoost)


def _boost_compute(p):
    d = _classes(p["dataset"], p["n"], 0.55, p["seed"])
    ys = np.where(d.y == 1, 1, -1)
    ab = M.adaboost(d.X, ys, rounds=p["rounds"])
    k = len(ab.stumps)
    return {"X": d.X, "y_signed": ys, "rounds_run": k, "errors": ab.errors, "alphas": ab.alphas,
            "train_acc": ab.train_accuracy, "sample_weights": [w.tolist() for w in ab.sample_weights],
            "stumps": ab.stumps, "final_acc": ab.train_accuracy[-1], "stopped": ab.stopped}


def _boost_oracle(p, e):
    out = [holds("weights_normalized", all(abs(sum(w) - 1.0) < 1e-8 for w in e["sample_weights"]),
                 "every round's weights sum to 1", "probability distribution")]
    for r, (err, alpha, w) in enumerate(zip(e["errors"], e["alphas"], e["sample_weights"])):
        best_e = ref.brute_weighted_stump_error(e["X"], e["y_signed"], w)
        out.append(close(f"round_{r}_stump_error", err, best_e, tol=1e-9, method="brute-force weighted stump"))
        ec = min(max(err, 1e-10), 1 - 1e-10)
        out.append(close(f"round_{r}_alpha", alpha, 0.5 * math.log((1 - ec) / ec), tol=1e-9, method="0.5 ln((1-e)/e)"))
    return out


def _boost_teach(p, e):
    k = e["rounds_run"]
    accs = [100.0 * a for a in e["train_acc"]]
    bars = BarsView(
        title="Training accuracy (%) across AdaBoost rounds", values=tuple(accs),
        labels=tuple(f"R{i + 1}" for i in range(k)),
        frames=tuple((float(r), tuple(accs[:r + 1] + [0.0] * (k - r - 1)), (r,)) for r in range(k)),
        beats=(Beat(f"Round 1 fits a single decision stump: error {fmt(e['errors'][0], 3)}, weight alpha {fmt(e['alphas'][0], 3)}.",
                    animate=("bars", 0, 0) if k == 1 else None, step=f"alpha_1 = {fmt(e['alphas'][0], 3)}"),
               Beat("Each next round boosts the weights of misclassified points so the new stump focuses on hard cases.",
                    animate=("bars", 0, k - 1) if k > 1 else None,
                    step=f"final accuracy = {fmt(100 * e['final_acc'], 3)}%")),
        panel_title="AdaBoost rounds", evidence=("errors", "alphas", "train_acc"))
    rows = tuple((str(i + 1), "x1" if s["feature"] == 0 else "x2", fmt(s["threshold"], 3), fmt(err, 3), fmt(al, 3))
                 for i, (s, err, al) in enumerate(zip(e["stumps"], e["errors"], e["alphas"])))
    table = TableView(title="Weak learners and weights", headers=("round", "feat", "thresh", "err", "alpha"), rows=rows,
                      beats=(Beat("Lower weighted error earns a larger vote alpha."),), evidence=("stumps",))
    return Teaching(
        hook="Can a string of weak rules—each barely better than a coin flip—build a strong classifier?",
        intuition="Put each mistake under a magnifying glass: raise the weight of points the last rule got wrong before training the next.",
        steps=(Step("fit stump h_t minimizing weighted error e_t", "Train a 1-split rule on weighted data."),
               Step("alpha_t = 0.5 * ln((1 - e_t) / e_t)", "Better stumps get larger votes."),
               Step("w_i <- w_i * exp(-alpha_t y_i h_t(x_i)), normalize", "Misclassified points gain weight.")),
        visuals=(bars, table),
        takeaway="Boosting turns weak learners into an accurate ensemble sequentially by reweighting mistakes.",
        misconception=("boosting trains learners independently like bagging",
                       "boosting is sequential: every learner adapts to the remaining errors of earlier rounds"),
        result_lines=(f"{k} rounds, final accuracy = {fmt(100 * e['final_acc'], 3)}%",
                      f"round 1: err = {fmt(e['errors'][0], 3)}, alpha = {fmt(e['alphas'][0], 3)}"),
        practice=(Practice("With weighted error e = " + fmt(e["errors"][0], 3) + ", what is alpha_1?",
                           fmt(e["alphas"][0], 3), "Compute 0.5 * ln((1 - e) / e)."),),
        application="Face detection cascades and gradient-boosted trees (XGBoost, LightGBM) on tabular data.")


BOOSTING = Capability(
    id="ml.classical_ml.boosting_adaboost", domain="ai_ml", category=CAT,
    title="Boosting and AdaBoost",
    summary="Sequentially reweight misclassified points and combine decision stumps by weighted vote.",
    objectives=("Fit a weighted decision stump", "Compute AdaBoost stump weights alpha", "Watch ensemble accuracy rise"),
    topics=("Boosting",),
    params=(p_choice("dataset", "two_moons", ("two_blobs", "two_moons", "circles"), "Toy dataset"),
            p_int("rounds", 6, 2, 12, "Maximum boosting rounds"),
            p_int("n", 24, 12, 36, "Training points"),
            p_int("seed", 2, 0, 9999, "Random seed")),
    examples=({}, {"dataset": "circles", "rounds": 8, "n": 28, "seed": 4},
              {"dataset": "two_blobs", "rounds": 4, "n": 20, "seed": 1}),
    invalid_examples=({"rounds": 1}, {"n": 4}),
    assumptions=("Binary labels in {-1, +1} with 1-split stump weak learners",),
    limitations=("Discrete AdaBoost on 2D data; stops early if a stump is perfect or hits chance",),
    compute=_boost_compute, oracle=_boost_oracle, teach=_boost_teach,
    oracle_method="Brute-force weighted stump error, closed-form alpha and weight normalization",
    result_kind="exact", difficulty="intermediate",
    prerequisites=("ml.classical_ml.decision_trees",), visual_family="bars")


# ============================================================================ Support vector machines


def _svm_compute(p):
    d = ds.two_blobs(p["n"], separation=p["separation"], std=0.65, seed=p["seed"])
    ys = np.where(d.y == 1, 1, -1)
    r = M.linear_svm(d.X, ys, lam=p["lam"], epochs=80, seed=p["seed"])
    xr, yr = _box(d.X, frac=0.14)
    w, b = r["weights"], r["bias"]
    g0 = M.linear_boundary_geometry(w, b, xr, yr)
    gp = M.linear_boundary_geometry(w, b - 1.0, xr, yr)
    gm = M.linear_boundary_geometry(w, b + 1.0, xr, yr)
    return {"X": d.X, "y_signed": ys, "weights": w, "bias": b, "margin_width": r["margin_width"],
            "support_idx": r["support_vectors"].tolist(), "n_sv": len(r["support_vectors"]),
            "objective": r["objective"][-1], "accuracy": r["accuracy"],
            "x_range": xr, "y_range": yr, "seg_0": g0["segment"], "seg_p": gp["segment"], "seg_m": gm["segment"],
            "pos_poly": g0["positive_polygon"]}


def _svm_oracle(p, e):
    X, y = np.array(e["X"]), np.array(e["y_signed"])
    dual_wb = ref.svm_dual_coordinate_descent(X, y, p["lam"], epochs=2000)
    primal_obj = M.svm_objective(e["weights"], e["bias"], X, y, p["lam"])
    dual_obj = M.svm_objective(dual_wb[:-1], float(dual_wb[-1]), X, y, p["lam"])
    wn = float(np.linalg.norm(e["weights"]))
    return [close("objective_matches_definition", e["objective"], primal_obj, tol=1e-8, method="lam/2 ||w||^2 + mean hinge"),
            close("margin_is_2_over_norm_w", e["margin_width"], 2.0 / wn, tol=1e-9, method="2 / ||w||"),
            holds("near_dual_optimum", e["objective"] <= dual_obj + 0.05,
                  f"primal {e['objective']:.4f} vs dual CD {dual_obj:.4f}", "dual coordinate descent")]


def _svm_teach(p, e):
    pts = _scatter(e["X"], (np.array(e["y_signed"]) > 0).astype(int))
    svs = tuple(Marker(f"sv{i}", tuple(e["X"][idx]), role="highlight", label="SV") for i, idx in enumerate(e["support_idx"][:6]))
    segs = []
    if e["seg_0"]:
        segs.append(Segment("b0", tuple(e["seg_0"][0]), tuple(e["seg_0"][1]), role="highlight", arrow=False, label="w·x+b=0"))
    if e["seg_p"]:
        segs.append(Segment("bp", tuple(e["seg_p"][0]), tuple(e["seg_p"][1]), role="secondary", arrow=False, dashed=True))
    if e["seg_m"]:
        segs.append(Segment("bm", tuple(e["seg_m"][0]), tuple(e["seg_m"][1]), role="primary", arrow=False, dashed=True))
    regs = (Region("pos", tuple(map(tuple, e["pos_poly"])), role="secondary"),) if len(e["pos_poly"]) >= 3 else ()
    view = PlotView(
        title="Maximum-margin hyperplane and support vectors",
        x_range=tuple(e["x_range"]), y_range=tuple(e["y_range"]), equal_aspect=True, x_label="x1", y_label="x2",
        markers=pts + svs, segments=tuple(segs), regions=regs,
        beats=(Beat("Many lines separate two blobs; an SVM picks the one with the widest street between classes.", show=_ids(pts)),
               Beat(f"The street width is 2 over ||w||, here {fmt(e['margin_width'], 3)}.",
                    show=tuple(s.id for s in segs) + tuple(r.id for r in regs), step=f"margin = {fmt(e['margin_width'], 3)}"),
               Beat(f"Only the {e['n_sv']} points on or inside the gutters, the support vectors, press on the boundary.",
                    show=tuple(m.id for m in svs), step=f"{e['n_sv']} support vectors, acc = {fmt(100 * e['accuracy'])}%")),
        panel_title="Soft-margin SVM", evidence=("margin_width", "n_sv", "accuracy"))
    return Teaching(
        hook="Infinitely many lines can separate two clusters. Which single line generalizes safest?",
        intuition="Place the widest possible no-man's-land street between the classes; only the closest edge points determine it.",
        steps=(Step("margin = 2 / ||w|| between w·x + b = +/-1", "Maximizing margin means minimizing ||w||^2."),
               Step("minimize (lam/2)||w||^2 + mean max(0, 1 - y(w·x + b))", "Hinge loss allows margin violations at cost."),
               Step("support vectors: points with y(w·x + b) <= 1", "Distant points do not move the boundary.")),
        visuals=(view,),
        takeaway="A linear SVM maximizes the margin between classes via hinge loss plus L2 regularization.",
        misconception=("moving points far from the boundary shifts the SVM line",
                       "only support vectors on or inside the margin have nonzero dual weight"),
        result_lines=(f"margin width = {fmt(e['margin_width'], 3)}, support vectors = {e['n_sv']}",
                      f"training accuracy = {fmt(100 * e['accuracy'])}%"),
        practice=(Practice("If ||w|| = " + fmt(2.0 / e["margin_width"], 3) + ", what is the margin width 2/||w||?",
                           fmt(e["margin_width"], 3), "Divide 2 by ||w||."),),
        application="Text categorization, bioinformatics and high-dimensional linear classification.")


SVM = Capability(
    id="ml.classical_ml.support_vector_machines", domain="ai_ml", category=CAT,
    title="Support vector machines and margins",
    summary="Train a soft-margin linear SVM with hinge loss and inspect the margin and support vectors.",
    objectives=("Relate weight norm to margin width", "Identify support vectors", "Balance margin width against hinge loss"),
    topics=("Support vector machines",),
    params=(p_float("separation", 3.0, 1.5, 5.0, "Class center separation"),
            p_float("lam", 0.02, 0.005, 0.2, "Regularization lambda"),
            p_int("n", 24, 12, 36, "Training points"),
            p_int("seed", 1, 0, 9999, "Random seed")),
    examples=({}, {"separation": 2.0, "lam": 0.05, "n": 28, "seed": 4},
              {"separation": 4.0, "lam": 0.01, "n": 20, "seed": 2}),
    invalid_examples=({"lam": 0.0}, {"n": 4}),
    assumptions=("Binary labels in {-1, +1}; bias penalized lightly with w in Pegasos",),
    limitations=("Linear soft-margin SVM; non-linear boundaries use kernels",),
    compute=_svm_compute, oracle=_svm_oracle, teach=_svm_teach,
    oracle_method="Dual coordinate descent comparison and primal objective / margin identity",
    result_kind="numerical", difficulty="intermediate", visual_family="decision_boundary")


# ============================================================================ Kernel methods


def _kern_compute(p):
    d = _classes(p["dataset"], p["n"], 0.35, p["seed"])
    ys = np.where(d.y == 1, 1, -1)
    lin = M.kernel_perceptron(d.X, ys, kind="linear", epochs=25, seed=p["seed"])
    nonlin = M.kernel_perceptron(d.X, ys, kind=p["kernel"], gamma=p["gamma"], degree=2, coef0=1.0, epochs=25, seed=p["seed"])
    K = M.kernel_matrix(d.X[:8], kind=p["kernel"], gamma=p["gamma"], degree=2, coef0=1.0)
    xr, yr = _box(d.X, frac=0.1)
    grid = M.decision_grid(lambda pts: nonlin.predict(pts), xr, yr, resolution=11)
    return {"X": d.X, "y_signed": ys, "K": K, "min_eig": float(np.min(np.linalg.eigvalsh(K))),
            "lin_acc": float(np.mean(lin.predict(d.X) == ys)),
            "kern_acc": float(np.mean(nonlin.predict(d.X) == ys)),
            "mistakes": nonlin.history, "grid": grid["values"], "n_sv": int(np.sum(nonlin.alpha != 0))}


def _kern_oracle(p, e):
    X = np.array(e["X"][:8])
    if p["kernel"] == "rbf":
        K_ref = [[math.exp(-p["gamma"] * sum((a - b) ** 2 for a, b in zip(xi, xj))) for xj in X] for xi in X]
    else:
        K_ref = [[(p["gamma"] * sum(a * b for a, b in zip(xi, xj)) + 1.0) ** 2 for xj in X] for xi in X]
    return [all_close("kernel_matrix_formula", e["K"], K_ref, tol=1e-9, method="explicit pairwise kernel formula"),
            holds("kernel_psd", e["min_eig"] >= -1e-9, f"min eigenvalue {e['min_eig']:.3e} >= 0", "Mercer positive semidefiniteness")]


def _kern_teach(p, e):
    bars = BarsView(
        title="Linear vs kernel accuracy (%)",
        values=(100.0 * e["lin_acc"], 100.0 * e["kern_acc"]), labels=("linear", f"{p['kernel']} kernel"),
        beats=(Beat(f"On {p['dataset']} data, a straight linear rule only gets {fmt(100 * e['lin_acc'], 3)}% accuracy.",
                    step=f"linear = {fmt(100 * e['lin_acc'], 3)}%"),
               Beat(f"Using the {p['kernel']} kernel lifts accuracy to {fmt(100 * e['kern_acc'], 3)}% without lifting coordinates explicitly.",
                    step=f"{p['kernel']} = {fmt(100 * e['kern_acc'], 3)}%")),
        panel_title="The kernel trick", evidence=("lin_acc", "kern_acc"))
    heat = HeatmapView(
        title="Kernel Gram matrix K_ij = k(x_i, x_j)", values=tuple(tuple(float(v) for v in row) for row in e["K"]),
        digits=2, row_labels=tuple(f"x{i + 1}" for i in range(8)), col_labels=tuple(f"x{j + 1}" for j in range(8)),
        beats=(Beat("Every entry measures similarity in a feature space; K is symmetric and positive semidefinite."),),
        evidence=("K",))
    return Teaching(
        hook="Circles inside circles cannot be separated by any straight line. How can a linear algorithm still solve them?",
        intuition="Compute dot products in a richer curved feature space directly via a kernel k(x, z), skipping the explicit coordinates.",
        steps=(Step("f(x) = sum_i alpha_i k(x, x_i)", "Dual prediction uses only pairwise similarities k(x, x_i)."),
               Step("RBF: k(x, z) = exp(-gamma ||x - z||^2)", "Infinite-dimensional smooth bump similarity."),
               Step("Poly: k(x, z) = (gamma x·z + c)^d", "Captures degree-d feature products implicitly.")),
        visuals=(bars, heat),
        takeaway="Kernels replace dot products with symmetric PSD similarities, letting linear dual methods learn curved boundaries.",
        misconception=("kernels explicitly compute infinite feature vectors",
                       "the kernel trick evaluates k(x, z) directly without forming lifted vectors"),
        result_lines=(f"linear {fmt(100 * e['lin_acc'], 3)}% vs {p['kernel']} {fmt(100 * e['kern_acc'], 3)}%",
                      f"support examples = {e['n_sv']}"),
        practice=(Practice(f"What is the diagonal value k(x, x) of an RBF kernel?", "1", "exp(0) equals 1."),),
        application="Non-linear SVMs, Gaussian processes and kernel ridge regression.")


KERNEL_METHODS = Capability(
    id="ml.classical_ml.kernel_methods", domain="ai_ml", category=CAT,
    title="Kernel methods and the kernel trick",
    summary="Solve non-linear data with RBF or polynomial kernels and inspect the PSD Gram matrix.",
    objectives=("Compare linear vs kernel boundaries", "Compute RBF and polynomial Gram matrices", "Verify Mercer PSD property"),
    topics=("Kernel methods",),
    params=(p_choice("dataset", "circles", ("circles", "xor", "two_moons"), "Non-linear dataset"),
            p_choice("kernel", "rbf", ("rbf", "polynomial"), "Kernel function"),
            p_float("gamma", 1.5, 0.2, 4.0, "Kernel scale gamma"),
            p_int("n", 24, 12, 36, "Training points"),
            p_int("seed", 3, 0, 9999, "Random seed")),
    examples=({}, {"dataset": "xor", "kernel": "polynomial", "gamma": 1.0, "n": 24, "seed": 2},
              {"dataset": "two_moons", "kernel": "rbf", "gamma": 2.0, "n": 28, "seed": 5}),
    invalid_examples=({"kernel": "sigmoid"}, {"gamma": 0.0}),
    assumptions=("Degree-2 polynomial or RBF kernel in dual perceptron",),
    limitations=("First 8 points shown in the Gram matrix",),
    compute=_kern_compute, oracle=_kern_oracle, teach=_kern_teach,
    oracle_method="Pairwise kernel formula check and eigenvalue non-negativity",
    result_kind="exact", difficulty="intermediate",
    prerequisites=("ml.classical_ml.support_vector_machines",), visual_family="bars")


# ============================================================================ Naive Bayes


def _nb_compute(p):
    d = ds.two_blobs(p["n"], separation=p["separation"], std=0.8, seed=p["seed"])
    nb = M.gaussian_naive_bayes(d.X, d.y, var_smoothing=1e-9)
    q = np.array(p["query"], dtype=float)
    probs = nb.predict_proba(q[None, :])[0]
    ellipses = [cl.covariance_ellipse(nb.means[c], np.diag(nb.variances[c]), radius=1.5, n_points=48) for c in range(2)]
    eps = 1e-9 * float(np.max(np.var(d.X, axis=0))) + 1e-300
    return {"X": d.X, "y": d.y, "query": q, "means": nb.means, "variances": nb.variances,
            "priors": nb.priors, "probs": probs, "prediction": int(nb.predict(q[None, :])[0]),
            "ellipses": ellipses, "eps": eps, "accuracy": float(np.mean(nb.predict(d.X) == d.y))}


def _nb_oracle(p, e):
    post = ref.gnb_log_posterior(e["X"], e["y"], e["query"], e["eps"])
    return [all_close("posterior_matches_formula", e["probs"], [post[0], post[1]], tol=1e-9,
                      method="independent per-class Gaussian Bayes formula"),
            close("posterior_sums_to_one", sum(e["probs"]), 1.0, tol=1e-9, method="probability normalization")]


def _nb_teach(p, e):
    pts = _scatter(e["X"], e["y"])
    q = tuple(e["query"])
    ell = tuple(Curve(f"c{c}", points=tuple(map(tuple, e["ellipses"][c])), role=CLASS_ROLES[c], label=f"class {c}")
                for c in range(2))
    all_pts = list(e["X"]) + [q] + [pt for el in e["ellipses"] for pt in el]
    xr, yr = _box(all_pts, frac=0.08)
    view = PlotView(
        title="Gaussian Naive Bayes fits axis-aligned ellipses", x_range=xr, y_range=yr, equal_aspect=True,
        x_label="x1", y_label="x2", markers=pts + (Marker("q", q, role="highlight", label="query"),),
        curves=ell,
        beats=(Beat("Model each class with independent bell curves along x1 and x2.", show=_ids(pts)),
               Beat(f"Class 0 mean is {_vec(e['means'][0])}; class 1 mean is {_vec(e['means'][1])}.",
                    show=("c0", "c1"), step="diagonal covariance per class"),
               Beat(f"At query {_vec(q)}, Bayes' rule gives P(class 1 | x) = {fmt(e['probs'][1], 3)}, predicting class {e['prediction']}.",
                    show=("q",), step=f"P(y=1|x) = {fmt(e['probs'][1], 3)}")),
        panel_title="Naive Bayes", evidence=("means", "probs", "prediction"))
    return Teaching(
        hook="How can a classifier learn from just per-feature means and variances without any optimization loop?",
        intuition="Assume features are conditionally independent given the class, multiply their 1D likelihoods, and normalize by Bayes' rule.",
        steps=(Step("P(y | x) proportional to P(y) * prod_j P(x_j | y)", "Conditional independence splits d dimensions into d 1D terms."),
               Step("P(x_j | y=c) = Normal(mu_cj, var_cj)", "Estimate each mean and variance in one pass."),
               Step("predict argmax_c log P(y=c) + sum_j log P(x_j | y=c)", "Add log-probabilities to avoid underflow.")),
        visuals=(view,),
        takeaway="Gaussian Naive Bayes models each class as an axis-aligned Gaussian and classifies via Bayes' rule in one pass.",
        misconception=("Naive Bayes requires independent features overall",
                       "it assumes independence given the class; correlated features often still work"),
        result_lines=(f"query {_vec(q)} → class {e['prediction']} (P(1)={fmt(e['probs'][1], 3)})",
                      f"training accuracy = {fmt(100 * e['accuracy'])}%"),
        practice=(Practice(f"If P(class 1 | x) = {fmt(e['probs'][1], 3)}, what is P(class 0 | x)?",
                           fmt(e["probs"][0], 3), "The two posteriors sum to 1."),),
        application="Fast spam filtering, document classification and baseline probabilistic classifiers.")


NAIVE_BAYES = Capability(
    id="ml.classical_ml.naive_bayes", domain="ai_ml", category=CAT,
    title="Gaussian Naive Bayes",
    summary="Fit per-class axis-aligned Gaussians in closed form and apply Bayes' rule.",
    objectives=("Estimate class priors, means and variances", "Compute posterior probabilities via log-Bayes rule",
                "Interpret conditional independence geometrically"),
    topics=("Naive Bayes",),
    params=(p_float("separation", 2.5, 1.0, 5.0, "Class center separation"),
            p_vector("query", [0.4, 0.2], -3, 3, 2, 2, "Query point"),
            p_int("n", 26, 12, 40, "Training points"),
            p_int("seed", 2, 0, 9999, "Random seed")),
    examples=({}, {"separation": 1.8, "query": [-0.3, 0.5], "n": 24, "seed": 5},
              {"separation": 3.5, "query": [1.0, -0.5], "n": 30, "seed": 9}),
    invalid_examples=({"n": 4}, {"query": [1.0, 2.0, 3.0]}),
    assumptions=("Gaussian feature likelihoods, conditionally independent given class",),
    limitations=("2D toy data; diagonal covariances only",),
    compute=_nb_compute, oracle=_nb_oracle, teach=_nb_teach,
    oracle_method="Exact per-class log-posterior Bayes formula",
    result_kind="exact", difficulty="introductory", visual_family="decision_boundary")


# ============================================================================ Cross-validation


def _cv_compute(p):
    d = ds.two_moons(p["n"], noise=0.25, seed=p["seed"])
    k_folds, k_nn = p["k_folds"], p["k_neighbors"]
    cv = M.cross_validate(lambda xtr, ytr, xte: M.knn_classify(xtr, ytr, xte, k=k_nn)["predictions"],
                          d.X, d.y, k=k_folds, seed=p["seed"], metric="accuracy")
    return {"X": d.X, "y": d.y, "scores": cv["scores"], "mean": cv["mean"], "std": cv["std"],
            "folds": [{"train": f["train"].tolist(), "test": f["test"].tolist(), "score": f["score"]} for f in cv["folds"]],
            "n": p["n"], "k_folds": k_folds}


def _cv_oracle(p, e):
    seen = [idx for f in e["folds"] for idx in f["test"]]
    disjoint_cover = sorted(seen) == list(range(e["n"]))
    overlap = any(set(f["train"]) & set(f["test"]) for f in e["folds"])
    mean_ref = sum(e["scores"]) / len(e["scores"])
    std_ref = math.sqrt(sum((s - mean_ref) ** 2 for s in e["scores"]) / len(e["scores"]))
    return [holds("folds_partition_dataset", disjoint_cover and not overlap,
                  f"{len(seen)} test indices cover 0..{e['n'] - 1} with zero leakage", "partition invariant"),
            close("mean_accuracy", e["mean"], mean_ref, tol=1e-9, method="arithmetic mean of fold accuracies"),
            close("std_accuracy", e["std"], std_ref, tol=1e-9, method="population std of fold accuracies")]


def _cv_teach(p, e):
    pcts = [100.0 * s for s in e["scores"]]
    labels = tuple(f"Fold {i + 1}" for i in range(e["k_folds"]))
    bars = BarsView(
        title=f"{e['k_folds']}-fold cross-validation accuracy (%)", values=tuple(pcts), labels=labels,
        beats=(Beat(f"Split the {e['n']} points into {e['k_folds']} disjoint folds; train on {e['k_folds'] - 1} and score the held-out fold.",
                    step=f"{e['k_folds']} disjoint test folds"),
               Beat(f"Fold scores average to {fmt(100 * e['mean'], 3)}% with spread {fmt(100 * e['std'], 3)}%.",
                    step=f"mean = {fmt(100 * e['mean'], 3)}% +/- {fmt(100 * e['std'], 3)}%")),
        panel_title="K-fold scores", evidence=("scores", "mean", "std"))
    rows = tuple((f"Fold {i + 1}", str(len(f["train"])), str(len(f["test"])), f"{fmt(100 * f['score'], 3)}%")
                 for i, f in enumerate(e["folds"]))
    table = TableView(title="Fold partition", headers=("fold", "train", "test", "accuracy"), rows=rows,
                      beats=(Beat("Every point acts as test data exactly once, with zero train/test overlap."),),
                      evidence=("folds",))
    return Teaching(
        hook="One lucky train/test split can make a mediocre model look great. How do you get a reliable score from small data?",
        intuition="Rotate which slice is held out until every observation has been tested fairly once, then average the fold scores.",
        steps=(Step("partition indices 0..n-1 into k balanced folds", "Each fold is held out once."),
               Step("fit on k - 1 folds, evaluate on the held-out fold", "No test label leaks into training."),
               Step("report mean and std across the k folds", "Captures both average score and split sensitivity.")),
        visuals=(bars, table),
        takeaway="K-fold cross-validation uses every data point for both training and validation without leakage, reporting mean and variance.",
        misconception=("tuning hyperparameters on the test fold leaves the score unbiased",
                       "selection by cross-validation still needs a separate untouched test set"),
        result_lines=(f"mean CV accuracy = {fmt(100 * e['mean'], 3)}% (std {fmt(100 * e['std'], 3)}%)",),
        practice=(Practice(f"Across {e['k_folds']} folds, how many times is each point in a test fold?", "1",
                           "Folds partition the dataset."),),
        application="Hyperparameter tuning (regularization, tree depth, k) when labelled data is limited.")


CROSS_VALIDATION = Capability(
    id="ml.classical_ml.cross_validation", domain="ai_ml", category=CAT,
    title="K-fold cross-validation",
    summary="Partition data into k disjoint folds, score each held-out fold, and compute mean and spread.",
    objectives=("Partition a dataset into k disjoint folds", "Avoid train/test leakage", "Summarize fold scores"),
    topics=("Cross-validation",),
    params=(p_int("k_folds", 5, 3, 8, "Number of folds k"),
            p_int("k_neighbors", 3, 1, 7, "k-NN neighbors evaluated"),
            p_int("n", 25, 12, 36, "Dataset size"),
            p_int("seed", 4, 0, 9999, "Shuffle and data seed")),
    examples=({}, {"k_folds": 4, "k_neighbors": 5, "n": 24, "seed": 1},
              {"k_folds": 6, "k_neighbors": 1, "n": 30, "seed": 7}),
    invalid_examples=({"k_folds": 1}, {"k_neighbors": 0}),
    assumptions=("Stratification omitted; balanced random folds",),
    limitations=("Evaluates a k-NN classifier on 2D two-moons data",),
    compute=_cv_compute, oracle=_cv_oracle, teach=_cv_teach,
    oracle_method="Fold partition completeness, zero overlap and direct mean/std formulas",
    result_kind="exact", difficulty="introductory",
    prerequisites=("ml.classical_ml.k_nearest_neighbors",), visual_family="bars")


# ============================================================================ Precision, recall, F1 & confusion matrices


def _metrics_compute(p):
    d = ds.two_blobs(p["n"], separation=p["separation"], std=0.9, seed=p["seed"])
    fit = M.logistic_regression(d.X, d.y, l2=0.05, steps=200, lr=0.4)
    probs = M.logistic_predict_proba(fit["weights"], fit["bias"], d.X)
    preds = (probs >= p["threshold"]).astype(int)
    cm = M.classification_metrics(d.y, preds, labels=[0, 1])
    mat = cm["confusion"]
    tn, fp, fn, tp = int(mat[0, 0]), int(mat[0, 1]), int(mat[1, 0]), int(mat[1, 1])
    return {"y_true": d.y.tolist(), "y_pred": preds.tolist(), "probs": probs,
            "confusion": mat, "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "accuracy": cm["accuracy"], "precision_1": float(cm["precision"][1]),
            "recall_1": float(cm["recall"][1]), "f1_1": float(cm["f1"][1])}


def _metrics_oracle(p, e):
    mat = ref.counted_confusion(e["y_true"], e["y_pred"], [0, 1])
    tp, fp, fn = e["tp"], e["fp"], e["fn"]
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return [holds("confusion_counts_match", e["confusion"] == mat, f"confusion {e['confusion']} == {mat}", "direct counting"),
            close("precision_class_1", e["precision_1"], prec, tol=1e-9, method="TP / (TP + FP)"),
            close("recall_class_1", e["recall_1"], rec, tol=1e-9, method="TP / (TP + FN)"),
            close("f1_harmonic_mean", e["f1_1"], f1, tol=1e-9, method="2*P*R / (P + R)")]


def _metrics_teach(p, e):
    heat = HeatmapView(
        title="Confusion matrix (rows: true, cols: predicted)",
        values=tuple(tuple(float(v) for v in row) for row in e["confusion"]), digits=0,
        row_labels=("true 0", "true 1"), col_labels=("pred 0", "pred 1"),
        beats=(Beat(f"At threshold {fmt(p['threshold'], 2)}, we get TP={e['tp']}, FP={e['fp']}, FN={e['fn']}, TN={e['tn']}.",
                    step=f"TP={e['tp']}, FP={e['fp']}, FN={e['fn']}, TN={e['tn']}"),),
        panel_title="Confusion counts", evidence=("confusion", "tp", "fp", "fn", "tn"))
    bars = BarsView(
        title="Class-1 metrics at this threshold",
        values=(e["accuracy"], e["precision_1"], e["recall_1"], e["f1_1"]),
        labels=("accuracy", "precision", "recall", "F1"),
        beats=(Beat(f"Precision is {fmt(e['precision_1'], 3)}: share of positive alerts that are truly positive.",
                    step=f"P = TP/(TP+FP) = {fmt(e['precision_1'], 3)}"),
               Beat(f"Recall is {fmt(e['recall_1'], 3)}: share of true positives caught. F1 is their harmonic mean, {fmt(e['f1_1'], 3)}.",
                    step=f"R = {fmt(e['recall_1'], 3)}, F1 = {fmt(e['f1_1'], 3)}")),
        panel_title="Precision, recall, F1", evidence=("precision_1", "recall_1", "f1_1", "accuracy"))
    return Teaching(
        hook="If nearly all emails are safe, a dumb filter that flags nothing looks great. Why is accuracy misleading?",
        intuition="Split errors into false alarms (precision) and missed positives (recall); F1 penalizes ignoring either one.",
        steps=(Step("Precision = TP / (TP + FP)", "How trustworthy positive predictions are."),
               Step("Recall = TP / (TP + FN)", "How many actual positives were caught."),
               Step("F1 = 2 * P * R / (P + R)", "Harmonic mean pulled toward the lower of P and R.")),
        visuals=(heat, bars),
        takeaway="Confusion matrices separate false positives from false negatives; precision, recall and F1 summarize that tradeoff.",
        misconception=("F1 is the simple average of precision and recall",
                       "F1 is the harmonic mean, so one low metric pulls F1 down sharply"),
        result_lines=(f"precision = {fmt(e['precision_1'], 3)}, recall = {fmt(e['recall_1'], 3)}",
                      f"F1 = {fmt(e['f1_1'], 3)}, accuracy = {fmt(e['accuracy'], 3)}"),
        practice=(Practice(f"With TP={e['tp']} and FP={e['fp']}, what is precision?", fmt(e["precision_1"], 3),
                           "Divide TP by TP + FP."),),
        application="Medical screening, fraud detection and information retrieval evaluation.")


CLASSIFICATION_METRICS = Capability(
    id="ml.classical_ml.precision_recall_f1", domain="ai_ml", category=CAT,
    title="Confusion matrices, precision, recall and F1",
    summary="Build a binary confusion matrix at a probability threshold and compute precision, recall and F1.",
    objectives=("Read TP, FP, FN, TN from a confusion matrix", "Compute precision, recall and F1",
                "See how raising the threshold trades recall for precision"),
    topics=("Precision, recall and F1", "Confusion matrices"),
    params=(p_float("threshold", 0.5, 0.2, 0.85, "Decision threshold on P(class 1)"),
            p_float("separation", 1.8, 0.8, 4.0, "Class separation"),
            p_int("n", 30, 16, 40, "Sample count"),
            p_int("seed", 3, 0, 9999, "Random seed")),
    examples=({}, {"threshold": 0.75, "separation": 1.6, "n": 32, "seed": 4},
              {"threshold": 0.25, "separation": 2.2, "n": 24, "seed": 7}),
    invalid_examples=({"threshold": 1.1}, {"n": 6}),
    assumptions=("Binary labels {0, 1} scored by logistic regression",),
    limitations=("In-sample threshold sweep on toy blobs",),
    compute=_metrics_compute, oracle=_metrics_oracle, teach=_metrics_teach,
    oracle_method="Direct confusion counting and P/R/F1 closed forms",
    result_kind="exact", difficulty="introductory",
    prerequisites=("ml.classical_ml.logistic_regression",), visual_family="heatmap")


# ============================================================================ ROC curves and AUC


def _roc_compute(p):
    d = ds.two_blobs(p["n"], separation=p["separation"], std=p["std"], seed=p["seed"])
    fit = M.logistic_regression(d.X, d.y, l2=0.05, steps=200, lr=0.4)
    scores = M.logistic_predict_proba(fit["weights"], fit["bias"], d.X)
    roc = M.roc_auc(d.y, scores)
    return {"y": d.y.tolist(), "scores": scores.tolist(), "fpr": roc["fpr"], "tpr": roc["tpr"],
            "thresholds": roc["thresholds"], "auc": roc["auc"], "n_pts": len(roc["fpr"])}


def _roc_oracle(p, e):
    auc_mw = ref.mann_whitney_auc(e["y"], e["scores"])
    return [close("auc_matches_mann_whitney", e["auc"], auc_mw, tol=1e-9,
                  method="Mann-Whitney P(score_pos > score_neg) + 0.5 P(tie)"),
            holds("roc_monotone_endpoints",
                  e["fpr"][0] == 0.0 and e["tpr"][0] == 0.0 and abs(e["fpr"][-1] - 1.0) < 1e-9 and abs(e["tpr"][-1] - 1.0) < 1e-9
                  and ref.is_non_decreasing(e["fpr"]) and ref.is_non_decreasing(e["tpr"]),
                  "ROC starts at (0,0), ends at (1,1) and is non-decreasing", "ROC boundary invariant")]


def _roc_teach(p, e):
    pts = tuple(zip(e["fpr"], e["tpr"]))
    frames = tuple((float(k), xy) for k, xy in enumerate(pts))
    n = len(pts) - 1
    view = PlotView(
        title="ROC curve: sweeping the threshold from 1 down to 0",
        x_range=(-0.03, 1.03), y_range=(-0.03, 1.03), equal_aspect=True,
        x_label="False Positive Rate (FPR)", y_label="True Positive Rate (TPR)",
        curves=(Curve("roc", points=pts, role="highlight", label=f"ROC (AUC={fmt(e['auc'], 3)})"),),
        segments=(Segment("diag", (0.0, 0.0), (1.0, 1.0), role="tertiary", arrow=False, dashed=True, label="chance"),),
        movers=(Mover("sweep", frames, role="primary", label="threshold"),),
        beats=(Beat("The dashed diagonal is random guessing, with AUC equal to one half.", show=("diag", "roc"),
                    step="chance baseline: AUC = 0.5"),
               Beat(f"Lower the threshold across all {e['n_pts']} steps from strict (0, 0) to lenient (1, 1).",
                    show=("sweep",), animate=("sweep", 0, n), step="sweep threshold high -> low"),
               Beat(f"The area under the curve is {fmt(e['auc'], 3)}: the probability a random positive outranks a random negative.",
                    step=f"AUC = {fmt(e['auc'], 3)}")),
        panel_title="ROC and AUC", evidence=("fpr", "tpr", "auc"))
    return Teaching(
        hook="How do you judge a classifier's ranking quality before picking a single cutoff threshold?",
        intuition="Plot true-positive rate against false-positive rate as the threshold slides from top to bottom; better separation hugs the top-left corner.",
        steps=(Step("TPR = TP / P,  FPR = FP / N at every threshold", "Sweeping the threshold traces (FPR, TPR)."),
               Step("AUC = integral TPR d(FPR)", "Area from (0, 0) to (1, 1) summarizes all thresholds."),
               Step("AUC = P(score(pos) > score(neg))", "Equals the pairwise ranking probability.")),
        visuals=(view,),
        takeaway="The ROC curve visualizes every threshold tradeoff at once, and AUC equals the probability a positive outranks a negative.",
        misconception=("AUC depends on the chosen classification threshold",
                       "AUC integrates across all thresholds; it measures ranking quality, not one cutoff"),
        result_lines=(f"AUC = {fmt(e['auc'], 3)} (chance = 0.5)",),
        practice=(Practice("What AUC does a random coin-flip scorer achieve?", "0.5",
                           "A random positive beats a random negative half the time."),),
        application="Comparing medical diagnostic scores and credit-default risk rankers across operating points.")


ROC_AUC = Capability(
    id="ml.classical_ml.roc_auc", domain="ai_ml", category=CAT,
    title="ROC curves and AUC",
    summary="Sweep classification thresholds to trace an ROC curve and verify AUC via Mann-Whitney ranking.",
    objectives=("Plot TPR against FPR across thresholds", "Compute AUC by trapezoids",
                "Interpret AUC as pairwise ranking probability"),
    topics=("ROC curves and AUC",),
    params=(p_float("separation", 1.8, 0.5, 4.0, "Class separation"),
            p_float("std", 1.0, 0.4, 1.5, "Class spread"),
            p_int("n", 30, 14, 40, "Sample count"),
            p_int("seed", 2, 0, 9999, "Random seed")),
    examples=({}, {"separation": 0.8, "std": 1.1, "n": 28, "seed": 5},
              {"separation": 3.0, "std": 0.7, "n": 24, "seed": 1}),
    invalid_examples=({"separation": 0.1}, {"n": 6}),
    assumptions=("Binary labels {0, 1} with both classes present",),
    limitations=("Evaluated on training probabilities of a 2D toy logistic model",),
    compute=_roc_compute, oracle=_roc_oracle, teach=_roc_teach,
    oracle_method="Mann-Whitney U pairwise ranking probability and ROC monotonicity invariant",
    result_kind="exact", difficulty="intermediate",
    prerequisites=("ml.classical_ml.precision_recall_f1",), visual_family="plot")

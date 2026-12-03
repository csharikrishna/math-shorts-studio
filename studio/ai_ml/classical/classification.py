"""Bias-variance, logistic regression, regularization, k-NN, trees, and random forests."""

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
    MovingVector,
    PlotView,
    Region,
    Segment,
    TableView,
    padded_range,
)
from studio.mathcore import linalg as la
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
    _subsample,
    _classes,
)


_TRUTHS = {"sine": (lambda x: np.sin(np.pi * np.asarray(x, dtype=float)), "sin(πx)"),
           "cubic": (lambda x: np.asarray(x, dtype=float) ** 3 - 0.5 * np.asarray(x, dtype=float), "x³ − 0.5x")}
_BV_DEGREES = (1, 2, 3, 4, 5, 6, 7)


def _bv_compute(p):
    f = _TRUTHS[p["truth"]][0]
    out = {d: M.bias_variance_decomposition(f, d, n_train=p["n_train"], rounds=p["rounds"], noise=p["noise"],
                                            n_test=21, seed=p["seed"]) for d in _BV_DEGREES}
    lo, hi = out[1], out[7]
    return {"degrees": list(_BV_DEGREES), "bias_sq": [out[d]["bias_sq"] for d in _BV_DEGREES],
            "variance": [out[d]["variance"] for d in _BV_DEGREES], "noise_var": p["noise"] ** 2,
            "total": [out[d]["bias_sq"] + out[d]["variance"] + p["noise"] ** 2 for d in _BV_DEGREES],
            "expected_test_mse": [out[d]["expected_test_mse"] for d in _BV_DEGREES],
            "x_test": lo["x_test"], "f_test": lo["f_test"], "pred_low": lo["predictions"][:8],
            "pred_high": hi["predictions"][:8], "mean_low": lo["mean_prediction"], "mean_high": hi["mean_prediction"],
            "low_all": lo["predictions"], "high_all": hi["predictions"],
            "best_degree": _BV_DEGREES[int(np.argmin([out[d]["bias_sq"] + out[d]["variance"] for d in _BV_DEGREES]))]}


def _bv_oracle(p, e):
    f = _TRUTHS[p["truth"]][0]
    out = [all_close("truth_values", e["f_test"], [float(f(x)) for x in e["x_test"]], tol=1e-12, method="closed form")]
    for name, preds, i in (("degree_1", e["low_all"], 0), ("degree_7", e["high_all"], 6)):
        P = np.array(preds)
        ft = np.array(e["f_test"])
        mean = P.mean(axis=0)
        b2 = float(np.mean((mean - ft) ** 2))
        var = float(np.mean(((P - mean) ** 2).mean(axis=0)))
        out.append(close(f"{name}_bias_sq", e["bias_sq"][i], b2, tol=1e-9, method="direct mean over refits"))
        out.append(close(f"{name}_variance", e["variance"][i], var, tol=1e-9, method="direct spread over refits"))
        out.append(close(f"{name}_decomposition", float(np.mean((P - ft) ** 2)), b2 + var, tol=1e-9,
                         method="identity mean (f̂ − f)² = bias² + variance"))
    return out


def _bv_teach(p, e):
    x = e["x_test"]
    allv = [v for r in e["pred_low"] + e["pred_high"] for v in r] + list(e["f_test"])
    yr = padded_range([max(min(allv), -4.0), min(max(allv), 4.0)], 0.06)
    clip = lambda r: tuple((a, min(max(b, yr[0]), yr[1])) for a, b in zip(x, r))  # noqa: E731
    lows = tuple(Curve(f"lo{i}", points=clip(r), role="secondary") for i, r in enumerate(e["pred_low"][:5]))
    highs = tuple(Curve(f"hi{i}", points=clip(r), role="danger") for i, r in enumerate(e["pred_high"][:5]))
    truth = Curve("truth", points=clip(e["f_test"]), role="success", label=_TRUTHS[p["truth"]][1])
    view = PlotView(
        title="Refit on fresh noisy samples", x_range=(-1.05, 1.05), y_range=yr, x_label="x", y_label="prediction",
        curves=(truth,) + lows + highs + (Curve("mean_lo", points=clip(e["mean_low"]), role="highlight", label="average fit"),),
        beats=(Beat(f"The true function is {_TRUTHS[p['truth']][1]}. Draw a new noisy training set of "
                    f"{p['n_train']} points many times.", show=("truth",)),
               Beat("Straight-line fits barely change between datasets, but all miss the curve the same way: high bias.",
                    show=tuple(c.id for c in lows) + ("mean_lo",), step=f"degree 1: bias² {fmt(e['bias_sq'][0])}"),
               Beat("Degree seven fits follow the curve on average but swing wildly between datasets: high variance.",
                    show=tuple(c.id for c in highs), hide=tuple(c.id for c in lows) + ("mean_lo",),
                    step=f"degree 7: variance {fmt(e['variance'][6])}")),
        panel_title="Bias and variance", evidence=("pred_low", "pred_high"))
    labels = tuple(f"d{d}" for d in e["degrees"])
    bi = e["degrees"].index(e["best_degree"])
    bars = BarsView(
        title="Error decomposition by degree", values=tuple(e["bias_sq"]), labels=labels,
        frames=((0.0, tuple(e["bias_sq"]), ()), (1.0, tuple(e["variance"]), ()), (2.0, tuple(e["total"]), (bi,))),
        beats=(Beat("Squared bias falls as the degree grows.", step="bias² ↓"),
               Beat("Variance rises as the degree grows.", animate=("bars", 0, 1), step="variance ↑"),
               Beat(f"Add them, plus the irreducible noise {fmt(e['noise_var'])}: the total is smallest at degree "
                    f"{e['best_degree']}.", animate=("bars", 1, 2), step=f"best degree {e['best_degree']}")),
        panel_title="Expected error = bias² + variance + noise", evidence=("bias_sq", "variance", "total"))
    return Teaching(
        hook="Why does a more flexible model sometimes predict worse, even with the true pattern inside its reach?",
        intuition="Think of darts: bias is aiming at the wrong spot, variance is a shaky hand. Flexibility fixes the aim but shakes the hand.",
        steps=(Step("E[(f̂ − y)²] = bias² + variance + σ²", "Expected test error splits into three parts."),
               Step("bias² = (E f̂ − f)²", "Bias is how far the average fit sits from the truth."),
               Step("variance = E (f̂ − E f̂)²", "Variance is how much the fit changes with the training sample.")),
        visuals=(view, bars),
        takeaway="Simple models have high bias, flexible ones high variance; the best complexity balances the two.",
        misconception=("more data cannot help an overfitting model", "more data reduces variance; it does not fix bias"),
        result_lines=(f"degree 1: bias² {fmt(e['bias_sq'][0])}, variance {fmt(e['variance'][0])}",
                      f"degree 7: bias² {fmt(e['bias_sq'][6])}, variance {fmt(e['variance'][6])}",
                      f"lowest bias² + variance at degree {e['best_degree']}"),
        practice=(Practice("At which degree is bias² + variance smallest?", str(e["best_degree"]), "Read the last bar chart."),),
        formal_note="Averages are over seeded refits; the decomposition identity holds exactly for the recorded fits.",
        application="Regularization, ensembling and data collection are all ways of trading bias against variance.")


BIAS_VARIANCE = Capability(
    id="ml.classical_ml.bias_variance", domain="ai_ml", category=CAT,
    title="The bias-variance tradeoff", summary="Refit polynomials on many noisy samples and decompose the error.",
    objectives=("Define bias and variance of an estimator", "Decompose expected error", "Relate complexity to the tradeoff"),
    topics=("Bias-variance tradeoff",),
    params=(p_choice("truth", "sine", ("sine", "cubic"), "True function"), p_float("noise", 0.3, 0.05, 1.0, "Noise std"),
            p_int("n_train", 15, 10, 40, "Training points per refit"), p_int("rounds", 40, 20, 60, "Number of refits"),
            p_int("seed", 0, 0, 9999, "Random seed")),
    examples=({"truth": "sine", "noise": 0.3, "n_train": 15, "rounds": 40, "seed": 0},
              {"truth": "cubic", "noise": 0.2, "n_train": 20, "rounds": 30, "seed": 3},
              {"truth": "sine", "noise": 0.5, "n_train": 30, "rounds": 50, "seed": 7}),
    invalid_examples=({"rounds": 5}, {"truth": "exp"}),
    assumptions=("Polynomial least squares on x uniform in [−1, 1]", "Averages over seeded refits"),
    limitations=("Seeded Monte Carlo estimates of expectations", "Degrees 1 to 7"),
    compute=_bv_compute, oracle=_bv_oracle, teach=_bv_teach,
    oracle_method="Direct recomputation of bias², variance and their exact identity from the recorded refits",
    result_kind="sampled", difficulty="intermediate", prerequisites=("ml.classical_ml.polynomial_overfitting",),
    visual_family="bars")


# ============================================================================ logistic regression


def _logit_data(p):
    return ds.two_blobs(p["n"], separation=p["separation"], std=p["std"], seed=p["seed"])


def _logit_compute(p):
    d = _logit_data(p)
    r = M.logistic_regression(d.X, d.y, lr=p["lr"], steps=p["steps"], l2=p["l2"])
    tr = r["trace"]
    xr, yr = _box(d.X, frac=0.12)
    geo = M.linear_boundary_geometry(r["weights"], r["bias"], xr, yr)
    keep = _subsample(len(tr.params), 25)
    x0, y0 = d.X[0], float(d.y[0])
    z0 = float(r["bias"] + la.dot(r["weights"], x0))
    gz = float(M.bce_with_logits_grad([y0], [z0])[0])
    return {"X": d.X, "y": d.y, "weights": r["weights"], "bias": r["bias"], "loss": tr.loss, "accuracy": r["accuracy"],
            "w_path": [tr.params[i][1:] for i in keep], "path_steps": keep, "segment": geo["segment"],
            "positive": geo["positive_polygon"], "x_range": xr, "y_range": yr, "grad_norm": tr.grad_norm[-1],
            "sample": x0, "sample_label": y0, "sample_z": z0, "sample_p": float(M.sigmoid(np.array([z0]))[0]),
            "sample_loss": M.bce_with_logits([y0], [z0]), "sample_dz": gz, "sample_dw": [gz * float(v) for v in x0]}


def _logit_oracle(p, e):
    X, y = np.array(e["X"]), np.array(e["y"])
    th = np.array([e["bias"], *e["weights"]])
    D = np.column_stack([np.ones(len(y)), X])
    newton = ref.newton_logistic(X, y, p["l2"])
    full = lambda t: ref.mp_bce_logits(y.tolist(), (D @ t).tolist()) + 0.5 * p["l2"] * float(t[1:] @ t[1:])  # noqa: E731
    x0, y0 = np.array(e["sample"]), e["sample_label"]
    single = lambda wb: ref.mp_bce_logits([y0], [float(wb[0] + wb[1:] @ x0)])  # noqa: E731
    g = ref.central_gradient(single, th)
    out = [close("reported_loss_high_precision", e["loss"][-1], full(th), tol=1e-9, method="mpmath log-loss + L2"),
           holds("not_below_newton_optimum", e["loss"][-1] >= full(newton) - 1e-9,
                 f"GD loss {e['loss'][-1]:.6g} ≥ Newton optimum {full(newton):.6g}", "Newton/IRLS optimum"),
           close("single_example_loss", e["sample_loss"], single(th), tol=1e-9, method="mpmath log(1+e^z) − yz"),
           all_close("single_example_gradient", [e["sample_dz"], *e["sample_dw"]], g, tol=1e-6,
                     method="central differences of the per-example loss"),
           holds("loss_non_increasing", ref.is_non_increasing(e["loss"]), "loss falls every step", "direct monotonicity")]
    if e["grad_norm"] < 1e-5:
        out.append(all_close("converged_to_newton", th, newton, tol=1e-3, method="Newton/IRLS solution"))
    return out


def _logit_teach(p, e):
    X, y = e["X"], e["y"]
    pts = _scatter(X, y)
    xr, yr = tuple(e["x_range"]), tuple(e["y_range"])
    path = [tuple(w) for w in e["w_path"]]
    vr = max(1.0, max(abs(c) for q in path for c in q))
    scale = 0.9 * min(xr[1] - xr[0], yr[1] - yr[0]) / 2 / vr
    cx, cy = 0.5 * (xr[0] + xr[1]), 0.5 * (yr[0] + yr[1])
    wv = MovingVector("wvec", tuple((float(s), (cx + scale * q[0], cy + scale * q[1])) for s, q in zip(e["path_steps"], path)),
                      start=(cx, cy), role="highlight", label="w")
    regions = (Region("class1", tuple(map(tuple, e["positive"])), role="secondary"),) if len(e["positive"]) >= 3 else ()
    segs = (Segment("boundary", tuple(e["segment"][0]), tuple(e["segment"][1]), role="highlight", arrow=False),) if e["segment"] else ()
    n = len(path) - 1
    view = PlotView(
        title="Logistic regression learns a linear boundary", x_range=xr, y_range=yr, x_label="x₁", y_label="x₂",
        markers=pts, regions=regions, segments=segs, vectors=(wv,),
        beats=(Beat(f"Two classes, {len(X)} points. We want the probability that a point belongs to class one.",
                    show=_ids(pts)),
               Beat("The weight vector starts at zero, so every probability starts at one half.", show=("wvec",),
                    step="p = σ(w·x + b)"),
               Beat(f"Gradient descent on the cross-entropy loss turns and grows the weight vector over {p['steps']} steps.",
                    animate=("wvec", 0, n), step="w ← w − η ∇L"),
               Beat(f"The boundary where p equals one half is the line perpendicular to w. Training accuracy is "
                    f"{fmt(100 * e['accuracy'])} percent.", show=tuple(s.id for s in segs) + tuple(r.id for r in regions),
                    step=f"accuracy = {fmt(100 * e['accuracy'])}%")),
        panel_title="Training the classifier", evidence=("weights", "bias", "w_path"))
    losses = e["loss"]
    sub = _subsample(len(losses), 61)
    lv = PlotView(
        title="Cross-entropy during training", x_range=padded_range([0.0, float(len(losses) - 1)], 0.04),
        y_range=padded_range([min(losses), max(losses)], 0.08), x_label="step", y_label="loss",
        curves=(Curve("loss", points=tuple((float(i), losses[i]) for i in sub), role="primary"),),
        beats=(Beat(f"The average cross-entropy falls from {fmt(losses[0])} to {fmt(losses[-1])}.", show=("loss",),
                    step=f"L: {fmt(losses[0])} → {fmt(losses[-1])}"),
               Beat(f"For one point with label {int(e['sample_label'])}, the logit is {fmt(e['sample_z'])} and the "
                    f"probability {fmt(e['sample_p'])}, so its loss is {fmt(e['sample_loss'])}.",
                    step=f"z = {fmt(e['sample_z'])}, p = {fmt(e['sample_p'])}"),
               Beat(f"Its gradient with respect to the logit is simply p minus y, {fmt(e['sample_dz'])}.",
                    step=f"∂L/∂z = p − y = {fmt(e['sample_dz'])}")),
        panel_title="Loss and gradient", evidence=("loss", "sample_loss", "sample_dz"))
    return Teaching(
        hook="How can a straight line output a probability instead of a hard yes or no?",
        intuition="Measure how far a point sits on one side of a line, then squash that distance into a probability with an S-curve.",
        steps=(Step("z = w·x + b,  p = σ(z) = 1/(1 + e^(−z))", "A linear score becomes a probability through the sigmoid."),
               Step("L = −[y log p + (1 − y) log(1 − p)]", "Cross-entropy charges heavily for confident wrong answers."),
               Step("∂L/∂z = p − y,  ∂L/∂w = (p − y)·x", "The chain rule gives a remarkably simple gradient.")),
        visuals=(view, lv),
        takeaway="Logistic regression is a linear score passed through a sigmoid and trained by gradient descent on cross-entropy.",
        misconception=("logistic regression is a regression method for continuous targets",
                       "it is a classifier; it regresses the log-odds of the class probability"),
        result_lines=(f"w = {_vec(e['weights'])}, b = {fmt(e['bias'])}", f"training accuracy = {fmt(100 * e['accuracy'])}%",
                      f"final cross-entropy = {fmt(losses[-1])}"),
        practice=(Practice(f"For a point with logit z = {fmt(e['sample_z'])} and label {int(e['sample_label'])}, what is ∂L/∂z?",
                           fmt(e["sample_dz"]), "Sigmoid of z minus the label."),
                  Practice("What probability does the model give a point exactly on the boundary?", "0.5",
                           "On the boundary z = 0 and σ(0) = 1/2.")),
        formal_note=f"An L2 penalty of {fmt(p['l2'])} keeps the optimum finite even for separable classes.",
        application="Click-through prediction, medical risk scores and the output layer of every binary classifier.")


LOGISTIC_REGRESSION = Capability(
    id="ml.classical_ml.logistic_regression", domain="ai_ml", category=CAT,
    title="Logistic regression and cross-entropy",
    summary="Train a linear classifier with the sigmoid and cross-entropy; derive the p − y gradient.",
    objectives=("Map a linear score to a probability", "Compute binary cross-entropy", "Apply the chain rule to get p − y"),
    topics=("Logistic regression", "Cross-entropy"),
    params=(p_float("separation", 2.5, 0.5, 5, "Distance between class centres"), p_float("std", 0.8, 0.3, 1.5, "Class spread"),
            p_int("n", 30, 10, 40, "Number of points"), p_float("l2", 0.05, 0.01, 1, "L2 penalty"),
            p_float("lr", 0.5, 0.05, 1.0, "Learning rate"), p_int("steps", 300, 20, 1500, "Gradient steps"),
            p_int("seed", 1, 0, 9999, "Random seed")),
    examples=({"separation": 2.5, "std": 0.8, "n": 30, "l2": 0.05, "lr": 0.5, "steps": 300, "seed": 1},
              {"separation": 1.5, "std": 1.0, "n": 40, "l2": 0.1, "lr": 0.8, "steps": 800, "seed": 4},
              {"separation": 4.0, "std": 0.5, "n": 20, "l2": 0.2, "lr": 0.3, "steps": 1500, "seed": 2}),
    invalid_examples=({"l2": 0.0}, {"n": 4}, {"steps": 3000}),
    assumptions=("Two Gaussian classes in the plane", "L2-regularized mean log-loss, intercept unpenalized"),
    limitations=("Fixed-step gradient descent may stop before full convergence; the loss is still exact",),
    compute=_logit_compute, oracle=_logit_oracle, teach=_logit_teach,
    oracle_method="mpmath log-loss, Newton/IRLS optimum bound, finite-difference per-example gradient",
    result_kind="numerical", difficulty="intermediate", prerequisites=("ml.classical_ml.gradient_descent",),
    visual_family="decision_boundary")


# ============================================================================ L1 / L2 regularization


def _reg_compute(p):
    # Correlated 3-feature regression where only feature 0 and 1 truly matter (feature 2 is noise/weak).
    d = ds.linear_multi(p["n"], np.array([2.0, 0.8, 0.0]), bias=0.5, noise=0.6, seed=p["seed"])
    lams = [0.05, 0.2, 0.5, 1.0, 2.0, 4.0]
    rp = M.regularization_path(d.X, d.y, lams, kind="ridge")
    lp = M.regularization_path(d.X, d.y, lams, kind="lasso")
    r_one = M.ridge(d.X, d.y, p["lam"])
    l_one = M.lasso(d.X, d.y, p["lam"])
    ols = M.linear_regression(d.X, d.y)
    return {"X": d.X, "y": d.y, "lambdas": lams, "ridge_path": rp["coefficients"], "lasso_path": lp["coefficients"],
            "ridge_w": r_one["weights"], "ridge_b": r_one["bias"], "ridge_mse": r_one["mse"],
            "lasso_w": l_one["weights"], "lasso_b": l_one["bias"], "lasso_mse": l_one["mse"],
            "ols_w": ols["weights"], "ridge_norm": float(np.linalg.norm(r_one["weights"])),
            "ols_norm": float(np.linalg.norm(ols["weights"])),
            "lasso_zeros": int(np.sum(np.abs(l_one["weights"]) < 1e-12))}


def _reg_oracle(p, e):
    X, y = np.array(e["X"]), np.array(e["y"])
    Xc, yc = X - X.mean(axis=0), y - y.mean()
    n = len(y)
    # Exact ridge via rational augmented least squares? Or closed-form (Xc^T Xc + lam I) w = Xc^T yc
    exact_ridge = np.linalg.solve(Xc.T @ Xc + p["lam"] * np.eye(3), Xc.T @ yc)
    # Lasso KKT: |(1/n) Xc_j^T (yc - Xc w)| <= lam, and equality with sign(w_j) when w_j != 0
    lw = np.array(e["lasso_w"])
    grad = (Xc.T @ (yc - Xc @ lw)) / n
    kkt_ok = all((abs(grad[j] - math.copysign(p["lam"], lw[j])) < 1e-6) if abs(lw[j]) > 1e-9
                 else (abs(grad[j]) <= p["lam"] + 1e-6) for j in range(3))
    return [all_close("ridge_closed_form", e["ridge_w"], exact_ridge, tol=1e-9, method="centered normal equations"),
            holds("ridge_shrinks_norm", e["ridge_norm"] <= e["ols_norm"] + 1e-9,
                  f"||w_ridge|| = {e['ridge_norm']:.4f} <= ||w_ols|| = {e['ols_norm']:.4f}", "L2 shrinkage"),
            holds("lasso_kkt", kkt_ok, "Lasso subgradient KKT conditions satisfied", "convex optimality")]


def _reg_teach(p, e):
    lams = e["lambdas"]
    rp, lp = np.array(e["ridge_path"]), np.array(e["lasso_path"])
    all_w = np.concatenate([rp.ravel(), lp.ravel(), [0.0]])
    yr = padded_range(all_w.tolist(), 0.1)
    xr = padded_range(lams, 0.05)
    r_curves = tuple(Curve(f"rw{j}", points=tuple(zip(lams, rp[:, j].tolist())),
                           role=("primary", "secondary", "tertiary")[j], label=f"w{j + 1}") for j in range(3))
    view_r = PlotView(
        title="Ridge (L2) shrinks every weight smoothly", x_range=xr, y_range=yr,
        x_label="penalty lambda", y_label="weight", curves=r_curves,
        beats=(Beat(f"Unpenalized weights have norm {fmt(e['ols_norm'], 3)}. Add an L2 penalty lambda times sum w squared.",
                    show=("rw0", "rw1", "rw2"), step="L2: MSE + lam * ||w||^2"),
               Beat(f"At lambda = {fmt(p['lam'])}, ridge weights are {_vec(e['ridge_w'])}, norm {fmt(e['ridge_norm'], 3)}.",
                    step=f"||w_ridge|| = {fmt(e['ridge_norm'], 3)}")),
        panel_title="Ridge shrinkage", evidence=("ridge_path", "ridge_w", "ridge_norm"))
    l_curves = tuple(Curve(f"lw{j}", points=tuple(zip(lams, lp[:, j].tolist())),
                           role=("primary", "secondary", "highlight")[j], label=f"w{j + 1}") for j in range(3))
    view_l = PlotView(
        title="Lasso (L1) drives weak weights to exact zero", x_range=xr, y_range=yr,
        x_label="penalty lambda", y_label="weight", curves=l_curves,
        beats=(Beat("Replace the squared norm with the L1 penalty lambda times sum |w_j|.",
                    show=("lw0", "lw1", "lw2"), step="L1: 0.5*MSE + lam * ||w||_1"),
               Beat(f"At lambda = {fmt(p['lam'])}, Lasso weights are {_vec(e['lasso_w'])}: {e['lasso_zeros']} weights hit exact zero.",
                    step=f"zero weights = {e['lasso_zeros']} of 3")),
        panel_title="Lasso sparsity", evidence=("lasso_path", "lasso_w", "lasso_zeros"))
    return Teaching(
        hook="Why does penalizing |w| drop useless features completely while penalizing w^2 only shrinks them?",
        intuition="L2 pulls big weights proportionally toward zero; L1 applies a constant pull all the way to zero, snapping small weights shut.",
        steps=(Step("Ridge (L2): minimize MSE + lam * ||w||^2", "Smooth shrinkage, closed-form (X^T X + lam I)^(-1) X^T y."),
               Step("Lasso (L1): minimize 0.5*MSE + lam * ||w||_1", "Corner at zero sets weak weights to exact zero."),
               Step("larger lam → smaller weights, lower variance", "Regularization trades a little bias for stability.")),
        visuals=(view_l, view_r),
        takeaway="L2 regularization shrinks coefficients smoothly; L1 regularization produces sparse models by zeroing weak features.",
        misconception=("the intercept b is penalized along with weights",
                       "penalizing b shifts predictions toward zero; ridge and lasso leave b unpenalized"),
        result_lines=(f"ridge w = {_vec(e['ridge_w'])}", f"lasso w = {_vec(e['lasso_w'])} ({e['lasso_zeros']} zeros)"),
        practice=(Practice(f"How many of the 3 Lasso weights are exactly zero at lambda = {fmt(p['lam'])}?",
                           str(e["lasso_zeros"]), "Count exact zeros in the Lasso solution."),),
        application="Feature selection in genomics, high-dimensional regression and weight decay in deep learning.")


REGULARIZATION = Capability(
    id="ml.classical_ml.regularization_l1_l2", domain="ai_ml", category=CAT,
    title="L1 and L2 regularization (Lasso and Ridge)",
    summary="Compare L2 shrinkage and L1 sparsity along the regularization path.",
    objectives=("Contrast L1 and L2 penalties", "Verify Lasso KKT sparsity", "Observe norm shrinkage"),
    topics=("L1 and L2 regularization",),
    params=(p_float("lam", 0.5, 0.05, 4.0, "Penalty strength lambda"),
            p_int("n", 24, 12, 40, "Observations"),
            p_int("seed", 2, 0, 9999, "Random seed")),
    examples=({}, {"lam": 1.2, "n": 20, "seed": 5}, {"lam": 0.1, "n": 30, "seed": 1}),
    invalid_examples=({"lam": -0.5}, {"n": 5}),
    assumptions=("Three standardized-scale Gaussian features; intercept unpenalized",),
    limitations=("Three features so every weight curve stays legible",),
    compute=_reg_compute, oracle=_reg_oracle, teach=_reg_teach,
    oracle_method="Closed-form ridge solve, norm inequality and Lasso KKT subgradient check",
    result_kind="numerical", difficulty="intermediate",
    prerequisites=("ml.classical_ml.multiple_regression",), visual_family="plot")


# ============================================================================ K-nearest neighbors


def _knn_compute(p):
    d = _classes(p["dataset"], p["n"], 0.65, p["seed"])
    q = np.array(p["query"], dtype=float)
    r = M.knn_classify(d.X, d.y, q[None, :], k=p["k"])
    xr, yr = _box(np.vstack([d.X, q[None, :]]), frac=0.1)
    grid = M.decision_grid(lambda pts: M.knn_classify(d.X, d.y, pts, k=p["k"])["predictions"], xr, yr, resolution=11)
    nbrs = r["neighbors"][0].tolist()
    return {"X": d.X, "y": d.y, "query": q, "k": p["k"], "neighbors": nbrs,
            "neighbor_pts": [d.X[i].tolist() for i in nbrs],
            "neighbor_dists": r["distances"][0].tolist(),
            "votes": r["votes"][0].tolist(), "prediction": int(r["predictions"][0]),
            "grid": grid["values"], "x_range": xr, "y_range": yr}


def _knn_oracle(p, e):
    idx, pred = ref.brute_knn(e["X"], e["y"], e["query"], p["k"])
    return [holds("neighbors_match_brute", e["neighbors"] == idx, f"neighbors {e['neighbors']} vs {idx}", "sorted Euclidean distances"),
            holds("prediction_matches_vote", e["prediction"] == pred, f"class {e['prediction']} vs {pred}", "majority vote"),
            close("nearest_distance", e["neighbor_dists"][0], math.dist(e["query"], e["X"][idx[0]]), tol=1e-9,
                  method="Euclidean distance to nearest point")]


def _knn_teach(p, e):
    X, y, q = e["X"], e["y"], tuple(e["query"])
    pts = _scatter(X, y)
    xr, yr = tuple(e["x_range"]), tuple(e["y_range"])
    segs = tuple(Segment(f"n{i}", q, tuple(pt), role="highlight", arrow=False, dashed=True)
                 for i, pt in enumerate(e["neighbor_pts"]))
    view = PlotView(
        title=f"k-nearest neighbors (k = {p['k']})", x_range=xr, y_range=yr, equal_aspect=True,
        x_label="x1", y_label="x2",
        markers=pts + (Marker("q", q, role="highlight", label="query"),), segments=segs,
        beats=(Beat(f"Classify the query point {_vec(q)} among {len(X)} labelled examples.", show=_ids(pts) + ("q",)),
               Beat(f"Find the {p['k']} closest training points; the nearest sits at distance {fmt(e['neighbor_dists'][0], 3)}.",
                    show=tuple(s.id for s in segs), step=f"k = {p['k']} nearest neighbors"),
               Beat(f"Count their labels: votes are {e['votes'][0]} for class 0 and {e['votes'][1]} for class 1, so we predict class {e['prediction']}.",
                    step=f"prediction = class {e['prediction']}")),
        panel_title="k-NN vote", evidence=("neighbor_dists", "votes", "prediction"))
    heat = HeatmapView(
        title="Coarse decision map across the plane", values=tuple(tuple(float(v) for v in row) for row in e["grid"]),
        digits=0, row_labels=tuple(f"y{i}" for i in range(11)), col_labels=tuple(f"x{j}" for j in range(11)),
        beats=(Beat("Query every grid cell with the same k-NN vote to map the non-linear boundary."),),
        evidence=("grid",))
    return Teaching(
        hook="What if a classifier stores the training data instead of fitting any formula at all?",
        intuition="Look up the k closest training examples to a query and let them vote by majority.",
        steps=(Step("compute distances d(q, x_i) to all training points", "No training optimization; work happens at query time."),
               Step("pick the k closest neighbors", "Small k follows local detail; large k smooths noise."),
               Step("predict the majority label among the k neighbors", "Voronoi cells form piecewise boundaries.")),
        visuals=(view, heat),
        takeaway="k-NN is a non-parametric classifier whose boundary adapts locally to the data; k controls smoothness.",
        misconception=("k-NN learns weights during training", "vanilla k-NN only memorizes examples and defers distance search to prediction"),
        result_lines=(f"query {_vec(q)} → class {e['prediction']}", f"votes: {e['votes'][0]} vs {e['votes'][1]}"),
        practice=(Practice(f"With votes {e['votes'][0]} for class 0 and {e['votes'][1]} for class 1, which class wins?",
                           f"class {e['prediction']}", "Take the majority vote."),),
        application="Recommendation candidates, anomaly lookup and baseline non-parametric classification.")


KNN = Capability(
    id="ml.classical_ml.k_nearest_neighbors", domain="ai_ml", category=CAT,
    title="K-nearest neighbors classification",
    summary="Find the k nearest points to a query, count their votes, and inspect the decision grid.",
    objectives=("Measure Euclidean distances to training examples", "Predict by majority vote of k neighbors",
                "See how k shapes local boundaries"),
    topics=("K-nearest neighbors",),
    params=(p_choice("dataset", "two_moons", ("two_blobs", "two_moons", "xor"), "Toy dataset"),
            p_int("k", 5, 1, 9, "Number of neighbors k"),
            p_vector("query", [0.2, 0.3], -3, 3, 2, 2, "Query point (x1, x2)"),
            p_int("n", 24, 12, 36, "Training points"),
            p_int("seed", 3, 0, 9999, "Random seed")),
    examples=({}, {"dataset": "two_blobs", "k": 3, "query": [-0.5, 0.2], "n": 20, "seed": 1},
              {"dataset": "xor", "k": 1, "query": [0.8, -0.8], "n": 24, "seed": 7}),
    invalid_examples=({"k": 0}, {"query": [1.0]}),
    assumptions=("Euclidean distance on 2D features", "Ties broken by nearest neighbor"),
    limitations=("2D toy datasets up to 36 points",),
    compute=_knn_compute, oracle=_knn_oracle, teach=_knn_teach,
    oracle_method="Brute-force sorted Euclidean distance and majority vote",
    result_kind="exact", difficulty="introductory", visual_family="decision_boundary")


# ============================================================================ Decision trees


def _tree_compute(p):
    d = _classes(p["dataset"], p["n"], 0.6, p["seed"])
    root = M.best_split(d.X, d.y, criterion=p["criterion"])
    tree = M.decision_tree(d.X, d.y, max_depth=p["max_depth"], criterion=p["criterion"])
    xr, yr = _box(d.X, frac=0.1)
    boxes = tree.leaf_boxes(xr, yr)
    preds = tree.predict(d.X)
    return {"X": d.X, "y": d.y, "x_range": xr, "y_range": yr,
            "root_feature": root["feature"], "root_threshold": root["threshold"], "root_gain": root["gain"],
            "root_impurity": root["impurity"], "n_leaves": len(boxes), "depth": tree.depth,
            "boxes": [{"box": list(b["box"]), "prediction": int(b["prediction"]), "counts": b["counts"].tolist()} for b in boxes],
            "splits": tree.splits, "accuracy": float(np.mean(preds == d.y))}


def _tree_oracle(p, e):
    br = ref.brute_best_split(e["X"], e["y"], criterion=p["criterion"])
    total_pts = sum(sum(b["counts"]) for b in e["boxes"])
    return [close("root_gain_matches_brute", e["root_gain"], br["gain"], tol=1e-9, method="brute-force all midpoints"),
            holds("root_split_matches", e["root_feature"] == br["feature"] and abs(e["root_threshold"] - br["threshold"]) < 1e-9,
                  f"feature {e['root_feature']} <= {e['root_threshold']:.4f}", "brute-force split"),
            holds("leaves_partition_data", total_pts == len(e["y"]), f"leaf sample sum {total_pts} == {len(e['y'])}", "partition invariant")]


def _tree_teach(p, e):
    pts = _scatter(e["X"], e["y"])
    xr, yr = tuple(e["x_range"]), tuple(e["y_range"])
    regions = tuple(Region(f"leaf{i}", ((b["box"][0], b["box"][2]), (b["box"][1], b["box"][2]),
                                        (b["box"][1], b["box"][3]), (b["box"][0], b["box"][3])),
                           role=CLASS_ROLES[b["prediction"] % 3]) for i, b in enumerate(e["boxes"]))
    f_name = "x1" if e["root_feature"] == 0 else "x2"
    t = e["root_threshold"]
    line = Segment("root", (t, yr[0]), (t, yr[1]), role="highlight", arrow=False) if e["root_feature"] == 0 \
        else Segment("root", (xr[0], t), (xr[1], t), role="highlight", arrow=False)
    view = PlotView(
        title="Decision tree axis-aligned boxes", x_range=xr, y_range=yr, x_label="x1", y_label="x2",
        markers=pts, regions=regions, segments=(line,),
        beats=(Beat(f"Start at the root with impurity {fmt(e['root_impurity'], 3)} using {p['criterion']}.",
                    show=_ids(pts), step=f"root impurity = {fmt(e['root_impurity'], 3)}"),
               Beat(f"Best first split: {f_name} at most {fmt(t, 3)}, giving impurity gain {fmt(e['root_gain'], 3)}.",
                    show=("root",), step=f"split: {f_name} <= {fmt(t, 3)}"),
               Beat(f"Splitting up to depth {e['depth']} tiles the plane into {e['n_leaves']} rectangles, reaching "
                    f"{fmt(100 * e['accuracy'])}% training accuracy.", show=tuple(r.id for r in regions),
                    step=f"{e['n_leaves']} leaves, acc = {fmt(100 * e['accuracy'])}%")),
        panel_title="Greedy CART splits", evidence=("root_threshold", "root_gain", "accuracy"))
    rows = tuple((str(s["depth"]), "x1" if s["feature"] == 0 else "x2", fmt(s["threshold"], 3), fmt(s["gain"], 3), str(s["n_samples"]))
                 for s in e["splits"][:6])
    table = TableView(title="Tree splits", headers=("depth", "feat", "threshold", "gain", "n"), rows=rows,
                      beats=(Beat("Each split greedily maximizes the drop in weighted child impurity."),),
                      evidence=("splits",))
    return Teaching(
        hook="How can simple yes-or-no threshold questions carve up a curved boundary?",
        intuition="Cut the feature space recursively with horizontal and vertical lines until each box holds mostly one class.",
        steps=(Step("Gini = 1 - sum p_c^2;  Entropy = -sum p_c log2 p_c", "Measure how mixed a node is."),
               Step("pick split maximizing parent - weighted child impurity", "Greedy search over features and midpoints."),
               Step("each leaf predicts the majority label in its box", "Leaves partition the domain into rectangles.")),
        visuals=(view, table),
        takeaway="Decision trees recursively partition space into axis-aligned boxes by greedily maximizing impurity reduction.",
        misconception=("decision trees find the globally optimal tree",
                       "CART greedily optimizes one split at a time; global optimality is NP-hard"),
        result_lines=(f"root split: {f_name} ≤ {fmt(t, 3)} (gain {fmt(e['root_gain'], 3)})",
                      f"{e['n_leaves']} leaves, training accuracy = {fmt(100 * e['accuracy'])}%"),
        practice=(Practice("Which feature does the root split test?", f_name, "Compare impurity gains across features."),),
        application="Tabular credit scoring, medical triage rules and base learners inside ensembles.")


DECISION_TREE = Capability(
    id="ml.classical_ml.decision_trees", domain="ai_ml", category=CAT,
    title="Decision trees and impurity splits",
    summary="Grow a CART tree with Gini or entropy and visualize its axis-aligned leaf boxes.",
    objectives=("Compute Gini impurity and entropy gain", "Select the best threshold split", "Interpret leaf regions"),
    topics=("Decision trees",),
    params=(p_choice("dataset", "two_moons", ("two_blobs", "two_moons", "xor"), "Toy dataset"),
            p_choice("criterion", "gini", ("gini", "entropy"), "Impurity criterion"),
            p_int("max_depth", 3, 1, 4, "Maximum tree depth"),
            p_int("n", 24, 12, 36, "Training points"),
            p_int("seed", 4, 0, 9999, "Random seed")),
    examples=({}, {"dataset": "xor", "criterion": "entropy", "max_depth": 3, "n": 24, "seed": 2},
              {"dataset": "two_blobs", "criterion": "gini", "max_depth": 2, "n": 20, "seed": 1}),
    invalid_examples=({"max_depth": 0}, {"criterion": "mse"}),
    assumptions=("Binary axis-aligned splits at midpoint thresholds",),
    limitations=("Greedy depth-limited CART on 2D data",),
    compute=_tree_compute, oracle=_tree_oracle, teach=_tree_teach,
    oracle_method="Brute-force search over all feature midpoints and leaf partition count",
    result_kind="exact", difficulty="introductory", visual_family="decision_boundary")


# ============================================================================ Random forests & ensemble learning


def _rf_compute(p):
    tr = _classes(p["dataset"], p["n"], 0.85, p["seed"])
    te = _classes(p["dataset"], 30, 0.85, p["seed"] + 101)
    single = M.decision_tree(tr.X, tr.y, max_depth=p["max_depth"])
    rf = M.random_forest(tr.X, tr.y, n_trees=p["n_trees"], max_depth=p["max_depth"], max_features=1, seed=p["seed"])
    tree_test_accs = [float(np.mean(t.predict(te.X) == te.y)) for t in rf.trees]
    rf_test_acc = float(np.mean(rf.predict(te.X) == te.y))
    single_test_acc = float(np.mean(single.predict(te.X) == te.y))
    votes_te = rf.votes(te.X)
    xr, yr = _box(tr.X, frac=0.1)
    grid = M.decision_grid(lambda pts: rf.predict(pts), xr, yr, resolution=11)
    return {"X": tr.X, "y": tr.y, "X_test": te.X, "y_test": te.y, "tree_test_accs": tree_test_accs,
            "mean_tree_acc": float(np.mean(tree_test_accs)), "rf_test_acc": rf_test_acc,
            "single_test_acc": single_test_acc, "oob_acc": rf.oob_accuracy if rf.oob_accuracy is not None else 0.0,
            "votes0": votes_te[0].tolist(), "pred0": int(rf.predict(te.X[:1])[0]),
            "preds_per_tree_0": [int(t.predict(te.X[:1])[0]) for t in rf.trees],
            "grid": grid["values"], "n_trees": p["n_trees"]}


def _rf_oracle(p, e):
    votes = [0, 0]
    for pr in e["preds_per_tree_0"]:
        votes[pr] += 1
    win = 0 if votes[0] >= votes[1] else 1
    return [holds("votes_sum_to_n_trees", sum(e["votes0"]) == p["n_trees"],
                  f"sum of votes {sum(e['votes0'])} == {p['n_trees']}", "ensemble count"),
            holds("majority_vote_matches", e["votes0"] == votes and e["pred0"] == win,
                  f"votes {e['votes0']}, winner {win}", "direct majority vote over trees")]


def _rf_teach(p, e):
    accs = [100.0 * v for v in e["tree_test_accs"]] + [100.0 * e["rf_test_acc"]]
    labels = tuple(f"T{i + 1}" for i in range(p["n_trees"])) + ("Forest",)
    bars = BarsView(
        title="Held-out accuracy (%): individual trees vs forest", values=tuple(accs), labels=labels,
        beats=(Beat(f"Train {p['n_trees']} trees, each on a bootstrap sample with random feature splits.",
                    step=f"mean single tree = {fmt(100 * e['mean_tree_acc'], 3)}%"),
               Beat(f"Averaging their votes lifts test accuracy to {fmt(100 * e['rf_test_acc'], 3)}% (out-of-bag {fmt(100 * e['oob_acc'], 3)}%).",
                    step=f"forest = {fmt(100 * e['rf_test_acc'], 3)}%")),
        panel_title="Wisdom of diverse trees", evidence=("tree_test_accs", "rf_test_acc", "oob_acc"))
    heat = HeatmapView(
        title="Forest majority-vote map", values=tuple(tuple(float(v) for v in row) for row in e["grid"]),
        digits=0, row_labels=tuple(f"y{i}" for i in range(11)), col_labels=tuple(f"x{j}" for j in range(11)),
        beats=(Beat("Combining axis-aligned boxes from many perturbed trees produces a smoother decision boundary."),),
        evidence=("grid",))
    return Teaching(
        hook="One deep decision tree memorizes noise. What happens if you average ten slightly different noisy trees?",
        intuition="Independent errors cancel when averaged; bootstrap sampling plus random feature splits makes trees disagree on noise while agreeing on signal.",
        steps=(Step("bootstrap: draw n samples with replacement per tree", "Each tree sees ~63% distinct points; ~37% are out-of-bag."),
               Step("subspace: pick best split from random sqrt(d) features", "Decorrelates trees so they do not all copy the root."),
               Step("predict by majority vote across all trees", "Variance drops without raising bias.")),
        visuals=(bars, heat),
        takeaway="Random forests reduce variance by bagging decorrelated trees and aggregating their votes.",
        misconception=("random forests average identical trees",
                       "bootstrap sampling and random feature splits make trees differ so errors cancel"),
        result_lines=(f"forest test accuracy = {fmt(100 * e['rf_test_acc'], 3)}%",
                      f"mean single tree = {fmt(100 * e['mean_tree_acc'], 3)}%"),
        practice=(Practice(f"For test point 0, trees cast votes {e['votes0'][0]} vs {e['votes0'][1]}. Which class wins?",
                           f"class {e['pred0']}", "Take the majority vote."),),
        application="Tabular Kaggle baselines, bioinformatics and anomaly/risk classification.")


RANDOM_FOREST = Capability(
    id="ml.classical_ml.random_forest_ensemble", domain="ai_ml", category=CAT,
    title="Random forests and ensemble learning",
    summary="Bag decorrelated trees with bootstrap samples and feature subsampling to reduce variance.",
    objectives=("Explain bootstrap aggregating (bagging)", "Decorrelate trees via feature subsampling",
                "Compare individual tree vs ensemble accuracy"),
    topics=("Random forests", "Ensemble learning"),
    params=(p_choice("dataset", "two_moons", ("two_blobs", "two_moons", "xor"), "Toy dataset"),
            p_int("n_trees", 7, 3, 11, "Number of trees"),
            p_int("max_depth", 3, 2, 4, "Tree depth"),
            p_int("n", 28, 16, 40, "Training points"),
            p_int("seed", 5, 0, 9999, "Random seed")),
    examples=({}, {"dataset": "two_blobs", "n_trees": 5, "max_depth": 2, "n": 24, "seed": 1},
              {"dataset": "xor", "n_trees": 9, "max_depth": 3, "n": 32, "seed": 8}),
    invalid_examples=({"n_trees": 0}, {"max_depth": 9}),
    assumptions=("1 of 2 features sampled per node on 2D toy data",),
    limitations=("Small ensemble up to 11 trees for legible bar plots",),
    compute=_rf_compute, oracle=_rf_oracle, teach=_rf_teach,
    oracle_method="Independent vote count over individual trees",
    result_kind="sampled", difficulty="intermediate",
    prerequisites=("ml.classical_ml.decision_trees",), visual_family="bars")

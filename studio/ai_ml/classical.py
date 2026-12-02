"""Classical machine learning capabilities: thin teaching layers over ``studio.mathcore.ml``.

No learning algorithm is implemented here. ``compute`` generates a seeded toy dataset with
``studio.mathcore.ml.datasets`` and calls the model / optimizer engines, which record their
training states (gradient paths, split trees, boosting weights, votes). ``oracle`` re-derives
the key facts independently with ``studio.mathcore.reference.ml_ref`` (exact rational least
squares, Newton/IRLS, brute-force search, pair counting, dual coordinate descent) or a direct
invariant, and ``teach`` turns the verified numbers into beats, regions and animations.
"""

from __future__ import annotations

import math

import numpy as np

from studio.advanced.capability import (
    Capability, Practice, Step, Teaching, all_close, close, fmt, holds, p_choice, p_float, p_int, p_vector,
)
from studio.advanced.visuals import (
    BarsView, Beat, Curve, HeatmapView, Marker, MatrixView, Mover, MovingVector, PlotView, Region, Segment,
    TableView, padded_range,
)
from studio.mathcore import linalg as la
from studio.mathcore import optimize as opt
from studio.mathcore.ml import cluster as cl
from studio.mathcore.ml import datasets as ds
from studio.mathcore.ml import models as M
from studio.mathcore.reference import linalg_ref as lref
from studio.mathcore.reference import ml_ref as ref

CAT = "classical_ml"
CLASS_ROLES = ("primary", "secondary", "success")
CLASS_NAMES = ("class 0", "class 1", "class 2")


# ============================================================================ shared display helpers


def _vec(v, d: int = 3) -> str:
    return "(" + ", ".join(fmt(x, d) for x in v) + ")"


def _box(points, frac: float = 0.1, min_span: float = 1.0) -> tuple[tuple[float, float], tuple[float, float]]:
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    return padded_range(pts[:, 0].tolist(), frac, min_span), padded_range(pts[:, 1].tolist(), frac, min_span)


def _scatter(X, labels, prefix: str = "pt") -> tuple[Marker, ...]:
    return tuple(Marker(f"{prefix}{i}", (float(x[0]), float(x[1])), role=CLASS_ROLES[int(c) % 3])
                 for i, (x, c) in enumerate(zip(X, labels)))


def _ids(markers) -> tuple[str, ...]:
    return tuple(m.id for m in markers)


def _subsample(n: int, limit: int) -> list[int]:
    """Indices 0..n-1 thinned to at most ``limit`` (first and last kept)."""
    if n <= limit:
        return list(range(n))
    return sorted(set(int(round(v)) for v in np.linspace(0, n - 1, limit)))


def _classes(kind: str, n: int, spread: float, seed: int) -> ds.Dataset:
    if kind == "two_blobs":
        return ds.two_blobs(n, separation=2.5, std=max(spread, 0.05) * 1.2, seed=seed)
    if kind == "three_blobs":
        return ds.three_blobs(n, radius=2.0, std=max(spread, 0.05) * 1.2, seed=seed)
    if kind == "two_moons":
        return ds.two_moons(n, noise=spread * 0.4, seed=seed)
    if kind == "xor":
        return ds.xor(n, noise=spread * 0.6, seed=seed)
    if kind == "circles":
        return ds.circles(n, factor=0.45, noise=spread * 0.25, seed=seed)
    raise ValueError(f"unknown dataset {kind}")


def _mse_direct(D, y):
    D, y = np.asarray(D, float), np.asarray(y, float)
    return lambda th: float(np.mean((D @ th - y) ** 2))


# ============================================================================ linear regression (OLS)


def _ols_compute(p):
    d = ds.linear(p["n"], slope=p["slope"], intercept=p["intercept"], noise=p["noise"], x_range=(-3.0, 3.0),
                  seed=p["seed"])
    r = M.linear_regression(d.X, d.y)
    x = d.X[:, 0]
    return {"x": x, "y": d.y, "w": float(r["weights"][0]), "b": r["bias"], "predictions": r["predictions"],
            "residuals": r["residuals"], "mse": r["mse"], "r2": r["r2"], "x_mean": float(np.mean(x)),
            "y_mean": float(np.mean(d.y)), "largest_residual": float(np.max(np.abs(r["residuals"])))}


def _ols_oracle(p, e):
    x, y, r = np.array(e["x"]), np.array(e["y"]), np.array(e["residuals"])
    exact = ref.exact_ols(x[:, None].tolist(), y.tolist())
    return [all_close("coefficients_exact", [e["b"], e["w"]], exact, tol=1e-8, method="exact rational (DᵀD)⁻¹Dᵀy"),
            close("residuals_sum_to_zero", float(np.sum(r)), 0.0, tol=1e-8, method="normal equation for the intercept"),
            close("residuals_orthogonal_to_x", float(np.dot(r, x)), 0.0, tol=1e-8, method="normal equation for the slope"),
            close("mse_definition", e["mse"], float(np.mean(r * r)), tol=1e-9, method="mean of squared residuals")]


def _ols_teach(p, e):
    x, y, pred = e["x"], e["y"], e["predictions"]
    expr = f"({e['b']!r})+({e['w']!r})*x"
    xr, yr = _box(list(zip(x, y)) + list(zip(x, pred)), frac=0.12)
    pts = tuple(Marker(f"pt{i}", (a, b), role="primary") for i, (a, b) in enumerate(zip(x, y)))
    res = tuple(Segment(f"res{i}", (a, b), (a, q), role="danger", arrow=False, dashed=True)
                for i, (a, b, q) in enumerate(zip(x, y, pred)))
    view = PlotView(
        title="Least squares: the line that minimizes squared vertical errors", x_range=xr, y_range=yr,
        x_label="feature x", y_label="target y", markers=pts + (Marker("mean", (e["x_mean"], e["y_mean"]),
                                                                       role="highlight", label="(x̄, ȳ)", on_curve=expr),),
        curves=(Curve("fit", expr=expr, role="highlight", label="ŷ = b + w·x"),), segments=res,
        beats=(Beat(f"Here are {len(x)} noisy observations of a target y against one feature x.", show=_ids(pts)),
               Beat(f"Least squares picks slope {fmt(e['w'])} and intercept {fmt(e['b'])}.", show=("fit",),
                    step=f"ŷ = {fmt(e['b'])} + {fmt(e['w'])}·x"),
               Beat("Each dashed segment is a residual: observed minus predicted.", show=_ids(res),
                    step="rᵢ = yᵢ − ŷᵢ"),
               Beat(f"Squaring and averaging the residuals gives a training mean squared error of {fmt(e['mse'])}.",
                    step=f"MSE = {fmt(e['mse'])}"),
               Beat("The fitted line always passes through the mean point, because the residuals sum to zero.",
                    show=("mean",), step=f"R² = {fmt(e['r2'])}")),
        panel_title="Ordinary least squares", evidence=("w", "b", "residuals", "mse"))
    return Teaching(
        hook="Through a cloud of noisy points, which straight line is the best one, and best in what sense?",
        intuition="Hang a spring from every point to the line; least squares is where the springs' total energy is lowest.",
        steps=(Step("ŷ = b + w·x", "The model predicts a straight line from one feature."),
               Step("minimize Σ (yᵢ − b − w·xᵢ)²", "Choose b and w to make the sum of squared residuals smallest."),
               Step("w = Σ(x−x̄)(y−ȳ) / Σ(x−x̄)²,  b = ȳ − w·x̄",
                    "Setting both derivatives to zero gives the closed-form slope and intercept.")),
        visuals=(view,),
        takeaway="Ordinary least squares fits the line with the smallest mean squared residual; residuals sum to zero.",
        misconception=("a low training error means the model will predict new data well",
                       "training error measures fit to these points only; generalization needs held-out data"),
        result_lines=(f"ŷ = {fmt(e['b'])} + {fmt(e['w'])}·x", f"training MSE = {fmt(e['mse'])}, R² = {fmt(e['r2'])}"),
        practice=(Practice(f"Using the fitted line, predict y at x = {fmt(x[0])}.", fmt(pred[0]),
                           "Substitute into b + w·x."),
                  Practice("What is the largest absolute residual?", fmt(e["largest_residual"]),
                           "Compare observed and predicted values point by point.")),
        formal_note="With the design matrix D = [1, x], the coefficients solve the normal equations DᵀD θ = Dᵀy.",
        application="Calibration curves, trend estimation and the baseline model for every regression problem.")


LINEAR_REGRESSION = Capability(
    id="ml.classical_ml.linear_regression", domain="ai_ml", category=CAT,
    title="Linear regression by least squares",
    summary="Fit a line to noisy data by minimizing squared residuals; read residuals, MSE and R².",
    objectives=("Frame supervised learning as fitting inputs to targets", "Compute slope and intercept",
                "Interpret residuals and training MSE"),
    topics=("Supervised learning fundamentals", "Linear regression"),
    params=(p_int("n", 12, 4, 20, "Number of observations"), p_float("slope", 1.5, -3, 3, "True slope"),
            p_float("intercept", 0.5, -3, 3, "True intercept"), p_float("noise", 0.8, 0, 3, "Noise standard deviation"),
            p_int("seed", 3, 0, 9999, "Random seed for the dataset")),
    examples=({"n": 12, "slope": 1.5, "intercept": 0.5, "noise": 0.8, "seed": 3},
              {"n": 8, "slope": -0.7, "intercept": 2.0, "noise": 0.5, "seed": 11},
              {"n": 16, "slope": 2.5, "intercept": -1.0, "noise": 1.5, "seed": 7}),
    invalid_examples=({"n": 2}, {"noise": 9.0}, {"seed": -1}),
    assumptions=("One feature, intercept included", "Seeded synthetic data y = slope·x + intercept + noise"),
    limitations=("Training-set fit only; generalization is taught in the overfitting lesson",),
    compute=_ols_compute, oracle=_ols_oracle, teach=_ols_teach,
    oracle_method="Exact rational normal-equation solve; residual orthogonality (normal equations)",
    result_kind="numerical", difficulty="introductory", visual_family="scatter_fit")


# ============================================================================ multiple regression


def _multi_compute(p):
    w_true = np.array(p["weights"])
    d = ds.linear_multi(p["n"], w_true, bias=p["bias"], noise=p["noise"], seed=p["seed"])
    r = M.linear_regression(d.X, d.y)
    query = d.X[0]
    return {"X": d.X, "y": d.y, "weights": r["weights"], "bias": r["bias"], "XtX": r["XtX"], "Xty": r["Xty"],
            "mse": r["mse"], "r2": r["r2"], "true_weights": w_true, "true_bias": p["bias"], "query": query,
            "query_prediction": float(r["predictions"][0]), "residuals": r["residuals"]}


def _multi_oracle(p, e):
    X, y, r = np.array(e["X"]), np.array(e["y"]), np.array(e["residuals"])
    D = np.column_stack([np.ones(len(y)), X])
    return [all_close("coefficients_exact", [e["bias"], *e["weights"]], ref.exact_ols(X.tolist(), y.tolist()), tol=1e-8,
                      method="exact rational normal-equation solve"),
            all_close("residual_orthogonal_to_columns", D.T @ r, np.zeros(D.shape[1]), tol=1e-8, method="Dᵀr = 0"),
            close("query_prediction", e["query_prediction"], e["bias"] + float(np.dot(e["weights"], e["query"])),
                  tol=1e-10, method="b + w·x")]


def _multi_teach(p, e):
    d = len(e["weights"])
    names = ["1"] + [f"x{j + 1}" for j in range(d)]
    gram = MatrixView(
        title="Normal equations: (DᵀD) θ = Dᵀy", rows=tuple(tuple(fmt(v, 4) for v in row) for row in e["XtX"]),
        beats=(Beat(f"With {d} features, stack a column of ones and the features into the design matrix D."),
               Beat("Multiplying D transpose by D gives this square matrix of sums and cross-products.",
                    step="DᵀD: sums of products of columns"),
               Beat(f"Its first entry counts the observations: {fmt(e['XtX'][0][0])}.", step=f"n = {fmt(e['XtX'][0][0])}"),
               Beat("Solving this system once gives every coefficient at the same time.", step="θ = (DᵀD)⁻¹ Dᵀy")),
        panel_title="Matrix form", evidence=("XtX",))
    rows = (("intercept", fmt(e["true_bias"]), fmt(e["bias"])),) + tuple(
        (f"w{j + 1} ({names[j + 1]})", fmt(t), fmt(w)) for j, (t, w) in enumerate(zip(e["true_weights"], e["weights"])))
    table = TableView(
        title="Recovered coefficients", headers=("coefficient", "true", "fitted"), rows=rows,
        beats=(Beat("Compare the fitted coefficients with the values used to generate the data."),
               Beat(f"Noise blurs them slightly; the training mean squared error is {fmt(e['mse'])}.",
                    step=f"MSE = {fmt(e['mse'])}, R² = {fmt(e['r2'])}"),
               Beat("Each weight is the change in prediction per unit of its feature, holding the others fixed.",
                    step="∂ŷ/∂xⱼ = wⱼ")),
        panel_title="Interpreting weights", evidence=("weights", "bias"))
    return Teaching(
        hook="House price depends on size, age and location at once. How do you fit all the slopes together?",
        intuition="Instead of a line, fit a flat plane (or hyperplane) through the cloud; matrix algebra handles every feature at once.",
        steps=(Step("ŷ = b + w₁x₁ + … + w_d x_d = D θ", "Collect the intercept and weights into one vector theta."),
               Step("minimize ‖y − Dθ‖²", "Least squares again: smallest sum of squared residuals."),
               Step("(DᵀD) θ = Dᵀy", "The gradient is zero exactly when the normal equations hold.")),
        visuals=(gram, table),
        takeaway="Multiple regression solves the normal equations; each weight is a partial effect holding other features fixed.",
        misconception=("a weight's size alone shows a feature's importance",
                       "weights depend on feature scale and correlation; standardize before comparing"),
        result_lines=("θ = (" + ", ".join(fmt(v) for v in [e["bias"], *e["weights"]]) + ")",
                      f"training MSE = {fmt(e['mse'])}"),
        practice=(Practice(f"Predict ŷ for x = {_vec(e['query'])}.", fmt(e["query_prediction"]),
                           "Add the intercept to the dot product of weights and features."),),
        application="Pricing models, demand forecasting and every linear baseline with several inputs.")


MULTIPLE_REGRESSION = Capability(
    id="ml.classical_ml.multiple_regression", domain="ai_ml", category=CAT,
    title="Multiple linear regression", summary="Fit several weights at once through the normal equations.",
    objectives=("Write regression in matrix form", "Solve the normal equations", "Interpret weights as partial effects"),
    topics=("Multiple linear regression",),
    params=(p_vector("weights", [1.5, -2.0], -3, 3, 2, 3, "True feature weights (2 or 3 features)"),
            p_float("bias", 0.5, -3, 3, "True intercept"), p_float("noise", 0.4, 0, 3, "Noise standard deviation"),
            p_int("n", 20, 6, 40, "Number of observations"), p_int("seed", 1, 0, 9999, "Random seed")),
    examples=({"weights": [1.5, -2.0], "bias": 0.5, "noise": 0.4, "n": 20, "seed": 1},
              {"weights": [0.5, 1.0, -1.0], "bias": -1.0, "noise": 0.2, "n": 25, "seed": 4},
              {"weights": [2.0, 0.0], "bias": 1.0, "noise": 1.0, "n": 12, "seed": 9}),
    invalid_examples=({"weights": [1.0]}, {"n": 3}),
    assumptions=("Features drawn from a standard normal distribution", "Intercept included"),
    limitations=("Up to three features for a legible matrix",),
    compute=_multi_compute, oracle=_multi_oracle, teach=_multi_teach,
    oracle_method="Exact rational normal-equation solve and Dᵀr = 0",
    result_kind="numerical", difficulty="intermediate", prerequisites=("ml.classical_ml.linear_regression",),
    visual_family="matrix")


# ============================================================================ loss functions


def _loss_compute(p):
    v = np.array(p["values"])
    lo, hi = float(v.min()), float(v.max())
    grid = np.linspace(lo, hi, 121)
    ones = np.ones_like(v)
    curves = {"mse": [M.mse(v, c * ones) for c in grid], "mae": [M.mae(v, c * ones) for c in grid],
              "huber": [M.huber(v, c * ones, p["delta"]) for c in grid]}
    # Huber has no closed-form minimizer: gradient descent on the engine's Huber gradient.
    hub = opt.minimize(lambda th: M.huber(v, th[0] * ones, p["delta"]),
                         lambda th: np.array([float(np.sum(M.huber_grad(v, th[0] * ones, p["delta"])))]),
                         [float(np.median(v))], lr=0.5, steps=400, tol=1e-12)
    arg = {k: float(grid[int(np.argmin(c))]) for k, c in curves.items()}
    return {"values": v, "grid": grid, "curves": curves, "argmin_mse": arg["mse"], "argmin_mae": arg["mae"],
            "huber_min": float(hub.final[0]), "spacing": float(grid[1] - grid[0]),
            "mse_at_min": float(min(curves["mse"])), "mae_at_min": float(min(curves["mae"])),
            "outlier": float(v[int(np.argmax(np.abs(v - np.median(v))))])}


def _loss_oracle(p, e):
    v = sorted(p["values"])
    mean = sum(v) / len(v)
    n = len(v)
    med_lo, med_hi = (v[n // 2], v[n // 2]) if n % 2 else (v[n // 2 - 1], v[n // 2])
    h = e["huber_min"]
    stationarity = sum(min(max(h - y, -p["delta"]), p["delta"]) for y in v) / n
    var = sum((y - mean) ** 2 for y in v) / n
    return [holds("mse_minimizer_is_mean", abs(e["argmin_mse"] - mean) <= e["spacing"],
                  f"grid argmin {e['argmin_mse']:.4g} vs mean {mean:.4g}", "closed form: d/dc mean (c−y)² = 0"),
            holds("mae_minimizer_is_median", med_lo - e["spacing"] <= e["argmin_mae"] <= med_hi + e["spacing"],
                  f"grid argmin {e['argmin_mae']:.4g} vs median interval [{med_lo}, {med_hi}]", "closed form: median"),
            close("huber_stationarity", stationarity, 0.0, tol=1e-6, method="mean clip(c − y, −δ, δ) = 0"),
            close("min_mse_is_variance", e["mse_at_min"], var, tol=1e-3 + e["spacing"] ** 2,
                  method="MSE at the mean = population variance")]


def _loss_teach(p, e):
    g, cv = e["grid"], e["curves"]
    top = max(max(cv["mse"]), max(cv["mae"]), max(cv["huber"]))
    xr = padded_range(list(g), 0.05)
    yr = (-0.08 * top, 1.08 * top)
    sub = _subsample(len(g), 61)
    curve = lambda key, role, label: Curve(key, points=tuple((g[i], cv[key][i]) for i in sub), role=role, label=label)  # noqa: E731
    data = tuple(Marker(f"d{i}", (y, 0.0), role="tertiary") for i, y in enumerate(e["values"]))
    view = PlotView(
        title="Loss of a constant prediction c", x_range=xr, y_range=yr, x_label="prediction c", y_label="average loss",
        markers=data + (Marker("m_mse", (e["argmin_mse"], 0.0), role="primary", label="mean"),
                        Marker("m_mae", (e["argmin_mae"], 0.0), role="secondary", label="median"),
                        Marker("m_hub", (e["huber_min"], 0.0), role="success", label="Huber")),
        curves=(curve("mse", "primary", "MSE"), curve("mae", "secondary", "MAE"), curve("huber", "success", "Huber")),
        beats=(Beat(f"Predict one constant c for these {len(e['values'])} targets; one of them, {fmt(e['outlier'])}, is an outlier.",
                    show=_ids(data)),
               Beat("Mean squared error grows with the square of each miss.", show=("mse",), step="MSE = mean (c − y)²"),
               Beat(f"Its minimum sits at the mean, about {fmt(e['argmin_mse'])}, dragged toward the outlier.",
                    show=("m_mse",), step=f"argmin MSE ≈ {fmt(e['argmin_mse'])}"),
               Beat("Mean absolute error grows only linearly, so one big miss counts less.", show=("mae",),
                    step="MAE = mean |c − y|"),
               Beat(f"Its minimum is the median, about {fmt(e['argmin_mae'])}.", show=("m_mae",),
                    step=f"argmin MAE ≈ {fmt(e['argmin_mae'])}"),
               Beat(f"Huber loss is quadratic near zero and linear beyond delta equals {fmt(p['delta'])}; "
                    f"gradient descent finds its minimum at {fmt(e['huber_min'])}.", show=("huber", "m_hub"),
                    step=f"Huber minimum ≈ {fmt(e['huber_min'])}")),
        panel_title="Same data, three losses", evidence=("curves", "argmin_mse", "argmin_mae", "huber_min"))
    return Teaching(
        hook="One sensor reading is wildly off. Should your model chase it?",
        intuition="A loss function is a price list for mistakes: squaring makes big mistakes very expensive, absolute value charges them fairly.",
        steps=(Step("MSE: mean (ŷ − y)²; gradient 2(ŷ − y)/n", "Squared error punishes large residuals heavily."),
               Step("MAE: mean |ŷ − y|; gradient sign(ŷ − y)/n", "Absolute error weighs every unit of error equally."),
               Step("Huber: ½r² if |r| ≤ δ, else δ(|r| − ½δ)", "Huber blends the two: smooth near zero, robust far away.")),
        visuals=(view,),
        takeaway="The loss decides what 'best' means: MSE targets the mean, MAE the median, Huber a robust compromise.",
        misconception=("MSE is always the right loss for regression",
                       "MSE is outlier-sensitive; MAE or Huber are more robust to rare large errors"),
        result_lines=(f"MSE minimizer = mean ≈ {fmt(e['argmin_mse'])}", f"MAE minimizer = median ≈ {fmt(e['argmin_mae'])}",
                      f"Huber minimizer ≈ {fmt(e['huber_min'])}"),
        practice=(Practice("Which constant minimizes the mean absolute error for these targets?", fmt(e["argmin_mae"]),
                           "The median minimizes the sum of absolute deviations."),
                  Practice("What is the smallest achievable MSE with a constant prediction?", fmt(e["mse_at_min"]),
                           "It equals the population variance of the targets.")),
        application="Robust regression for sensor data, quantile-style objectives and gradient-boosted trees.")


LOSS_FUNCTIONS = Capability(
    id="ml.classical_ml.loss_functions", domain="ai_ml", category=CAT,
    title="Loss functions: MSE, MAE and Huber", summary="Compare how three losses price errors and where each is minimized.",
    objectives=("Define MSE, MAE and Huber loss", "Relate each loss to its minimizer", "Explain outlier sensitivity"),
    topics=("Loss functions", "Mean squared error", "Mean absolute error"),
    params=(p_vector("values", [1.0, 2.0, 2.5, 3.0, 4.0, 12.0], -20, 20, 3, 9, "Target values"),
            p_float("delta", 1.0, 0.2, 5, "Huber threshold δ")),
    examples=({"values": [1.0, 2.0, 2.5, 3.0, 4.0, 12.0], "delta": 1.0},
              {"values": [-2.0, 0.0, 1.0, 1.5, 9.0], "delta": 2.0},
              {"values": [3.0, 3.5, 4.0, 5.0, 5.5, 6.0, -6.0], "delta": 0.5}),
    invalid_examples=({"values": [1.0, 2.0]}, {"delta": 0.0}),
    assumptions=("A single constant prediction for all targets",),
    limitations=("Minimizers of MSE and MAE are located on a 121-point grid", "Huber minimizer found by gradient descent"),
    compute=_loss_compute, oracle=_loss_oracle, teach=_loss_teach,
    oracle_method="Closed forms: mean, median interval, Huber stationarity, population variance",
    result_kind="numerical", difficulty="introductory", visual_family="plot",
    cross_check=lambda p: _spread(p["values"]))


def _spread(values):
    if max(values) - min(values) < 0.5:
        raise ValueError("targets must span at least 0.5 so the loss curves differ")


# ============================================================================ gradient descent


def _gd_data(p):
    d = ds.linear(p["n"], slope=p["slope"], intercept=p["intercept"], noise=0.5, x_range=(-2.0, 2.0), seed=p["seed"])
    return d, M.linear_regression(d.X, d.y)


def _hessian(cf, n):
    return 2.0 * np.asarray(cf["XtX"]) / n


def _gd_check(p):
    d, cf = _gd_data(p)
    lam = float(la.eigen(_hessian(cf, p["n"])).values[0])
    if p["lr"] >= 0.98 * 2.0 / lam:
        raise ValueError(f"learning rate must be below the stability limit 2/λmax = {2.0 / lam:.4g}")


def _gd_compute(p):
    d, cf = _gd_data(p)
    r = M.linear_regression_gd(d.X, d.y, lr=p["lr"], steps=p["steps"], theta0=p["start"])
    tr = r["trace"]
    H = _hessian(cf, p["n"])
    eig = la.eigen(H)
    theta_star = np.array([cf["bias"], float(cf["weights"][0])])
    Hinv = la.pseudoinverse(H)["pinv"]
    gap0 = tr.loss[0] - cf["mse"]
    levels = [gap0, 0.25 * gap0, 0.04 * gap0]
    contours = [cl.covariance_ellipse(theta_star, 0.5 * (Hinv + Hinv.T), radius=math.sqrt(2.0 * g), n_points=60)
                for g in levels if g > 1e-9]
    keep = _subsample(len(tr.params), 31)
    return {"x": d.X[:, 0], "y": d.y, "path": [tr.params[i] for i in keep], "path_steps": keep, "loss": tr.loss,
            "first_steps": tr.params[:4], "last_pair": tr.params[-2:], "theta_star": theta_star,
            "min_loss": cf["mse"], "lambda_max": float(eig.values[0]), "lambda_min": float(eig.values[-1]),
            "lr_limit": 2.0 / float(eig.values[0]), "hessian": H, "contours": contours, "final": tr.final,
            "final_loss": tr.final_loss, "grad0": tr.grad_norm[0], "contraction": float(np.max(np.abs(1 - p["lr"] * eig.values)))}


def _gd_oracle(p, e):
    D = np.column_stack([np.ones(len(e["x"])), e["x"]])
    f = _mse_direct(D, e["y"])
    out = [all_close("minimizer_exact", e["theta_star"], ref.exact_ols(np.array(e["x"])[:, None].tolist(), e["y"]),
                     tol=1e-8, method="exact rational least squares")]
    seq = e["first_steps"] if len(e["first_steps"]) > 1 else []
    replay = [np.array(a) - p["lr"] * ref.central_gradient(f, a) - np.array(b) for a, b in zip(seq, seq[1:])]
    a, b = e["last_pair"] if len(e["last_pair"]) == 2 else (e["final"], e["final"])
    replay.append(np.array(a) - p["lr"] * ref.central_gradient(f, a) - np.array(b) if len(e["last_pair"]) == 2 else np.zeros(2))
    out.append(all_close("updates_follow_gradient", replay, np.zeros((len(replay), 2)), tol=1e-6,
                         method="θ − η·(central-difference gradient)"))
    out.append(holds("loss_non_increasing", ref.is_non_increasing(e["loss"]), "monotone loss for η < 2/λmax",
                     "direct monotonicity"))
    lam = max(z.real for z in lref.characteristic_eigenvalues(e["hessian"]))
    out.append(close("lambda_max_exact", e["lambda_max"], lam, tol=1e-9, method="characteristic polynomial of H"))
    return out


def _gd_teach(p, e):
    path = [tuple(t) for t in e["path"]]
    contour_pts = [tuple(q) for c in e["contours"] for q in c]
    xr, yr = _box(path + contour_pts + [tuple(e["theta_star"])], frac=0.06)
    contours = tuple(Curve(f"level{i}", points=tuple(tuple(q) for q in c), role="tertiary")
                     for i, c in enumerate(e["contours"]))
    mover = Mover("theta", tuple((float(s), q) for s, q in zip(e["path_steps"], path)), role="highlight", label="θ", style="ring")
    n = len(path) - 1
    view = PlotView(
        title="Gradient descent on the MSE bowl", x_range=xr, y_range=yr, x_label="intercept b", y_label="slope w",
        curves=contours, movers=(mover,),
        markers=(Marker("start", path[0], role="secondary", label="start"),
                 Marker("opt", tuple(e["theta_star"]), role="success", label="minimum")),
        beats=(Beat("Every intercept and slope pair has a training error; the ellipses are its contour lines.",
                    show=tuple(c.id for c in contours)),
               Beat(f"We start at {_vec(path[0])}, where the error is {fmt(e['loss'][0])}.", show=("start", "theta"),
                    step=f"L(θ₀) = {fmt(e['loss'][0])}"),
               Beat(f"Each step moves against the gradient, scaled by the learning rate {fmt(p['lr'])}.",
                    step="θ ← θ − η ∇L(θ)"),
               Beat(f"Watch {p['steps']} steps slide downhill across the contours.", animate=("theta", 0, n)),
               Beat(f"The path ends with error {fmt(e['final_loss'])}; the true minimum is {fmt(e['min_loss'])}.",
                    show=("opt",), step=f"L* = {fmt(e['min_loss'])}"),
               Beat(f"The bowl's steepest curvature is {fmt(e['lambda_max'])}, so any learning rate below "
                    f"{fmt(e['lr_limit'])} is stable here.", step=f"stable iff η < 2/λmax = {fmt(e['lr_limit'])}")),
        panel_title="Descending the loss", evidence=("path", "loss", "theta_star"))
    steps_idx = list(range(len(e["loss"])))
    loss_sub = _subsample(len(steps_idx), 61)
    lv = PlotView(
        title="Training loss per step", x_range=padded_range([0.0, float(len(e["loss"]) - 1)], 0.04),
        y_range=padded_range([e["min_loss"], max(e["loss"])], 0.08), x_label="step", y_label="MSE",
        curves=(Curve("loss", points=tuple((float(i), e["loss"][i]) for i in loss_sub), role="primary"),),
        beats=(Beat("Plot the error after every step: it falls quickly, then flattens near the minimum.", show=("loss",)),
               Beat(f"Per step the remaining error shrinks by at most a factor {fmt(e['contraction'])} in each direction.",
                    step=f"max |1 − η λ| = {fmt(e['contraction'])}")),
        panel_title="Convergence", evidence=("loss",))
    one = e["first_steps"][1] if len(e["first_steps"]) > 1 else e["first_steps"][0]
    return Teaching(
        hook="No formula in hand, only a slope under your feet: can you still find the bottom of the valley?",
        intuition="Stand on the loss surface, feel which way is downhill, take a small step, and repeat.",
        steps=(Step("L(b, w) = mean (b + w·x − y)²", "The training error of a line is a quadratic bowl in its two parameters."),
               Step("∇L = (2/n) Dᵀ(Dθ − y)", "The gradient points uphill; its size shows how steep it is."),
               Step("θ ← θ − η ∇L(θ)", "Step against the gradient, scaled by the learning rate eta."),
               Step("converges iff 0 < η < 2/λmax(H)", "Too large a step overshoots the bowl and diverges.")),
        visuals=(view, lv),
        takeaway="Gradient descent repeatedly steps downhill; on a quadratic loss it converges whenever η is below 2/λmax.",
        misconception=("a bigger learning rate always trains faster",
                       "beyond 2/λmax the iterates overshoot and blow up"),
        result_lines=(f"final MSE = {fmt(e['final_loss'])} (min {fmt(e['min_loss'])})",
                      f"stability limit: η below {fmt(e['lr_limit'])}"),
        practice=(Practice(f"From θ₀ = {_vec(e['first_steps'][0])} with η = {fmt(p['lr'])}, where is θ₁?", _vec(one),
                           "Subtract eta times the gradient at the start."),
                  Practice("What is the largest stable learning rate for this bowl?", fmt(e["lr_limit"]),
                           "Two divided by the largest Hessian eigenvalue.")),
        formal_note="For the quadratic loss the error evolves as θ_k − θ* = (I − ηH)^k (θ₀ − θ*).",
        application="The same update trains every neural network, with stochastic gradients and adaptive step sizes.")


GRADIENT_DESCENT = Capability(
    id="ml.classical_ml.gradient_descent", domain="ai_ml", category=CAT,
    title="Gradient descent on a quadratic loss",
    summary="Train a line by gradient descent and watch the parameters slide down the MSE bowl.",
    objectives=("Explain gradient updates", "Interpret a loss curve", "Relate the learning rate to curvature"),
    topics=("Gradient descent",),
    params=(p_float("lr", 0.15, 0.005, 2.0, "Learning rate η"), p_int("steps", 25, 3, 200, "Number of updates"),
            p_vector("start", [-2.0, -1.5], -5, 5, 2, 2, "Starting (intercept, slope)"),
            p_float("slope", 1.2, -3, 3, "True slope"), p_float("intercept", 0.5, -3, 3, "True intercept"),
            p_int("n", 12, 4, 30, "Number of observations"), p_int("seed", 2, 0, 9999, "Random seed")),
    examples=({"lr": 0.15, "steps": 25, "start": [-2.0, -1.5], "slope": 1.2, "intercept": 0.5, "n": 12, "seed": 2},
              {"lr": 0.05, "steps": 60, "start": [2.0, 3.0], "slope": -0.8, "intercept": 1.0, "n": 15, "seed": 5},
              {"lr": 0.3, "steps": 15, "start": [0.0, -3.0], "slope": 2.0, "intercept": -1.0, "n": 10, "seed": 8}),
    invalid_examples=({"lr": 1.9, "steps": 10}, {"steps": 0}, {"start": [1.0]}),
    assumptions=("Mean squared error of a one-feature linear model", "Constant learning rate below 2/λmax"),
    limitations=("A convex quadratic loss; neural-network losses are not convex",
                 "Learning rates at or above the stability limit are rejected"),
    compute=_gd_compute, oracle=_gd_oracle, teach=_gd_teach,
    oracle_method="Exact least-squares minimizer, finite-difference replay of updates, exact Hessian eigenvalue",
    result_kind="numerical", difficulty="introductory", prerequisites=("ml.classical_ml.linear_regression",),
    cross_check=_gd_check, visual_family="optimization_path")


# ============================================================================ stochastic and mini-batch


def _sgd_compute(p):
    d = ds.linear(p["n"], slope=p["slope"], intercept=0.5, noise=0.5, x_range=(-2.0, 2.0), seed=p["seed"])
    full = M.linear_regression_gd(d.X, d.y, lr=p["lr"], steps=p["epochs"], theta0=p["start"])
    mb = M.linear_regression_gd(d.X, d.y, lr=p["lr"], steps=p["epochs"], theta0=p["start"], batch_size=p["batch_size"],
                                seed=p["seed"])
    ft, mt, cf = full["trace"], mb["trace"], full["closed_form"]
    keep = _subsample(len(mt.params), 40)
    per_epoch = -(-p["n"] // p["batch_size"])
    epoch_ends = [mt.loss[k * per_epoch] for k in range(p["epochs"] + 1)]
    return {"x": d.X[:, 0], "y": d.y, "full_path": ft.params, "full_loss": ft.loss, "mb_path": [mt.params[i] for i in keep],
            "mb_steps": keep, "mb_loss_epochs": epoch_ends, "updates": mt.steps, "per_epoch": per_epoch,
            "first_batches": mt.batches[:3], "mb_first": mt.params[:4], "theta_star": [cf["bias"], float(cf["weights"][0])],
            "min_loss": cf["mse"], "full_final_loss": ft.final_loss, "mb_final_loss": mt.final_loss,
            "batch_loss_first": mt.batch_loss[:3]}


def _sgd_oracle(p, e):
    D = np.column_stack([np.ones(len(e["x"])), e["x"]])
    y = np.array(e["y"])
    replay = []
    for a, b, idx in zip(e["mb_first"], e["mb_first"][1:], e["first_batches"]):
        f = _mse_direct(D[idx], y[idx])
        replay.append(np.array(a) - p["lr"] * ref.central_gradient(f, a) - np.array(b))
    exact = ref.exact_ols(np.array(e["x"])[:, None].tolist(), e["y"])
    return [all_close("minibatch_updates_use_batch_gradient", replay, np.zeros((len(replay), 2)), tol=1e-6,
                      method="replay with central-difference gradient of the batch MSE"),
            holds("update_count", e["updates"] == p["epochs"] * -(-p["n"] // p["batch_size"]),
                  f"{e['updates']} updates", "epochs × ⌈n / batch⌉"),
            holds("full_batch_monotone", ref.is_non_increasing(e["full_loss"]), "full-batch loss never rises",
                  "direct monotonicity"),
            holds("losses_above_optimum", min(e["full_final_loss"], e["mb_final_loss"]) >= _mse_direct(D, y)(np.array(exact)) - 1e-9,
                  "no run beats the exact least-squares loss", "exact optimum bound")]


def _sgd_check(p):
    if p["batch_size"] > p["n"]:
        raise ValueError("batch size cannot exceed the number of observations")


def _sgd_teach(p, e):
    fp, mp = [tuple(t) for t in e["full_path"]], [tuple(t) for t in e["mb_path"]]
    xr, yr = _box(fp + mp + [tuple(e["theta_star"])], frac=0.1)
    full = Mover("full", tuple((float(i), q) for i, q in enumerate(fp)), role="primary", label="full batch")
    mini = Mover("mini", tuple((float(s), q) for s, q in zip(e["mb_steps"], mp)), role="secondary", label=f"batch {p['batch_size']}")
    view = PlotView(
        title="Full batch versus mini-batch paths", x_range=xr, y_range=yr, x_label="intercept b", y_label="slope w",
        movers=(full, mini), markers=(Marker("opt", tuple(e["theta_star"]), role="success", label="minimum"),),
        curves=(Curve("full_trail", points=tuple(fp), role="tertiary"),),
        beats=(Beat(f"Both runs start from {_vec(fp[0])} on the same {p['n']} points, with learning rate {fmt(p['lr'])}.",
                    show=("full", "mini", "opt")),
               Beat(f"Full-batch descent uses every point for each step: {p['epochs']} steps for {p['epochs']} passes.",
                    animate=("full", 0, len(fp) - 1), show=("full_trail",), step="g = ∇ mean over all n"),
               Beat(f"Mini-batch descent uses {p['batch_size']} points per step: {e['per_epoch']} noisy steps per pass, "
                    f"{e['updates']} in total.", animate=("mini", 0, len(mp) - 1),
                    step=f"g ≈ ∇ mean over a batch of {p['batch_size']}"),
               Beat(f"After the same {p['epochs']} passes the errors are {fmt(e['full_final_loss'])} and "
                    f"{fmt(e['mb_final_loss'])}; the minimum is {fmt(e['min_loss'])}.",
                    step=f"MSE: full {fmt(e['full_final_loss'])}, mini {fmt(e['mb_final_loss'])}")),
        panel_title="Same data, different gradients", evidence=("full_path", "mb_path"))
    ep = e["mb_loss_epochs"]
    bars = BarsView(
        title="Full-data error at the end of each pass (mini-batch run)", values=tuple(ep[: 16]),
        labels=tuple(f"pass {i}" for i in range(min(16, len(ep)))),
        beats=(Beat("Each bar is the training error after a whole pass through the data."),
               Beat("The noise in each step averages out over a pass, so the error still trends down.",
                    step=f"pass 0: {fmt(ep[0])} → pass {min(15, len(ep) - 1)}: {fmt(ep[min(15, len(ep) - 1)])}")),
        panel_title="Progress per pass", evidence=("mb_loss_epochs",))
    return Teaching(
        hook="With a billion training examples, can you afford to look at all of them before every step?",
        intuition="Ask a small random poll instead of the whole country: the answer is noisy but cheap, so you can ask far more often.",
        steps=(Step("full: g = (1/n) Σᵢ ∇ℓᵢ(θ)", "Full-batch descent averages the gradient over every example."),
               Step("mini-batch: g = (1/|B|) Σ_{i∈B} ∇ℓᵢ(θ)", "A random batch gives an unbiased but noisy estimate."),
               Step("batch size 1 = stochastic gradient descent", "One example per step is classic SGD."),
               Step("steps per pass = ⌈n / |B|⌉", "Smaller batches mean more, cheaper updates per pass.")),
        visuals=(view, bars),
        takeaway="Mini-batch gradients trade exactness for many more updates per pass; their noise averages out over time.",
        misconception=("stochastic gradients are wrong because they are noisy",
                       "they are unbiased estimates; with a small enough step size the noise averages out"),
        result_lines=(f"{e['updates']} mini-batch updates vs {p['epochs']} full-batch updates",
                      f"final MSE: full {fmt(e['full_final_loss'])}, mini-batch {fmt(e['mb_final_loss'])}"),
        practice=(Practice(f"With {p['n']} examples and batch size {p['batch_size']}, how many updates per pass?",
                           str(e["per_epoch"]), "Divide and round up."),),
        formal_note="With a constant step size SGD hovers in a noise ball around θ*; decaying steps give convergence.",
        application="Every large model is trained with mini-batch gradients on GPUs.")


MINIBATCH_SGD = Capability(
    id="ml.classical_ml.stochastic_minibatch_gd", domain="ai_ml", category=CAT,
    title="Stochastic and mini-batch gradient descent",
    summary="Compare full-batch descent with noisy mini-batch steps on the same regression.",
    objectives=("Estimate gradients from mini-batches", "Count updates per pass", "Explain gradient noise"),
    topics=("Stochastic gradient descent", "Mini-batch gradient descent"),
    params=(p_int("batch_size", 4, 1, 30, "Mini-batch size (1 = SGD)"), p_float("lr", 0.05, 0.005, 0.15, "Learning rate"),
            p_int("epochs", 8, 1, 40, "Passes through the data"), p_vector("start", [-2.0, -1.5], -5, 5, 2, 2, "Start (b, w)"),
            p_float("slope", 1.2, -3, 3, "True slope"), p_int("n", 16, 4, 30, "Number of observations"),
            p_int("seed", 4, 0, 9999, "Random seed (data and batch order)")),
    examples=({"batch_size": 4, "lr": 0.05, "epochs": 8, "start": [-2.0, -1.5], "slope": 1.2, "n": 16, "seed": 4},
              {"batch_size": 1, "lr": 0.03, "epochs": 5, "start": [2.0, 2.0], "slope": -1.0, "n": 12, "seed": 1},
              {"batch_size": 8, "lr": 0.1, "epochs": 12, "start": [0.0, -3.0], "slope": 2.0, "n": 24, "seed": 6}),
    invalid_examples=({"batch_size": 20, "n": 10}, {"lr": 0.5}),
    assumptions=("Mean squared error of a one-feature line", "Seeded random batch order without replacement per pass"),
    limitations=("Constant learning rate; no momentum",),
    compute=_sgd_compute, oracle=_sgd_oracle, teach=_sgd_teach,
    oracle_method="Replay of the first mini-batch updates with finite-difference batch gradients; exact optimum bound",
    result_kind="numerical", difficulty="intermediate", prerequisites=("ml.classical_ml.gradient_descent",),
    cross_check=_sgd_check, visual_family="optimization_path")


# ============================================================================ polynomial regression and overfitting


def _poly_compute(p):
    tr = ds.polynomial(p["n_train"], p["coefficients"], noise=p["noise"], seed=p["seed"])
    te = ds.polynomial(40, p["coefficients"], noise=p["noise"], seed=p["seed"] + 1)
    degrees = list(range(1, p["max_degree"] + 1))
    sw = M.degree_sweep(tr.X[:, 0], tr.y, te.X[:, 0], te.y, degrees)
    grid = np.linspace(-1.0, 1.0, 61)
    show = sorted({1, sw["best_degree"], p["max_degree"]})
    fits = {str(dg): M.polynomial_eval(sw["coefficients"][dg - 1], grid) for dg in show}
    return {"x_train": tr.X[:, 0], "y_train": tr.y, "x_test": te.X[:, 0], "y_test": te.y, "degrees": degrees,
            "train_mse": sw["train_mse"], "test_mse": sw["test_mse"], "best_degree": sw["best_degree"],
            "coefficients": sw["coefficients"], "grid": grid, "fits": fits, "shown": show,
            "truth": M.polynomial_eval(p["coefficients"], grid)}


def _poly_oracle(p, e):
    xt, yt = np.array(e["x_train"]), np.array(e["y_train"])
    out = []
    for dg, c in zip(e["degrees"], e["coefficients"]):
        ref_c = np.polynomial.polynomial.polyfit(xt, yt, dg)
        out.append(all_close(f"coefficients_degree_{dg}", c, ref_c, tol=1e-6, method="numpy polyfit (independent lstsq)"))
    out.append(all_close("degree_2_exact", e["coefficients"][1] if len(e["coefficients"]) > 1 else e["coefficients"][0],
                         ref.exact_ols(np.column_stack([xt, xt ** 2]).tolist(), yt.tolist()) if len(e["coefficients"]) > 1
                         else ref.exact_ols(xt[:, None].tolist(), yt.tolist()), tol=1e-7, method="exact rational OLS"))
    out.append(holds("train_error_non_increasing", ref.is_non_increasing(e["train_mse"], tol=1e-7),
                     "nested models never fit training data worse", "invariant of nested least squares"))
    xs, ys = np.array(e["x_test"]), np.array(e["y_test"])
    test = [float(np.mean((np.polynomial.polynomial.polyval(xs, c) - ys) ** 2)) for c in e["coefficients"]]
    out.append(all_close("test_mse_recomputed", e["test_mse"], test, tol=1e-9, method="direct evaluation on test points"))
    return out


def _poly_teach(p, e):
    g = e["grid"]
    yvals = list(e["y_train"]) + list(e["truth"]) + [v for f in e["fits"].values() for v in f]
    xr = (-1.1, 1.1)
    lo, hi = min(yvals), max(yvals)
    yr = padded_range([lo, hi], 0.08)
    roles = {1: "secondary", e["best_degree"]: "success", p["max_degree"]: "danger"}
    curves = tuple(Curve(f"deg{dg}", points=tuple(zip(g, e["fits"][str(dg)])), role=roles.get(dg, "primary"),
                         label=f"degree {dg}") for dg in e["shown"])
    pts = tuple(Marker(f"tr{i}", (a, b), role="primary") for i, (a, b) in enumerate(zip(e["x_train"], e["y_train"])))
    beats = [Beat(f"Here are {len(pts)} noisy training points from a smooth curve.", show=_ids(pts))]
    for dg in e["shown"]:
        i = dg - 1
        if dg == 1:
            say = f"A straight line underfits: training error {fmt(e['train_mse'][i])}, test error {fmt(e['test_mse'][i])}."
        elif dg == e["best_degree"]:
            say = f"Degree {dg} gives the lowest test error, {fmt(e['test_mse'][i])}."
        else:
            say = (f"Degree {dg} bends to chase the noise: training error drops to {fmt(e['train_mse'][i])} "
                   f"but test error is {fmt(e['test_mse'][i])}.")
        beats.append(Beat(say, show=(f"deg{dg}",), step=f"degree {dg}: train {fmt(e['train_mse'][i])}, test {fmt(e['test_mse'][i])}"))
    view = PlotView(title="Fitting polynomials of increasing degree", x_range=xr, y_range=yr, x_label="x", y_label="y",
                    markers=pts, curves=curves, beats=tuple(beats), panel_title="Train vs test error",
                    evidence=("fits", "train_mse", "test_mse"))
    labels = tuple(f"d{dg}" for dg in e["degrees"])
    best_i = e["best_degree"] - 1
    bars = BarsView(
        title="Mean squared error by degree", values=tuple(e["train_mse"]), labels=labels,
        frames=((0.0, tuple(e["train_mse"]), ()), (1.0, tuple(e["test_mse"]), (best_i,))),
        beats=(Beat("Training error by degree keeps falling: more flexible models always fit the training set better.",
                    step="train MSE ↓ with degree"),
               Beat("Now switch to error on fresh test points: it falls, then rises again.", animate=("bars", 0, 1),
                    step=f"best test MSE at degree {e['best_degree']}"),
               Beat("Left of the minimum the model underfits; right of it, it overfits.")),
        panel_title="Under- and overfitting", evidence=("train_mse", "test_mse"))
    return Teaching(
        hook="A model that fits every training point perfectly can still be the worst predictor. How?",
        intuition="Too stiff a ruler misses the shape; too floppy a wire traces every speck of noise. Generalization lives in between.",
        steps=(Step("ŷ = c₀ + c₁x + … + c_d x^d", "Polynomial regression is linear regression on powers of x."),
               Step("train MSE never increases with d", "A higher degree contains every lower-degree fit."),
               Step("test MSE: down (underfit), then up (overfit)", "Held-out error reveals when extra flexibility fits noise.")),
        visuals=(view, bars),
        takeaway="Choose model complexity by held-out error, not training error: too simple underfits, too flexible overfits.",
        misconception=("the model with the lowest training error is the best model",
                       "training error always favors complexity; only held-out error shows generalization"),
        result_lines=(f"best degree by test error: {e['best_degree']}",
                      f"degree {p['max_degree']}: train {fmt(e['train_mse'][-1])}, test {fmt(e['test_mse'][-1])}"),
        practice=(Practice("Which degree has the lowest test error?", str(e["best_degree"]), "Read the minimum of the test bars."),),
        application="Choosing tree depth, network size or polynomial order in any predictive model.")


POLYNOMIAL_OVERFITTING = Capability(
    id="ml.classical_ml.polynomial_overfitting", domain="ai_ml", category=CAT,
    title="Polynomial regression, underfitting and overfitting",
    summary="Sweep polynomial degree and compare training and test error.",
    objectives=("Fit polynomial regression", "Diagnose underfitting and overfitting from train/test error"),
    topics=("Polynomial regression", "Overfitting and underfitting"),
    params=(p_vector("coefficients", [0.0, 1.0, 0.0, -1.5], -3, 3, 2, 4, "True polynomial coefficients c₀..c₃"),
            p_float("noise", 0.15, 0.02, 0.6, "Noise standard deviation"),
            p_int("n_train", 12, 8, 30, "Training points"), p_int("max_degree", 8, 3, 9, "Highest degree tried"),
            p_int("seed", 5, 0, 9999, "Random seed")),
    examples=({"coefficients": [0.0, 1.0, 0.0, -1.5], "noise": 0.15, "n_train": 12, "max_degree": 8, "seed": 5},
              {"coefficients": [0.5, -1.0, 2.0], "noise": 0.2, "n_train": 15, "max_degree": 7, "seed": 2},
              {"coefficients": [1.0, 0.5, -2.0, 1.0], "noise": 0.1, "n_train": 10, "max_degree": 8, "seed": 9}),
    invalid_examples=({"max_degree": 12}, {"n_train": 8, "max_degree": 9}),
    assumptions=("Inputs uniform on [−1, 1]", "Independent 40-point test set from the same curve"),
    limitations=("One held-out set, not cross-validation",),
    compute=_poly_compute, oracle=_poly_oracle, teach=_poly_teach,
    oracle_method="numpy polyfit per degree, exact rational OLS for degree 2, nested-model monotonicity, direct test MSE",
    result_kind="numerical", difficulty="intermediate", prerequisites=("ml.classical_ml.linear_regression",),
    cross_check=lambda p: _poly_check(p), visual_family="plot")


def _poly_check(p):
    if p["n_train"] <= p["max_degree"] + 1:
        raise ValueError("need more training points than the highest degree plus one")


# ============================================================================ bias-variance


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


CAPABILITIES = (
    LINEAR_REGRESSION, MULTIPLE_REGRESSION, LOSS_FUNCTIONS, GRADIENT_DESCENT, MINIBATCH_SGD,
    POLYNOMIAL_OVERFITTING, BIAS_VARIANCE, LOGISTIC_REGRESSION,
    REGULARIZATION, KNN, DECISION_TREE, RANDOM_FOREST, BOOSTING, SVM, KERNEL_METHODS,
    NAIVE_BAYES, CROSS_VALIDATION, CLASSIFICATION_METRICS, ROC_AUC,
)

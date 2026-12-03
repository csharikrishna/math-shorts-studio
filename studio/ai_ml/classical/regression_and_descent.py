"""OLS regression, loss curves, gradient descent, mini-batch SGD, and overfitting."""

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
    p_float,
    p_int,
    p_vector,
)
from studio.advanced.visuals import (
    BarsView,
    Beat,
    Curve,
    Marker,
    MatrixView,
    Mover,
    PlotView,
    Segment,
    TableView,
    padded_range,
)
from studio.mathcore import linalg as la
from studio.mathcore import optimize as opt
from studio.mathcore.ml import cluster as cl
from studio.mathcore.ml import datasets as ds
from studio.mathcore.ml import models as M
from studio.mathcore.reference import linalg_ref as lref
from studio.mathcore.reference import ml_ref as ref
from studio.ai_ml.classical.common import (
    CAT,
    _vec,
    _box,
    _ids,
    _subsample,
    _mse_direct,
)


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

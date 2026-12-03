"""Autoencoders, VAEs, GAN minimax game, and GAN training trajectories."""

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
)
from studio.advanced.visuals import (
    Beat,
    Curve,
    Marker,
    Mover,
    PlotView,
    Segment,
    TableView,
    padded_range,
)
from studio.mathcore.ml import generative as gn
from studio.mathcore.reference import ml_seq_ref as ref
from studio.ai_ml.generative.common import (
    CAT,
    TOY,
    _pt,
    _sub,
    _pdf_expr,
    _normal_logpdf,
    _line_data,
)


def _ae_compute(p):
    X = _line_data(p["seed"], p["n_points"], p["angle_deg"], p["noise"])
    ae = gn.linear_autoencoder(X, 1)
    tr = gn.train_tiny_autoencoder(X, 1, epochs=p["epochs"], learning_rate=p["learning_rate"], seed=p["seed"])
    z = ae["latent"][:, 0]
    i_lo, i_hi = int(np.argmin(z)), int(np.argmax(z))
    li = gn.latent_interpolation([z[i_lo]], [z[i_hi]], 8, decoder=ae["components"].T, offset=ae["mean"])
    hist = tr["loss_history"]
    idx = _sub(hist, 40)
    n = X.shape[0]
    return {"data": X, "mean": ae["mean"], "direction": ae["components"][:, 0], "latent": z,
            "reconstruction": ae["reconstruction"], "squared_error": ae["squared_error"],
            "eigenvalues": ae["eigenvalues"], "discarded_energy": ae["discarded_energy"],
            "pca_mean_loss": ae["squared_error"] / n, "trained_initial_loss": hist[0], "trained_final_loss": tr["final_loss"],
            "loss_curve": [[float(i), float(hist[i])] for i in idx],
            "interp_t": li["t"], "interp_latent": li["latents"][:, 0], "interp_decoded": li["decoded"],
            "z_low": z[i_lo], "z_high": z[i_hi], "idx_low": i_lo, "idx_high": i_hi,
            "energy_kept_pct": 100 * ae["eigenvalues"][0] / float(np.sum(ae["eigenvalues"]))}


def _ae_oracle(p, e):
    X = np.array(e["data"])
    Xc = X - X.mean(axis=0)
    ev = np.sort(np.linalg.eigvalsh(Xc.T @ Xc))[::-1]
    v = np.array(e["direction"])
    resid = X - np.array(e["reconstruction"])
    dec = np.array(e["interp_decoded"]) - np.array(e["mean"])
    perp = np.array([-v[1], v[0]])
    return [close("pca_error_is_discarded_eigenvalue", e["squared_error"], float(ev[1]), tol=1e-8,
                  method="eigenvalues of the scatter matrix (numpy eigvalsh)"),
            all_close("residual_orthogonal_to_code_axis", resid @ v, np.zeros(len(X)), tol=1e-9,
                      method="reconstruction error is perpendicular to the latent direction"),
            all_close("decoded_interpolation_on_latent_line", dec @ perp, np.zeros(len(dec)), tol=1e-9,
                      method="decoded latents stay on the 1D decoder line"),
            holds("pca_is_lower_bound", e["trained_final_loss"] >= e["pca_mean_loss"] - 1e-9,
                  f"trained {e['trained_final_loss']:.6g} >= optimal {e['pca_mean_loss']:.6g}", "Eckart-Young optimality"),
            holds("training_approaches_optimum", e["trained_final_loss"] <= 1.1 * e["pca_mean_loss"] + 0.02,
                  f"trained {e['trained_final_loss']:.6g} vs optimal {e['pca_mean_loss']:.6g}", "convergence bound")]


def _ae_teach(p, e):
    X, R = e["data"], e["reconstruction"]
    n = len(X)
    allpts = [c for q in list(X) + list(R) for c in q]
    lim = padded_range(allpts)
    v, m = e["direction"], e["mean"]
    span = max(abs(lim[0]), abs(lim[1]))
    a = (m[0] - 0.9 * span * v[0], m[1] - 0.9 * span * v[1])
    b = (m[0] + 0.9 * span * v[0], m[1] + 0.9 * span * v[1])
    lim = padded_range(allpts + [a[0], a[1], b[0], b[1]])
    markers = tuple(Marker(f"x{i}", tuple(X[i]), role="primary") for i in range(n))
    drops = tuple(Segment(f"d{i}", tuple(X[i]), tuple(R[i]), role="tertiary", arrow=False, dashed=True) for i in range(n))
    mover = Mover("walk", tuple((float(t), tuple(xy)) for t, xy in zip(e["interp_t"], e["interp_decoded"])),
                  role="highlight", label="decode(z)")
    view = PlotView(
        title="Squeezing 2D points through a 1D code", x_range=lim, y_range=lim, equal_aspect=True,
        markers=markers, segments=(Segment("axis", a, b, role="secondary", arrow=False, label="latent axis"),) + drops,
        movers=(mover,),
        beats=(Beat(f"Here are {n} points in the plane. The encoder may keep only one number per point.",
                    show=tuple(mk.id for mk in markers)),
               Beat("The best linear code is the coordinate along the principal direction.", show=("axis",),
                    step=f"direction = {_pt(v)}"),
               Beat(f"Decoding drops each point onto that line; the total squared error is {fmt(e['squared_error'])}.",
                    show=tuple(d.id for d in drops), step=f"Σ‖x − x̂‖² = {fmt(e['squared_error'])}"),
               Beat(f"The line keeps {fmt(e['energy_kept_pct'], 3)} percent of the spread: that is the latent space.",
                    step=f"kept energy = {fmt(e['energy_kept_pct'], 3)}%"),
               Beat(f"Walk the code from {fmt(e['z_low'], 3)} to {fmt(e['z_high'], 3)}: every decoded point slides along the line.",
                    show=("walk",), animate=("walk", 0, len(e["interp_t"]) - 1), step="decode((1−t)z₁ + t z₂)")),
        panel_title="Linear autoencoder", evidence=("reconstruction", "squared_error"))
    curve = e["loss_curve"]
    xs, ys = [c[0] for c in curve], [c[1] for c in curve] + [e["pca_mean_loss"]]
    lr = (0.0, float(xs[-1]) + 1.0)
    yr = padded_range(ys)
    loss = PlotView(
        title="Gradient descent finds the same code", x_range=lr, y_range=yr, x_label="epoch", y_label="mean loss",
        curves=(Curve("loss", points=tuple(tuple(c) for c in curve), role="primary", label="training loss"),),
        segments=(Segment("floor", (lr[0], e["pca_mean_loss"]), (lr[1], e["pca_mean_loss"]), role="highlight",
                          arrow=False, dashed=True, label="PCA optimum"),),
        movers=(Mover("iter", tuple((c[0], tuple(c)) for c in curve), role="secondary"),),
        beats=(Beat(f"Now train a tiny encoder and decoder from random weights; the loss starts at {fmt(e['trained_initial_loss'])}.",
                    show=("loss", "iter")),
               Beat(f"After {p['epochs']} epochs it reaches {fmt(e['trained_final_loss'])}.",
                    animate=("iter", 0, len(curve) - 1)),
               Beat(f"It cannot beat the dashed floor, {fmt(e['pca_mean_loss'])}, the error of the principal-axis code.",
                    show=("floor",))),
        evidence=("loss_curve", "pca_mean_loss"))
    return Teaching(
        hook="Can a network learn to describe each point with fewer numbers than it started with?",
        intuition="An autoencoder is a bottleneck: squeeze, then rebuild. What survives the squeeze is the direction of greatest spread.",
        steps=(Step("z = encode(x),  x̂ = decode(z)", "Encoder compresses, decoder rebuilds."),
               Step("minimize Σ ‖x − x̂‖² over both maps", "Training minimizes reconstruction error."),
               Step("linear case: z = (x − μ)·v₁,  x̂ = μ + z v₁", "For linear maps the optimum is the principal direction."),
               Step("error = sum of discarded eigenvalues", "What is thrown away is exactly the unexplained variance.")),
        visuals=(view, loss),
        takeaway="A linear autoencoder learns the principal subspace; its latent space is the coordinate along it.",
        misconception=("an autoencoder memorizes its training points",
                       "a narrow bottleneck forces it to keep only the dominant structure and discard the rest"),
        result_lines=(f"reconstruction error = {fmt(e['squared_error'])}", f"kept energy = {fmt(e['energy_kept_pct'], 3)}%"),
        practice=(Practice("What total squared error does the best one-number code leave?", fmt(e["squared_error"]),
                           "It equals the smaller eigenvalue of the scatter matrix."),),
        formal_note="Eckart–Young: the rank-k truncated SVD minimizes Frobenius reconstruction error among rank-k maps.",
        application="Compression, denoising and the latent spaces that VAEs and latent diffusion models build on.")


AUTOENCODER = Capability(
    id="ml.generative_ai.autoencoder_latent", domain="ai_ml", category=CAT,
    title="Autoencoders and latent spaces",
    summary="Compress 2D points to a 1D code, compare training with the PCA optimum, and walk the latent line.",
    objectives=("Describe the encoder-bottleneck-decoder structure", "Relate linear autoencoders to PCA",
                "Interpolate in latent space and decode"),
    topics=("Autoencoders", "Latent spaces"),
    params=(p_int("seed", 3, 0, 999, "Random seed for the data and initial weights"),
            p_int("n_points", 10, 6, 14, "Number of data points"),
            p_float("angle_deg", 30.0, -80.0, 80.0, "Direction of the data cloud", "degrees"),
            p_float("noise", 0.25, 0.05, 0.6, "Spread perpendicular to the main direction"),
            p_int("epochs", 300, 50, 800, "Gradient-descent epochs for the tiny autoencoder"),
            p_float("learning_rate", 0.05, 0.01, 0.1, "Learning rate")),
    examples=({"seed": 3, "n_points": 10, "angle_deg": 30.0, "noise": 0.25, "epochs": 300, "learning_rate": 0.05},
              {"seed": 7, "n_points": 12, "angle_deg": -45.0, "noise": 0.4, "epochs": 500, "learning_rate": 0.05},
              {"seed": 11, "n_points": 8, "angle_deg": 70.0, "noise": 0.1, "epochs": 400, "learning_rate": 0.08}),
    invalid_examples=({"n_points": 40}, {"learning_rate": 0.5}),
    assumptions=("Linear encoder and decoder with a 1D code", "Points in the plane"),
    limitations=(TOY, "Nonlinear autoencoders can learn curved manifolds; this lesson shows the linear case only"),
    compute=_ae_compute, oracle=_ae_oracle, teach=_ae_teach,
    oracle_method="Scatter-matrix eigenvalues (numpy eigvalsh), residual orthogonality, Eckart-Young lower bound",
    result_kind="numerical", difficulty="introductory", visual_family="plot", tags=("autoencoder", "pca", "latent"))


# ============================================================================ VAE


def _vae_compute(p):
    x, a, s2, mq, vq = p["x"], p["a"], p["noise_var"], p["mu_q"], p["var_q"]
    r = gn.linear_gaussian_elbo(x, mq, vq, a=a, noise_var=s2, mc_samples=4000, seed=p["seed"])
    pm, pv = r["posterior_mean"], r["posterior_variance"]
    rp = gn.reparameterize([mq], [math.log(vq)], seed=p["seed"])
    span = max(abs(mq), abs(pm)) + 2.0
    grid = np.linspace(-span, span, 41)
    elbo_q = [gn.linear_gaussian_elbo(x, float(m), vq, a=a, noise_var=s2)["elbo"] for m in grid]
    elbo_post = [gn.linear_gaussian_elbo(x, float(m), pv, a=a, noise_var=s2)["elbo"] for m in grid]
    path = [gn.linear_gaussian_elbo(x, mq + t * (pm - mq), vq + t * (pv - vq), a=a, noise_var=s2)
            for t in np.linspace(0, 1, 9)]
    return {**{k: r[k] for k in ("expected_log_likelihood", "kl", "elbo", "log_evidence", "gap", "posterior_mean",
                                  "posterior_variance", "kl_to_posterior", "elbo_monte_carlo")},
            "eps": rp["eps"][0], "sigma": rp["sigma"][0], "z": rp["z"][0],
            "grid": grid, "elbo_q": elbo_q, "elbo_post": elbo_post,
            "path_mu": [mq + t * (pm - mq) for t in np.linspace(0, 1, 9)], "path_elbo": [q["elbo"] for q in path]}


def _vae_oracle(p, e):
    x, a, s2, mq, vq = p["x"], p["a"], p["noise_var"], p["mu_q"], p["var_q"]
    # completing the square: p(z|x) ∝ N(z;0,1) N(x; a z, s2)
    pv = s2 / (a * a + s2)
    pm = a * x / (a * a + s2)
    kl_post = 0.5 * (math.log(pv / vq) + (vq + (mq - pm) ** 2) / pv - 1)
    log_px = _normal_logpdf(x, 0.0, a * a + s2)
    return [close("kl_monte_carlo", e["kl"], ref.kl_monte_carlo([mq], [vq], [0.0], [1.0], n=200_000, seed=1), tol=0.02,
                  method="seeded Monte Carlo E_q[log q − log p]"),
            close("posterior_mean", e["posterior_mean"], pm, method="completing the square"),
            close("posterior_variance", e["posterior_variance"], pv, method="completing the square"),
            close("log_evidence", e["log_evidence"], log_px, method="marginal N(0, a² + s²) density"),
            close("gap_is_kl_to_posterior", log_px - e["elbo"], kl_post, tol=1e-9, method="log p(x) − ELBO = KL(q‖p(z|x))"),
            close("elbo_monte_carlo", e["elbo_monte_carlo"], e["elbo"], tol=0.05 * max(1.0, abs(e["elbo"])),
                  method="4000-sample Monte Carlo ELBO"),
            close("reparameterization", e["z"], mq + math.sqrt(vq) * e["eps"], method="z = μ + σ ε"),
            holds("elbo_below_evidence", max(e["elbo_q"] + e["elbo_post"]) <= log_px + 1e-9,
                  "every ELBO on the grid is at most log p(x)", "Jensen bound")]


def _vae_teach(p, e):
    grid = e["grid"]
    ys = list(e["elbo_q"]) + list(e["elbo_post"]) + [e["log_evidence"]]
    yr = padded_range(ys)
    xr = (float(grid[0]), float(grid[-1]))
    view = PlotView(
        title="The ELBO sits below the evidence", x_range=xr, y_range=yr, x_label="encoder mean μ", y_label="nats",
        curves=(Curve("elbo_q", points=tuple((float(g), float(v)) for g, v in zip(grid, e["elbo_q"])), role="primary",
                      label=f"ELBO, var {fmt(p['var_q'], 3)}"),
                Curve("elbo_post", points=tuple((float(g), float(v)) for g, v in zip(grid, e["elbo_post"])),
                      role="secondary", label="ELBO, posterior var")),
        segments=(Segment("evidence", (xr[0], e["log_evidence"]), (xr[1], e["log_evidence"]), role="highlight",
                          arrow=False, dashed=True, label="log p(x)"),),
        markers=(Marker("now", (p["mu_q"], e["elbo"]), role="primary", label="q"),
                 Marker("best", (e["posterior_mean"], e["log_evidence"]), role="highlight", label="p(z|x)")),
        movers=(Mover("tune", tuple((float(i), (float(m), float(v))) for i, (m, v) in enumerate(zip(e["path_mu"], e["path_elbo"]))),
                      role="highlight"),),
        beats=(Beat(f"The dashed line is the log evidence of x, {fmt(e['log_evidence'])}: the number we cannot compute in real models.",
                    show=("evidence",)),
               Beat(f"Our encoder guesses mean {fmt(p['mu_q'], 3)} and variance {fmt(p['var_q'], 3)}; its ELBO is {fmt(e['elbo'])}.",
                    show=("elbo_q", "now"), step=f"ELBO = {fmt(e['expected_log_likelihood'])} − {fmt(e['kl'])}"),
               Beat(f"The gap, {fmt(e['gap'])}, is exactly the KL divergence from q to the true posterior.",
                    step=f"gap = KL(q‖p(z|x)) = {fmt(e['kl_to_posterior'])}"),
               Beat("Move the encoder toward the true posterior and the ELBO rises.", show=("tune",),
                    animate=("tune", 0, len(e["path_mu"]) - 1)),
               Beat(f"At mean {fmt(e['posterior_mean'], 3)} and variance {fmt(e['posterior_variance'], 3)} the bound touches the evidence.",
                    show=("elbo_post", "best"), step="q = p(z|x)  ⇒  gap = 0")),
        panel_title="Evidence lower bound", evidence=("elbo", "log_evidence", "gap"))
    table = TableView(
        title="Reparameterization: sampling you can differentiate", headers=("quantity", "value"),
        rows=(("μ", fmt(p["mu_q"], 4)), ("σ = exp(½ log σ²)", fmt(e["sigma"], 4)), ("ε ~ N(0,1)", fmt(e["eps"], 4)),
              ("z = μ + σ ε", fmt(e["z"], 4))),
        beats=(Beat("To train the encoder by gradient descent we write the random code as a deterministic function of noise."),
               Beat(f"With noise {fmt(e['eps'], 4)}, the code is z equals {fmt(e['z'], 4)}; its derivative with respect to the mean is one.")),
        evidence=("z", "eps", "sigma"))
    return Teaching(
        hook="How do you maximize a probability you cannot even compute?",
        intuition="Replace the impossible log-evidence by a lower bound you can compute, then push the bound up.",
        steps=(Step("log p(x) = ELBO(q) + KL(q ‖ p(z|x))", "The evidence splits into a bound and a non-negative gap."),
               Step("ELBO = E_q[log p(x|z)] − KL(q ‖ p(z))", "Reconstruct well, but stay close to the prior."),
               Step("KL(N(μ,σ²) ‖ N(0,1)) = ½(μ² + σ² − log σ² − 1)", "For Gaussians the KL term is closed form."),
               Step("z = μ + σ ε,  ε ~ N(0,1)", "Reparameterization lets gradients reach μ and σ.")),
        visuals=(view, table),
        takeaway="A VAE maximizes a computable lower bound; the bound is tight exactly when the encoder matches the true posterior.",
        misconception=("the KL term is just a regularizer bolted on",
                       "it is part of an exact identity: evidence = ELBO + KL to the posterior"),
        result_lines=(f"ELBO = {fmt(e['elbo'])}", f"log p(x) = {fmt(e['log_evidence'])}", f"gap = {fmt(e['gap'])}"),
        practice=(Practice(f"What is KL(q ‖ N(0,1)) for μ = {fmt(p['mu_q'], 3)}, σ² = {fmt(p['var_q'], 3)}?", fmt(e["kl"]),
                           "Use ½(μ² + σ² − log σ² − 1)."),),
        formal_note="Linear-Gaussian model p(z)=N(0,1), p(x|z)=N(a z, s²): posterior and evidence are exact, so the gap is visible.",
        application="Variational autoencoders, and the variational bounds behind diffusion-model training losses.")


VAE = Capability(
    id="ml.generative_ai.vae_elbo", domain="ai_ml", category=CAT,
    title="Variational autoencoders and the ELBO",
    summary="Compute the ELBO, its KL term and the gap to the exact evidence in a 1D linear-Gaussian VAE.",
    objectives=("Derive the ELBO decomposition", "Compute the Gaussian KL term", "Explain the reparameterization trick"),
    topics=("Variational autoencoders",),
    params=(p_float("x", 1.5, -3.0, 3.0, "Observed data point"),
            p_float("a", 2.0, 0.3, 3.0, "Decoder slope: p(x|z) = N(a z, s²)"),
            p_float("noise_var", 0.5, 0.2, 2.0, "Decoder noise variance s²"),
            p_float("mu_q", 0.0, -2.0, 2.0, "Encoder mean"),
            p_float("var_q", 1.0, 0.05, 2.0, "Encoder variance"),
            p_int("seed", 0, 0, 9999, "Seed for the Monte Carlo check and reparameterization noise")),
    examples=({"x": 1.5, "a": 2.0, "noise_var": 0.5, "mu_q": 0.0, "var_q": 1.0, "seed": 0},
              {"x": -1.0, "a": 1.0, "noise_var": 1.0, "mu_q": 0.5, "var_q": 0.3, "seed": 4},
              {"x": 2.5, "a": 0.7, "noise_var": 1.5, "mu_q": -1.0, "var_q": 1.8, "seed": 9}),
    invalid_examples=({"var_q": 0.0}, {"noise_var": -1.0}),
    assumptions=("Prior p(z) = N(0, 1)", "Gaussian decoder p(x|z) = N(a z, s²)", "Gaussian encoder q(z) = N(μ, σ²)"),
    limitations=(TOY, "One-dimensional latent and data so the exact posterior is available"),
    compute=_vae_compute, oracle=_vae_oracle, teach=_vae_teach,
    oracle_method="Completing the square for the posterior, marginal Gaussian evidence, Monte Carlo KL and ELBO",
    result_kind="numerical", difficulty="intermediate", prerequisites=("ml.generative_ai.autoencoder_latent",),
    visual_family="plot", tags=("vae", "elbo", "kl"))


# ============================================================================ GANs


def _gan_compute(p):
    data, gen = (p["data_mean"], p["data_sd"]), (p["gen_mean"], p["gen_sd"])
    dv = gn.gan_divergences(data, gen)
    lo = min(data[0] - 3.5 * data[1], gen[0] - 3.5 * gen[1])
    hi = max(data[0] + 3.5 * data[1], gen[0] + 3.5 * gen[1])
    xs = np.linspace(lo, hi, 81)
    dstar = gn.optimal_discriminator(xs, data, gen)
    sweep_means = np.linspace(gen[0], data[0], 7)
    sweep = [gn.gan_divergences(data, (float(m), gen[1])) for m in sweep_means]
    return {"js": dv["js"], "value": dv["value_at_optimal_d"], "minus_log4_plus_2js": dv["minus_log4_plus_2js"],
            "minus_log4": -math.log(4), "x": xs, "d_star": dstar,
            "d_at_data_mean": float(gn.optimal_discriminator(data[0], data, gen)),
            "sweep_means": sweep_means, "sweep_values": [s["value_at_optimal_d"] for s in sweep],
            "sweep_js": [s["js"] for s in sweep], "lo": lo, "hi": hi}


def _gan_oracle(p, e):
    data, gen = (p["data_mean"], p["data_sd"]), (p["gen_mean"], p["gen_sd"])
    js = ref.js_divergence_quad(data, gen)
    pd = math.exp(_normal_logpdf(data[0], data[0], data[1] ** 2))
    pg = math.exp(_normal_logpdf(data[0], gen[0], gen[1] ** 2))
    return [close("js_quadrature", e["js"], js, tol=1e-6, method="adaptive mpmath quadrature"),
            close("value_identity", e["value"], -math.log(4) + 2 * js, tol=1e-6, method="V(D*,G) = −log 4 + 2 JS"),
            close("d_star_formula", e["d_at_data_mean"], pd / (pd + pg), tol=1e-10, method="p_data/(p_data + p_g) by hand"),
            holds("js_bounds", 0 <= e["js"] <= math.log(2) + 1e-9, "0 ≤ JS ≤ log 2", "divergence bounds"),
            close("sweep_end_js", e["sweep_js"][-1], ref.js_divergence_quad(data, (data[0], gen[1])), tol=1e-6,
                  method="mpmath quadrature at the end of the sweep")]


def _gan_teach(p, e):
    xs, ds = e["x"], e["d_star"]
    peak = max(1 / (p["data_sd"] * math.sqrt(2 * math.pi)), 1 / (p["gen_sd"] * math.sqrt(2 * math.pi)))
    yr = (-0.05, max(1.05, peak * 1.1))
    xr = (float(e["lo"]), float(e["hi"]))
    view = PlotView(
        title="The best possible discriminator", x_range=xr, y_range=yr, x_label="x", y_label="density / D*(x)",
        curves=(Curve("pdata", expr=_pdf_expr(p["data_mean"], p["data_sd"]), role="primary", label="p_data"),
                Curve("pgen", expr=_pdf_expr(p["gen_mean"], p["gen_sd"]), role="secondary", label="p_g"),
                Curve("dstar", points=tuple((float(x), float(d)) for x, d in zip(xs, ds)), role="highlight", label="D*")),
        segments=(Segment("half", (xr[0], 0.5), (xr[1], 0.5), role="tertiary", arrow=False, dashed=True),),
        beats=(Beat(f"Real data comes from a bell curve centred at {fmt(p['data_mean'], 3)}; the generator's sits at {fmt(p['gen_mean'], 3)}.",
                    show=("pdata", "pgen")),
               Beat("For a fixed generator, the best discriminator is the fraction of density that is real at each x.",
                    show=("dstar",), step="D*(x) = p_data / (p_data + p_g)"),
               Beat(f"At the real mean it says {fmt(e['d_at_data_mean'], 3)}; where the curves cross it says one half.",
                    show=("half",), step=f"D*({fmt(p['data_mean'], 3)}) = {fmt(e['d_at_data_mean'], 3)}")),
        panel_title="Optimal discriminator", evidence=("d_star",))
    sm, sv = e["sweep_means"], e["sweep_values"]
    curve_pts = tuple((float(m), float(v)) for m, v in zip(sm, sv))
    xr2 = padded_range(list(sm))
    yr2 = padded_range(list(sv) + [e["minus_log4"]])
    value = PlotView(
        title="Moving the generator lowers the game value", x_range=xr2, y_range=yr2, x_label="generator mean",
        y_label="V(D*, G)",
        curves=(Curve("val", points=curve_pts, role="primary", label="V at D*"),),
        segments=(Segment("floor", (xr2[0], e["minus_log4"]), (xr2[1], e["minus_log4"]), role="highlight", arrow=False,
                          dashed=True, label="−log 4"),),
        movers=(Mover("g", tuple((float(i), pt) for i, pt in enumerate(curve_pts)), role="secondary", label="G"),),
        beats=(Beat(f"With the best discriminator, the game value is {fmt(e['value'])}, which is minus log four plus twice the JS divergence.",
                    show=("val", "floor"), step=f"V = −log 4 + 2·JS = {fmt(e['value'])}"),
               Beat("Slide the generator's mean toward the data and the value falls.", show=("g",),
                    animate=("g", 0, len(curve_pts) - 1)),
               Beat(f"It ends at {fmt(sv[-1])}; it can only reach minus log four, {fmt(e['minus_log4'])}, when the two distributions match.",
                    step=f"JS = {fmt(e['js'])} at the start")),
        panel_title="Generator objective", evidence=("sweep_values", "js"))
    return Teaching(
        hook="Two networks compete: one forges, one detects. What does the forger actually minimize?",
        intuition="If the detector is as good as possible, the forger's score measures how distinguishable fake and real still are.",
        steps=(Step("min_G max_D  E_data[log D(x)] + E_g[log(1 − D(x))]", "The minimax game."),
               Step("D*(x) = p_data(x) / (p_data(x) + p_g(x))", "Maximize pointwise over D for fixed G."),
               Step("V(D*, G) = −log 4 + 2·JS(p_data ‖ p_g)", "Substituting D* reveals a Jensen–Shannon divergence."),
               Step("minimum at p_g = p_data, where D* = 1/2", "The ideal generator makes the detector guess.")),
        visuals=(view, value),
        takeaway="Against an optimal discriminator, the GAN generator minimizes the Jensen–Shannon divergence to the data.",
        misconception=("the discriminator's job is to be right about every sample",
                       "at the game's optimum it outputs one half everywhere: fakes are indistinguishable"),
        result_lines=(f"JS = {fmt(e['js'])}", f"V(D*, G) = {fmt(e['value'])}"),
        practice=(Practice(f"What does D* output at x = {fmt(p['data_mean'], 3)}?", fmt(e["d_at_data_mean"], 3),
                           "Divide the real density by the sum of both densities."),),
        formal_note="Goodfellow et al., Proposition 1 and Theorem 1; densities here are 1D Gaussians so JS is a quadrature.",
        application="Image and audio GANs; the same density-ratio view underlies noise-contrastive estimation.")


GAN_THEORY = Capability(
    id="ml.generative_ai.gan_optimal_discriminator", domain="ai_ml", category=CAT,
    title="GANs: the optimal discriminator and JS divergence",
    summary="Plot D* for two 1D Gaussians and show the game value equals −log 4 + 2 JS.",
    objectives=("State the GAN minimax objective", "Derive the optimal discriminator",
                "Connect the generator objective to Jensen–Shannon divergence"),
    topics=("Generative adversarial networks",),
    params=(p_float("data_mean", 0.0, -3.0, 3.0, "Mean of the real data"),
            p_float("data_sd", 1.0, 0.3, 2.0, "Standard deviation of the real data"),
            p_float("gen_mean", 2.0, -3.0, 3.0, "Mean of the generator distribution"),
            p_float("gen_sd", 1.0, 0.3, 2.0, "Standard deviation of the generator distribution")),
    examples=({"data_mean": 0.0, "data_sd": 1.0, "gen_mean": 2.0, "gen_sd": 1.0},
              {"data_mean": 1.0, "data_sd": 0.5, "gen_mean": -1.5, "gen_sd": 1.5},
              {"data_mean": -1.0, "data_sd": 0.8, "gen_mean": 0.5, "gen_sd": 0.8}),
    invalid_examples=({"data_sd": 0.0}, {"gen_mean": 9.0}),
    assumptions=("Real and generated distributions are 1D Gaussians", "The discriminator is optimal for the current generator"),
    limitations=(TOY, "Real GANs never reach the optimal discriminator; training is an alternating approximation"),
    compute=_gan_compute, oracle=_gan_oracle, teach=_gan_teach,
    oracle_method="Adaptive mpmath JS quadrature, hand-evaluated D* formula and the −log 4 + 2 JS identity",
    result_kind="numerical", difficulty="intermediate", visual_family="plot", tags=("gan", "divergence"))


def _gan_train_compute(p):
    tr = gn.gan_train_1d(p["data_mean"], p["data_sd"], steps=p["steps"], batch=64, lr_disc=p["lr_disc"],
                         lr_gen=p["lr_gen"], seed=p["seed"])
    h = tr["history"]
    idx = _sub(h, 24)
    g = np.random.default_rng(p["seed"] + 1)
    real = p["data_mean"] + p["data_sd"] * g.standard_normal(32)
    z = g.standard_normal(32)
    probe = gn.gan_losses_and_grads(real, z, tr["generator"], tr["discriminator"])
    a, b = float(tr["generator"][0]), float(tr["generator"][1])
    return {"steps_kept": [h[i]["step"] for i in idx], "b_path": [h[i]["b"] for i in idx],
            "sd_path": [abs(h[i]["a"]) for i in idx], "disc_obj": [h[i]["disc_objective"] for i in idx],
            "gen_loss": [h[i]["gen_loss"] for i in idx], "final_a": a, "final_b": b, "final_sd": abs(a),
            "disc": tr["discriminator"], "final_js": tr["final_divergences"]["js"],
            "start_js": gn.gan_divergences((p["data_mean"], p["data_sd"]), (0.0, 1.0))["js"],
            "probe_real": real, "probe_z": z, "probe_grad_disc": probe["grad_disc"], "probe_grad_gen": probe["grad_gen"],
            "probe_disc_objective": probe["disc_objective"], "probe_gen_loss": probe["gen_loss"]}


def _gan_train_oracle(p, e):
    real, z = np.array(e["probe_real"]), np.array(e["probe_z"])
    gp, dp = np.array([e["final_a"], e["final_b"]]), np.array(e["disc"])

    def j_d(w):
        f = lambda x: w[0] + w[1] * x + w[2] * x * x  # noqa: E731
        fake = gp[0] * z + gp[1]
        return float(np.mean(np.log(1 / (1 + np.exp(-f(real))) + 1e-12)) + np.mean(np.log(1 - 1 / (1 + np.exp(-f(fake))) + 1e-12)))

    def l_g(gv):
        fake = gv[0] * z + gv[1]
        return float(-np.mean(np.log(1 / (1 + np.exp(-(dp[0] + dp[1] * fake + dp[2] * fake ** 2))) + 1e-12)))

    return [all_close("disc_gradient_fd", e["probe_grad_disc"], ref.central_difference(j_d, dp), tol=1e-5,
                      method="central differences of an independently written J_D"),
            all_close("gen_gradient_fd", e["probe_grad_gen"], ref.central_difference(l_g, gp), tol=1e-5,
                      method="central differences of an independently written L_G"),
            close("final_js_quadrature", e["final_js"],
                  ref.js_divergence_quad((p["data_mean"], p["data_sd"]), (e["final_b"], max(e["final_sd"], 1e-6))),
                  tol=1e-5, method="adaptive mpmath quadrature"),
            holds("generator_moved_toward_data", e["final_js"] < e["start_js"],
                  f"JS {e['start_js']:.4g} → {e['final_js']:.4g}", "divergence decreased")]


def _gan_train_teach(p, e):
    st, bp, sp = e["steps_kept"], e["b_path"], e["sd_path"]
    xr = (0.0, float(st[-1]) + 1.0)
    yr = padded_range(list(bp) + list(sp) + [p["data_mean"], p["data_sd"]])
    view = PlotView(
        title="Alternating updates pull the generator to the data", x_range=xr, y_range=yr, x_label="step",
        y_label="generator parameter",
        curves=(Curve("bcurve", points=tuple((float(s), float(b)) for s, b in zip(st, bp)), role="primary", label="mean b"),
                Curve("scurve", points=tuple((float(s), float(v)) for s, v in zip(st, sp)), role="secondary", label="spread |a|")),
        segments=(Segment("tmean", (xr[0], p["data_mean"]), (xr[1], p["data_mean"]), role="highlight", arrow=False,
                          dashed=True, label="data mean"),
                  Segment("tsd", (xr[0], p["data_sd"]), (xr[1], p["data_sd"]), role="tertiary", arrow=False, dashed=True,
                          label="data sd")),
        movers=(Mover("gen", tuple((float(s), (float(s), float(b))) for s, b in zip(st, bp)), role="highlight"),),
        beats=(Beat("The generator turns noise z into a times z plus b; it starts at mean zero and spread one.",
                    show=("tmean", "tsd")),
               Beat("Each step, the discriminator climbs its objective on a fresh batch, then the generator descends its own loss.",
                    step="D: w ← w + η ∇J_D,  G: θ ← θ − η ∇L_G"),
               Beat(f"Watch the mean b travel over {p['steps']} steps.", show=("bcurve", "gen"),
                    animate=("gen", 0, len(st) - 1)),
               Beat(f"It ends at {fmt(e['final_b'], 3)} with spread {fmt(e['final_sd'], 3)}; the data has {fmt(p['data_mean'], 3)} and {fmt(p['data_sd'], 3)}.",
                    show=("scurve",), step=f"b = {fmt(e['final_b'], 3)},  |a| = {fmt(e['final_sd'], 3)}"),
               Beat(f"The JS divergence fell from {fmt(e['start_js'])} to {fmt(e['final_js'])}.",
                    step=f"JS: {fmt(e['start_js'])} → {fmt(e['final_js'])}")),
        panel_title="Two players, two objectives", evidence=("b_path", "final_js"))
    table = TableView(
        title="Gradient of each player at the final step", headers=("player", "objective", "gradient"),
        rows=(("discriminator", fmt(e["probe_disc_objective"], 4), _pt(e["probe_grad_disc"])),
              ("generator", fmt(e["probe_gen_loss"], 4), _pt(e["probe_grad_gen"]))),
        beats=(Beat("On a fresh probe batch we read both objectives and their exact gradients."),
               Beat("Each gradient is checked against finite differences of an independently written loss.")),
        evidence=("probe_grad_disc", "probe_grad_gen"))
    return Teaching(
        hook="Two models train against each other with opposite goals. Does anything converge?",
        intuition="The detector points out where fakes differ; the forger follows that hint; repeat with small steps.",
        steps=(Step("J_D = mean log D(x_real) + mean log(1 − D(G(z)))", "The discriminator ascends this."),
               Step("L_G = −mean log D(G(z))", "The generator descends the non-saturating loss."),
               Step("G(z) = a z + b,  D(x) = σ(w₀ + w₁x + w₂x²)", "Tiny models make every number visible.")),
        visuals=(view, table),
        takeaway="GAN training alternates ascent for the discriminator and descent for the generator; here it moves the generator toward the data.",
        misconception=("the generator minimizes −J_D, the same objective the discriminator maximizes",
                       "it uses the non-saturating loss −log D(G(z)), which keeps early gradients alive"),
        result_lines=(f"final generator: mean {fmt(e['final_b'], 3)}, sd {fmt(e['final_sd'], 3)}",
                      f"JS {fmt(e['start_js'])} → {fmt(e['final_js'])}"),
        practice=(Practice("Where does the generator's mean end up?", fmt(e["final_b"], 3),
                           "Read the last point of the mean curve."),),
        application="Adversarial training in image synthesis, super-resolution and domain adaptation.")


GAN_TRAIN = Capability(
    id="ml.generative_ai.gan_training", domain="ai_ml", category=CAT,
    title="Generator and discriminator objectives in training",
    summary="Run seeded alternating gradient steps on a 2-parameter generator and a 3-parameter discriminator.",
    objectives=("Write both players' objectives", "Explain the non-saturating generator loss",
                "Trace alternating gradient updates"),
    topics=("Generator and discriminator objectives",),
    params=(p_float("data_mean", 2.0, -2.0, 3.0, "Mean of the real data"),
            p_float("data_sd", 0.5, 0.3, 1.5, "Standard deviation of the real data"),
            p_int("steps", 300, 100, 500, "Alternating training steps"),
            p_float("lr_disc", 0.05, 0.01, 0.1, "Discriminator learning rate"),
            p_float("lr_gen", 0.02, 0.005, 0.05, "Generator learning rate"),
            p_int("seed", 2, 0, 9999, "Seed for minibatches")),
    examples=({"data_mean": 2.0, "data_sd": 0.5, "steps": 300, "lr_disc": 0.05, "lr_gen": 0.02, "seed": 2},
              {"data_mean": -1.5, "data_sd": 0.8, "steps": 400, "lr_disc": 0.05, "lr_gen": 0.03, "seed": 5},
              {"data_mean": 1.0, "data_sd": 1.2, "steps": 250, "lr_disc": 0.08, "lr_gen": 0.02, "seed": 11}),
    invalid_examples=({"steps": 5000}, {"lr_gen": 0.0}),
    assumptions=("Generator G(z) = a z + b with z ~ N(0,1)", "Quadratic-logit discriminator", "Minibatches of 64"),
    limitations=(TOY, "Convergence is not guaranteed in general; mode collapse cannot appear with a unimodal target"),
    compute=_gan_train_compute, oracle=_gan_train_oracle, teach=_gan_train_teach,
    oracle_method="Finite-difference gradients of independently written losses; mpmath JS quadrature of the final generator",
    result_kind="sampled", difficulty="intermediate", prerequisites=("ml.generative_ai.gan_optimal_discriminator",),
    visual_family="plot", tags=("gan", "training"))

"""Generative AI capabilities: thin teaching layers over ``studio.mathcore.ml.generative``.

Every model here is a deliberately small educational model with closed-form or analytic pieces
(PCA autoencoders, a 1D linear-Gaussian VAE, 1D Gaussian GANs, diffusion with the exact score of
a Gaussian mixture, bigram language models). ``compute`` only arranges inputs and calls the
engine; ``oracle`` re-derives the key facts with ``studio.mathcore.reference.ml_seq_ref``,
closed forms, or invariants; ``teach`` turns the verified numbers into beats and visuals.
"""

from __future__ import annotations

import math

import numpy as np

from studio.advanced.capability import (
    Capability, Practice, Step, Teaching, all_close, close, fmt, holds, p_choice, p_float, p_int,
)
from studio.advanced.visuals import (
    BarsView, Beat, Curve, Marker, Mover, PlotView, Segment, TableView, padded_range,
)
from studio.mathcore.ml import generative as gn
from studio.mathcore.ml import text as tx
from studio.mathcore.reference import ml_seq_ref as ref

CAT = "generative_ai"
TOY = "Simplified educational model: tiny, seeded and analytic; production generators use large learned networks."


def _pt(v) -> str:
    return "(" + ", ".join(fmt(x, 3) for x in v) + ")"


def _sub(seq, count: int) -> list[int]:
    """Evenly spaced indices into a sequence (always keeps the first and last)."""
    n = len(seq)
    if n <= count:
        return list(range(n))
    return sorted({int(round(i)) for i in np.linspace(0, n - 1, count)})


def _pdf_expr(mean: float, sd: float, weight: float = 1.0) -> str:
    return f"{weight:.8g}*exp(-(x-({mean:.8g}))**2/(2*{sd:.8g}**2))/({sd:.8g}*sqrt(2*pi))"


def _normal_logpdf(x: float, mean: float, var: float) -> float:
    return -0.5 * math.log(2 * math.pi * var) - (x - mean) ** 2 / (2 * var)


# ============================================================================ autoencoders & latent spaces


def _line_data(seed: int, n: int, angle_deg: float, noise: float) -> np.ndarray:
    g = np.random.default_rng(seed)
    t = np.linspace(-2.0, 2.0, n) + 0.15 * g.standard_normal(n)
    u = np.array([math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))])
    return t[:, None] * u[None, :] + noise * g.standard_normal((n, 2))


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


# ============================================================================ diffusion: forward process & schedules


def _fwd_compute(p):
    T = p["T"]
    lin = gn.noise_schedule("linear", T, beta_start=1e-4, beta_end=p["beta_end"])
    cos = gn.noise_schedule("cosine", T)
    idx = _sub(range(T), 41)
    ts = [i + 1 for i in idx]
    t = p["t_show"]
    f = gn.forward_diffuse(np.full(p["n_samples"], p["x0"]), t, lin, seed=p["seed"])
    path_ts = _sub(range(T + 1), 21)
    one = [gn.forward_diffuse(np.array([p["x0"]]), k, lin, seed=p["seed"] + 1) for k in path_ts]
    half = lambda ab: int(np.argmax(np.asarray(ab) < 0.5)) + 1  # noqa: E731
    return {"t_grid": ts, "ab_linear": [float(lin["alpha_bar"][i]) for i in idx],
            "ab_cosine": [float(cos["alpha_bar"][i]) for i in idx],
            "ab_t": f["alpha_bar"], "signal_coef": math.sqrt(f["alpha_bar"]), "noise_sd": math.sqrt(1 - f["alpha_bar"]),
            "snr": f["alpha_bar"] / (1 - f["alpha_bar"]), "mean_target": math.sqrt(f["alpha_bar"]) * p["x0"],
            "sample_mean": float(f["x_t"].mean()), "sample_var": float(f["x_t"].var()), "var_target": 1 - f["alpha_bar"],
            "path_t": path_ts, "path_x": [float(o["x_t"][0]) for o in one], "path_eps": float(one[0]["eps"][0]),
            "path_ab": [o["alpha_bar"] for o in one],
            "half_linear": half(lin["alpha_bar"]), "half_cosine": half(cos["alpha_bar"]),
            "ab_T_linear": float(lin["alpha_bar"][-1]), "ab_T_cosine": float(cos["alpha_bar"][-1]),
            "beta_t": float(lin["betas"][t - 1])}


def _fwd_oracle(p, e):
    T, t = p["T"], p["t_show"]
    betas = [1e-4 + (p["beta_end"] - 1e-4) * i / (T - 1) for i in range(T)]
    ab = math.prod(1 - b for b in betas[:t])
    s = 0.008
    fcos = lambda k: math.cos((k / T + s) / (1 + s) * math.pi / 2) ** 2  # noqa: E731
    n = p["n_samples"]
    se_mean = math.sqrt(e["var_target"] / n)
    eps = e["path_eps"]
    return [close("alpha_bar_product", e["ab_t"], ab, tol=1e-10, method="explicit product of (1 − β_s)"),
            all_close("cosine_closed_form", [a for t_, a in zip(e["t_grid"], e["ab_cosine"]) if t_ < T],
                      [fcos(t_) / fcos(0) for t_ in e["t_grid"] if t_ < T], tol=1e-9, method="cosine schedule f(t)/f(0)"),
            holds("cosine_half_point", fcos(e["half_cosine"]) / fcos(0) < 0.5 <= fcos(e["half_cosine"] - 1) / fcos(0),
                  f"first t with ᾱ < 1/2 is {e['half_cosine']}", "closed-form cosine schedule"),
            holds("sample_mean", abs(e["sample_mean"] - math.sqrt(ab) * p["x0"]) <= 5 * se_mean,
                  f"|mean − √ᾱ x₀| ≤ 5 SE ({5 * se_mean:.3g})", "sampling distribution of the mean"),
            holds("sample_variance", abs(e["sample_var"] - (1 - ab)) <= 5 * (1 - ab) * math.sqrt(2 / n) + 1e-12,
                  "variance within 5 SE of 1 − ᾱ", "sampling distribution of the variance"),
            all_close("reparameterized_path", e["path_x"],
                      [math.sqrt(a) * p["x0"] + math.sqrt(1 - a) * eps for a in e["path_ab"]], tol=1e-10,
                      method="x_t = √ᾱ x₀ + √(1−ᾱ) ε with the same ε")]


def _fwd_teach(p, e):
    tg = e["t_grid"]
    sched = PlotView(
        title="How fast the signal fades", x_range=(0.0, float(p["T"])), y_range=(-0.05, 1.05), x_label="timestep t",
        y_label="ᾱ_t (signal kept)",
        curves=(Curve("lin", points=tuple((float(t), float(a)) for t, a in zip(tg, e["ab_linear"])), role="primary",
                      label="linear β"),
                Curve("cos", points=tuple((float(t), float(a)) for t, a in zip(tg, e["ab_cosine"])), role="secondary",
                      label="cosine")),
        markers=(Marker("hl", (float(e["half_linear"]), 0.5), role="primary"),
                 Marker("hc", (float(e["half_cosine"]), 0.5), role="secondary")),
        beats=(Beat("A schedule decides how much of the original signal survives at each step: the curve alpha bar.",
                    show=("lin",), step="ᾱ_t = Π (1 − β_s)"),
               Beat(f"With linear betas, half the signal is gone by step {e['half_linear']}.", show=("hl",),
                    step=f"linear: ᾱ < ½ at t = {e['half_linear']}"),
               Beat(f"The cosine schedule fades more gently and crosses one half at step {e['half_cosine']}.",
                    show=("cos", "hc"), step=f"cosine: ᾱ < ½ at t = {e['half_cosine']}"),
               Beat(f"At the last step the linear schedule keeps {fmt(e['ab_T_linear'], 3)} and the cosine keeps {fmt(e['ab_T_cosine'], 3)}: nearly pure noise.")),
        panel_title="Noise schedules", evidence=("ab_linear", "ab_cosine"))
    pt, px = e["path_t"], e["path_x"]
    band_hi = [math.sqrt(a) * p["x0"] + 2 * math.sqrt(1 - a) for a in e["path_ab"]]
    band_lo = [math.sqrt(a) * p["x0"] - 2 * math.sqrt(1 - a) for a in e["path_ab"]]
    yr = padded_range(list(px) + band_hi + band_lo)
    fwd = PlotView(
        title="One data point dissolving into noise", x_range=(0.0, float(p["T"])), y_range=yr, x_label="timestep t",
        y_label="x_t",
        curves=(Curve("hi", points=tuple((float(t), float(v)) for t, v in zip(pt, band_hi)), role="tertiary",
                      label="mean + 2 sd"),
                Curve("lo", points=tuple((float(t), float(v)) for t, v in zip(pt, band_lo)), role="tertiary",
                      label="mean − 2 sd")),
        movers=(Mover("xt", tuple((float(t), (float(t), float(x))) for t, x in zip(pt, px)), role="highlight", label="x_t"),),
        beats=(Beat(f"Start from the clean value {fmt(p['x0'], 3)}.", show=("xt",)),
               Beat("We never simulate step by step: x t is the shrunken signal plus scaled Gaussian noise, in one jump.",
                    step="x_t = √ᾱ_t x₀ + √(1−ᾱ_t) ε"),
               Beat("As t grows, the point drifts from its data value to a pure noise sample.", show=("hi", "lo"),
                    animate=("xt", 0, len(pt) - 1)),
               Beat(f"At step {p['t_show']}, {p['n_samples']} noisy copies have mean {fmt(e['sample_mean'], 3)} and variance {fmt(e['sample_var'], 3)}, matching {fmt(e['mean_target'], 3)} and {fmt(e['var_target'], 3)}.",
                    step=f"t = {p['t_show']}: mean {fmt(e['sample_mean'], 3)}, var {fmt(e['sample_var'], 3)}")),
        panel_title="Forward process q(x_t | x₀)", evidence=("path_x", "sample_mean", "sample_var"))
    return Teaching(
        hook="To learn to create images from noise, diffusion models first destroy images on purpose. Why?",
        intuition="Destroying is easy and exactly known; if every step of the destruction is Gaussian, the reverse can be learned one small step at a time.",
        steps=(Step("q(x_t | x_{t−1}) = N(√(1−β_t) x_{t−1}, β_t)", "Each step shrinks slightly and adds a little noise."),
               Step("ᾱ_t = Π_{s≤t} (1 − β_s)", "The steps compose into one Gaussian."),
               Step("q(x_t | x₀) = N(√ᾱ_t x₀, 1 − ᾱ_t)", "So any timestep can be sampled directly."),
               Step("SNR(t) = ᾱ_t / (1 − ᾱ_t)", "The schedule is a choice of how fast signal-to-noise falls.")),
        visuals=(fwd, sched),
        takeaway="The forward process is a fixed Gaussian corruption whose strength is set by the schedule; x_t can be sampled in one jump.",
        misconception=("the forward process must be simulated step by step",
                       "because Gaussians compose, x_t = √ᾱ x₀ + √(1−ᾱ) ε gives any step directly"),
        result_lines=(f"ᾱ at t = {p['t_show']}: {fmt(e['ab_t'], 4)}", f"SNR = {fmt(e['snr'], 4)}"),
        practice=(Practice(f"What fraction of the signal amplitude survives at t = {p['t_show']}?", fmt(e["signal_coef"], 4),
                           "Take the square root of alpha bar."),),
        formal_note="Ho et al. linear schedule and the Nichol and Dhariwal cosine schedule with a small offset s.",
        application="Training every diffusion model: sample t, noise the data in one jump, and learn to predict the noise.")


FORWARD = Capability(
    id="ml.generative_ai.forward_noise_schedules", domain="ai_ml", category=CAT,
    title="Diffusion forward process and noise schedules",
    summary="Compare linear and cosine schedules and sample q(x_t | x₀) in one jump.",
    objectives=("Write the forward noising process", "Compute ᾱ_t from a schedule", "Compare linear and cosine schedules"),
    topics=("Forward noise process", "Noise schedules"),
    params=(p_int("T", 200, 50, 1000, "Number of diffusion steps"),
            p_float("beta_end", 0.04, 0.01, 0.05, "Final beta of the linear schedule (beta_start = 0.0001)"),
            p_float("x0", 1.5, -3.0, 3.0, "Clean data value"),
            p_int("t_show", 40, 1, 1000, "Timestep to sample"),
            p_int("n_samples", 2000, 500, 4000, "Noisy copies drawn at t_show"),
            p_int("seed", 0, 0, 9999, "Noise seed")),
    examples=({"T": 200, "beta_end": 0.04, "x0": 1.5, "t_show": 40, "n_samples": 2000, "seed": 0},
              {"T": 1000, "beta_end": 0.02, "x0": -2.0, "t_show": 300, "n_samples": 3000, "seed": 3},
              {"T": 100, "beta_end": 0.05, "x0": 0.8, "t_show": 10, "n_samples": 1000, "seed": 7}),
    invalid_examples=({"T": 100, "t_show": 150}, {"beta_end": 0.5}),
    assumptions=("Variance-preserving Gaussian forward process", "Scalar data value for clarity"),
    limitations=(TOY, "Images use the same process independently per pixel"),
    compute=_fwd_compute, oracle=_fwd_oracle, teach=_fwd_teach,
    oracle_method="Explicit products of (1 − β), cosine closed form, sampling-error bounds, reparameterization identity",
    result_kind="sampled", difficulty="intermediate", visual_family="plot",
    cross_check=lambda p: _fwd_check(p), tags=("diffusion", "schedule"))


def _fwd_check(p) -> None:
    if p["t_show"] > p["T"]:
        raise ValueError("t_show must not exceed T")
    if p["T"] * (p["beta_end"] + 1e-4) / 2 < 1.0:
        raise ValueError("schedule too short to destroy the signal: increase T or beta_end")


# ============================================================================ diffusion: reverse process


def _mix_from(p):
    return gn.make_mixture([p["weight_left"], 1 - p["weight_left"]], [[p["mean_left"]], [p["mean_right"]]],
                           [p["sd"], p["sd"]], labels=[0, 1])


def _rev_compute(p):
    mix = _mix_from(p)
    sched = gn.noise_schedule("cosine", p["T"])
    n = p["n_samples"]
    if p["sampler"] == "ddpm":
        r = gn.ddpm_sample(mix, sched, n, seed=p["seed"], record_every=max(1, p["T"] // 10))
    else:
        r = gn.ddim_sample(mix, sched, n, steps=min(25, p["T"]), seed=p["seed"])
    path = r["path"]
    keep = _sub(path, 11)
    lo, hi = min(-3.0, p["mean_left"] - 3 * p["sd"]), max(3.0, p["mean_right"] + 3 * p["sd"])
    edges = np.linspace(lo, hi, 13)
    frames = []
    for k in keep:
        h, _ = np.histogram(np.clip(path[k]["x"][:, 0], lo, hi), bins=edges)
        frames.append((float(path[k]["t"]), (h / n).tolist()))
    s = r["samples"][:, 0]
    mid = 0.5 * (p["mean_left"] + p["mean_right"])
    probes = [p["mean_left"], mid, p["mean_right"]]
    probe_ab = float(sched["alpha_bar"][p["T"] // 2 - 1])
    sc = gn.mixture_score(np.array(probes)[:, None], mix, probe_ab)["score"][:, 0]
    pmv = gn.posterior_mean_variance(0.3, p["mean_right"], p["T"] // 2, sched)
    trace = [[float(path[k]["t"]), [float(v) for v in path[k]["x"][:5, 0]]] for k in keep]
    mom = gn.mixture_moments(mix)
    return {"bin_edges": edges, "hist_frames": frames, "bin_labels": [fmt(0.5 * (a + b), 2) for a, b in zip(edges, edges[1:])],
            "sample_mean": float(s.mean()), "sample_var": float(s.var()), "frac_right": float(np.mean(s > mid)),
            "target_mean": float(mom["mean"][0]), "target_var": float(mom["covariance"][0, 0]),
            "weight_right": 1 - p["weight_left"], "midpoint": mid,
            "probe_x": probes, "probe_alpha_bar": probe_ab, "probe_score": sc,
            "posterior_mean": float(pmv["mean"]), "posterior_var": pmv["variance"],
            "post_t": p["T"] // 2, "post_beta": float(sched["betas"][p["T"] // 2 - 1]),
            "post_ab_prev": float(sched["alpha_bar"][p["T"] // 2 - 2]) if p["T"] // 2 >= 2 else 1.0,
            "trace": trace, "steps_used": len(path) - 1}


def _rev_oracle(p, e):
    w = [p["weight_left"], 1 - p["weight_left"]]
    means, sd = [p["mean_left"], p["mean_right"]], p["sd"]
    mean = w[0] * means[0] + w[1] * means[1]
    var = sum(wi * (sd ** 2 + mi ** 2) for wi, mi in zip(w, means)) - mean ** 2
    n = p["n_samples"]
    fd = [ref.central_difference(lambda v: ref.mixture_log_density_loops(v, w, [[m] for m in means], [sd, sd],
                                                                        e["probe_alpha_bar"]), [x])[0] for x in e["probe_x"]]
    pm, pv = ref.posterior_by_completing_square(0.3, p["mean_right"], e["post_beta"], e["post_ab_prev"])
    return [all_close("score_finite_difference", e["probe_score"], fd, tol=1e-5,
                      method="finite differences of a loop-evaluated diffused density"),
            close("posterior_mean", e["posterior_mean"], pm, tol=1e-9, method="completing the square"),
            close("posterior_variance", e["posterior_var"], pv, tol=1e-9, method="completing the square"),
            holds("sample_mean", abs(e["sample_mean"] - mean) <= 5 * math.sqrt(var / n) + 0.08,
                  f"sample mean {e['sample_mean']:.4g} vs exact {mean:.4g}", "closed-form mixture moments"),
            holds("sample_variance", abs(e["sample_var"] - var) <= 0.15 * var + 0.05,
                  f"sample var {e['sample_var']:.4g} vs exact {var:.4g}", "closed-form mixture moments"),
            holds("mode_weight", abs(e["frac_right"] - w[1]) <= 5 * math.sqrt(w[0] * w[1] / n) + 0.04,
                  f"right-mode fraction {e['frac_right']:.3g} vs weight {w[1]:.3g}", "binomial sampling bound")]


def _rev_teach(p, e):
    frames = e["hist_frames"]
    labels = tuple(e["bin_labels"])
    bars = BarsView(
        title="Noise becomes data, one denoising step at a time", values=tuple(frames[-1][1]), labels=labels,
        frames=tuple((t, tuple(v), ()) for t, v in frames),
        beats=(Beat(f"Start with {p['n_samples']} samples of pure Gaussian noise.", step="x_T ~ N(0, 1)"),
               Beat("Each step nudges every sample along the score, the direction in which the noisy data density rises.",
                    step="x_{t−1} = (x_t − β_t/√(1−ᾱ_t) ε̂)/√α_t + √β_t z" if p["sampler"] == "ddpm"
                    else "x_{t−1} = √ᾱ_{t−1} x̂₀ + √(1−ᾱ_{t−1}) ε̂"),
               Beat("Watch the histogram split into two modes as the noise level falls.",
                    animate=("bars", 0, len(frames) - 1)),
               Beat(f"In the end {fmt(100 * e['frac_right'], 3)} percent land in the right mode, whose true weight is {fmt(100 * e['weight_right'], 3)} percent.",
                    step=f"right mode: {fmt(100 * e['frac_right'], 3)}% vs {fmt(100 * e['weight_right'], 3)}%")),
        panel_title=f"{p['sampler'].upper()} sampling", evidence=("hist_frames", "frac_right"))
    tr = e["trace"]
    yr = padded_range([v for _, xs in tr for v in xs])
    movers = tuple(Mover(f"s{j}", tuple((float(t), (float(t), float(xs[j]))) for t, xs in tr), role="highlight")
                   for j in range(len(tr[0][1])))
    xr = (min(float(tr[-1][0]), 0.0) - 1.0, float(tr[0][0]) + 1.0)
    paths = PlotView(
        title="Five samples finding a mode", x_range=xr, y_range=yr, x_label="timestep t (counting down)", y_label="x",
        segments=(Segment("ml", (xr[0], p["mean_left"]), (xr[1], p["mean_left"]), role="tertiary", arrow=False, dashed=True),
                  Segment("mr", (xr[0], p["mean_right"]), (xr[1], p["mean_right"]), role="tertiary", arrow=False, dashed=True)),
        movers=movers,
        beats=(Beat(f"The dashed lines are the two modes, at {fmt(p['mean_left'], 3)} and {fmt(p['mean_right'], 3)}.",
                    show=("ml", "mr")),
               Beat("Follow five individual samples from step T down to zero.", show=tuple(m.id for m in movers),
                    animate=("s0", 0, len(tr) - 1)),
               Beat(f"The sample mean ends at {fmt(e['sample_mean'], 3)}; the exact mixture mean is {fmt(e['target_mean'], 3)}.")),
        evidence=("trace",))
    return Teaching(
        hook="How can a model turn pure static into a realistic sample?",
        intuition="At every noise level, the score points uphill on the noisy data density. Many small uphill steps carry noise back to data.",
        steps=(Step("score s(x, t) = ∇ₓ log p_t(x)", "The direction in which noisy data becomes more likely."),
               Step("ε̂ = −√(1−ᾱ_t) · s(x, t)", "Predicting the noise is equivalent to knowing the score."),
               Step("reverse step: remove predicted noise, rescale, add a little fresh noise",
                    "DDPM is ancestral sampling; DDIM takes deterministic larger steps."),
               Step("here s is exact for a Gaussian mixture", "No network: the score is computed in closed form.")),
        visuals=(bars, paths),
        takeaway="Diffusion models generate by running a learned denoising process backwards; with the exact score the samples reproduce the data distribution.",
        misconception=("the reverse process removes all the noise in one step",
                       "it takes many small steps, each guided by the score at that noise level"),
        result_lines=(f"sample mean {fmt(e['sample_mean'], 3)} vs exact {fmt(e['target_mean'], 3)}",
                      f"sample variance {fmt(e['sample_var'], 3)} vs exact {fmt(e['target_var'], 3)}"),
        practice=(Practice("What fraction of samples landed in the right-hand mode?", fmt(100 * e["frac_right"], 3) + "%",
                           "Compare with that component's mixture weight."),),
        formal_note="Score-based view (Song et al.): DDPM and DDIM discretize the reverse SDE / probability-flow ODE.",
        application="Image, audio and video diffusion models, where a network learns the score this lesson computes exactly.")


REVERSE = Capability(
    id="ml.generative_ai.reverse_denoising", domain="ai_ml", category=CAT,
    title="Reverse denoising: sampling a diffusion model",
    summary="Run DDPM or DDIM with the exact score of a 1D Gaussian mixture and watch noise become data.",
    objectives=("Explain the score and noise prediction", "Run ancestral (DDPM) or deterministic (DDIM) sampling",
                "Check samples against the target distribution"),
    topics=("Diffusion model fundamentals", "Reverse denoising process"),
    params=(p_float("mean_left", -2.0, -3.0, -0.5, "Left mode"), p_float("mean_right", 2.0, 0.5, 3.0, "Right mode"),
            p_float("sd", 0.5, 0.2, 0.8, "Mode standard deviation"),
            p_float("weight_left", 0.3, 0.2, 0.8, "Weight of the left mode"),
            p_int("T", 100, 50, 300, "Diffusion steps (cosine schedule)"),
            p_choice("sampler", "ddpm", ("ddpm", "ddim"), "Sampler"),
            p_int("n_samples", 1000, 300, 1500, "Number of samples"), p_int("seed", 4, 0, 9999, "Seed")),
    examples=({"mean_left": -2.0, "mean_right": 2.0, "sd": 0.5, "weight_left": 0.3, "T": 100, "sampler": "ddpm",
               "n_samples": 1000, "seed": 4},
              {"mean_left": -1.5, "mean_right": 2.5, "sd": 0.4, "weight_left": 0.6, "T": 200, "sampler": "ddim",
               "n_samples": 1200, "seed": 1},
              {"mean_left": -2.5, "mean_right": 1.0, "sd": 0.6, "weight_left": 0.5, "T": 150, "sampler": "ddpm",
               "n_samples": 800, "seed": 9}),
    invalid_examples=({"sampler": "euler"}, {"sd": 2.0}),
    assumptions=("Data distribution is a two-component 1D Gaussian mixture", "Exact analytic score; cosine schedule"),
    limitations=(TOY, "Real models approximate the score with a neural network trained by denoising score matching"),
    compute=_rev_compute, oracle=_rev_oracle, teach=_rev_teach,
    oracle_method="Finite-difference score of a loop-evaluated density, completing-the-square posterior, exact mixture moments",
    result_kind="sampled", difficulty="advanced", prerequisites=("ml.generative_ai.forward_noise_schedules",),
    visual_family="bars", tags=("diffusion", "ddpm", "ddim", "score"))


# ============================================================================ latent diffusion


def _latent_data(seed: int, n: int, d: int, spread: float) -> np.ndarray:
    g = np.random.default_rng(seed)
    centers = np.array([[-1.5, 0.0], [1.5, 0.8], [0.0, -1.5]])
    lat = centers[np.arange(n) % 3] + spread * g.standard_normal((n, 2))
    mixmat = g.standard_normal((2, d)) / math.sqrt(2)
    return lat @ mixmat + 0.15 * g.standard_normal((n, d))


def _ld_compute(p):
    X = _latent_data(p["seed"], p["n_points"], p["dim"], p["spread"])
    sched = gn.noise_schedule("cosine", 100)
    r = gn.latent_diffusion(X, 2, sched, p["n_samples"], steps=p["steps"], bandwidth=p["bandwidth"], seed=p["seed"])
    ae = r["autoencoder"]
    path = r["latent_path"]
    keep = _sub(path, 12)
    ev = ae["eigenvalues"]
    return {"data": X, "latent": ae["latent"], "mean": ae["mean"], "components": ae["components"],
            "eigenvalues": ev, "kept_pct": 100 * float(np.sum(ev[:2]) / np.sum(ev)),
            "squared_error": ae["squared_error"], "latent_samples": r["latent_samples"][:40],
            "decoded": r["decoded"][:40], "sample_latent_mean": r["latent_samples"].mean(axis=0),
            "trace": [[float(path[k]["t"]), path[k]["x"][:4].tolist()] for k in keep],
            "dim": p["dim"], "compression": p["dim"] / 2}


def _ld_oracle(p, e):
    X = np.array(e["data"])
    Xc = X - X.mean(axis=0)
    w, V = np.linalg.eigh(Xc.T @ Xc)
    order = np.argsort(w)[::-1]
    w, V = w[order], V[:, order[:2]]
    dec = np.array(e["decoded"]) - X.mean(axis=0)
    resid = dec - dec @ V @ V.T
    n = len(X)
    lat = np.array(e["latent"])
    sd = math.sqrt(float(np.max(np.var(lat, axis=0))) + p["bandwidth"] ** 2)
    return [close("pca_error_is_discarded_energy", e["squared_error"], float(np.sum(w[2:])), tol=1e-8,
                  method="eigenvalues of the scatter matrix (numpy eigh)"),
            holds("decoded_in_principal_plane", float(np.max(np.abs(resid))) < 1e-8,
                  f"max off-plane residual {float(np.max(np.abs(resid))):.2e}", "projection onto independent eigenvectors"),
            all_close("latent_codes_centered", lat.mean(axis=0), np.zeros(2), tol=1e-10, method="PCA codes have zero mean"),
            holds("sample_mean_matches", float(np.max(np.abs(np.array(e["sample_latent_mean"])))) <= 5 * sd / math.sqrt(p["n_samples"]) + 0.1,
                  "latent sample mean near the kernel-mixture mean 0", "sampling bound"),
            holds("data_count", lat.shape[0] == n, f"{n} latent codes", "shape")]


def _ld_teach(p, e):
    lat = e["latent"]
    tr = e["trace"]
    pts = [c for q in lat for c in q] + [c for _, xs in tr for q in xs for c in q]
    lim = padded_range(pts)
    markers = tuple(Marker(f"z{i}", tuple(q), role="primary") for i, q in enumerate(lat))
    movers = tuple(Mover(f"m{j}", tuple((float(t), tuple(xs[j])) for t, xs in tr), role="highlight")
                   for j in range(len(tr[0][1])))
    view = PlotView(
        title="Diffusing in a small latent space", x_range=lim, y_range=lim, equal_aspect=True, x_label="z₁", y_label="z₂",
        markers=markers, movers=movers,
        beats=(Beat(f"Each data point lives in {p['dim']} dimensions. An autoencoder first maps it to just two latent numbers.",
                    show=tuple(m.id for m in markers), step=f"encode: ℝ^{p['dim']} → ℝ²"),
               Beat(f"The two-number code keeps {fmt(e['kept_pct'], 3)} percent of the variation.",
                    step=f"kept energy = {fmt(e['kept_pct'], 3)}%"),
               Beat("Diffusion now runs entirely in this small space: four latent samples start as noise.",
                    show=tuple(m.id for m in movers)),
               Beat(f"In {p['steps']} denoising steps they settle among the data codes.",
                    animate=("m0", 0, len(tr) - 1), step="DDIM in latent space"),
               Beat(f"Finally the decoder lifts each latent sample back to {p['dim']} dimensions.",
                    step=f"decode: ℝ² → ℝ^{p['dim']}")),
        panel_title="Latent diffusion", evidence=("latent", "trace"))
    dec = e["decoded"][:4]
    table = TableView(
        title="Decoded samples", headers=("sample",) + tuple(f"x{j + 1}" for j in range(p["dim"])),
        rows=tuple((f"s{i + 1}",) + tuple(fmt(v, 3) for v in row) for i, row in enumerate(dec)),
        beats=(Beat("Here are the first decoded samples in the full space."),
               Beat("Each one lies exactly in the plane spanned by the decoder, which the oracle checks.")),
        evidence=("decoded",))
    return Teaching(
        hook="Why do image generators diffuse in a compressed space instead of on raw pixels?",
        intuition="Noise and denoise in a small summary space, then decode: same generative idea, far fewer numbers per step.",
        steps=(Step("z = E(x) ∈ ℝ^k, k ≪ d", "Compress with an autoencoder."),
               Step("run diffusion on z: z_T ~ N(0, I) → z₀", "Generate in the latent space."),
               Step("x̂ = D(z₀)", "Decode the generated latent.")),
        visuals=(view, table),
        takeaway="Latent diffusion generates in a compressed latent space and decodes, trading a little fidelity for much cheaper steps.",
        misconception=("latent diffusion generates pixels directly", "it generates latent codes; the decoder produces the output"),
        result_lines=(f"compression {p['dim']} → 2 dimensions", f"kept energy = {fmt(e['kept_pct'], 3)}%"),
        practice=(Practice("How many numbers does each denoising step update per sample?", "2",
                           "Diffusion runs in the two-dimensional latent space."),),
        formal_note="Rombach et al.; here the autoencoder is linear (PCA) and the latent density a Gaussian kernel mixture.",
        application="Stable Diffusion-style image generation, which diffuses in a learned VAE latent space.")


LATENT = Capability(
    id="ml.generative_ai.latent_diffusion", domain="ai_ml", category=CAT,
    title="Latent diffusion",
    summary="Compress data with a linear autoencoder, run DDIM in the 2D latent space, and decode.",
    objectives=("Explain why diffusion runs in a latent space", "Trace encode → diffuse → decode"),
    topics=("Latent diffusion",),
    params=(p_int("seed", 1, 0, 9999, "Seed for data and sampling"), p_int("n_points", 12, 6, 16, "Data points"),
            p_int("dim", 5, 3, 6, "Ambient data dimension"), p_float("spread", 0.3, 0.1, 0.6, "Cluster spread in the latent"),
            p_float("bandwidth", 0.25, 0.1, 0.6, "Kernel width of the latent density"),
            p_int("steps", 25, 10, 50, "DDIM steps"), p_int("n_samples", 100, 20, 200, "Generated samples")),
    examples=({"seed": 1, "n_points": 12, "dim": 5, "spread": 0.3, "bandwidth": 0.25, "steps": 25, "n_samples": 100},
              {"seed": 6, "n_points": 9, "dim": 4, "spread": 0.2, "bandwidth": 0.3, "steps": 40, "n_samples": 150},
              {"seed": 13, "n_points": 15, "dim": 6, "spread": 0.5, "bandwidth": 0.15, "steps": 15, "n_samples": 60}),
    invalid_examples=({"dim": 20}, {"bandwidth": 0.0}),
    assumptions=("Linear (PCA) autoencoder with a 2D latent", "Latent density modelled by a Gaussian kernel mixture"),
    limitations=(TOY, "Real latent diffusion uses a learned convolutional VAE and a neural denoiser"),
    compute=_ld_compute, oracle=_ld_oracle, teach=_ld_teach,
    oracle_method="Independent eigendecomposition of the scatter matrix; decoded samples checked to lie in the principal plane",
    result_kind="sampled", difficulty="advanced",
    prerequisites=("ml.generative_ai.autoencoder_latent", "ml.generative_ai.reverse_denoising"),
    visual_family="plot", tags=("diffusion", "latent"))


# ============================================================================ conditional generation & CFG


def _cfg_compute(p):
    mix = gn.make_mixture([0.5, 0.5], [[p["mean_a"]], [p["mean_b"]]], [p["sd"], p["sd"]], labels=[0, 1])
    sched = gn.noise_schedule("cosine", 100)
    label = 0 if p["target"] == "a" else 1
    ws = sorted({0.0, 0.5, 1.0, 2.0, p["guidance"]})
    lo, hi = min(p["mean_a"], p["mean_b"]) - 3 * p["sd"] - 1, max(p["mean_a"], p["mean_b"]) + 3 * p["sd"] + 1
    edges = np.linspace(lo, hi, 13)
    rows, frames = [], []
    for w in ws:
        s = gn.ddim_sample(mix, sched, p["n_samples"], steps=30, seed=p["seed"], label=label, guidance=w)["samples"]
        resp = gn.mixture_score(s, mix, 1.0)["responsibilities"][:, label]
        h, _ = np.histogram(np.clip(s[:, 0], lo, hi), bins=edges)
        frames.append((w, (h / p["n_samples"]).tolist()))
        rows.append({"w": w, "on_target": float(np.mean(resp > 0.5)), "mean": float(s.mean()), "sd": float(s.std())})
    unc = gn.ddim_sample(mix, sched, p["n_samples"], steps=30, seed=p["seed"])["samples"]
    ab = float(sched["alpha_bar"][49])
    probe = np.array([[0.5 * (p["mean_a"] + p["mean_b"])]])
    eu = gn.mixture_score(probe, mix, ab)["eps_hat"][0, 0]
    ec = gn.mixture_score(probe, gn.make_mixture([1.0], [[p["mean_a"] if label == 0 else p["mean_b"]]], [p["sd"]]), ab)["eps_hat"][0, 0]
    eg = float(gn.classifier_free_guidance([eu], [ec], p["guidance"])[0])
    mine = next(r for r in rows if r["w"] == p["guidance"])
    w0 = next(r for r in rows if r["w"] == 0.0)
    return {"guidance_values": ws, "rows": rows, "hist_frames": frames,
            "bin_labels": [fmt(0.5 * (a + b), 2) for a, b in zip(edges, edges[1:])],
            "w0_matches_unconditional": bool(np.array_equal(
                gn.ddim_sample(mix, sched, p["n_samples"], steps=30, seed=p["seed"], label=label, guidance=0.0)["samples"], unc)),
            "probe_x": float(probe[0, 0]), "probe_alpha_bar": ab, "eps_uncond": eu, "eps_cond": ec, "eps_guided": eg,
            "on_target": mine["on_target"], "on_target_w0": w0["on_target"],
            "on_target_w1": next(r for r in rows if r["w"] == 1.0)["on_target"],
            "target_mean": p["mean_a"] if label == 0 else p["mean_b"]}


def _cfg_oracle(p, e):
    ab, x = e["probe_alpha_bar"], e["probe_x"]
    m = e["target_mean"]
    v = ab * p["sd"] ** 2 + 1 - ab
    ec = -math.sqrt(1 - ab) * (-(x - math.sqrt(ab) * m) / v)
    w = [0.5, 0.5]
    fd = ref.central_difference(lambda z: ref.mixture_log_density_loops(z, w, [[p["mean_a"]], [p["mean_b"]]],
                                                                       [p["sd"], p["sd"]], ab), [x])[0]
    eu = -math.sqrt(1 - ab) * fd
    n = p["n_samples"]
    return [close("conditional_eps_closed_form", e["eps_cond"], ec, tol=1e-9, method="single-Gaussian score in closed form"),
            close("unconditional_eps_fd", e["eps_uncond"], eu, tol=1e-6, method="finite-difference mixture score"),
            close("guidance_combination", e["eps_guided"], eu + p["guidance"] * (ec - eu), tol=1e-6,
                  method="ε_u + w(ε_c − ε_u) by hand"),
            holds("w0_is_unconditional", e["w0_matches_unconditional"], "w = 0 reproduces unconditional samples", "identity"),
            holds("unconditional_balance", abs(e["on_target_w0"] - 0.5) <= 5 * math.sqrt(0.25 / n) + 0.04,
                  f"w = 0 on-target fraction {e['on_target_w0']:.3g} vs 0.5", "binomial bound"),
            holds("conditional_hits_class", e["on_target_w1"] >= 0.9, f"w = 1 on-target {e['on_target_w1']:.3g} ≥ 0.9",
                  "well-separated classes")]


def _cfg_teach(p, e):
    frames = e["hist_frames"]
    rows = e["rows"]
    lbl = "A" if p["target"] == "a" else "B"
    bars = BarsView(
        title="Turning up the guidance weight", values=tuple(frames[-1][1]), labels=tuple(e["bin_labels"]),
        frames=tuple((w, tuple(v), ()) for w, v in frames),
        beats=(Beat(f"Two classes, A near {fmt(p['mean_a'], 3)} and B near {fmt(p['mean_b'], 3)}, with equal weight. We ask for class {lbl}.",
                    step="ε̃ = ε_u + w (ε_c − ε_u)"),
               Beat(f"At guidance zero the prompt is ignored: only {fmt(100 * e['on_target_w0'], 3)} percent land in class {lbl}.",
                    step=f"w = 0: {fmt(100 * e['on_target_w0'], 3)}% on target"),
               Beat("Increase w and the histogram migrates to the requested class.",
                    animate=("bars", 0, len(frames) - 1)),
               Beat(f"At w equal to {fmt(p['guidance'], 3)}, {fmt(100 * e['on_target'], 3)} percent are on target.",
                    step=f"w = {fmt(p['guidance'], 3)}: {fmt(100 * e['on_target'], 3)}% on target")),
        panel_title="Classifier-free guidance", evidence=("hist_frames", "on_target"))
    table = TableView(
        title="Guidance trades diversity for fidelity", headers=("w", "on target", "mean", "spread"),
        rows=tuple((fmt(r["w"], 3), fmt(100 * r["on_target"], 3) + "%", fmt(r["mean"], 3), fmt(r["sd"], 3)) for r in rows),
        beats=(Beat("The table lists each guidance weight with the share on target, the mean and the spread."),
               Beat("Beyond w equal to one the samples are pushed past the class centre and the spread shrinks: less variety.")),
        evidence=("rows",))
    return Teaching(
        hook="How does a text-to-image model make the picture follow the prompt more strongly?",
        intuition="Compare what the model would do with and without the prompt, then exaggerate the difference.",
        steps=(Step("conditional model: ε_c = ε(x_t, t, y)", "Conditioning on the label y gives a class-specific denoiser."),
               Step("unconditional model: ε_u = ε(x_t, t, ∅)", "The same model with the label dropped."),
               Step("ε̃ = ε_u + w (ε_c − ε_u)", "Guidance extrapolates from unconditional toward conditional."),
               Step("w = 0 ignores y; w = 1 is plain conditioning; w > 1 sharpens", "One knob trades variety for fidelity.")),
        visuals=(bars, table),
        takeaway="Classifier-free guidance mixes conditional and unconditional noise predictions; larger w follows the condition more but with less diversity.",
        misconception=("higher guidance is always better", "past w = 1 samples overshoot the class and lose diversity"),
        result_lines=(f"w = {fmt(p['guidance'], 3)}: {fmt(100 * e['on_target'], 3)}% on target",
                      f"guided ε at the probe = {fmt(e['eps_guided'], 4)}"),
        practice=(Practice(f"With ε_u = {fmt(e['eps_uncond'], 4)}, ε_c = {fmt(e['eps_cond'], 4)} and w = {fmt(p['guidance'], 3)}, what is ε̃?",
                           fmt(e["eps_guided"], 4), "Compute ε_u + w(ε_c − ε_u)."),),
        formal_note="Ho & Salimans. Scores here are exact for a two-class Gaussian mixture; no classifier or network.",
        application="Text-to-image and text-to-audio diffusion models expose this as the 'guidance scale'.")


CFG = Capability(
    id="ml.generative_ai.classifier_free_guidance", domain="ai_ml", category=CAT,
    title="Conditional generation and classifier-free guidance",
    summary="Condition a 1D diffusion model on a class and sweep the guidance weight.",
    objectives=("Condition a generator on a label", "Compute the guided noise prediction",
                "Explain the fidelity–diversity trade-off"),
    topics=("Conditional generation", "Classifier-free guidance"),
    params=(p_float("mean_a", -2.0, -3.0, -1.0, "Class A centre"), p_float("mean_b", 2.0, 1.0, 3.0, "Class B centre"),
            p_float("sd", 0.5, 0.2, 0.7, "Class standard deviation"), p_choice("target", "b", ("a", "b"), "Requested class"),
            p_float("guidance", 3.0, 0.0, 6.0, "Guidance weight w"), p_int("n_samples", 600, 200, 1000, "Samples per setting"),
            p_int("seed", 5, 0, 9999, "Seed")),
    examples=({"mean_a": -2.0, "mean_b": 2.0, "sd": 0.5, "target": "b", "guidance": 3.0, "n_samples": 600, "seed": 5},
              {"mean_a": -1.5, "mean_b": 1.5, "sd": 0.4, "target": "a", "guidance": 1.5, "n_samples": 500, "seed": 2},
              {"mean_a": -2.5, "mean_b": 2.5, "sd": 0.7, "target": "a", "guidance": 4.0, "n_samples": 400, "seed": 8}),
    invalid_examples=({"target": "c"}, {"guidance": -1.0}),
    assumptions=("Two equally weighted 1D Gaussian classes", "Exact class-conditional and unconditional scores",
                 "DDIM sampling with 30 steps on a cosine schedule"),
    limitations=(TOY, "Real models learn ε_c and ε_u with one network by randomly dropping the condition"),
    compute=_cfg_compute, oracle=_cfg_oracle, teach=_cfg_teach,
    oracle_method="Closed-form single-Gaussian score, finite-difference mixture score, hand-computed guidance combination",
    result_kind="sampled", difficulty="advanced", prerequisites=("ml.generative_ai.reverse_denoising",),
    visual_family="bars", tags=("diffusion", "guidance", "conditional"))


# ============================================================================ autoregressive generation

CORPORA = {
    "pets": ("the cat sat on the mat", "the cat ate the fish", "the dog sat on the rug", "a dog ate the bone",
             "the cat saw a dog"),
    "weather": ("the sky is blue", "the sky is grey today", "rain is cold", "the sun is warm today", "the rain is warm"),
    "kitchen": ("we bake bread", "we bake a cake", "they eat bread", "they eat a warm cake", "we eat soup"),
}


def _tok(w: str) -> str:
    return "END" if w == "</s>" else w


def _ar_compute(p):
    sents = [s.split() for s in CORPORA[p["corpus"]]]
    model = tx.ngram_model(sents, 2, alpha=p["alpha"])
    top_k = None if p["top_k"] == 0 else p["top_k"]
    gen = tx.generate_from_ngram(model, [], max_new_tokens=10, temperature=p["temperature"], top_k=top_k, seed=p["seed"])
    toks = gen["tokens"]
    fac = gn.autoregressive_factorization(model, toks)
    vocab = model["vocab"]
    shown = vocab[:16]
    frames = []
    for i, step in enumerate(gen["trace"][:10]):
        dist = tx.ngram_distribution(model, step["context"])
        frames.append((float(i), [dist[w] for w in shown], [shown.index(step["token"])] if step["token"] in shown else []))
    return {"tokens": toks, "generated_text": " ".join(toks), "factors": [f["probability"] for f in fac["factors"]],
            "factor_tokens": [f["token"] for f in fac["factors"]], "log_probability": fac["log_probability"],
            "probability": fac["probability"], "vocab_shown": shown, "frames": frames,
            "kept": [s["kept"] for s in gen["trace"]], "drawn": [s["token"] for s in gen["trace"]],
            "uniforms": [s["uniform"] for s in gen["trace"]], "vocab_size": len(vocab)}


def _ar_oracle(p, e):
    sents = [s.split() for s in CORPORA[p["corpus"]]]
    toks = e["tokens"] + ["</s>"]
    prev = ["<s>"] + e["tokens"]
    exact = [float(ref.bigram_probability(sents, a, b, p["alpha"])) for a, b in zip(prev, toks)]
    logp = sum(math.log(x) for x in exact) if all(x > 0 for x in exact) else -math.inf
    return [all_close("chain_rule_factors", e["factors"], exact, tol=1e-12, method="exact bigram count ratios"),
            close("log_probability", e["log_probability"], logp, tol=1e-10, method="sum of log factors"),
            holds("drawn_tokens_in_support", all(d in k for d, k in zip(e["drawn"], e["kept"])),
                  "every sampled token was in the kept (top-k) set", "trace invariant"),
            holds("ends_with_stop", e["drawn"][-1] == "</s>" or len(e["drawn"]) == 10,
                  "generation stops at </s> or the length limit", "trace invariant")]


def _ar_teach(p, e):
    frames = e["frames"]
    shown = e["vocab_shown"]
    bars = BarsView(
        title="Predict, sample, append, repeat", values=tuple(frames[0][1]), labels=tuple(_tok(w) for w in shown),
        frames=tuple((t, tuple(v), tuple(h)) for t, v, h in frames), normalized=len(shown) == e["vocab_size"],
        beats=(Beat("The model only ever answers one question: given the words so far, what comes next?",
                    step="P(x_t | x_<t)"),
               Beat(f"Each step it shows a distribution over the vocabulary, draws one word with temperature {fmt(p['temperature'], 3)}, and appends it.",
                    animate=("bars", 0, len(frames) - 1) if len(frames) > 1 else None,
                    step="sample → append → repeat"),
               Beat(f"The generated sentence is: {e['generated_text']}.", step=" ".join(e["tokens"])[:80] or "(empty)")),
        panel_title="Autoregressive sampling", evidence=("frames", "tokens"))
    table = TableView(
        title="The chain rule, factor by factor", headers=("next token", "P(token | previous)"),
        rows=tuple((_tok(t), fmt(f, 4)) for t, f in zip(e["factor_tokens"], e["factors"])),
        beats=(Beat("The probability of the whole sentence is the product of one conditional probability per token."),
               Beat(f"Multiplying these factors gives {fmt(e['probability'], 4)}; the log probability is {fmt(e['log_probability'], 4)}.",
                    step=f"log P = {fmt(e['log_probability'], 4)}")),
        panel_title="Chain rule", evidence=("factors", "log_probability"))
    return Teaching(
        hook="A language model writes a whole paragraph. Yet it only ever predicts one word. How?",
        intuition="Any joint probability can be built one piece at a time: first word, then the next given the first, and so on.",
        steps=(Step("P(x₁, …, x_m) = Π_t P(x_t | x₁, …, x_{t−1})", "The chain rule of probability; no approximation."),
               Step("bigram model: P(x_t | x_{t−1}) = count(x_{t−1} x_t) / count(x_{t−1})", "Our toy model looks back one word."),
               Step("generate: sample x_t, append, condition on it next", "Generation repeats the same prediction step."),
               Step("training: minimize −Σ log P(x_t | x_<t)", "Transformers optimize exactly this, with longer context.")),
        visuals=(bars, table),
        takeaway="Autoregressive generation factorizes a sequence's probability by the chain rule and samples one token at a time.",
        misconception=("the model plans the whole sentence in advance", "it commits to one token at a time; earlier choices condition later ones"),
        result_lines=(f"generated: {e['generated_text']}"[:90], f"log P = {fmt(e['log_probability'], 4)}"),
        practice=(Practice("What is the probability of the generated sentence under the model?", fmt(e["probability"], 4),
                           "Multiply the conditional probabilities in the table."),),
        formal_note="Bigram (n = 2) model with add-alpha smoothing; temperature and top-k change sampling, not the model probabilities.",
        application="GPT-style language models, autoregressive image and audio tokens, and code completion.")


AUTOREGRESSIVE = Capability(
    id="ml.generative_ai.autoregressive_generation", domain="ai_ml", category=CAT,
    title="Autoregressive generation and the chain rule",
    summary="Sample a sentence from a bigram model token by token and factor its probability.",
    objectives=("State the chain-rule factorization", "Trace token-by-token sampling", "Compute a sequence probability"),
    topics=("Autoregressive generation",),
    params=(p_choice("corpus", "pets", tuple(CORPORA), "Training sentences"),
            p_float("alpha", 0.0, 0.0, 1.0, "Add-alpha smoothing"), p_float("temperature", 1.0, 0.3, 2.0, "Sampling temperature"),
            p_int("top_k", 0, 0, 8, "Keep only the k most likely tokens (0 = all)"), p_int("seed", 1, 0, 9999, "Sampling seed")),
    examples=({"corpus": "pets", "alpha": 0.0, "temperature": 1.0, "top_k": 0, "seed": 1},
              {"corpus": "weather", "alpha": 0.0, "temperature": 0.7, "top_k": 3, "seed": 4},
              {"corpus": "kitchen", "alpha": 0.5, "temperature": 1.2, "top_k": 0, "seed": 2}),
    invalid_examples=({"corpus": "news"}, {"temperature": 0.0}),
    assumptions=("Bigram language model trained on a handful of sentences", "Each sentence ends with an explicit end token"),
    limitations=(TOY, "Transformers condition on the whole prefix, not just the previous word"),
    compute=_ar_compute, oracle=_ar_oracle, teach=_ar_teach,
    oracle_method="Exact bigram count ratios (Fractions) for every factor; trace invariants for sampling",
    result_kind="exact", difficulty="introductory", visual_family="bars", tags=("language model", "sampling"))


CAPABILITIES = (AUTOENCODER, VAE, GAN_THEORY, GAN_TRAIN, FORWARD, REVERSE, LATENT, CFG, AUTOREGRESSIVE)

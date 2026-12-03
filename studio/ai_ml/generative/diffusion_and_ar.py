"""Forward/reverse diffusion, latent DDPM, classifier-free guidance, and AR LM."""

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
)
from studio.advanced.visuals import (
    BarsView,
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
from studio.mathcore.ml import text as tx
from studio.mathcore.reference import ml_seq_ref as ref
from studio.ai_ml.generative.common import CAT, TOY, _sub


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

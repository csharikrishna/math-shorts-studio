"""Generative-model mathematics in closed form or on tiny parameter counts.

* Autoencoders: the optimal linear autoencoder (PCA via SVD) and a tiny gradient-trained one;
  latent interpolation (linear / spherical).
* VAE pieces: reparameterization, Gaussian KL in closed form, the ELBO of a 1D linear-Gaussian
  model where log p(x) and the true posterior are exact (so the ELBO gap is visible).
* GAN in 1D: optimal discriminator, value at D* = -log 4 + 2 JS, a few seeded alternating steps.
* Diffusion with analytic scores of Gaussian mixtures (no neural network): schedules, forward
  noising, closed-form posterior, DDPM / DDIM sampling, latent diffusion in a PCA latent, and
  classifier-free guidance on class-conditional analytic scores.

All of this is an educational model; production generators learn the score / decoder with
large networks. Everything here is small, seeded and recorded.
"""

from __future__ import annotations

import math

import numpy as np

from studio.mathcore._util import EngineError, MAX_ITER, check_size, require_finite, rng
from studio.mathcore import linalg as la
from studio.mathcore.ml import text as _text
from studio.mathcore.ml.neural import gelu, layer_norm, sigmoid, softmax

MAX_POINTS = 400
MAX_FEATURES = 12
MAX_COMPONENTS = 32
MAX_MIX_DIM = 4
MAX_T = 1000
MAX_SAMPLES_GEN = 2000
LOG_2PI = math.log(2 * math.pi)


def _data(x, name: str = "data") -> np.ndarray:
    m = np.asarray(x, dtype=float)
    if m.ndim == 1:
        m = m[:, None]
    if m.ndim != 2 or not 2 <= m.shape[0] <= MAX_POINTS or not 1 <= m.shape[1] <= MAX_FEATURES:
        raise EngineError(f"{name} must be (2..{MAX_POINTS}) x (1..{MAX_FEATURES})")
    if not np.all(np.isfinite(m)):
        raise EngineError(f"{name} contains non-finite values")
    return m


def _trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    return float(np.sum((y[1:] + y[:-1]) * np.diff(x)) / 2)


def _normal_pdf(x, mu, sd):
    return np.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * math.sqrt(2 * math.pi))


# ---------------------------------------------------------------------------- autoencoders

def linear_autoencoder(data, k: int) -> dict:
    """Optimal rank-k linear autoencoder = PCA. Encoder z = (x - mean) V_k, decoder x = z V_k^T + mean.

    The total squared reconstruction error equals the sum of discarded scatter eigenvalues.
    """
    X = _data(data)
    d = X.shape[1]
    check_size(k, d, "latent dimension k")
    mean = X.mean(axis=0)
    Xc = X - mean
    s = la.svd(Xc.T @ Xc)                      # scatter matrix: right singular vectors = principal axes
    V = s.Vt[:k].T
    Z = Xc @ V
    recon = Z @ V.T + mean
    err = float(np.sum((X - recon) ** 2))
    return {"mean": mean, "components": V, "latent": Z, "reconstruction": recon, "squared_error": err,
            "eigenvalues": s.S, "discarded_energy": float(np.sum(s.S[k:]))}


def autoencoder_loss_and_grads(data, w_enc, w_dec, b_dec) -> dict:
    """L = (1/n) sum_i ||x_i W_e W_d + b - x_i||^2 and its exact gradients (R = residual)."""
    X = _data(data)
    We, Wd = np.asarray(w_enc, dtype=float), np.asarray(w_dec, dtype=float)
    b = np.asarray(b_dec, dtype=float).reshape(-1)
    n, d = X.shape
    if We.ndim != 2 or We.shape[0] != d or Wd.shape != (We.shape[1], d) or b.size != d:
        raise EngineError("w_enc must be d x k, w_dec k x d and b_dec length d")
    Z = X @ We
    R = Z @ Wd + b - X
    return {"loss": float(np.sum(R ** 2) / n), "grad_enc": 2 / n * X.T @ R @ Wd.T, "grad_dec": 2 / n * Z.T @ R,
            "grad_bias": 2 / n * R.sum(axis=0)}


def train_tiny_autoencoder(data, k: int, *, epochs: int = 300, learning_rate: float = 0.05, seed: int = 0) -> dict:
    """Full-batch gradient descent on the linear autoencoder; records the loss every epoch.

    Converges toward the PCA error (``linear_autoencoder``) for a small enough learning rate.
    """
    X = _data(data)
    d = X.shape[1]
    check_size(k, d, "latent dimension k")
    check_size(epochs, MAX_ITER, "epochs")
    if not 0 < learning_rate <= 1:
        raise EngineError("learning_rate must be in (0, 1]")
    g = rng(seed)
    We = g.normal(0, 0.3, (d, k))
    Wd = g.normal(0, 0.3, (k, d))
    b = np.zeros(d)
    history = []
    for _ in range(epochs):
        r = autoencoder_loss_and_grads(X, We, Wd, b)
        history.append(r["loss"])
        We -= learning_rate * r["grad_enc"]
        Wd -= learning_rate * r["grad_dec"]
        b -= learning_rate * r["grad_bias"]
        require_finite(We, "autoencoder weights")
    final = autoencoder_loss_and_grads(X, We, Wd, b)["loss"]
    history.append(final)
    return {"w_enc": We, "w_dec": Wd, "b_dec": b, "loss_history": history, "final_loss": final}


def latent_interpolation(z_a, z_b, steps: int, *, decoder=None, offset=None, spherical: bool = False) -> dict:
    """Points z(t) between two latents (linear, or slerp), optionally decoded by z W + offset."""
    a = np.asarray(z_a, dtype=float).reshape(-1)
    b = np.asarray(z_b, dtype=float).reshape(-1)
    if a.shape != b.shape or a.size > MAX_FEATURES or not np.all(np.isfinite(np.r_[a, b])):
        raise EngineError("latents must be finite and the same length")
    check_size(steps, 64, "steps")
    ts = np.linspace(0, 1, steps + 1)
    if spherical:
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na == 0 or nb == 0:
            raise EngineError("spherical interpolation needs non-zero latents")
        om = math.acos(float(np.clip(a @ b / (na * nb), -1, 1)))
        if om < 1e-12:
            path = np.array([a + t * (b - a) for t in ts])
        else:
            path = np.array([(math.sin((1 - t) * om) * a + math.sin(t * om) * b) / math.sin(om) for t in ts])
    else:
        path = np.array([(1 - t) * a + t * b for t in ts])
    out = {"t": ts, "latents": path}
    if decoder is not None:
        W = np.asarray(decoder, dtype=float)
        off = np.zeros(W.shape[1]) if offset is None else np.asarray(offset, dtype=float)
        out["decoded"] = path @ W + off
    return out


# ---------------------------------------------------------------------------- VAE pieces

def reparameterize(mu, log_var, *, seed: int | None = None, eps=None) -> dict:
    """z = mu + sigma * eps with sigma = exp(log_var / 2) and eps ~ N(0, I) (seeded or given)."""
    m = np.asarray(mu, dtype=float).reshape(-1)
    lv = np.asarray(log_var, dtype=float).reshape(-1)
    if m.shape != lv.shape or m.size > MAX_FEATURES or np.any(np.abs(lv) > 50):
        raise EngineError("mu and log_var must match (<= 12 entries, |log_var| <= 50)")
    if eps is None:
        if seed is None:
            raise EngineError("pass a seed or an explicit eps")
        e = rng(seed).standard_normal(m.size)
    else:
        e = np.asarray(eps, dtype=float).reshape(-1)
        if e.shape != m.shape:
            raise EngineError("eps must match mu")
    sigma = np.exp(0.5 * lv)
    # dz/dmu = 1 and dz/dlog_var = 0.5 sigma eps: gradients flow through the deterministic path.
    return {"eps": e, "sigma": sigma, "z": m + sigma * e, "dz_dmu": np.ones_like(m), "dz_dlog_var": 0.5 * sigma * e}


def gaussian_kl(mu_q, var_q, mu_p=None, var_p=None) -> float:
    """KL(N(mu_q, diag var_q) || N(mu_p, diag var_p)) = 0.5 sum [ln(var_p/var_q) + (var_q + (mu_q-mu_p)^2)/var_p - 1].

    Defaults to the standard-normal prior used by VAEs.
    """
    mq = np.asarray(mu_q, dtype=float).reshape(-1)
    vq = np.asarray(var_q, dtype=float).reshape(-1)
    mp = np.zeros_like(mq) if mu_p is None else np.asarray(mu_p, dtype=float).reshape(-1)
    vp = np.ones_like(mq) if var_p is None else np.asarray(var_p, dtype=float).reshape(-1)
    if not (mq.shape == vq.shape == mp.shape == vp.shape) or np.any(vq <= 0) or np.any(vp <= 0):
        raise EngineError("means and positive variances must share a shape")
    return float(0.5 * np.sum(np.log(vp / vq) + (vq + (mq - mp) ** 2) / vp - 1))


def linear_gaussian_elbo(x: float, mu_q: float, var_q: float, *, a: float = 1.0, b: float = 0.0,
                         noise_var: float = 1.0, mc_samples: int = 0, seed: int = 0) -> dict:
    """1D latent model p(z) = N(0,1), p(x|z) = N(a z + b, s^2) with encoder q(z) = N(mu_q, var_q).

    E_q[log p(x|z)] = -0.5 ln(2 pi s^2) - ((x - a mu_q - b)^2 + a^2 var_q) / (2 s^2)
    ELBO = E_q[log p(x|z)] - KL(q || p(z)) ;  log p(x) = log N(x; b, a^2 + s^2)
    gap  = log p(x) - ELBO = KL(q || p(z|x)) >= 0, zero at the exact posterior.
    """
    for v, nm in ((x, "x"), (mu_q, "mu_q"), (a, "a"), (b, "b")):
        if not math.isfinite(v):
            raise EngineError(f"{nm} must be finite")
    if var_q <= 0 or noise_var <= 0:
        raise EngineError("variances must be positive")
    exp_ll = -0.5 * math.log(2 * math.pi * noise_var) - ((x - a * mu_q - b) ** 2 + a * a * var_q) / (2 * noise_var)
    kl = gaussian_kl([mu_q], [var_q])
    elbo = exp_ll - kl
    marg_var = a * a + noise_var
    log_px = -0.5 * math.log(2 * math.pi * marg_var) - (x - b) ** 2 / (2 * marg_var)
    post_var = 1 / (1 + a * a / noise_var)
    post_mu = post_var * a * (x - b) / noise_var
    out = {"expected_log_likelihood": exp_ll, "kl": kl, "elbo": elbo, "log_evidence": log_px, "gap": log_px - elbo,
           "posterior_mean": post_mu, "posterior_variance": post_var,
           "kl_to_posterior": gaussian_kl([mu_q], [var_q], [post_mu], [post_var])}
    if mc_samples:
        check_size(mc_samples, 20_000, "mc_samples")
        z = mu_q + math.sqrt(var_q) * rng(seed).standard_normal(mc_samples)
        ll = -0.5 * math.log(2 * math.pi * noise_var) - (x - a * z - b) ** 2 / (2 * noise_var)
        out["elbo_monte_carlo"] = float(ll.mean()) - kl
    return out


# ---------------------------------------------------------------------------- 1D GAN

def optimal_discriminator(x, data=(0.0, 1.0), generator=(0.0, 1.0)) -> np.ndarray:
    """D*(x) = p_data(x) / (p_data(x) + p_g(x)) for Gaussian p_data and p_g given as (mean, sd)."""
    xs = np.asarray(x, dtype=float)
    pd = _normal_pdf(xs, *data)
    pg = _normal_pdf(xs, *generator)
    return pd / (pd + pg)


def _grid_for(*gaussians, points: int = 4001) -> np.ndarray:
    lo = min(m - 10 * s for m, s in gaussians)
    hi = max(m + 10 * s for m, s in gaussians)
    return np.linspace(lo, hi, points)


def gan_divergences(data=(0.0, 1.0), generator=(1.0, 1.0)) -> dict:
    """JS(p_data, p_g) by quadrature and the GAN value at the optimal discriminator.

    V(D*, G) = E_data[log D*] + E_g[log(1 - D*)] = -log 4 + 2 JS(p_data || p_g).
    """
    for m, s in (data, generator):
        if not (math.isfinite(m) and math.isfinite(s) and s > 0):
            raise EngineError("Gaussians are (mean, sd) with sd > 0")
    x = _grid_for(data, generator)
    pd, pg = _normal_pdf(x, *data), _normal_pdf(x, *generator)
    mix = 0.5 * (pd + pg)
    tiny = 1e-300
    kl_pm = _trapezoid(pd * np.log(np.maximum(pd, tiny) / np.maximum(mix, tiny)), x)
    kl_gm = _trapezoid(pg * np.log(np.maximum(pg, tiny) / np.maximum(mix, tiny)), x)
    js = 0.5 * (kl_pm + kl_gm)
    d = pd / np.maximum(pd + pg, tiny)
    value = _trapezoid(pd * np.log(np.maximum(d, tiny)) + pg * np.log(np.maximum(1 - d, tiny)), x)
    return {"js": js, "value_at_optimal_d": value, "minus_log4_plus_2js": -math.log(4) + 2 * js}


_sig = sigmoid


def gan_losses_and_grads(real, z, gen_params, disc_params) -> dict:
    """Generator g(z) = a z + b; discriminator D(x) = sigmoid(w0 + w1 x + w2 x^2).

    D maximizes J_D = mean log D(x_real) + mean log(1 - D(g(z))).
    G minimizes the non-saturating loss L_G = -mean log D(g(z)). Exact gradients returned.
    """
    xr = np.asarray(real, dtype=float).reshape(-1)
    zz = np.asarray(z, dtype=float).reshape(-1)
    a, b = (float(v) for v in gen_params)
    w = np.asarray(disc_params, dtype=float).reshape(3)
    xf = a * zz + b
    phi = lambda x: np.stack([np.ones_like(x), x, x * x], axis=1)  # noqa: E731
    fr, ff = phi(xr) @ w, phi(xf) @ w
    dr, df = _sig(fr), _sig(ff)
    eps = 1e-12
    j_d = float(np.mean(np.log(dr + eps)) + np.mean(np.log(1 - df + eps)))
    grad_w = np.mean((1 - dr)[:, None] * phi(xr), axis=0) - np.mean(df[:, None] * phi(xf), axis=0)
    l_g = float(-np.mean(np.log(df + eps)))
    dl_dx = -(1 - df) * (w[1] + 2 * w[2] * xf)
    return {"generated": xf, "d_real": dr, "d_fake": df, "disc_objective": j_d, "grad_disc": grad_w,
            "gen_loss": l_g, "grad_gen": np.array([np.mean(dl_dx * zz), np.mean(dl_dx)])}


def gan_train_1d(data_mean: float = 2.0, data_sd: float = 0.5, *, steps: int = 200, batch: int = 64,
                 lr_disc: float = 0.05, lr_gen: float = 0.02, seed: int = 0) -> dict:
    """A few seeded alternating steps (D ascent then G descent) on a 2-parameter generator."""
    check_size(steps, MAX_ITER, "steps")
    check_size(batch, 512, "batch")
    if not data_sd > 0:
        raise EngineError("data_sd must be positive")
    g = rng(seed)
    gen = np.array([1.0, 0.0])
    disc = np.zeros(3)
    history = []
    for t in range(steps):
        real = data_mean + data_sd * g.standard_normal(batch)
        z = g.standard_normal(batch)
        r = gan_losses_and_grads(real, z, gen, disc)
        disc = disc + lr_disc * r["grad_disc"]
        r2 = gan_losses_and_grads(real, z, gen, disc)
        gen = gen - lr_gen * r2["grad_gen"]
        require_finite(np.r_[gen, disc], "GAN parameters")
        history.append({"step": t, "a": float(gen[0]), "b": float(gen[1]), "disc": disc.copy(),
                        "disc_objective": r["disc_objective"], "gen_loss": r2["gen_loss"]})
    return {"generator": gen, "discriminator": disc, "history": history,
            "final_divergences": gan_divergences((data_mean, data_sd), (float(gen[1]), abs(float(gen[0])) or 1e-6))}


# ---------------------------------------------------------------------------- diffusion

def noise_schedule(kind: str = "linear", steps: int = 100, *, beta_start: float = 1e-4, beta_end: float = 0.02,
                   s: float = 0.008) -> dict:
    """Linear betas, or cosine: alpha_bar(t) = f(t)/f(0), f(t) = cos^2(((t/T) + s)/(1 + s) * pi/2),
    beta_t = 1 - alpha_bar_t / alpha_bar_{t-1} (clipped at 0.999). Index i holds timestep t = i + 1."""
    check_size(steps, MAX_T, "steps")
    if kind == "linear":
        if not 0 < beta_start <= beta_end < 1:
            raise EngineError("need 0 < beta_start <= beta_end < 1")
        betas = np.linspace(beta_start, beta_end, steps)
    elif kind == "cosine":
        t = np.arange(steps + 1) / steps
        f = np.cos((t + s) / (1 + s) * math.pi / 2) ** 2
        ab = f / f[0]
        betas = np.minimum(1 - ab[1:] / ab[:-1], 0.999)
    else:
        raise EngineError("kind must be linear or cosine")
    alphas = 1 - betas
    return {"kind": kind, "T": steps, "betas": betas, "alphas": alphas, "alpha_bar": np.cumprod(alphas)}


def _ab(schedule: dict, t: int) -> float:
    """alpha_bar at timestep t in [0, T] (alpha_bar_0 = 1)."""
    if type(t) is not int or not 0 <= t <= schedule["T"]:
        raise EngineError(f"timestep must be an integer in [0, {schedule['T']}]")
    return 1.0 if t == 0 else float(schedule["alpha_bar"][t - 1])


def forward_diffuse(x0, t: int, schedule: dict, *, seed: int) -> dict:
    """Sample q(x_t | x_0) = N(sqrt(ab_t) x_0, (1 - ab_t) I) as x_t = sqrt(ab) x0 + sqrt(1-ab) eps."""
    x = np.asarray(x0, dtype=float)
    if x.size > MAX_SAMPLES_GEN * MAX_MIX_DIM or not np.all(np.isfinite(x)):
        raise EngineError("x0 too large or non-finite")
    ab = _ab(schedule, t)
    eps = rng(seed).standard_normal(x.shape)
    return {"alpha_bar": ab, "eps": eps, "x_t": math.sqrt(ab) * x + math.sqrt(1 - ab) * eps}


def posterior_mean_variance(x_t, x0, t: int, schedule: dict) -> dict:
    """q(x_{t-1} | x_t, x_0): mean = sqrt(ab_{t-1}) beta_t/(1-ab_t) x0 + sqrt(alpha_t)(1-ab_{t-1})/(1-ab_t) x_t,
    variance = beta_t (1 - ab_{t-1}) / (1 - ab_t)."""
    if type(t) is not int or not 1 <= t <= schedule["T"]:
        raise EngineError("posterior needs 1 <= t <= T")
    beta = float(schedule["betas"][t - 1])
    alpha = 1 - beta
    ab, ab_prev = _ab(schedule, t), _ab(schedule, t - 1)
    c0 = math.sqrt(ab_prev) * beta / (1 - ab)
    ct = math.sqrt(alpha) * (1 - ab_prev) / (1 - ab)
    xt, x0a = np.asarray(x_t, dtype=float), np.asarray(x0, dtype=float)
    return {"coef_x0": c0, "coef_xt": ct, "mean": c0 * x0a + ct * xt, "variance": beta * (1 - ab_prev) / (1 - ab)}


def make_mixture(weights, means, stds, labels=None) -> dict:
    """Validated isotropic Gaussian mixture (optionally with class labels per component)."""
    w = np.asarray(weights, dtype=float).reshape(-1)
    m = np.asarray(means, dtype=float)
    if m.ndim == 1:
        m = m[:, None]
    s = np.asarray(stds, dtype=float).reshape(-1)
    K = w.size
    if not 1 <= K <= MAX_COMPONENTS or m.shape[0] != K or s.size != K or not 1 <= m.shape[1] <= MAX_MIX_DIM:
        raise EngineError(f"mixture needs 1..{MAX_COMPONENTS} components with matching means/stds (dim <= {MAX_MIX_DIM})")
    if np.any(w <= 0) or np.any(s <= 0) or not np.all(np.isfinite(np.r_[w, s, m.ravel()])):
        raise EngineError("weights and stds must be positive and finite")
    lab = None if labels is None else [int(v) for v in labels]
    if lab is not None and len(lab) != K:
        raise EngineError("one label per component")
    return {"weights": w / w.sum(), "means": m, "stds": s, "labels": lab}


def _conditional(mixture: dict, label: int) -> dict:
    if mixture["labels"] is None or label not in mixture["labels"]:
        raise EngineError(f"no component carries label {label}")
    idx = [i for i, v in enumerate(mixture["labels"]) if v == label]
    return make_mixture(mixture["weights"][idx], mixture["means"][idx], mixture["stds"][idx], [label] * len(idx))


def mixture_score(x, mixture: dict, alpha_bar: float = 1.0) -> dict:
    """Score of the diffused mixture p_t = sum_k w_k N(sqrt(ab) mu_k, (ab s_k^2 + 1 - ab) I):

    grad log p_t(x) = sum_k r_k(x) (sqrt(ab) mu_k - x) / v_k  with responsibilities r_k.
    The noise prediction is eps_hat = -sqrt(1 - ab) * score.
    """
    X = np.asarray(x, dtype=float)
    D = mixture["means"].shape[1]
    X = X.reshape(-1, D)
    mu = math.sqrt(alpha_bar) * mixture["means"]
    v = alpha_bar * mixture["stds"] ** 2 + (1 - alpha_bar)
    diff = mu[None, :, :] - X[:, None, :]                     # n x K x D
    logp = (np.log(mixture["weights"])[None, :] - 0.5 * D * np.log(2 * math.pi * v)[None, :]
            - 0.5 * np.sum(diff ** 2, axis=2) / v[None, :])
    mx = logp.max(axis=1, keepdims=True)
    r = np.exp(logp - mx)
    lse = mx[:, 0] + np.log(r.sum(axis=1))
    r /= r.sum(axis=1, keepdims=True)
    score = np.sum(r[:, :, None] * diff / v[None, :, None], axis=1)
    return {"score": score, "responsibilities": r, "log_density": lse,
            "eps_hat": -math.sqrt(max(1 - alpha_bar, 0.0)) * score}


def classifier_free_guidance(eps_uncond, eps_cond, weight: float) -> np.ndarray:
    """eps_guided = eps_uncond + w (eps_cond - eps_uncond); w = 0 -> unconditional, w = 1 -> conditional."""
    u, c = np.asarray(eps_uncond, dtype=float), np.asarray(eps_cond, dtype=float)
    if u.shape != c.shape or not math.isfinite(weight):
        raise EngineError("eps arrays must share a shape and the weight must be finite")
    return u + weight * (c - u)


def _eps(x, mixture, ab, label, guidance):
    eu = mixture_score(x, mixture, ab)["eps_hat"]
    if label is None:
        return eu
    ec = mixture_score(x, _conditional(mixture, label), ab)["eps_hat"]
    return classifier_free_guidance(eu, ec, 1.0 if guidance is None else guidance)


def _sampler_setup(mixture, schedule, n_samples, seed):
    check_size(n_samples, MAX_SAMPLES_GEN, "n_samples")
    g = rng(seed)
    return g, g.standard_normal((n_samples, mixture["means"].shape[1]))


def ddpm_sample(mixture: dict, schedule: dict, n_samples: int, *, seed: int, label: int | None = None,
                guidance: float | None = None, record_every: int = 0) -> dict:
    """Ancestral DDPM sampling with the analytic eps-prediction:

    x_{t-1} = (x_t - beta_t / sqrt(1 - ab_t) eps_hat) / sqrt(alpha_t) + sqrt(beta_t) z   (no noise at t = 1).
    ``label`` + ``guidance`` apply classifier-free guidance. Snapshots every ``record_every`` steps.
    """
    g, x = _sampler_setup(mixture, schedule, n_samples, seed)
    T = schedule["T"]
    path = [{"t": T, "x": x.copy()}]
    for t in range(T, 0, -1):
        beta = float(schedule["betas"][t - 1])
        ab = _ab(schedule, t)
        eps = _eps(x, mixture, ab, label, guidance)
        x = (x - beta / math.sqrt(1 - ab) * eps) / math.sqrt(1 - beta)
        if t > 1:
            x = x + math.sqrt(beta) * g.standard_normal(x.shape)
        if record_every and ((t - 1) % record_every == 0):
            path.append({"t": t - 1, "x": x.copy()})
    require_finite(x, "DDPM samples")
    return {"samples": x, "path": path}


def ddim_sample(mixture: dict, schedule: dict, n_samples: int, *, steps: int = 20, eta: float = 0.0, seed: int,
                label: int | None = None, guidance: float | None = None) -> dict:
    """DDIM on an evenly spaced sub-sequence of timesteps:

    x0_hat = (x_t - sqrt(1 - ab_t) eps) / sqrt(ab_t);
    x_prev = sqrt(ab_prev) x0_hat + sqrt(1 - ab_prev - sigma^2) eps + sigma z,
    sigma = eta sqrt((1 - ab_prev)/(1 - ab_t)) sqrt(1 - ab_t/ab_prev). eta = 0 is deterministic.
    """
    T = schedule["T"]
    check_size(steps, T, "steps")
    if not 0 <= eta <= 1:
        raise EngineError("eta must be in [0, 1]")
    g, x = _sampler_setup(mixture, schedule, n_samples, seed)
    ts = sorted({int(round(v)) for v in np.linspace(T, 1, steps)}, reverse=True)
    path = [{"t": ts[0], "x": x.copy()}]
    for i, t in enumerate(ts):
        t_prev = ts[i + 1] if i + 1 < len(ts) else 0
        ab, ab_prev = _ab(schedule, t), _ab(schedule, t_prev)
        eps = _eps(x, mixture, ab, label, guidance)
        x0 = (x - math.sqrt(1 - ab) * eps) / math.sqrt(ab)
        sigma = eta * math.sqrt((1 - ab_prev) / (1 - ab)) * math.sqrt(max(1 - ab / ab_prev, 0.0))
        x = math.sqrt(ab_prev) * x0 + math.sqrt(max(1 - ab_prev - sigma ** 2, 0.0)) * eps
        if sigma > 0:
            x = x + sigma * g.standard_normal(x.shape)
        path.append({"t": t_prev, "x": x.copy(), "x0_hat": x0})
    require_finite(x, "DDIM samples")
    return {"samples": x, "timesteps": ts, "path": path}


def latent_diffusion(data, k: int, schedule: dict, n_samples: int, *, steps: int = 20, bandwidth: float = 0.3,
                     seed: int) -> dict:
    """Diffusion in a PCA latent: encode data to k dims, model the latent by a Gaussian kernel mixture
    (one component per data point, std = bandwidth), DDIM-sample latents, decode with the PCA decoder."""
    X = _data(data)
    if X.shape[0] > MAX_COMPONENTS:
        raise EngineError(f"latent diffusion toy supports at most {MAX_COMPONENTS} data points")
    check_size(k, min(MAX_MIX_DIM, X.shape[1]), "latent dimension k")
    ae = linear_autoencoder(X, k)
    mix = make_mixture(np.ones(X.shape[0]), ae["latent"], np.full(X.shape[0], bandwidth))
    lat = ddim_sample(mix, schedule, n_samples, steps=steps, seed=seed)
    decoded = lat["samples"] @ ae["components"].T + ae["mean"]
    return {"autoencoder": ae, "latent_samples": lat["samples"], "decoded": decoded, "latent_path": lat["path"]}


def mixture_moments(mixture: dict) -> dict:
    """Exact mean and covariance of the mixture (for checking samplers)."""
    w, m, s = mixture["weights"], mixture["means"], mixture["stds"]
    mean = w @ m
    D = m.shape[1]
    cov = sum(w[i] * (s[i] ** 2 * np.eye(D) + np.outer(m[i] - mean, m[i] - mean)) for i in range(w.size))
    return {"mean": mean, "covariance": cov}


# ---------------------------------------------------------------------------- autoregressive link

def autoregressive_factorization(model: dict, tokens) -> dict:
    """p(x_1..x_m) = prod_i p(x_i | x_<i) using an n-gram model from ``text.ngram_model``:
    the same chain rule that next-token transformers optimize with cross-entropy."""
    r = _text.sentence_log_probability(model, tokens)
    return {"factors": r["terms"], "log_probability": r["log_probability"],
            "probability": math.exp(r["log_probability"]) if math.isfinite(r["log_probability"]) else 0.0}

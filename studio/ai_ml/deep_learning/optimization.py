"""Backpropagation, SGD/momentum, AdamW, and learning-rate schedules."""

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
    p_int_vector,
    p_matrix,
    p_vector,
)
from studio.advanced.visuals import (
    Beat,
    Curve,
    Marker,
    Mover,
    NetworkView,
    PlotView,
    TableView,
    padded_range,
)
from studio.mathcore import optimize as opt
from studio.mathcore.ml import neural as nn
from studio.mathcore.reference import ml_ref
from studio.mathcore.reference import ml_seq_ref as seq_ref
from studio.ai_ml.deep_learning.common import (
    CAT,
    _ACT_NAME,
    _vec,
    _np_act,
    _subsample,
)


# ============================================================================ backpropagation and weight updates

_BP_STEPS = 8
_BP_NAMES = ("W¹[1,1]", "W¹[1,2]", "W¹[1,3]", "W¹[2,1]", "W¹[2,2]", "W¹[2,3]", "b¹[1]", "b¹[2]", "b¹[3]",
             "W²[1]", "W²[2]", "W²[3]", "b²")


def _bp_cross(p):
    if any(v not in (0, 1) for v in p["labels"]) or len(set(p["labels"])) < 2:
        raise ValueError("labels must be 0/1 with both classes present")


def _bp_compute(p):
    X, y, act = np.array(p["points"]), np.array(p["labels"]), p["activation"]
    params0 = nn.init_mlp([2, 3, 1], scheme="xavier", seed=p["seed"])

    def run(th):
        return nn.mlp_loss_and_grads(nn.unflatten_params(th, params0), X, y, loss="bce", activation=act)

    theta0 = nn.flatten_params(params0)
    r = run(theta0)
    analytic = nn.flatten_params(r["grads"])
    fd = ml_ref.central_gradient(lambda th: run(th)["loss"], theta0)
    trace = opt.minimize(lambda th: run(th)["loss"], lambda th: nn.flatten_params(run(th)["grads"]), theta0,
                         method="gd", lr=p["lr"], steps=_BP_STEPS)
    return {"theta0": theta0, "loss0": r["loss"], "analytic": analytic, "fd": fd,
            "max_abs_diff": float(np.max(np.abs(analytic - fd))), "hidden": r["caches"][0]["A"],
            "losses": trace.loss, "theta1": trace.params[1], "grad_norm0": trace.grad_norm[0]}


def _bp_oracle(p, e):
    X, y, act = np.array(p["points"]), np.array(p["labels"], dtype=float), p["activation"]

    def L(th):
        W1, b1, W2, b2 = th[:6].reshape(2, 3), th[6:9], th[9:12], th[12]
        z = _np_act(act, X @ W1 + b1) @ W2 + b2
        return float(np.mean(np.logaddexp(0.0, z) - y * z))

    def logits(th):
        return _np_act(act, X @ th[:6].reshape(2, 3) + th[6:9]) @ th[9:12] + th[12]

    th0, th1 = np.array(e["theta0"]), np.array(e["theta1"])
    fd = seq_ref.central_difference(L, th0, h=1e-5)
    return [close("loss_high_precision", e["loss0"], ml_ref.mp_bce_logits(y.tolist(), logits(th0).tolist()), tol=1e-10,
                  method="mpmath binary cross-entropy"),
            all_close("backprop_vs_finite_difference", e["analytic"], fd, tol=1e-7,
                      method="central differences of an independent closed-form network"),
            all_close("weight_update_rule", th1, th0 - p["lr"] * np.array(e["analytic"]), tol=1e-10, method="θ ← θ − η∇L"),
            close("loss_after_update", e["losses"][1], L(th1), tol=1e-10, method="closed-form loss at θ₁"),
            holds("displayed_fd_agrees", e["max_abs_diff"] < 1e-6, f"max |backprop − fd| = {e['max_abs_diff']:.2e}")]


def _bp_teach(p, e):
    name = _ACT_NAME[p["activation"]]
    an, fd = e["analytic"], e["fd"]
    nodes = ((-2.6, 0.8), (-2.6, -0.8), (-0.6, 1.4), (-0.6, 0.0), (-0.6, -1.4), (1.2, 0.0), (2.7, 0.0))
    labels = ("x1", "x2", "h1", "h2", "h3", "logit", "loss")
    edges = ((0, 2), (0, 3), (0, 4), (1, 2), (1, 3), (1, 4), (2, 5), (3, 5), (4, 5), (5, 6))
    losses = e["losses"]
    dec = losses[-1] < losses[0]
    net_frames = (
        (0.0, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9), "forward"),
        (1.0, (6, 7, 8, 9), "backward"),
        (2.0, (0, 1, 2, 3, 4, 5), "backward"),
        (3.0, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9), "forward"),
    )
    net = NetworkView(
        title=f"Backpropagation through a 2-3-1 {name} network", nodes=nodes, labels=labels, edges=edges,
        frames=net_frames,
        beats=(Beat(f"Forward: four labelled points pass through the network; the average cross-entropy is {fmt(e['loss0'])}.",
                    step=f"L(θ₀) = {fmt(e['loss0'])}"),
               Beat(f"Backward, the output layer first: the gradient for the three output weights is {_vec(an[9:12])}.",
                    animate=("network", 0, 1),
                    step=f"∂L/∂W² = {_vec(an[9:12])}"),
               Beat(f"That error signal flows back through W² and {name}'s slope to the first layer: {_vec(an[0:3])} for the first row.",
                    animate=("network", 1, 2),
                    step=f"δ¹ = (δ²W²ᵀ) ⊙ {name}'(z¹)"),
               Beat(f"Finite differences agree to within {fmt(e['max_abs_diff'], 2)} on every parameter.",
                    animate=("network", 2, 3),
                    step=f"max |backprop − FD| = {fmt(e['max_abs_diff'], 2)}"),
               Beat(f"A gradient step with learning rate {fmt(p['lr'])} moves every weight against its gradient; the loss becomes {fmt(losses[1])}.",
                    step=f"θ₁ = θ₀ − η∇L, L(θ₁) = {fmt(losses[1])}")),
        panel_title="Backward pass", evidence=("analytic", "fd", "losses"))
    rows = tuple((_BP_NAMES[i], fmt(an[i]), fmt(fd[i])) for i in (0, 1, 2, 9, 10, 11, 12))
    table = TableView(
        title="Backprop versus finite differences", headers=("parameter", "backprop", "finite diff."), rows=rows,
        beats=(Beat("Each row compares the exact backprop gradient with a numerical slope from nudging that one weight."),
               Beat("They match to the shown digits: the chain rule was applied correctly.")),
        evidence=("analytic", "fd"))
    steps_x = list(range(len(losses)))
    plot = PlotView(
        title="Loss over gradient steps", x_range=padded_range(steps_x, frac=0.05), y_range=padded_range(losses, frac=0.15, min_span=0.05),
        x_label="step", y_label="loss", curves=(Curve("loss", points=tuple(zip(steps_x, losses)), label="loss"),),
        movers=(Mover("theta", tuple((float(t), (float(t), l)) for t, l in zip(steps_x, losses)), label="θₜ"),),
        beats=(Beat(f"Repeating the update {_BP_STEPS} times takes the loss from {fmt(losses[0])} to {fmt(losses[-1])}."
                    if dec else f"With this learning rate the loss goes from {fmt(losses[0])} to {fmt(losses[-1])}; it did not decrease.",
                    show=("theta",), animate=("theta", 0, len(losses) - 1)),),
        evidence=("losses",))
    return Teaching(
        hook="How does a network know which of its weights to blame for a wrong answer?",
        intuition="The output error is passed backward, layer by layer; each weight receives blame in proportion to how much it contributed.",
        steps=(Step("δ² = σ(o) − y  (per sample)", "Output error signal for cross-entropy."),
               Step("∂L/∂W² = hᵀ·δ²", "Output-layer weights multiply hidden activations by δ²."),
               Step("δ¹ = (δ²W²ᵀ) ⊙ φ'(z¹),  ∂L/∂W¹ = xᵀ·δ¹", "Each hidden layer reuses the signal from above."),
               Step("θ ← θ − η·∇L", "A weight update steps against the gradient.")),
        visuals=(plot, net, table),
        takeaway="Backpropagation computes every gradient in one backward sweep; gradient descent then updates all weights at once.",
        misconception=("each weight's gradient needs its own forward pass", "one backward pass gives all gradients at about the cost of one forward pass"),
        result_lines=(f"L: {fmt(losses[0])} → {fmt(losses[-1])}", f"max |backprop − FD| = {fmt(e['max_abs_diff'], 2)}"),
        practice=(Practice(f"After one step with η = {fmt(p['lr'])}, what is the loss?", fmt(losses[1]),
                           "Apply θ − η∇L and recompute the forward pass."),),
        formal_note="Seeded Xavier-uniform initialization; binary cross-entropy on logits; full-batch gradient descent.",
        application="Training any neural network repeats exactly this loop: forward, backward, update.")


BACKPROP = Capability(
    id="ml.deep_learning.backpropagation_weight_updates", domain="ai_ml", category=CAT,
    title="Backpropagation and weight updates",
    summary="Backpropagate through a small MLP, check against finite differences and take gradient steps.",
    objectives=("Propagate error signals backward through layers", "Verify gradients numerically",
                "Apply gradient-descent weight updates"),
    topics=("Backpropagation", "Weight updates"),
    params=(p_matrix("points", [[1.0, 1.0], [-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0]], -3, 3, "Four 2D inputs", shape=(4, 2)),
            p_int_vector("labels", [1, 1, 0, 0], 0, 1, 4, 4, "Binary labels"),
            p_int("seed", 2, 0, 999, "Weight seed"),
            p_float("lr", 0.5, 0.05, 2.0, "Learning rate η"),
            p_choice("activation", "tanh", ("tanh", "sigmoid"), "Hidden activation")),
    examples=({"points": [[1.0, 1.0], [-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0]], "labels": [1, 1, 0, 0], "seed": 2,
               "lr": 0.5, "activation": "tanh"},
              {"points": [[0.5, 2.0], [1.5, 1.0], [-1.0, -0.5], [-2.0, 0.5]], "labels": [1, 1, 0, 0], "seed": 5,
               "lr": 1.0, "activation": "sigmoid"},
              {"points": [[2.0, 0.0], [0.0, 2.0], [-2.0, 0.0], [0.0, -2.0]], "labels": [1, 0, 1, 0], "seed": 9,
               "lr": 0.3, "activation": "tanh"}),
    invalid_examples=({"labels": [1, 1, 1, 1]}, {"lr": 3.0}),
    assumptions=("Binary cross-entropy on one output logit", "Full-batch gradient descent"),
    limitations=("2-3-1 network, four samples",),
    compute=_bp_compute, oracle=_bp_oracle, teach=_bp_teach,
    oracle_method="mpmath loss, central differences of an independent closed-form network, update-rule replay",
    result_kind="numerical", difficulty="intermediate", cross_check=_bp_cross,
    prerequisites=("ml.deep_learning.computational_graph_chain_rule", "ml.deep_learning.forward_propagation"),
    visual_family="network")


# ============================================================================ momentum, RMSProp, Adam

_OPT_METHODS = ("gd", "momentum", "rmsprop", "adam")
_OPT_LABEL = {"gd": "GD", "momentum": "momentum", "rmsprop": "RMSProp", "adam": "Adam"}


def _opt_cross(p):
    if math.hypot(*p["x0"]) < 0.5:
        raise ValueError("start at least 0.5 away from the minimum")


def _opt_compute(p):
    bowl = opt.bowl_2d(p["kappa"], angle=p["angle"])
    lam = bowl.eigenvalues
    lr_gd = p["lr_scale"] / float(lam[0])
    lrs = {"gd": lr_gd, "momentum": lr_gd, "rmsprop": p["lr_adaptive"], "adam": p["lr_adaptive"]}
    runs = {m: opt.minimize(bowl.value, bowl.grad, p["x0"], method=m, lr=lrs[m], steps=p["steps"], divergence="flag")
            for m in _OPT_METHODS}
    f0 = bowl.value(p["x0"])
    ts = np.linspace(0, 2 * math.pi, 41)
    contours = []
    for frac in (1.0, 0.25, 0.04):
        c = f0 * frac
        r = [math.sqrt(2 * c / float(l)) for l in lam]
        contours.append([bowl.minimizer + r[0] * math.cos(t) * bowl.eigenvectors[:, 0] + r[1] * math.sin(t) * bowl.eigenvectors[:, 1]
                         for t in ts])
    out = {"A": bowl.A, "minimizer": bowl.minimizer, "eigenvalues": lam, "lrs": lrs, "contours": contours,
           "contour_levels": [f0, 0.25 * f0, 0.04 * f0], "g0": bowl.grad(p["x0"])}
    for m, tr in runs.items():
        keep = _subsample(len(tr.params), 25)
        out[m] = {"path": [tr.params[k] for k in keep], "path_steps": keep, "loss": tr.loss,
                  "first": tr.params[1] if len(tr.params) > 1 else tr.params[0], "final_loss": tr.final_loss,
                  "diverged": tr.diverged}
    return out


def _opt_oracle(p, e):
    A = np.array(e["A"])
    x0, g0 = np.array(p["x0"]), A @ np.array(p["x0"])
    lrs, eps = e["lrs"], 1e-8
    first = {"gd": x0 - lrs["gd"] * g0, "momentum": x0 - lrs["momentum"] * g0,
             "rmsprop": x0 - lrs["rmsprop"] * g0 / (np.sqrt(0.1 * g0 * g0) + eps),
             "adam": x0 - lrs["adam"] * g0 / (np.abs(g0) + eps)}
    out = [all_close("minimizer_exact", e["minimizer"], ml_ref.exact_quadratic_minimizer(A.tolist(), [0.0, 0.0]), tol=1e-10,
                     method="exact rational solve of A x = b")]
    for m in _OPT_METHODS:
        out.append(all_close(f"{m}_first_step", e[m]["first"], first[m], tol=1e-9, method="first update written in closed form"))
    pts = np.array(e["contours"][1])
    out.append(all_close("contour_on_level_set", 0.5 * np.einsum("ij,jk,ik->i", pts, A, pts),
                         np.full(len(pts), e["contour_levels"][1]), tol=1e-9, method="½xᵀAx on the drawn ellipse"))
    return out


def _opt_teach(p, e):
    all_pts = [q for m in _OPT_METHODS for q in e[m]["path"]] + [q for c in e["contours"] for q in c]
    xr = padded_range([q[0] for q in all_pts], frac=0.08)
    yr = padded_range([q[1] for q in all_pts], frac=0.08)
    lo, hi = min(xr[0], yr[0]), max(xr[1], yr[1])
    roles = {"gd": "secondary", "momentum": "primary", "rmsprop": "tertiary", "adam": "highlight"}
    movers = tuple(Mover(m, tuple((float(s), tuple(q)) for s, q in zip(e[m]["path_steps"], e[m]["path"])),
                         role=roles[m], label=_OPT_LABEL[m]) for m in _OPT_METHODS)
    fl = {m: e[m]["final_loss"] for m in _OPT_METHODS}
    beats = [Beat(f"A long, narrow valley: curvature differs by a factor of {fmt(p['kappa'])} between its two axes.",
                  show=("c0", "c1", "c2", "opt"))]
    beats.append(Beat(f"Plain gradient descent zigzags across the valley; after {p['steps']} steps the loss is {fmt(fl['gd'])}.",
                      show=("gd",), animate=("gd", 0, len(e["gd"]["path"]) - 1), step=f"GD: f = {fmt(fl['gd'])}"))
    beats.append(Beat(f"Momentum accumulates velocity along the valley floor and damps the zigzag: loss {fmt(fl['momentum'])}.",
                      show=("momentum",), animate=("momentum", 0, len(e["momentum"]["path"]) - 1),
                      step=f"momentum: f = {fmt(fl['momentum'])}"))
    beats.append(Beat(f"RMSProp divides each coordinate by its recent gradient size, equalizing the axes: loss {fmt(fl['rmsprop'])}.",
                      show=("rmsprop",), animate=("rmsprop", 0, len(e["rmsprop"]["path"]) - 1),
                      step=f"RMSProp: f = {fmt(fl['rmsprop'])}"))
    beats.append(Beat(f"Adam combines both ideas, with bias correction for the early steps: loss {fmt(fl['adam'])}.",
                      show=("adam",), animate=("adam", 0, len(e["adam"]["path"]) - 1), step=f"Adam: f = {fmt(fl['adam'])}"))
    view = PlotView(
        title="Four optimizers in an ill-conditioned valley", x_range=(lo, hi), y_range=(lo, hi), equal_aspect=True,
        x_label="θ₁", y_label="θ₂",
        curves=tuple(Curve(f"c{i}", points=tuple(tuple(q) for q in c), role="tertiary") for i, c in enumerate(e["contours"])),
        markers=(Marker("opt", tuple(e["minimizer"]), role="highlight", label="minimum"),),
        movers=movers, beats=tuple(beats), panel_title="Loss after the run", evidence=("gd", "momentum", "rmsprop", "adam"))
    curves, ys = [], []
    for m in _OPT_METHODS:
        lg = [math.log10(max(v, 1e-12)) for v in e[m]["loss"]]
        ys += lg
        curves.append(Curve(f"l_{m}", points=tuple((float(t), v) for t, v in enumerate(lg)), label=_OPT_LABEL[m], role=roles[m]))
    plot = PlotView(
        title="Loss on a log scale", x_range=padded_range([0, p["steps"]], frac=0.03), y_range=padded_range(ys, frac=0.08),
        x_label="step", y_label="log₁₀ f", curves=tuple(curves),
        beats=(Beat("On a log scale, straight lines mean steady geometric progress; compare the slopes."),),
        evidence=("gd", "momentum", "rmsprop", "adam"))
    best = min(_OPT_METHODS, key=lambda m: fl[m])
    return Teaching(
        hook="Why does plain gradient descent crawl through narrow valleys, and how do modern optimizers fix it?",
        intuition="Gradient descent only sees the local slope, which points across a narrow valley. Momentum remembers where it was heading; adaptive methods rescale each direction.",
        steps=(Step("momentum: v ← βv − η∇f,  θ ← θ + v", "Velocity averages past gradients."),
               Step("RMSProp: s ← ρs + (1−ρ)g²,  θ ← θ − ηg/(√s + ε)", "Per-coordinate step sizes."),
               Step("Adam: m̂ = m/(1−β₁ᵗ), ŝ = s/(1−β₂ᵗ),  θ ← θ − η m̂/(√ŝ + ε)", "Momentum plus RMSProp with bias correction.")),
        visuals=(view, plot),
        takeaway="Momentum smooths the direction and adaptive methods rescale each coordinate; both help in ill-conditioned landscapes.",
        misconception=("Adam always beats gradient descent", "well-tuned plain or momentum steps can match or beat Adam on some problems"),
        result_lines=tuple(f"{_OPT_LABEL[m]}: f = {fmt(fl[m])}" for m in _OPT_METHODS[:3]) ,
        practice=(Practice(f"Which optimizer reached the lowest loss after {p['steps']} steps?", _OPT_LABEL[best],
                           "Compare the final loss values."),),
        formal_note="Quadratic bowl f = ½θᵀAθ with eigenvalues 1 and κ; default momentum, decay and ε hyperparameters.",
        application="Adam and its variants are the default optimizers for training transformers and most deep networks.")


OPTIMIZERS = Capability(
    id="ml.deep_learning.momentum_rmsprop_adam", domain="ai_ml", category=CAT,
    title="Momentum, RMSProp and Adam",
    summary="Race four optimizers through an ill-conditioned quadratic valley.",
    objectives=("State the momentum, RMSProp and Adam updates", "Explain why they help on ill-conditioned problems",
                "Compare optimizer trajectories"),
    topics=("Momentum", "RMSProp", "Adam"),
    params=(p_float("kappa", 10.0, 2.0, 40.0, "Condition number κ of the bowl"),
            p_float("angle", 0.5, -1.5, 1.5, "Rotation of the valley (radians)"),
            p_vector("x0", [2.5, 1.5], -3, 3, 2, 2, "Starting point"),
            p_float("lr_scale", 0.9, 0.1, 1.5, "GD / momentum step as a multiple of 1/λmax"),
            p_float("lr_adaptive", 0.3, 0.02, 0.6, "RMSProp / Adam learning rate"),
            p_int("steps", 40, 10, 80, "Iterations")),
    examples=({"kappa": 10.0, "angle": 0.5, "x0": [2.5, 1.5], "lr_scale": 0.9, "lr_adaptive": 0.3, "steps": 40},
              {"kappa": 25.0, "angle": -0.3, "x0": [-2.0, 2.0], "lr_scale": 1.5, "lr_adaptive": 0.2, "steps": 60},
              {"kappa": 4.0, "angle": 1.0, "x0": [1.0, -2.5], "lr_scale": 0.5, "lr_adaptive": 0.1, "steps": 30}),
    invalid_examples=({"kappa": 100.0}, {"x0": [0.1, 0.1]}),
    assumptions=("Deterministic full gradients on a convex quadratic",
                 "Hyperparameters β = 0.9, ρ = 0.9, β₁ = 0.9, β₂ = 0.999, ε = 1e-8"),
    limitations=("2D quadratic bowl only; real loss surfaces are not quadratic",),
    compute=_opt_compute, oracle=_opt_oracle, teach=_opt_teach,
    oracle_method="Exact rational minimizer, first update of each method in closed form, level-set check of contours",
    result_kind="numerical", difficulty="intermediate", cross_check=_opt_cross, visual_family="trajectory")


# ============================================================================ AdamW


def _adamw_cross(p):
    if abs(p["theta0"][1]) < 0.5:
        raise ValueError("θ₂ must start at least 0.5 away from zero to show decay")
    if abs(p["theta0"][0] - p["c"]) < 0.25:
        raise ValueError("θ₁ must start away from the target c")


def _adamw_compute(p):
    a, c = p["a"], p["c"]

    def value(th):
        return 0.5 * a * (th[0] - c) ** 2

    def grad(th):
        return np.array([a * (th[0] - c), 0.0])

    kw = {"lr": p["lr"], "steps": p["steps"], "weight_decay": p["weight_decay"], "divergence": "flag"}
    tr_l2 = opt.minimize(value, grad, p["theta0"], method="adam", **kw)
    tr_w = opt.minimize(value, grad, p["theta0"], method="adamw", **kw)
    return {"l2_theta2": [q[1] for q in tr_l2.params], "adamw_theta2": [q[1] for q in tr_w.params],
            "l2_theta1": [q[0] for q in tr_l2.params], "adamw_theta1": [q[0] for q in tr_w.params],
            "decay_factor": 1.0 - p["lr"] * p["weight_decay"], "lr_times_wd": p["lr"] * p["weight_decay"],
            "steps_run": [len(tr_l2.params) - 1, len(tr_w.params) - 1]}


def _adamw_oracle(p, e):
    t2 = p["theta0"][1]
    lr, wd = p["lr"], p["weight_decay"]
    n = len(e["adamw_theta2"])
    g = wd * t2
    return [all_close("adamw_geometric_decay", e["adamw_theta2"], [t2 * (1 - lr * wd) ** k for k in range(n)], tol=1e-9,
                      method="closed form θ₂ₜ = θ₂₀(1 − ηλ)ᵗ for a zero-gradient coordinate"),
            close("adam_l2_first_step", e["l2_theta2"][1], t2 - lr * g / (abs(g) + 1e-8), tol=1e-9,
                  method="Adam's first step is −η·g/(|g| + ε) whatever λ is"),
            holds("full_runs", e["steps_run"] == [p["steps"], p["steps"]], "neither run stopped early")]


def _adamw_teach(p, e):
    n = len(e["adamw_theta2"])
    ks = _subsample(n, 21)
    l2, aw = e["l2_theta2"], e["adamw_theta2"]
    steps = list(range(n))
    xr = padded_range([0, n - 1], frac=0.03)
    yr = padded_range(l2 + aw + [0.0], frac=0.1)
    view = PlotView(
        title="Weight decay on a weight the loss ignores", x_range=xr, y_range=yr, x_label="step", y_label="θ₂",
        curves=(Curve("adam_l2", points=tuple(zip(steps, l2)), label="Adam + L2", role="secondary"),
                Curve("adamw", points=tuple(zip(steps, aw)), label="AdamW", role="highlight")),
        movers=(Mover("m_l2", tuple((float(k), (float(k), l2[k])) for k in ks), role="secondary"),
                Mover("m_w", tuple((float(k), (float(k), aw[k])) for k in ks), role="highlight")),
        beats=(Beat(f"The loss only cares about θ₁. θ₂ starts at {fmt(p['theta0'][1])} and only weight decay acts on it."),
               Beat(f"Adam with an L2 penalty adds λθ₂ to the gradient, then divides by its own size: each step moves about {fmt(p['lr'])}, whatever λ is.",
                    show=("adam_l2", "m_l2"), animate=("m_l2", 0, len(ks) - 1),
                    step=f"Adam + L2: θ₂ → {fmt(l2[-1])}"),
               Beat(f"AdamW applies decay outside the adaptive step: θ₂ is multiplied by {fmt(e['decay_factor'])} every step.",
                    show=("adamw", "m_w"), animate=("m_w", 0, len(ks) - 1),
                    step=f"AdamW: θ₂ → {fmt(aw[-1])}"),
               Beat(f"After {n - 1} steps AdamW has shrunk θ₂ geometrically to {fmt(aw[-1])}, exactly as the decay rate predicts.",
                    step=f"θ₂ = θ₂₀·{fmt(e['decay_factor'])}ᵗ")),
        panel_title="Coupled versus decoupled decay", evidence=("l2_theta2", "adamw_theta2", "decay_factor"))
    return Teaching(
        hook="Adam with L2 regularization and AdamW sound identical. Why did AdamW become the default for transformers?",
        intuition="Adam rescales every gradient by its own size. If the penalty is hidden inside the gradient, Adam rescales it away; AdamW keeps decay separate so it acts as intended.",
        steps=(Step("Adam + L2: g ← ∇f + λθ, then adaptive step on g", "The penalty is normalized like any gradient."),
               Step("AdamW: θ ← θ − η·m̂/(√ŝ + ε) − ηλθ", "Decay is applied directly, outside the normalization."),
               Step("zero gradient ⇒ θₜ = θ₀(1 − ηλ)ᵗ", "So a weight the loss ignores decays geometrically.")),
        visuals=(view,),
        takeaway="Decoupled weight decay shrinks weights at a rate set by ηλ, while L2 inside Adam is distorted by the adaptive scaling.",
        misconception=("L2 regularization and weight decay are always the same thing", "they coincide for plain SGD but not for adaptive optimizers like Adam"),
        result_lines=(f"AdamW θ₂ → {fmt(aw[-1])}", f"Adam + L2 θ₂ → {fmt(l2[-1])}"),
        practice=(Practice(f"With η = {fmt(p['lr'])} and λ = {fmt(p['weight_decay'])}, by what factor does AdamW shrink an ignored weight each step?",
                           fmt(e["decay_factor"]), "The factor is 1 − ηλ."),),
        formal_note="Objective f(θ) = ½a(θ₁ − c)²; default Adam moments; the same λ for both methods.",
        application="AdamW (Loshchilov and Hutter) is the standard optimizer for BERT, GPT-style and vision transformers.")


ADAMW = Capability(
    id="ml.deep_learning.adamw_decoupled_decay", domain="ai_ml", category=CAT,
    title="AdamW: decoupled weight decay", summary="Compare Adam with an L2 penalty and AdamW on a weight the loss ignores.",
    objectives=("Distinguish L2 regularization from weight decay", "State the AdamW update",
                "Predict geometric decay under AdamW"),
    topics=("AdamW",),
    params=(p_float("a", 2.0, 0.5, 5.0, "Curvature of the loss in θ₁"), p_float("c", 1.0, -2, 2, "Target value for θ₁"),
            p_vector("theta0", [-1.0, 2.0], -3, 3, 2, 2, "Starting parameters"),
            p_float("lr", 0.05, 0.01, 0.2, "Learning rate η"), p_float("weight_decay", 0.1, 0.02, 0.5, "Weight decay λ"),
            p_int("steps", 100, 20, 150, "Iterations")),
    examples=({"a": 2.0, "c": 1.0, "theta0": [-1.0, 2.0], "lr": 0.05, "weight_decay": 0.1, "steps": 100},
              {"a": 1.0, "c": -0.5, "theta0": [1.5, -2.5], "lr": 0.1, "weight_decay": 0.3, "steps": 60},
              {"a": 4.0, "c": 0.0, "theta0": [2.0, 1.0], "lr": 0.02, "weight_decay": 0.5, "steps": 150}),
    invalid_examples=({"theta0": [-1.0, 0.1]}, {"weight_decay": 2.0}),
    assumptions=("One parameter is ignored by the loss so decay acts alone on it",
                 "Adam defaults β₁ = 0.9, β₂ = 0.999, ε = 1e-8"),
    limitations=("Two parameters; illustrates the mechanism, not generalization benefits",),
    compute=_adamw_compute, oracle=_adamw_oracle, teach=_adamw_teach,
    oracle_method="Closed-form geometric decay (1 − ηλ)ᵗ and Adam's first step in closed form",
    result_kind="numerical", difficulty="advanced", prerequisites=("ml.deep_learning.momentum_rmsprop_adam",),
    cross_check=_adamw_cross, visual_family="plot")


# ============================================================================ learning-rate schedules

_SCHED = ("step", "exponential", "cosine", "warmup_cosine")
_SCHED_LABEL = {"step": "step decay", "exponential": "exponential decay", "cosine": "cosine annealing",
                "warmup_cosine": "warmup + cosine"}


def _sched_cross(p):
    if p["schedule"] == "warmup_cosine" and p["warmup_steps"] >= p["steps"]:
        raise ValueError("warmup must be shorter than the run")


def _sched_kwargs(p):
    kw = {"step_size": p["step_size"], "gamma": p["gamma"]}
    if p["schedule"] == "warmup_cosine":
        kw["warmup_steps"] = p["warmup_steps"]
    return kw


def _sched_compute(p):
    kw = _sched_kwargs(p)
    lrs = opt.learning_rates(p["base_lr"], p["steps"], p["schedule"], **kw)
    bowl = opt.bowl_2d(5.0, scale=0.2, angle=0.5)
    x0 = [2.0, 2.0]
    tr_s = opt.minimize(bowl.value, bowl.grad, x0, method="gd", lr=p["base_lr"], steps=p["steps"], schedule=p["schedule"], **kw)
    tr_c = opt.minimize(bowl.value, bowl.grad, x0, method="gd", lr=p["base_lr"], steps=p["steps"])
    return {"lrs": lrs, "lr_sum": float(np.sum(lrs)), "lr_final": float(lrs[-1]), "lr_peak": float(np.max(lrs)),
            "A": bowl.A, "x0": x0, "loss_schedule": tr_s.loss, "loss_constant": tr_c.loss,
            "first_step": tr_s.params[1]}


def _sched_formula(p, t):
    b, T, s = p["base_lr"], p["steps"], p["schedule"]
    if s == "step":
        return b * p["gamma"] ** (t // p["step_size"])
    if s == "exponential":
        return b * p["gamma"] ** t
    if s == "cosine":
        return 0.5 * b * (1 + math.cos(math.pi * t / (T - 1)))
    W = p["warmup_steps"]
    if t < W:
        return b * (t + 1) / W
    return 0.5 * b * (1 + math.cos(math.pi * (t - W) / max(T - W - 1, 1)))


def _sched_oracle(p, e):
    A, x0 = np.array(e["A"]), np.array(e["x0"])
    expected = [_sched_formula(p, t) for t in range(p["steps"])]
    lr0 = expected[0]
    return [all_close("schedule_formula", e["lrs"], expected, tol=1e-10, method="closed-form schedule per step"),
            close("lr_budget", e["lr_sum"], math.fsum(expected), tol=1e-10, method="sum of closed-form rates"),
            all_close("first_gd_step", e["first_step"], x0 - lr0 * (A @ x0), tol=1e-10, method="θ₁ = θ₀ − η₀∇f(θ₀)"),
            close("loss_quadratic", e["loss_schedule"][0], 0.5 * x0 @ A @ x0, tol=1e-10, method="½xᵀAx")]


def _sched_teach(p, e):
    lrs = e["lrs"]
    T = len(lrs)
    ts = list(range(T))
    ks = _subsample(T, 21)
    lab = _SCHED_LABEL[p["schedule"]]
    view = PlotView(
        title=f"Learning rate: {lab}", x_range=padded_range([0, T - 1], frac=0.03),
        y_range=padded_range(list(lrs) + [0.0, p["base_lr"]], frac=0.08), x_label="step", y_label="η",
        curves=(Curve("const", points=((0.0, p["base_lr"]), (float(T - 1), p["base_lr"])), label="constant", role="secondary"),
                Curve("sched", points=tuple(zip(ts, lrs)), label=lab, role="highlight")),
        movers=(Mover("now", tuple((float(k), (float(k), lrs[k])) for k in ks), label="ηₜ"),),
        beats=(Beat(f"A constant learning rate of {fmt(p['base_lr'])} uses the same step size from start to finish.", show=("const",)),
               Beat(f"A {lab} schedule changes the step size over the {T} steps.", show=("sched",)),
               Beat(f"Follow it: it peaks at {fmt(e['lr_peak'])} and ends at {fmt(e['lr_final'])}.",
                    show=("now",), animate=("now", 0, len(ks) - 1), step=f"η_final = {fmt(e['lr_final'])}"),
               Beat(f"The total step budget, the sum of all rates, is {fmt(e['lr_sum'])}.", step=f"Σ ηₜ = {fmt(e['lr_sum'])}")),
        panel_title="Schedule", evidence=("lrs", "lr_sum"))
    ls = [math.log10(max(v, 1e-14)) for v in e["loss_schedule"]]
    lc = [math.log10(max(v, 1e-14)) for v in e["loss_constant"]]
    plot = PlotView(
        title="Effect on a training run", x_range=padded_range([0, T], frac=0.03), y_range=padded_range(ls + lc, frac=0.08),
        x_label="step", y_label="log₁₀ loss",
        curves=(Curve("lc", points=tuple(enumerate(lc)), label="constant", role="secondary"),
                Curve("ls", points=tuple(enumerate(ls)), label=lab, role="highlight")),
        beats=(Beat(f"Gradient descent on a small quadratic: the constant rate ends at loss {fmt(e['loss_constant'][-1])},",
                    show=("lc",)),
               Beat(f"while the {lab} schedule ends at {fmt(e['loss_schedule'][-1])}.", show=("ls",))),
        evidence=("loss_schedule", "loss_constant"))
    return Teaching(
        hook="Why do training recipes change the learning rate during training instead of picking one good value?",
        intuition="Early on, big steps cover ground quickly; later, small steps settle into the minimum instead of bouncing around it.",
        steps=(Step("step: η₀·γ^⌊t/k⌋     exponential: η₀·γᵗ", "Decay in jumps or smoothly."),
               Step("cosine: ½η₀(1 + cos(πt/(T−1)))", "A smooth slide to zero by the end."),
               Step("warmup: η₀(t+1)/W for t < W, then cosine", "Start gently, then anneal.")),
        visuals=(view, plot),
        takeaway="A learning-rate schedule trades fast early progress against precise late convergence.",
        misconception=("a decaying schedule always reaches a lower loss", "decaying too early can stall progress; on easy problems a constant rate may win"),
        result_lines=(f"η: peak {fmt(e['lr_peak'])}, final {fmt(e['lr_final'])}", f"Σ ηₜ = {fmt(e['lr_sum'])}"),
        practice=(Practice(f"What learning rate does this {lab} schedule use at the last step?", fmt(e["lr_final"]),
                           "Evaluate the schedule formula at t = T − 1."),),
        formal_note="The training run is plain gradient descent on a fixed two-dimensional quadratic bowl.",
        application="Warmup plus cosine decay is the standard schedule for training large language models.")


SCHEDULES = Capability(
    id="ml.deep_learning.learning_rate_schedules", domain="ai_ml", category=CAT,
    title="Learning-rate scheduling", summary="Step, exponential, cosine and warmup schedules and their effect on a run.",
    objectives=("Compute common learning-rate schedules", "Explain warmup and annealing", "Compare a schedule with a constant rate"),
    topics=("Learning rate scheduling",),
    params=(p_choice("schedule", "warmup_cosine", _SCHED, "Schedule"), p_float("base_lr", 0.8, 0.05, 1.0, "Base learning rate η₀"),
            p_int("steps", 40, 10, 80, "Total steps T"), p_float("gamma", 0.9, 0.5, 0.99, "Decay factor γ"),
            p_int("step_size", 10, 2, 40, "Steps between decays (step schedule)"),
            p_int("warmup_steps", 5, 1, 20, "Warmup steps W")),
    examples=({"schedule": "warmup_cosine", "base_lr": 0.8, "steps": 40, "gamma": 0.9, "step_size": 10, "warmup_steps": 5},
              {"schedule": "step", "base_lr": 1.0, "steps": 30, "gamma": 0.5, "step_size": 8, "warmup_steps": 1},
              {"schedule": "exponential", "base_lr": 0.6, "steps": 50, "gamma": 0.95, "step_size": 10, "warmup_steps": 1},
              {"schedule": "cosine", "base_lr": 0.9, "steps": 25, "gamma": 0.9, "step_size": 10, "warmup_steps": 1}),
    invalid_examples=({"schedule": "warmup_cosine", "steps": 10, "warmup_steps": 15}, {"base_lr": 3.0}),
    assumptions=("Minimum learning rate 0 for cosine schedules",
                 "Demonstration bowl f = ½θᵀAθ with eigenvalues 0.2 and 1, started at (2, 2)"),
    limitations=("Demonstration run is a 2D quadratic, not a neural network",),
    compute=_sched_compute, oracle=_sched_oracle, teach=_sched_teach,
    oracle_method="Closed-form schedule formulas evaluated per step and the first gradient step by hand",
    result_kind="exact", difficulty="intermediate", cross_check=_sched_cross, visual_family="plot")

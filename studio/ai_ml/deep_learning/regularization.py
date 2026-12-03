"""Xavier/He initialization, inverted dropout, normalization, and residual skips."""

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
    p_matrix,
    p_vector,
)
from studio.advanced.visuals import (
    Beat,
    Curve,
    HeatmapView,
    Marker,
    NetworkView,
    PlotView,
    TableView,
    padded_range,
)
from studio.mathcore._util import rng
from studio.mathcore.ml import neural as nn
from studio.mathcore.reference import ml_ref
from studio.mathcore.reference import ml_seq_ref as seq_ref
from studio.ai_ml.deep_learning.common import (
    CAT,
    _ACT_NAME,
    _vec,
    _np_act,
)


# ============================================================================ initialization and gradient flow


def _contrast(p):
    rec = "he" if p["activation"] == "relu" else "xavier"
    return "normal" if p["scheme"] == rec else rec


def _gf_compute(p):
    other = _contrast(p)
    a = nn.gradient_flow(p["depth"], width=p["width"], activation=p["activation"], scheme=p["scheme"], seed=p["seed"])
    b = nn.gradient_flow(p["depth"], width=p["width"], activation=p["activation"], scheme=other, seed=p["seed"])

    def lg(v):
        return [math.log10(max(x, 1e-300)) for x in v]

    return {"norms": a["layer_grad_norms"], "log_norms": lg(a["layer_grad_norms"]), "ratio": a["first_to_last_ratio"],
            "contrast_scheme": other, "contrast_norms": b["layer_grad_norms"], "contrast_log_norms": lg(b["layer_grad_norms"]),
            "contrast_ratio": b["first_to_last_ratio"], "activation_std": a["activation_std"]}


def _gf_oracle(p, e):
    depth, width, act = p["depth"], p["width"], p["activation"]
    params = nn.init_mlp([4] + [width] * (depth - 1) + [1], scheme=p["scheme"], seed=p["seed"], max_layers=nn.MAX_PROBE_DEPTH)
    gen = rng(p["seed"] + 1)
    X, y = gen.standard_normal((64, 4)), gen.standard_normal((64, 1))
    Ws, bs = [q["W"] for q in params], [q["b"] for q in params]

    def loss(k, Wk):
        A = X
        for i in range(depth):
            Z = A @ (Wk if i == k else Ws[i]) + bs[i]
            A = Z if i == depth - 1 else _np_act(act, Z)
        return float(np.mean((A - y) ** 2))

    out = []
    for k, name in ((depth - 1, "last"), (0, "first")):
        fd = ml_ref.central_gradient(lambda W, k=k: loss(k, W), Ws[k], h=1e-5)
        nrm = float(np.linalg.norm(fd))
        got = e["norms"][k]
        out.append(holds(f"{name}_layer_norm_fd", abs(got - nrm) <= 1e-3 * max(nrm, got) + 1e-10,
                         f"engine {got:.6g} vs finite differences {nrm:.6g}", "central differences of an independent forward pass"))
    out.append(close("ratio_consistent", e["ratio"], e["norms"][0] / e["norms"][-1], tol=1e-9, method="ratio of reported norms"))
    return out


def _gf_teach(p, e):
    d = p["depth"]
    layers = list(range(1, d + 1))
    ys = e["log_norms"] + e["contrast_log_norms"]
    sch, oth = p["scheme"], e["contrast_scheme"]
    ln, lc = e["log_norms"], e["contrast_log_norms"]
    view = PlotView(
        title=f"Gradient size by layer ({p['activation']}, depth {d})", x_range=padded_range([1, d], frac=0.05),
        y_range=padded_range(ys, frac=0.1), x_label="layer", y_label="log₁₀ ‖∂L/∂W‖",
        curves=(Curve("chosen", points=tuple(zip(layers, ln)), label=f"{sch} init", role="highlight"),
                Curve("contrast", points=tuple(zip(layers, lc)), label=f"{oth} init", role="secondary")),
        markers=(Marker("first", (1.0, ln[0]), role="highlight", label="layer 1"),
                 Marker("last", (float(d), ln[-1]), role="highlight", label=f"layer {d}")),
        beats=(Beat(f"Each point is the size of one layer's weight gradient, on a log scale, for {sch} initialization.",
                    show=("chosen",)),
               Beat(f"The output layer's gradient has size {fmt(e['norms'][-1], 3)}; layer one's has size {fmt(e['norms'][0], 3)}.",
                    show=("first", "last"), step=f"‖∂L/∂W₁‖ / ‖∂L/∂W_L‖ = {fmt(e['ratio'], 3)}"),
               Beat("A ratio far below one means gradients vanish on the way back; far above one means they explode."
                    if not 0.1 <= e["ratio"] <= 10 else "This ratio is close to one: the gradient keeps its size through the depth."),
               Beat(f"With {oth} initialization instead, the ratio becomes {fmt(e['contrast_ratio'], 3)}.",
                    show=("contrast",), step=f"{oth}: ratio = {fmt(e['contrast_ratio'], 3)}")),
        panel_title="Gradient flow", evidence=("log_norms", "contrast_log_norms", "ratio"))
    return Teaching(
        hook="Why were very deep networks so hard to train, even with plenty of data?",
        intuition="Backprop multiplies one factor per layer. Factors a bit below one shrink the gradient to nothing; a bit above one blow it up.",
        steps=(Step("δˡ = (δˡ⁺¹ Wˡ⁺¹ᵀ) ⊙ φ'(zˡ)", "Each layer multiplies the signal by a weight matrix and an activation slope."),
               Step("Xavier: Var(W) = 2/(n_in + n_out),  He: Var(W) = 2/n_in", "Initialization chooses the variance so the factor is near one."),
               Step("sigmoid' ≤ 1/4 ⇒ vanishing;  large Var(W) ⇒ exploding", "The two classic failure modes.")),
        visuals=(view,),
        takeaway="Careful initialization keeps per-layer gradient factors near one, preventing vanishing or exploding gradients.",
        misconception=("small random weights are always safe", "too small and gradients vanish; the right scale depends on width and activation"),
        result_lines=(f"{sch}: first/last gradient ratio = {fmt(e['ratio'], 3)}", f"{oth}: ratio = {fmt(e['contrast_ratio'], 3)}"),
        practice=(Practice(f"Is the layer-one gradient larger or smaller than the last layer's with {sch} init?",
                           "larger" if e["ratio"] > 1 else "smaller", f"The ratio is {fmt(e['ratio'], 3)}."),),
        formal_note=f"One random regression batch, width {p['width']}, MSE loss; seed {p['seed']}.",
        application="He initialization for ReLU networks and Xavier for tanh are the defaults in PyTorch and Keras layers.")


INIT = Capability(
    id="ml.deep_learning.initialization_gradient_flow", domain="ai_ml", category=CAT,
    title="Weight initialization and vanishing / exploding gradients",
    summary="Measure gradient size layer by layer and see how initialization controls it.",
    objectives=("Explain vanishing and exploding gradients", "Compare Xavier and He initialization",
                "Read gradient norms across depth"),
    topics=("Weight initialization", "Vanishing gradients", "Exploding gradients"),
    params=(p_int("depth", 10, 3, 12, "Number of weight layers"),
            p_choice("activation", "sigmoid", ("sigmoid", "tanh", "relu"), "Hidden activation"),
            p_choice("scheme", "xavier", ("normal", "uniform", "xavier", "he"), "Initialization scheme"),
            p_int("width", 16, 4, 16, "Hidden width"), p_int("seed", 0, 0, 999, "Seed")),
    examples=({"depth": 10, "activation": "sigmoid", "scheme": "xavier", "width": 16, "seed": 0},
              {"depth": 8, "activation": "relu", "scheme": "normal", "width": 16, "seed": 1},
              {"depth": 12, "activation": "tanh", "scheme": "uniform", "width": 8, "seed": 4}),
    invalid_examples=({"depth": 20}, {"scheme": "orthogonal"}),
    assumptions=("Fully connected network, one random batch of 64 samples with 4 inputs",),
    limitations=("Gradient size at initialization only; no training",),
    compute=_gf_compute, oracle=_gf_oracle, teach=_gf_teach,
    oracle_method="Central-difference gradients of the first and last layers through an independently written forward pass",
    result_kind="sampled", difficulty="intermediate", prerequisites=("ml.deep_learning.backpropagation_weight_updates",),
    visual_family="plot")


# ============================================================================ dropout

_MC = 400


def _drop_compute(p):
    X = np.array(p["activations"])
    out, mask = nn.dropout_forward(X, p["p"], seed=p["seed"])
    ev, _ = nn.dropout_forward(X, p["p"], seed=p["seed"], training=False)
    mc = np.mean([nn.dropout_forward(X, p["p"], seed=p["seed"] + k + 1)[0] for k in range(_MC)], axis=0)
    return {"X": X, "mask": mask, "out": out, "eval_out": ev, "mc_mean": mc, "scale": 1.0 / (1.0 - p["p"]),
            "dropped": int(np.sum(mask == 0)), "total": int(mask.size), "dX": nn.dropout_backward(np.ones_like(X), mask),
            "samples": _MC}


def _drop_oracle(p, e):
    X, out, mask = np.array(e["X"]), np.array(e["out"]), np.array(e["mask"])
    s = 1.0 / (1.0 - p["p"])
    kept = mask > 0
    sd = np.abs(X) * math.sqrt(p["p"] / (1 - p["p"])) / math.sqrt(_MC)
    fd = ml_ref.central_gradient(lambda Z: float(np.sum(Z * mask)), X)
    return [holds("mask_values", bool(np.all(np.isclose(mask, 0) | np.isclose(mask, s))), "mask entries are 0 or 1/(1−p)"),
            all_close("inverted_scaling", out, np.where(kept, X * s, 0.0), tol=1e-10, method="kept units scaled by 1/(1−p)"),
            all_close("eval_is_identity", e["eval_out"], X, tol=1e-10, method="no dropout at inference"),
            all_close("backward_vs_finite_difference", e["dX"], fd, tol=1e-8, method="central differences"),
            holds("expectation_preserved", bool(np.all(np.abs(np.array(e["mc_mean"]) - X) <= 5 * sd + 1e-12)),
                  "Monte Carlo mean within 5 standard errors of x", "binomial standard error")]


def _drop_teach(p, e):
    X = e["X"]
    flat = lambda M: tuple(float(v) for r in M for v in r)  # noqa: E731
    dropped = tuple(i for i, v in enumerate(flat(e["mask"])) if v == 0)
    frames = ((0.0, flat(X), ()), (1.0, flat(e["mask"]), dropped), (2.0, flat(e["out"]), dropped), (3.0, flat(e["mc_mean"]), ()))
    heat = HeatmapView(
        title="Dropout on a batch of activations", values=tuple(tuple(r) for r in X), diverging=True, digits=2,
        row_labels=tuple(f"s{i + 1}" for i in range(len(X))), col_labels=tuple(f"u{j + 1}" for j in range(len(X[0]))),
        frames=frames,
        beats=(Beat("Here are the activations of six units for four samples."),
               Beat(f"During training each unit is dropped with probability {fmt(p['p'])}: {e['dropped']} of {e['total']} are zeroed here; survivors are scaled by {fmt(e['scale'])}.",
                    animate=("heatmap", 0, 1), step=f"mask ∈ {{0, {fmt(e['scale'])}}}"),
               Beat("Multiplying gives the training output.", animate=("heatmap", 1, 2), step="out = x ⊙ mask"),
               Beat(f"Averaged over {e['samples']} random masks the output returns to the original activations, so inference can skip dropout.",
                    animate=("heatmap", 2, 3), step="E[out] = x")),
        panel_title="Inverted dropout", evidence=("mask", "out", "mc_mean"))
    return Teaching(
        hook="How can randomly switching off neurons make a network better?",
        intuition="If any unit may vanish, no unit can rely on a particular partner; the network learns redundant, robust features.",
        steps=(Step("mask ~ Bernoulli(1 − p) / (1 − p)", "Keep each unit with probability 1 − p, rescale survivors."),
               Step("E[x ⊙ mask] = x", "Rescaling keeps the expected activation unchanged."),
               Step("backward: ∂L/∂x = ∂L/∂out ⊙ mask", "Dropped units also pass no gradient.")),
        visuals=(heat,),
        takeaway="Inverted dropout zeroes random units and rescales the rest, preserving expectations so inference needs no change.",
        misconception=("dropout is also applied when making predictions", "it is switched off at inference; the rescaling during training makes that consistent"),
        result_lines=(f"dropped {e['dropped']} of {e['total']} units", f"survivor scale = {fmt(e['scale'])}"),
        practice=(Practice(f"With drop probability {fmt(p['p'])}, what factor multiplies the surviving activations?",
                           fmt(e["scale"]), "Inverted dropout divides by 1 − p."),),
        application="Dropout regularizes fully connected layers in classifiers and is used inside transformer blocks.")


DROPOUT = Capability(
    id="ml.deep_learning.dropout", domain="ai_ml", category=CAT,
    title="Dropout", summary="Inverted dropout: random masks, rescaling and preserved expectation.",
    objectives=("Apply an inverted dropout mask", "Explain why survivors are rescaled", "Describe dropout at inference"),
    topics=("Dropout",),
    params=(p_matrix("activations", [[1.2, -0.5, 0.8, 2.0, -1.1, 0.3], [0.4, 1.5, -0.7, 0.9, 0.2, -1.8],
                                     [-0.3, 0.6, 1.9, -1.2, 0.7, 1.1], [2.2, -0.9, 0.1, 0.5, -1.4, 0.8]], -3, 3,
                     "Activations: 4 samples x 6 units", shape=(4, 6)),
            p_float("p", 0.5, 0.1, 0.8, "Drop probability"), p_int("seed", 7, 0, 99999, "Mask seed")),
    examples=({"p": 0.5, "seed": 7}, {"p": 0.2, "seed": 3}, {"p": 0.7, "seed": 42}),
    invalid_examples=({"p": 0.95}, {"activations": [[1.0, 2.0], [3.0, 4.0]]}),
    assumptions=("Independent Bernoulli masks per unit",),
    limitations=("Fixed 4 x 6 activation grid",),
    compute=_drop_compute, oracle=_drop_oracle, teach=_drop_teach,
    oracle_method="Mask/scaling invariants, central-difference backward check and a binomial standard-error bound",
    result_kind="sampled", difficulty="intermediate", visual_family="heatmap")


# ============================================================================ batch and layer normalization


def _norm_cross(p):
    X = np.array(p["X"])
    if np.any(X.var(axis=0) < 1e-2) or np.any(X.var(axis=1) < 1e-2):
        raise ValueError("every row and column needs some spread for normalization to be meaningful")


def _norm_compute(p):
    X = np.array(p["X"])
    d = X.shape[1]
    g, b = np.full(d, p["gamma"]), np.full(d, p["beta"])
    bn, bc = nn.batch_norm_forward(X, g, b)
    ln, lc = nn.layer_norm_forward(X, g, b)
    return {"X": X, "bn": bn, "ln": ln, "bn_mean": bc["mean"][0], "bn_var": bc["var"][0], "ln_mean": lc["mean"][:, 0],
            "ln_var": lc["var"][:, 0]}


def _norm_oracle(p, e):
    X = np.array(p["X"])
    g, b = p["gamma"], p["beta"]
    ln_ref = np.array(seq_ref.loop_layer_norm(X)) * g + b
    bn_ref = np.array(seq_ref.loop_layer_norm(X.T)).T * g + b
    return [all_close("layer_norm_loops", e["ln"], ln_ref, tol=1e-10, method="per-row loops"),
            all_close("batch_norm_is_layer_norm_of_transpose", e["bn"], bn_ref, tol=1e-10,
                      method="per-column loops on the transpose"),
            all_close("bn_columns_centered", np.mean(e["bn"], axis=0), np.full(X.shape[1], b), tol=1e-9, method="column mean = β"),
            all_close("ln_rows_centered", np.mean(e["ln"], axis=1), np.full(X.shape[0], b), tol=1e-9, method="row mean = β")]


def _norm_teach(p, e):
    X = e["X"]
    n, d = len(X), len(X[0])
    flat = lambda M: tuple(float(v) for r in M for v in r)  # noqa: E731
    col0 = tuple(i * d for i in range(n))
    row0 = tuple(range(d))
    frames = ((0.0, flat(X), ()), (1.0, flat(X), col0), (2.0, flat(e["bn"]), col0), (3.0, flat(X), row0), (4.0, flat(e["ln"]), row0))
    heat = HeatmapView(
        title="Same data, two normalizations", values=tuple(tuple(r) for r in X), diverging=True, digits=2,
        row_labels=tuple(f"s{i + 1}" for i in range(n)), col_labels=tuple(f"f{j + 1}" for j in range(d)), frames=frames,
        beats=(Beat(f"A batch of {n} samples with {d} features each."),
               Beat(f"Batch norm looks down a column: feature one has batch mean {fmt(e['bn_mean'][0])} and variance {fmt(e['bn_var'][0])}.",
                    animate=("heatmap", 0, 1), step=f"BN: μ_f1 = {fmt(e['bn_mean'][0])}, σ²_f1 = {fmt(e['bn_var'][0])}"),
               Beat("Subtract the column mean and divide by its standard deviation, for every column.",
                    animate=("heatmap", 1, 2), step="x̂ = (x − μ_batch)/√(σ² + ε)"),
               Beat(f"Layer norm looks along a row instead: sample one has mean {fmt(e['ln_mean'][0])} and variance {fmt(e['ln_var'][0])}.",
                    animate=("heatmap", 2, 3), step=f"LN: μ_s1 = {fmt(e['ln_mean'][0])}, σ²_s1 = {fmt(e['ln_var'][0])}"),
               Beat(f"Each sample is normalized on its own, then scaled by γ = {fmt(p['gamma'])} and shifted by β = {fmt(p['beta'])}.",
                    animate=("heatmap", 3, 4), step="y = γ·x̂ + β")),
        panel_title="Which axis?", evidence=("bn", "ln", "bn_mean", "ln_mean"))
    return Teaching(
        hook="Batch norm and layer norm use the same formula. Why do CNNs prefer one and transformers the other?",
        intuition="Both re-centre and rescale numbers, but over different groups: batch norm compares a feature across samples, layer norm compares features within one sample.",
        steps=(Step("x̂ = (x − μ)/√(σ² + ε),  y = γx̂ + β", "The shared recipe."),
               Step("batch norm: μ, σ² per feature over the batch", "Depends on the other samples in the batch."),
               Step("layer norm: μ, σ² per sample over its features", "Works with batch size one and variable-length sequences.")),
        visuals=(heat,),
        takeaway="Batch norm normalizes each feature across the batch; layer norm normalizes each sample across its features.",
        misconception=("batch norm behaves the same in training and inference", "at inference it uses running averages, not the current batch's statistics"),
        result_lines=(f"BN feature-1 mean {fmt(e['bn_mean'][0])}", f"LN sample-1 mean {fmt(e['ln_mean'][0])}"),
        practice=(Practice("What is the batch mean of feature one?", fmt(e["bn_mean"][0]), "Average the first column."),),
        formal_note="Training-mode statistics with biased variance and ε = 1e-5; γ and β shared across features here for clarity.",
        application="Batch norm is standard in convolutional networks; layer norm sits in every transformer block.")


NORM = Capability(
    id="ml.deep_learning.batch_and_layer_normalization", domain="ai_ml", category=CAT,
    title="Batch normalization and layer normalization",
    summary="Normalize the same activations along the batch axis and along the feature axis.",
    objectives=("Compute batch-norm statistics", "Compute layer-norm statistics", "Choose the right normalization"),
    topics=("Batch normalization", "Layer normalization"),
    params=(p_matrix("X", [[1.0, 4.0, -2.0], [3.0, 0.0, 1.0], [-1.0, 2.0, 5.0], [2.0, -3.0, 0.5]], -6, 6,
                     "Activations: 4 samples x 3 features", shape=(4, 3)),
            p_float("gamma", 1.0, 0.5, 2.0, "Scale γ"), p_float("beta", 0.0, -1.0, 1.0, "Shift β")),
    examples=({"X": [[1.0, 4.0, -2.0], [3.0, 0.0, 1.0], [-1.0, 2.0, 5.0], [2.0, -3.0, 0.5]], "gamma": 1.0, "beta": 0.0},
              {"X": [[0.5, 1.5, 2.5], [2.0, -1.0, 0.0], [4.0, 3.0, -2.0], [-1.5, 0.5, 1.0]], "gamma": 1.5, "beta": 0.5},
              {"X": [[5.0, -5.0, 0.0], [1.0, 2.0, 3.0], [-2.0, 4.0, 1.0], [0.0, 1.0, -4.0]], "gamma": 0.8, "beta": -0.3}),
    invalid_examples=({"X": [[1.0, 1.0, 1.0], [2.0, 0.0, 1.0], [3.0, 2.0, 5.0], [4.0, -3.0, 0.5]]}, {"gamma": 5.0}),
    assumptions=("Training-mode statistics", "Biased variance, ε = 1e-5"),
    limitations=("Fixed 4 x 3 activation grid; running averages not shown",),
    compute=_norm_compute, oracle=_norm_oracle, teach=_norm_teach,
    oracle_method="Independent per-row loops (layer norm) and the same loops on the transpose (batch norm)",
    result_kind="exact", difficulty="intermediate", cross_check=_norm_cross, visual_family="heatmap")


# ============================================================================ residual connections


def _res_compute(p):
    gen = rng(p["seed"])
    W1 = nn.init_weights(3, 4, "xavier", gen)
    W2 = nn.init_weights(4, 3, "xavier", gen) * p["branch_scale"]
    out, cache = nn.residual_block_forward([p["x"]], W1, np.zeros(4), W2, np.zeros(3), activation=p["activation"])
    g = nn.residual_block_backward(np.ones((1, 3)), cache)
    return {"W1": W1, "W2": W2, "out": out[0], "f": cache["f"][0], "dx": g["dx"][0], "identity": g["identity_path"][0],
            "branch": g["residual_path"][0], "dx_norm": float(np.linalg.norm(g["dx"])),
            "branch_norm": float(np.linalg.norm(g["residual_path"]))}


def _res_oracle(p, e):
    W1, W2, x = np.array(e["W1"]), np.array(e["W2"]), np.array(p["x"])

    def block(v):
        return v + _np_act(p["activation"], v @ W1) @ W2

    fd = ml_ref.central_gradient(lambda v: float(np.sum(block(v))), x)
    return [all_close("forward_closed_form", e["out"], block(x), tol=1e-10, method="x + φ(xW₁)W₂"),
            all_close("dx_vs_finite_difference", e["dx"], fd, tol=1e-7, method="central differences of Σ out"),
            all_close("identity_plus_branch", e["dx"], np.array(e["identity"]) + np.array(e["branch"]), tol=1e-10,
                      method="gradient splits into the two paths")]


def _res_teach(p, e):
    name = _ACT_NAME[p["activation"]]
    nodes = ((-2.7, 0.0), (-1.4, 1.2), (-0.1, 1.2), (1.2, 1.2), (1.9, 0.0), (2.8, 0.0))
    labels = ("x", "W₁", name, "W₂", "⊕", "out")
    edges = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 4), (4, 5))
    net = NetworkView(
        title="A residual block", nodes=nodes, labels=labels, edges=edges,
        beats=(Beat(f"The input {_vec(p['x'])} takes two routes: through two layers, and straight across the skip connection."),
               Beat(f"The branch computes F(x) = {_vec(e['f'])}; the block outputs x plus that, {_vec(e['out'])}.",
                    step=f"out = x + F(x) = {_vec(e['out'])}"),
               Beat("Going backward, the gradient of the sum also splits: the skip passes it through unchanged.",
                    step="∂out/∂x = I + ∂F/∂x"),
               Beat(f"So the input's gradient is {_vec(e['dx'])}: the identity part plus a branch part of size {fmt(e['branch_norm'], 3)}.",
                    step=f"∂L/∂x = {_vec(e['dx'])}")),
        panel_title="Skip connection", evidence=("out", "dx"))
    rows = tuple((f"x{i + 1}", fmt(e["identity"][i]), fmt(e["branch"][i]), fmt(e["dx"][i])) for i in range(3))
    table = TableView(
        title="Where the gradient comes from", headers=("input", "skip path", "branch path", "total"), rows=rows,
        beats=(Beat("Each input component receives one from the skip path plus whatever the branch contributes."),
               Beat(f"Even if the branch's gradient is small, here of size {fmt(e['branch_norm'], 3)}, the total cannot vanish.")),
        evidence=("identity", "branch", "dx"))
    return Teaching(
        hook="Adding the input back to a layer's output sounds trivial. How did it make thousand-layer networks trainable?",
        intuition="A skip connection is an express lane: signals and gradients can bypass the layers, so depth can only add refinements instead of blocking the flow.",
        steps=(Step("out = x + F(x),  F(x) = φ(xW₁)W₂", "The block learns a correction F to the identity."),
               Step("∂out/∂x = I + ∂F/∂x", "The Jacobian always contains the identity."),
               Step("stacked: ∂L/∂x₀ includes a direct path through every skip", "Gradients reach early layers undiminished.")),
        visuals=(net, table),
        takeaway="Residual connections add an identity path, so the gradient through a block is the incoming gradient plus a correction.",
        misconception=("skip connections just copy data and add no capacity", "the block still learns F; the skip makes optimization of deep stacks feasible"),
        result_lines=(f"out = {_vec(e['out'])}", f"∂L/∂x = {_vec(e['dx'])}"),
        practice=(Practice("For L = Σ out, what does the skip path alone contribute to each component of ∂L/∂x?", "1",
                           "The identity passes the upstream gradient of one straight through."),),
        formal_note=f"Seeded Xavier weights (seed {p['seed']}), branch output scaled by {fmt(p['branch_scale'])}; zero biases; L = sum of outputs.",
        application="ResNets in vision and every transformer layer use residual connections around attention and feedforward blocks.")


RESIDUAL = Capability(
    id="ml.deep_learning.residual_connections", domain="ai_ml", category=CAT,
    title="Residual connections", summary="A residual block's forward pass and how its gradient splits into skip and branch.",
    objectives=("Compute a residual block's output", "Decompose its gradient into identity and branch paths",
                "Explain why skips help deep networks train"),
    topics=("Residual connections",),
    params=(p_vector("x", [1.0, -0.5, 2.0], -2, 2, 3, 3, "Input vector"), p_int("seed", 1, 0, 999, "Weight seed"),
            p_float("branch_scale", 0.5, 0.01, 2.0, "Scale of the branch's second weight matrix"),
            p_choice("activation", "relu", ("relu", "tanh"), "Branch activation")),
    examples=({"x": [1.0, -0.5, 2.0], "seed": 1, "branch_scale": 0.5, "activation": "relu"},
              {"x": [0.3, 1.2, -1.5], "seed": 4, "branch_scale": 0.05, "activation": "tanh"},
              {"x": [-1.0, 0.8, 0.6], "seed": 9, "branch_scale": 1.5, "activation": "tanh"}),
    invalid_examples=({"x": [1.0, 2.0]}, {"branch_scale": 0.0}),
    assumptions=("Identity skip with matching dimensions", "L = sum of block outputs"),
    limitations=("Single block of width 3 with 4 hidden units",),
    compute=_res_compute, oracle=_res_oracle, teach=_res_teach,
    oracle_method="Closed-form forward pass and central-difference input gradient",
    result_kind="exact", difficulty="intermediate", prerequisites=("ml.deep_learning.computational_graph_chain_rule",),
    visual_family="network")

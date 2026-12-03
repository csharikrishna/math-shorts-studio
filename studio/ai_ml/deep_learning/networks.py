"""Single neuron, perceptron, activations, softmax, MLP forward, and computation graph."""

from __future__ import annotations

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
    BarsView,
    Beat,
    Curve,
    HeatmapView,
    Marker,
    MovingVector,
    NetworkView,
    PlotView,
    Segment,
    TableView,
    padded_range,
)
from studio.mathcore.ml import neural as nn
from studio.mathcore.reference import ml_ref
from studio.mathcore.reference import ml_seq_ref as seq_ref
from studio.ai_ml.deep_learning.common import (
    CAT,
    _ACT_NAME,
    _vec,
    _closed_act,
    _subsample,
    _clip_line,
)


# ============================================================================ artificial neuron


def _neuron_compute(p):
    x, w = np.array(p["x"]), np.array(p["w"])
    r = nn.neuron(x, w, p["b"], activation=p["activation"])
    zs = np.linspace(min(-4.0, r["z"] - 1.0), max(4.0, r["z"] + 1.0), 41)
    return {"products": x * w, "z": r["z"], "a": r["a"], "da_dz": r["da_dz"], "da_dw": r["da_dw"],
            "da_db": r["da_db"], "curve_z": zs, "curve_a": nn.activate(p["activation"], zs)}


def _neuron_oracle(p, e):
    act, x, w, b = p["activation"], p["x"], p["w"], p["b"]
    z = sum(xi * wi for xi, wi in zip(x, w)) + b
    out = [close("weighted_sum", e["z"], z, tol=1e-10, method="explicit sum"),
           close("activation_value", e["a"], _closed_act(act, z), tol=1e-10, method="closed-form activation")]
    if act == "relu" and abs(z) < 1e-3:
        out.append(holds("relu_slope_convention", e["da_dz"] == 0.0, "ReLU'(0) taken as 0"))
    else:
        fd = ml_ref.central_gradient(lambda wv: _closed_act(act, float(np.dot(x, wv)) + b), w)
        out.append(all_close("dadw_vs_finite_difference", e["da_dw"], fd, tol=1e-6, method="central differences"))
    return out


def _neuron_teach(p, e):
    act, x, w = p["activation"], p["x"], p["w"]
    n = len(x)
    name = _ACT_NAME[act]
    ys = np.linspace(1.6, -1.6, n + 1)
    nodes = tuple((-2.6, float(ys[i])) for i in range(n)) + ((-2.6, float(ys[n])), (-0.2, 0.0), (1.3, 0.0), (2.7, 0.0))
    labels = tuple(f"x{i + 1}" for i in range(n)) + ("b", "Σ", name, "a")
    edges = tuple((i, n + 1) for i in range(n + 1)) + ((n + 1, n + 2), (n + 2, n + 3))
    net = NetworkView(
        title="One artificial neuron", nodes=nodes, labels=labels, edges=edges,
        beats=(Beat(f"The inputs are {_vec(x)} and the weights are {_vec(w)}."),
               Beat(f"Each input is scaled by its weight, giving {_vec(e['products'])}; the bias {fmt(p['b'])} is added.",
                    step=f"z = w·x + b = {fmt(e['z'])}"),
               Beat(f"The activation {name} turns z into the output a, equal to {fmt(e['a'])}.",
                    step=f"a = {name}(z) = {fmt(e['a'])}"),
               Beat(f"The local slope of {name} at z is {fmt(e['da_dz'])}, so each weight's influence is that slope times its input.",
                    step=f"∂a/∂w = {name}'(z)·x = {_vec(e['da_dw'])}")),
        panel_title="Weighted sum, then activation", evidence=("z", "a", "da_dw"))
    zs, a_s = e["curve_z"], e["curve_a"]
    xr = padded_range(list(zs), frac=0.02)
    yr = padded_range(list(a_s) + [e["a"]], frac=0.1)
    half = 0.6
    t0, t1 = (e["z"] - half, e["a"] - half * e["da_dz"]), (e["z"] + half, e["a"] + half * e["da_dz"])
    yr = padded_range(list(a_s) + [t0[1], t1[1]], frac=0.1)
    plot = PlotView(
        title=f"Where this neuron sits on {name}", x_range=xr, y_range=yr, x_label="z", y_label="a",
        curves=(Curve("act", points=tuple(zip(zs, a_s)), label=name),),
        markers=(Marker("here", (e["z"], e["a"]), role="highlight", label="(z, a)"),),
        segments=(Segment("slope", t0, t1, role="secondary", arrow=False, label="slope"),),
        beats=(Beat(f"Here is the whole {name} curve."),
               Beat(f"Our neuron sits at z equal to {fmt(e['z'])}.", show=("here",)),
               Beat(f"The tangent has slope {fmt(e['da_dz'])}: a flat tangent means a tiny gradient for learning.",
                    show=("slope",))),
        evidence=("curve_a", "z", "a"))
    return Teaching(
        hook="How can a single formula like w·x + b decide anything?",
        intuition="A neuron is a weighted vote: each input pushes the total up or down, and the activation decides how strongly to fire.",
        steps=(Step("z = w₁x₁ + … + wₙxₙ + b", "First, a weighted sum plus a bias."),
               Step("a = φ(z)", "Then a nonlinear activation φ shapes the response."),
               Step("∂a/∂wᵢ = φ'(z)·xᵢ", "The chain rule gives how each weight changes the output.")),
        visuals=(net, plot),
        takeaway="An artificial neuron is a weighted sum followed by a nonlinearity; its gradient is the activation slope times the input.",
        misconception=("a neuron with a larger weight always fires more",
                       "the effect of a weight depends on the sign of its input and on the activation's slope"),
        result_lines=(f"z = {fmt(e['z'])}", f"a = {fmt(e['a'])}"),
        practice=(Practice(f"With these inputs, weights and bias {fmt(p['b'])}, what is z?", fmt(e["z"]),
                           "Multiply matching entries, add them, then add the bias."),),
        application="Every unit in a dense layer of a neural network is exactly this computation.")


def _same_len(p):
    if len(p["x"]) != len(p["w"]):
        raise ValueError("x and w must have the same length")


NEURON = Capability(
    id="ml.deep_learning.artificial_neuron", domain="ai_ml", category=CAT,
    title="The artificial neuron", summary="Weighted sum, bias and activation of a single neuron with its gradient.",
    objectives=("Compute a neuron's pre-activation and output", "Interpret the bias", "Differentiate the output with respect to the weights"),
    topics=("Artificial neurons",),
    params=(p_vector("x", [1.0, -0.5, 2.0], -2, 2, 1, 3, "Inputs (1-3 values)"),
            p_vector("w", [0.8, 1.2, -0.4], -2, 2, 1, 3, "Weights, one per input"),
            p_float("b", 0.3, -2, 2, "Bias"),
            p_choice("activation", "sigmoid", ("sigmoid", "tanh", "relu"), "Activation function")),
    examples=({"x": [1.0, -0.5, 2.0], "w": [0.8, 1.2, -0.4], "b": 0.3, "activation": "sigmoid"},
              {"x": [0.5, 1.5], "w": [-1.0, 0.6], "b": 0.2, "activation": "tanh"},
              {"x": [2.0, 1.0, -1.0], "w": [0.5, 0.5, 0.25], "b": -0.5, "activation": "relu"}),
    invalid_examples=({"x": [1.0, 2.0], "w": [1.0]}, {"b": 5.0}),
    assumptions=("Real-valued inputs and weights", "Single neuron, no training"),
    limitations=("At most three inputs for a legible diagram",),
    compute=_neuron_compute, oracle=_neuron_oracle, teach=_neuron_teach,
    oracle_method="Explicit weighted sum, closed-form activation and central finite differences of ∂a/∂w",
    result_kind="exact", difficulty="introductory", cross_check=_same_len, visual_family="network")


# ============================================================================ perceptron


def _perc_cross(p):
    if any(v not in (-1, 1) for v in p["labels"]):
        raise ValueError("labels must be +1 or -1")
    if len(set(p["labels"])) < 2:
        raise ValueError("both classes must be present")


def _perc_compute(p):
    X, y = np.array(p["points"]), np.array(p["labels"])
    r = nn.perceptron(X, y, lr=p["lr"], epochs=p["epochs"])
    ups = r["updates"]
    return {"weights": r["weights"], "bias": r["bias"], "converged": r["converged"],
            "mistakes_per_epoch": r["mistakes_per_epoch"], "n_updates": len(ups), "epochs_run": len(r["mistakes_per_epoch"]),
            "update_index": [u["index"] for u in ups], "w_before": [u["w_before"] for u in ups],
            "b_before": [u["b_before"] for u in ups], "w_after": [u["w_after"] for u in ups],
            "b_after": [u["b_after"] for u in ups]}


def _perc_oracle(p, e):
    X, y, lr = np.array(p["points"]), np.array(p["labels"], dtype=float), p["lr"]
    out = []
    if e["n_updates"]:
        idx = np.array(e["update_index"])
        wb, wa = np.array(e["w_before"]), np.array(e["w_after"])
        bb, ba = np.array(e["b_before"]), np.array(e["b_after"])
        out.append(all_close("update_rule_weights", wa, wb + lr * y[idx][:, None] * X[idx], tol=1e-10,
                             method="w ← w + η·y·x for every recorded update"))
        out.append(all_close("update_rule_bias", ba, bb + lr * y[idx], tol=1e-10, method="b ← b + η·y"))
        margins_at_update = y[idx] * (np.sum(wb * X[idx], axis=1) + bb)
        out.append(holds("updates_only_on_mistakes", bool(np.all(margins_at_update <= 1e-12)),
                         "every update was triggered by a misclassified point"))
        out.append(all_close("chain_is_continuous", wb[1:], wa[:-1], tol=1e-10, method="each update starts where the last ended"))
    final_margins = y * (X @ np.array(e["weights"]) + e["bias"])
    if e["converged"]:
        out.append(holds("separates_all_points", bool(np.all(final_margins > 0)), f"min margin {final_margins.min():.4g}"))
    else:
        out.append(holds("not_converged_has_mistake", bool(np.any(final_margins <= 1e-12)) or e["mistakes_per_epoch"][-1] > 0,
                         "a non-converged run still misclassifies a point"))
    return out


def _perc_teach(p, e):
    X, y = np.array(p["points"]), np.array(p["labels"])
    W = [np.zeros(2)] + [np.array(w) for w in e["w_after"]]
    keep = _subsample(len(W), 14)
    pts = [tuple(x) for x in X] + [tuple(W[k]) for k in keep] + [(0.0, 0.0)]
    xr = padded_range([q[0] for q in pts], frac=0.15)
    yr = padded_range([q[1] for q in pts], frac=0.15)
    markers = tuple(Marker(f"p{i}", tuple(X[i]), role="primary" if y[i] > 0 else "secondary",
                           label="+" if y[i] > 0 else "−") for i in range(len(X)))
    segs = []
    line = _clip_line(e["weights"], e["bias"], xr, yr)
    if line is not None:
        segs.append(Segment("boundary", line[0], line[1], role="highlight", arrow=False, dashed=True, label="boundary"))
    vec_frames = tuple((float(k), tuple(W[k])) for k in keep)
    beats = [Beat("Six labelled points: the perceptron must find a line with all plus points on one side.",
                  show=tuple(m.id for m in markers))]
    if len(vec_frames) >= 2:
        beats.append(Beat(f"Starting from zero weights, every mistake nudges w toward the misclassified point: {e['n_updates']} updates in all.",
                          show=("w",), animate=("w", 0, len(vec_frames) - 1), step="mistake: w ← w + η·y·x"))
    if segs:
        beats.append(Beat(f"The final weights {_vec(e['weights'])} and bias {fmt(e['bias'])} define the boundary, perpendicular to w.",
                          show=("boundary",), step=f"w = {_vec(e['weights'])}, b = {fmt(e['bias'])}"))
    beats.append(Beat("Every point is now on its correct side, so training stopped." if e["converged"] else
                      "Some point is still misclassified after the allowed epochs.",
                      step=f"converged after {e['epochs_run']} epochs" if e["converged"] else "not converged"))
    view = PlotView(
        title="The perceptron rule moving a boundary", x_range=xr, y_range=yr, equal_aspect=True,
        markers=markers, segments=tuple(segs),
        vectors=(MovingVector("w", vec_frames, role="highlight", label="w"),) if len(vec_frames) >= 2 else (),
        beats=tuple(beats), panel_title="Perceptron learning", evidence=("weights", "bias", "w_after"))
    mist = e["mistakes_per_epoch"]
    bars = BarsView(
        title="Mistakes per epoch", values=tuple(float(m) for m in mist[:16]),
        labels=tuple(f"ep {i + 1}" for i in range(min(16, len(mist)))),
        beats=(Beat(f"Mistakes per pass over the data: {', '.join(str(m) for m in mist[:6])}{' and so on' if len(mist) > 6 else ''}."),),
        evidence=("mistakes_per_epoch",))
    return Teaching(
        hook="Can a machine learn a rule just by being told when it is wrong?",
        intuition="Each mistake tugs the weight vector toward the point it got wrong, rotating the boundary until the classes fall on opposite sides.",
        steps=(Step("predict sign(w·x + b)", "The perceptron outputs plus or minus one."),
               Step("if y(w·x + b) ≤ 0:  w ← w + η·y·x,  b ← b + η·y", "Only mistakes cause an update."),
               Step("separable data ⇒ finitely many updates", "If a separating line exists, the rule finds one.")),
        visuals=(view, bars),
        takeaway="The perceptron learns a linear boundary by correcting only its mistakes, and it converges whenever the data are linearly separable.",
        misconception=("the perceptron finds the best separating line", "it stops at the first line that separates; it does not maximize the margin"),
        result_lines=(f"w = {_vec(e['weights'])}, b = {fmt(e['bias'])}", f"updates = {e['n_updates']}"),
        practice=(Practice("How many weight updates did the perceptron make?", str(e["n_updates"]), "Count every misclassification event."),),
        application="The perceptron is the ancestor of every linear classifier and of the neurons in deep networks.")


PERCEPTRON = Capability(
    id="ml.deep_learning.perceptron", domain="ai_ml", category=CAT,
    title="The perceptron learning rule", summary="Watch Rosenblatt's rule correct mistakes until a line separates two classes.",
    objectives=("State the perceptron update", "Trace updates on a small dataset", "Relate convergence to linear separability"),
    topics=("Perceptrons",),
    params=(p_matrix("points", [[1.0, 2.0], [2.0, 3.0], [3.0, 3.0], [-1.0, -1.0], [-2.0, -1.0], [-1.0, -3.0]], -4, 4,
                     "Six 2D points (rows)", shape=(6, 2)),
            p_int_vector("labels", [1, 1, 1, -1, -1, -1], -1, 1, 6, 6, "Labels +1 or -1"),
            p_float("lr", 1.0, 0.1, 2.0, "Learning rate η"),
            p_int("epochs", 10, 1, 20, "Maximum passes over the data")),
    examples=({"points": [[1.0, 2.0], [2.0, 3.0], [3.0, 3.0], [-1.0, -1.0], [-2.0, -1.0], [-1.0, -3.0]],
               "labels": [1, 1, 1, -1, -1, -1], "lr": 1.0, "epochs": 10},
              {"points": [[0.0, 1.0], [1.0, 1.0], [2.0, 0.5], [0.0, -1.0], [1.0, -1.5], [2.0, -1.0]],
               "labels": [1, 1, 1, -1, -1, -1], "lr": 0.5, "epochs": 10},
              {"points": [[2.0, 0.0], [3.0, 1.0], [2.5, -1.0], [-0.5, 0.5], [0.0, 2.0], [-1.0, -0.5]],
               "labels": [1, 1, 1, -1, -1, -1], "lr": 1.0, "epochs": 20}),
    invalid_examples=({"labels": [1, 0, 1, -1, -1, -1]}, {"labels": [1, 1, 1, 1, 1, 1]}, {"lr": 5.0}),
    assumptions=("Binary labels ±1", "Points processed in index order"),
    limitations=("Six 2D points; no margin maximization",),
    compute=_perc_compute, oracle=_perc_oracle, teach=_perc_teach,
    oracle_method="Replays every recorded update against w ← w + η·y·x and checks final margins directly",
    result_kind="exact", difficulty="introductory", cross_check=_perc_cross, visual_family="vector_plot")


# ============================================================================ activation functions

_ACTS = ("sigmoid", "tanh", "relu", "gelu")


def _act_compute(p):
    zs = np.linspace(-4.0, 4.0, 41)
    z0 = p["z0"]
    return {"z": zs, "curves": {a: nn.activate(a, zs) for a in _ACTS},
            "value_at_z0": {a: float(nn.activate(a, z0)) for a in _ACTS},
            "slope_at_z0": {a: float(nn.activation_derivative(a, z0)) for a in _ACTS}}


def _act_oracle(p, e):
    z0 = p["z0"]
    out = []
    for a in _ACTS:
        out.append(close(f"{a}_value", e["value_at_z0"][a], _closed_act(a, z0), tol=1e-10,
                         method="closed form (mpmath for GELU)"))
        if a == "relu":
            out.append(holds("relu_slope", e["slope_at_z0"][a] == (1.0 if z0 > 0 else 0.0), "step function slope"))
        else:
            fd = ml_ref.central_derivative(lambda z, a=a: np.vectorize(lambda t: _closed_act(a, float(t)))(z), z0, h=1e-5)
            out.append(close(f"{a}_slope", e["slope_at_z0"][a], float(fd), tol=1e-7, method="central difference"))
    return out


def _act_teach(p, e):
    f, z0 = p["focus"], p["z0"]
    zs = e["z"]
    curves = tuple(Curve(a, points=tuple(zip(zs, e["curves"][a])), label=_ACT_NAME[a],
                         role="highlight" if a == f else "secondary") for a in _ACTS)
    ys = [v for a in _ACTS for v in e["curves"][a]]
    view = PlotView(
        title="Four activation functions", x_range=(-4.4, 4.4), y_range=padded_range(ys, frac=0.06),
        x_label="z", y_label="φ(z)", curves=curves,
        markers=(Marker("pt", (z0, e["value_at_z0"][f]), role="highlight", label=_ACT_NAME[f]),),
        beats=(Beat("Sigmoid squashes everything into zero to one.", show=("sigmoid",)),
               Beat("Tanh is a centred version, from minus one to one.", show=("tanh",)),
               Beat("ReLU passes positive values and zeroes negatives.", show=("relu",)),
               Beat("GELU is a smooth ReLU: the input times the probability a standard normal falls below it.",
                    show=("gelu",)),
               Beat(f"At z equal to {fmt(z0)}, {_ACT_NAME[f]} gives {fmt(e['value_at_z0'][f])} with slope {fmt(e['slope_at_z0'][f])}.",
                    show=("pt",), step=f"{_ACT_NAME[f]}({fmt(z0)}) = {fmt(e['value_at_z0'][f])}")),
        panel_title="Activations", evidence=("curves", "value_at_z0"))
    table = TableView(
        title=f"Value and slope at z = {fmt(z0)}", headers=("activation", "φ(z)", "φ'(z)"),
        rows=tuple((_ACT_NAME[a], fmt(e["value_at_z0"][a]), fmt(e["slope_at_z0"][a])) for a in _ACTS),
        beats=(Beat("The slope is what backpropagation multiplies by, so compare the slopes."),
               Beat(f"Sigmoid's slope is {fmt(e['slope_at_z0']['sigmoid'])} and never exceeds a quarter; ReLU's is {fmt(e['slope_at_z0']['relu'])}.",
                    step=f"σ'({fmt(z0)}) = {fmt(e['slope_at_z0']['sigmoid'])}"),
               Beat(f"Tanh's slope here is {fmt(e['slope_at_z0']['tanh'])} and GELU's is {fmt(e['slope_at_z0']['gelu'])}.",
                    step=f"GELU'({fmt(z0)}) = {fmt(e['slope_at_z0']['gelu'])}")),
        panel_title="Gradient that passes through", evidence=("slope_at_z0",))
    return Teaching(
        hook="Why can't a deep network just use straight lines everywhere?",
        intuition="Without a bend, stacking layers only composes linear maps into one linear map; activations put the bends in.",
        steps=(Step("σ(z) = 1/(1 + e^(−z)),  σ' = σ(1 − σ)", "Sigmoid and its slope, at most one quarter."),
               Step("tanh(z) = 2σ(2z) − 1,  tanh' = 1 − tanh²", "Tanh is a rescaled sigmoid with zero-centred output."),
               Step("ReLU(z) = max(0, z),  GELU(z) = z·Φ(z)", "ReLU and its smooth cousin GELU.")),
        visuals=(view, table),
        takeaway="Activations add the nonlinearity networks need, and their slopes control how much gradient flows backward.",
        misconception=("any nonlinearity works equally well",
                       "saturating sigmoid has tiny slopes for large |z|, which slows learning in deep stacks"),
        result_lines=(f"{_ACT_NAME[f]}({fmt(z0)}) = {fmt(e['value_at_z0'][f])}",
                      f"slope = {fmt(e['slope_at_z0'][f])}"),
        practice=(Practice(f"What is the slope of sigmoid at z = {fmt(z0)}?", fmt(e["slope_at_z0"]["sigmoid"]),
                           "Use σ'(z) = σ(z)(1 − σ(z))."),),
        application="ReLU dominates vision networks; GELU is standard in transformers such as BERT and GPT.")


ACTIVATIONS = Capability(
    id="ml.deep_learning.activation_functions", domain="ai_ml", category=CAT,
    title="Activation functions", summary="Compare sigmoid, tanh, ReLU and GELU: values and gradients.",
    objectives=("Evaluate common activations", "Compute their derivatives", "Relate slopes to gradient flow"),
    topics=("Activation functions", "Sigmoid", "Tanh", "ReLU", "GELU"),
    params=(p_float("z0", 1.5, -4, 4, "Pre-activation value to inspect"),
            p_choice("focus", "gelu", _ACTS, "Activation to highlight")),
    examples=({"z0": 1.5, "focus": "gelu"}, {"z0": -2.0, "focus": "sigmoid"}, {"z0": 0.5, "focus": "tanh"},
              {"z0": 3.0, "focus": "relu"}),
    invalid_examples=({"z0": 9.0}, {"focus": "swish"}),
    assumptions=("Exact GELU z·Φ(z) (erf form)", "ReLU'(0) taken as 0"),
    limitations=("Scalar inputs; z restricted to [-4, 4] for display",),
    compute=_act_compute, oracle=_act_oracle, teach=_act_teach,
    oracle_method="Closed-form values (mpmath for GELU) and central-difference slopes",
    result_kind="exact", difficulty="introductory", visual_family="plot")


# ============================================================================ softmax


def _softmax_compute(p):
    z, T = np.array(p["logits"]), p["temperature"]
    temps = sorted({0.5, 1.0, 2.0, T})
    return {"probs": nn.stable_softmax(z / T), "jacobian": nn.softmax_jacobian(z / T) / T, "temperatures": temps,
            "probs_by_temperature": [nn.stable_softmax(z / t) for t in temps], "argmax": int(np.argmax(z))}


def _np_softmax(z, T):
    z = np.asarray(z, dtype=float) / T
    ez = np.exp(z - z.max())
    return ez / ez.sum()


def _softmax_oracle(p, e):
    z, T = p["logits"], p["temperature"]
    fd = np.array([seq_ref.central_difference(lambda v, i=i: float(_np_softmax(v, T)[i]), z, h=1e-6) for i in range(len(z))])
    return [all_close("softmax_exact", e["probs"], seq_ref.exact_softmax(z, T), tol=1e-10, method="SymPy exact exponentials"),
            close("sums_to_one", sum(e["probs"]), 1.0, tol=1e-10, method="normalization"),
            all_close("jacobian_finite_difference", e["jacobian"], fd, tol=1e-6, method="central differences of closed form"),
            all_close("jacobian_columns_sum_zero", np.sum(e["jacobian"], axis=0), np.zeros(len(z)), tol=1e-10,
                      method="Σᵢ ∂pᵢ/∂zⱼ = 0")]


def _softmax_teach(p, e):
    z, T = p["logits"], p["temperature"]
    n = len(z)
    labels = tuple(f"c{i + 1}" for i in range(n))
    temps = e["temperatures"]
    k_T = temps.index(T)
    frames = tuple((float(t), tuple(pr), (e["argmax"],)) for t, pr in zip(temps, e["probs_by_temperature"]))
    pmax = e["probs"][e["argmax"]]
    bars = BarsView(
        title="Logits become probabilities", values=tuple(e["probs"]), labels=labels, normalized=True,
        frames=frames,
        beats=(Beat(f"The raw scores are {_vec(z)}. Softmax exponentiates and divides by the total.",
                    step=f"p = softmax(z / T), T = {fmt(T)}"),
               Beat(f"At temperature {fmt(T)} the largest score gets probability {fmt(pmax)}.",
                    step=f"p_max = {fmt(pmax)}"),
               Beat(f"Sweep the temperature from {fmt(temps[0])} to {fmt(temps[-1])}: low temperature sharpens, high temperature flattens.",
                    animate=("bars", 0, len(frames) - 1)),
               Beat(f"Back at temperature {fmt(T)}, the bars still add to one.", animate=("bars", len(frames) - 1, k_T))
               if k_T != len(frames) - 1 else
               Beat("Whatever the temperature, the bars always add up to one.")),
        panel_title="Softmax", evidence=("probs", "probs_by_temperature"))
    J = e["jacobian"]
    heat = HeatmapView(
        title="Softmax Jacobian ∂pᵢ/∂zⱼ", values=tuple(tuple(r) for r in J), diverging=True, digits=3,
        row_labels=tuple(f"p{i + 1}" for i in range(n)), col_labels=tuple(f"z{j + 1}" for j in range(n)),
        beats=(Beat(f"Raising one logit raises its own probability, the diagonal, by up to {fmt(max(J[i][i] for i in range(n)), 3)}.",
                    step="∂pᵢ/∂zᵢ = pᵢ(1 − pᵢ)/T"),
               Beat("and lowers all the others, the negative off-diagonal entries, so each column sums to zero.",
                    step="∂pᵢ/∂zⱼ = −pᵢpⱼ/T")),
        panel_title="How probabilities respond", evidence=("jacobian",))
    return Teaching(
        hook="How do you turn arbitrary scores, even negative ones, into probabilities?",
        intuition="Exponentiate to make every score positive, then share out one unit of probability in proportion.",
        steps=(Step("pᵢ = e^(zᵢ/T) / Σⱼ e^(zⱼ/T)", "Softmax with temperature T."),
               Step("subtract max z first: same result, no overflow", "Shifting all logits leaves softmax unchanged."),
               Step("∂pᵢ/∂zⱼ = pᵢ(δᵢⱼ − pⱼ)/T", "Its Jacobian couples every output to every input.")),
        visuals=(bars, heat),
        takeaway="Softmax maps scores to a probability distribution; temperature controls how peaked it is.",
        misconception=("softmax probabilities are calibrated confidences", "they are only as calibrated as the training made them"),
        result_lines=(f"p = {_vec(e['probs'])}",),
        practice=(Practice(f"What probability does softmax give class {e['argmax'] + 1} at T = {fmt(T)}?", fmt(pmax),
                           "Exponentiate each logit over T and divide by the sum."),),
        application="Every classifier's output layer and every attention weight in a transformer is a softmax.")


SOFTMAX = Capability(
    id="ml.deep_learning.softmax", domain="ai_ml", category=CAT,
    title="Softmax and its Jacobian", summary="Turn logits into probabilities, vary temperature, read the Jacobian.",
    objectives=("Compute softmax stably", "Explain the effect of temperature", "Interpret the softmax Jacobian"),
    topics=("Softmax",),
    params=(p_vector("logits", [2.0, 1.0, 0.1, -1.0], -6, 6, 3, 6, "Logits (3-6 values)"),
            p_float("temperature", 1.0, 0.25, 4.0, "Temperature T")),
    examples=({"logits": [2.0, 1.0, 0.1, -1.0], "temperature": 1.0},
              {"logits": [0.5, 3.0, 1.0], "temperature": 0.5},
              {"logits": [-1.0, 0.0, 1.0, 2.0, 0.5], "temperature": 3.0}),
    invalid_examples=({"logits": [1.0, 2.0]}, {"temperature": 0.0}),
    assumptions=("Finite logits", "Temperature strictly positive"),
    limitations=("Three to six classes",),
    compute=_softmax_compute, oracle=_softmax_oracle, teach=_softmax_teach,
    oracle_method="Exact SymPy softmax and central-difference Jacobian of an independent closed form",
    result_kind="exact", difficulty="introductory", visual_family="bars")


# ============================================================================ forward propagation


def _fwd_compute(p):
    params = nn.init_mlp([2, p["hidden"], 3], scheme="xavier", seed=p["seed"])
    logits, caches = nn.mlp_forward(params, [p["x"]], activation=p["activation"])
    return {"W1": params[0]["W"], "b1": params[0]["b"], "W2": params[1]["W"], "b2": params[1]["b"],
            "Z1": caches[0]["Z"][0], "A1": caches[0]["A"][0], "logits": logits[0],
            "probs": nn.stable_softmax(logits[0]), "predicted": int(np.argmax(logits[0]))}


def _fwd_oracle(p, e):
    x, W1, b1, W2, b2 = p["x"], e["W1"], e["b1"], e["W2"], e["b2"]
    h = len(b1)
    z1 = [sum(x[i] * W1[i][j] for i in range(2)) + b1[j] for j in range(h)]
    a1 = [_closed_act(p["activation"], v) for v in z1]
    z2 = [sum(a1[j] * W2[j][k] for j in range(h)) + b2[k] for k in range(3)]
    return [all_close("hidden_preactivation", e["Z1"], z1, tol=1e-10, method="explicit sums"),
            all_close("hidden_activation", e["A1"], a1, tol=1e-10, method="closed-form activation"),
            all_close("logits", e["logits"], z2, tol=1e-10, method="explicit sums"),
            all_close("probabilities", e["probs"], seq_ref.exact_softmax(z2), tol=1e-10, method="exact softmax")]


def _fwd_teach(p, e):
    h = p["hidden"]
    name = _ACT_NAME[p["activation"]]
    ys_h = np.linspace(1.8, -1.8, h)
    nodes = ((-2.6, 0.8), (-2.6, -0.8)) + tuple((0.0, float(v)) for v in ys_h) + tuple((2.6, float(v)) for v in (1.4, 0.0, -1.4))
    labels = ("x1", "x2") + tuple(f"h{j + 1}" for j in range(h)) + ("o1", "o2", "o3")
    edges = tuple((i, 2 + j) for i in range(2) for j in range(h)) + tuple((2 + j, 2 + h + k) for j in range(h) for k in range(3))
    net = NetworkView(
        title=f"A 2-{h}-3 feedforward network", nodes=nodes, labels=labels, edges=edges,
        beats=(Beat(f"The input {_vec(p['x'])} enters on the left."),
               Beat(f"Each hidden unit forms a weighted sum plus bias: {_vec(e['Z1'])}.",
                    step=f"z¹ = xW¹ + b¹ = {_vec(e['Z1'])}"),
               Beat(f"Applying {name} gives the hidden activations {_vec(e['A1'])}.",
                    step=f"h = {name}(z¹) = {_vec(e['A1'])}"),
               Beat(f"The output layer mixes them into three scores, {_vec(e['logits'])}.",
                    step=f"o = hW² + b² = {_vec(e['logits'])}"),
               Beat(f"Softmax turns the scores into probabilities; output {e['predicted'] + 1} is largest.",
                    step=f"p = {_vec(e['probs'])}")),
        panel_title="Forward propagation", evidence=("Z1", "A1", "logits", "probs"))
    bars = BarsView(
        title="Output probabilities", values=tuple(e["probs"]), labels=("o1", "o2", "o3"), normalized=True,
        beats=(Beat(f"The network assigns probability {fmt(e['probs'][e['predicted']])} to output {e['predicted'] + 1}. "
                    "These are seeded, untrained weights, so the prediction itself means nothing yet."),),
        evidence=("probs",))
    return Teaching(
        hook="What actually happens inside a neural network when it makes a prediction?",
        intuition="Data flows left to right: each layer re-describes its input as a new list of numbers, a little more useful than the last.",
        steps=(Step("z¹ = xW¹ + b¹,  h = φ(z¹)", "Hidden layer: affine map then activation."),
               Step("o = hW² + b²", "Output layer: another affine map."),
               Step("p = softmax(o)", "Scores become class probabilities.")),
        visuals=(net, bars),
        takeaway="Forward propagation is a chain of affine maps and activations, computed layer by layer.",
        misconception=("each neuron detects one human-meaningful feature", "units usually encode distributed, mixed features"),
        result_lines=(f"hidden h = {_vec(e['A1'])}", f"p = {_vec(e['probs'])}"),
        practice=(Practice("Which output has the highest probability?", str(e["predicted"] + 1),
                           "Pick the largest logit; softmax preserves order."),),
        formal_note="Weights are seeded Xavier-uniform draws with zero biases; this is an untrained educational network.",
        application="Every inference call to a neural network, from image classifiers to language models, is a forward pass.")


FORWARD = Capability(
    id="ml.deep_learning.forward_propagation", domain="ai_ml", category=CAT,
    title="Forward propagation in a feedforward network",
    summary="Push one input through a small dense network layer by layer.",
    objectives=("Compute hidden pre-activations and activations", "Compute output scores and probabilities",
                "Describe a feedforward architecture"),
    topics=("Feedforward neural networks", "Forward propagation"),
    params=(p_vector("x", [1.0, -0.5], -2, 2, 2, 2, "Input vector"),
            p_int("hidden", 4, 2, 4, "Hidden units"),
            p_choice("activation", "relu", ("relu", "tanh", "sigmoid"), "Hidden activation"),
            p_int("seed", 3, 0, 999, "Weight seed")),
    examples=({"x": [1.0, -0.5], "hidden": 4, "activation": "relu", "seed": 3},
              {"x": [0.5, 1.5], "hidden": 3, "activation": "tanh", "seed": 11},
              {"x": [-1.0, 2.0], "hidden": 2, "activation": "sigmoid", "seed": 0}),
    invalid_examples=({"hidden": 9}, {"x": [1.0]}),
    assumptions=("Seeded Xavier-uniform weights, zero biases", "Untrained network"),
    limitations=("Two inputs, up to four hidden units, three outputs",),
    compute=_fwd_compute, oracle=_fwd_oracle, teach=_fwd_teach,
    oracle_method="Explicit scalar sums, closed-form activations and exact softmax",
    result_kind="exact", difficulty="introductory", prerequisites=("ml.deep_learning.artificial_neuron",),
    visual_family="network")


# ============================================================================ computational graph and chain rule


def _graph(x, w, b, y, act, backward=True):
    g = nn.ComputationGraph()
    ix, iw = g.input([x], "x"), g.parameter([w], "w")
    ib, iy = g.parameter([b], "b"), g.input([y], "y")
    u = g.mul(iw, ix, "w·x")
    z = g.add(u, ib, "z")
    a = g.activation(z, act, "a")
    L = g.mse_loss(a, iy, "L")
    if backward:
        g.backward(L)
    return g, {"x": ix, "w": iw, "b": ib, "y": iy, "u": u, "z": z, "a": a, "L": L}


def _graph_compute(p):
    x, w, b, y, act = p["x"], p["w"], p["b"], p["y"], p["activation"]
    g, ids = _graph(x, w, b, y, act)
    val = {k: float(g.value(i)[0]) if g.value(i).ndim else float(g.value(i)) for k, i in ids.items()}
    grad = {k: float(np.asarray(g.grad(i)).reshape(-1)[0]) for k, i in ids.items()}

    def loss(th):
        gg, ii = _graph(x, float(th[0]), float(th[1]), y, act, backward=False)
        return float(gg.value(ii["L"]))

    fd = ml_ref.central_gradient(loss, [w, b])
    ws = np.linspace(w - 3.0, w + 3.0, 41)
    return {"values": val, "grads": grad, "local_slope": float(nn.activation_derivative(act, val["z"])),
            "fd_w": float(fd[0]), "fd_b": float(fd[1]),
            "fd_rel_error": ml_ref.relative_error([grad["w"], grad["b"]], fd),
            "curve_w": ws, "curve_L": [loss([wv, b]) for wv in ws]}


def _graph_oracle(p, e):
    x, w, b, y, act = p["x"], p["w"], p["b"], p["y"], p["activation"]

    def L(th):
        return (_closed_act(act, th[0] * x + th[1]) - y) ** 2

    a = _closed_act(act, w * x + b)
    slope = a * (1 - a) if act == "sigmoid" else 1 - a * a
    dLdw = 2 * (a - y) * slope * x
    fd = seq_ref.central_difference(L, np.array([w, b]), h=1e-5)
    return [close("loss_closed_form", e["values"]["L"], L([w, b]), tol=1e-10, method="closed form"),
            close("dLdw_chain_rule", e["grads"]["w"], dLdw, tol=1e-10, method="2(a−y)·φ'(z)·x by hand"),
            all_close("grads_vs_finite_difference", [e["grads"]["w"], e["grads"]["b"]], fd, tol=1e-7,
                      method="central differences of the closed-form loss (h = 1e-5)"),
            holds("displayed_fd_agrees", e["fd_rel_error"] < 1e-6, f"relative error {e['fd_rel_error']:.2e}")]


def _graph_teach(p, e):
    v, g = e["values"], e["grads"]
    name = _ACT_NAME[p["activation"]]
    nodes = ((-2.7, 1.2), (-2.7, -0.2), (-1.3, 0.5), (-1.3, -1.5), (0.1, -0.2), (1.4, -0.2), (1.4, -1.7), (2.7, -0.9))
    labels = ("x", "w", "×", "b", "+ → z", name, "y", "L")
    edges = ((0, 2), (1, 2), (2, 4), (3, 4), (4, 5), (5, 7), (6, 7))
    net = NetworkView(
        title="A computational graph for one neuron's loss", nodes=nodes, labels=labels, edges=edges,
        beats=(Beat(f"Forward: w times x is {fmt(v['u'])}; adding b gives z equal to {fmt(v['z'])}.",
                    step=f"z = w·x + b = {fmt(v['z'])}"),
               Beat(f"Then a = {name}(z) = {fmt(v['a'])}, and the squared error against y = {fmt(p['y'])} is {fmt(v['L'])}.",
                    step=f"L = (a − y)² = {fmt(v['L'])}"),
               Beat(f"Backward starts at the loss. Its sensitivity to a is twice the error: {fmt(g['a'])}.",
                    step=f"∂L/∂a = 2(a − y) = {fmt(g['a'])}"),
               Beat(f"Passing through {name} multiplies by its local slope {fmt(e['local_slope'])}, giving {fmt(g['z'])}.",
                    step=f"∂L/∂z = ∂L/∂a · {name}'(z) = {fmt(g['z'])}"),
               Beat(f"Since z = w·x + b, multiply by x for w and by one for b: {fmt(g['w'])} and {fmt(g['b'])}.",
                    step=f"∂L/∂w = {fmt(g['w'])},  ∂L/∂b = {fmt(g['b'])}"),
               Beat(f"Check: nudging w slightly up and down gives a finite-difference slope of {fmt(e['fd_w'])}, matching backprop.",
                    step=f"finite difference ∂L/∂w ≈ {fmt(e['fd_w'])} ✓")),
        panel_title="Forward values, backward gradients", evidence=("values", "grads", "fd_w"))
    ws, Ls = e["curve_w"], e["curve_L"]
    half = 0.8
    t0, t1 = (p["w"] - half, v["L"] - half * g["w"]), (p["w"] + half, v["L"] + half * g["w"])
    plot = PlotView(
        title="The gradient is the slope of the loss", x_range=padded_range(list(ws), frac=0.02),
        y_range=padded_range(list(Ls) + [t0[1], t1[1]], frac=0.1), x_label="w", y_label="L(w)",
        curves=(Curve("loss", points=tuple(zip(ws, Ls)), label="L(w)"),),
        markers=(Marker("now", (p["w"], v["L"]), role="highlight", label="current w"),),
        segments=(Segment("tangent", t0, t1, role="secondary", arrow=False, label="slope"),),
        beats=(Beat("Hold b fixed and sweep w: this is the loss along one direction."),
               Beat(f"At the current weight the tangent's slope is {fmt(g['w'])}, exactly ∂L/∂w.", show=("now", "tangent"))),
        evidence=("curve_L",))
    return Teaching(
        hook="A network can have billions of weights. How does it find the gradient for every one of them?",
        intuition="Write the computation as a graph of tiny steps. Each step knows its own local slope; multiplying slopes backward along the graph gives every gradient.",
        steps=(Step("forward: x, w → u = w·x → z = u + b → a = φ(z) → L = (a − y)²", "Record every intermediate value."),
               Step("chain rule: ∂L/∂w = ∂L/∂a · ∂a/∂z · ∂z/∂w", "Gradients multiply along the path."),
               Step("backward pass reuses ∂L/∂z for both w and b", "Shared prefixes are computed once.")),
        visuals=(net, plot),
        takeaway="Backpropagation is the chain rule applied on a computational graph, and a finite-difference check confirms it.",
        misconception=("backpropagation is an approximation", "it computes exact derivatives; finite differences are the approximate check"),
        result_lines=(f"∂L/∂w = {fmt(g['w'])}", f"∂L/∂b = {fmt(g['b'])}", f"finite difference ≈ {fmt(e['fd_w'])}"),
        practice=(Practice("What is ∂L/∂b for this graph?", fmt(g["b"]), "∂z/∂b = 1, so ∂L/∂b equals ∂L/∂z."),),
        application="PyTorch, JAX and TensorFlow all build exactly this kind of graph and run reverse-mode differentiation.")


GRAPH = Capability(
    id="ml.deep_learning.computational_graph_chain_rule", domain="ai_ml", category=CAT,
    title="Computational graphs and the chain rule",
    summary="Forward values and backward gradients on a one-neuron graph, checked by finite differences.",
    objectives=("Draw a computation as a graph", "Apply the chain rule backward through it",
                "Verify gradients with finite differences"),
    topics=("Computational graphs", "Chain rule"),
    params=(p_float("x", 1.5, -3, 3, "Input"), p_float("w", 0.8, -3, 3, "Weight"), p_float("b", -0.2, -3, 3, "Bias"),
            p_float("y", 1.0, 0, 1, "Target"), p_choice("activation", "sigmoid", ("sigmoid", "tanh"), "Activation")),
    examples=({"x": 1.5, "w": 0.8, "b": -0.2, "y": 1.0, "activation": "sigmoid"},
              {"x": -1.0, "w": 2.0, "b": 0.5, "y": 0.0, "activation": "tanh"},
              {"x": 2.5, "w": -0.4, "b": 1.0, "y": 0.3, "activation": "sigmoid"}),
    invalid_examples=({"y": 2.0}, {"activation": "relu"}),
    assumptions=("Squared-error loss on one sample", "Smooth activation"),
    limitations=("Scalar graph with one weight and one bias",),
    compute=_graph_compute, oracle=_graph_oracle, teach=_graph_teach,
    oracle_method="Hand-derived chain rule and central differences of an independent closed-form loss",
    result_kind="exact", difficulty="intermediate", prerequisites=("ml.deep_learning.artificial_neuron",),
    visual_family="network")

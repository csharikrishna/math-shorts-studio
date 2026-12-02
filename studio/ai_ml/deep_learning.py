"""Deep-learning capabilities: thin teaching layers over ``studio.mathcore.ml.neural`` and
``studio.mathcore.optimize``.

No algorithm is implemented here. ``compute`` calls the engines (and, for backpropagation
lessons, the reference finite-difference routine whose result is *displayed* as the gradient
check), ``oracle`` re-derives the key numbers from closed forms written out independently or from
``studio.mathcore.reference``, and ``teach`` turns the verified numbers into beats and visuals.
All networks are tiny, seeded educational models, not trained production systems.
"""

from __future__ import annotations

import math

import numpy as np

from studio.advanced.capability import (
    Capability, Practice, Step, Teaching, all_close, close, fmt, holds, p_choice, p_float,
    p_int, p_int_vector, p_matrix, p_vector,
)
from studio.advanced.visuals import (
    BarsView, Beat, Curve, HeatmapView, Marker, Mover, MovingVector, NetworkView, PlotView, Segment, TableView,
    padded_range,
)
from studio.mathcore import optimize as opt
from studio.mathcore._util import rng
from studio.mathcore.ml import neural as nn
from studio.mathcore.reference import ml_ref
from studio.mathcore.reference import ml_seq_ref as seq_ref

CAT = "deep_learning"
_ACT_NAME = {"sigmoid": "σ", "tanh": "tanh", "relu": "ReLU", "gelu": "GELU"}


def _vec(v, d: int = 3) -> str:
    return "(" + ", ".join(fmt(x, d) for x in np.asarray(v, dtype=float).reshape(-1)) + ")"


def _closed_act(name: str, z: float) -> float:
    """Closed-form activations written independently of the engine."""
    if name == "sigmoid":
        return 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))
    if name == "tanh":
        return math.tanh(z)
    if name == "relu":
        return max(z, 0.0)
    if name == "gelu":
        return ml_ref.mp_gelu(z)
    raise ValueError(name)


def _np_act(name: str, z):
    z = np.asarray(z, dtype=float)
    if name == "sigmoid":
        return 0.5 * (1.0 + np.tanh(0.5 * z))  # identity sigma(z) = (1 + tanh(z/2)) / 2
    if name == "tanh":
        return np.tanh(z)
    if name == "relu":
        return np.where(z > 0, z, 0.0)
    raise ValueError(name)


def _subsample(n: int, k: int) -> list[int]:
    if n <= k:
        return list(range(n))
    return sorted(set(int(round(i * (n - 1) / (k - 1))) for i in range(k)))


def _clip_line(w, b, xr, yr):
    """Endpoints of the line w·p + b = 0 inside the box, or None (display geometry only)."""
    w = np.asarray(w, dtype=float)
    nrm = float(w @ w)
    if nrm < 1e-12:
        return None
    foot = -b * w / nrm
    d = np.array([-w[1], w[0]]) / math.sqrt(nrm)
    lo_t, hi_t = -1e9, 1e9
    for k, (lo, hi) in enumerate((xr, yr)):
        if abs(d[k]) < 1e-12:
            if not lo <= foot[k] <= hi:
                return None
            continue
        t1, t2 = sorted(((lo - foot[k]) / d[k], (hi - foot[k]) / d[k]))
        lo_t, hi_t = max(lo_t, t1), min(hi_t, t2)
    if hi_t - lo_t < 1e-6:
        return None
    p, q = foot + lo_t * d, foot + hi_t * d
    shrink = 0.999
    mid = 0.5 * (p + q)
    return tuple(mid + shrink * (p - mid)), tuple(mid + shrink * (q - mid))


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


CAPABILITIES = (NEURON, PERCEPTRON, ACTIVATIONS, SOFTMAX, FORWARD, GRAPH, BACKPROP, OPTIMIZERS, ADAMW, SCHEDULES, INIT,
                DROPOUT, NORM, RESIDUAL)

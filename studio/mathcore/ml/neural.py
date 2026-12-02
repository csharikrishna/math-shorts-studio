"""Neural-network engine: activations, a recorded reverse-mode graph, small MLPs and layers.

Educational scale only: dense MLPs with at most ``MAX_LAYERS`` weight layers of at most
``MAX_UNITS`` units are trained (deeper stacks up to ``MAX_PROBE_DEPTH`` are allowed only for
one-shot gradient-flow measurements). Everything is float64 NumPy with explicit forward
caches and hand-written backward passes, so a lesson can show every intermediate tensor.
Training uses the optimizers of ``studio.mathcore.optimize``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np


def sigmoid(z) -> np.ndarray:
    """Numerically stable logistic function."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def softmax(z, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax."""
    z = np.asarray(z, dtype=float)
    e = np.exp(z - np.max(z, axis=axis, keepdims=True))
    return e / np.sum(e, axis=axis, keepdims=True)


from studio.mathcore import optimize as opt
from studio.mathcore._util import EngineError, as_vector, check_size, rng
from studio.mathcore.ml.models import (
    MAX_POINTS, as_features, as_labels, as_signed, logsumexp,
)

MAX_LAYERS = 4
MAX_UNITS = 32
MAX_PROBE_DEPTH = 12
MAX_OUTPUTS = 10
MAX_GRAPH_NODES = 256
MAX_TENSOR = 20_000
ACTIVATIONS = ("identity", "sigmoid", "tanh", "relu", "leaky_relu", "gelu", "gelu_tanh")
INIT_SCHEMES = ("zeros", "uniform", "normal", "xavier", "he")
LOSSES = ("mse", "bce", "ce")

_erf = np.vectorize(math.erf, otypes=[float])
_GELU_K = math.sqrt(2.0 / math.pi)


# ----------------------------------------------------------------------------- activations


def _arr(z) -> np.ndarray:
    a = np.asarray(z, dtype=float)
    if a.size > MAX_TENSOR or not np.all(np.isfinite(a)):
        raise EngineError("input must be finite and bounded in size")
    return a


def activate(name: str, z, *, alpha: float = 0.01) -> np.ndarray:
    """Elementwise activation. ``gelu`` is exact (``x Phi(x)`` via erf); ``gelu_tanh`` is the
    tanh approximation ``0.5 x (1 + tanh(sqrt(2/pi)(x + 0.044715 x^3)))``."""
    z = _arr(z)
    if name == "identity":
        return z.copy()
    if name == "sigmoid":
        return sigmoid(z)
    if name == "tanh":
        return np.tanh(z)
    if name == "relu":
        return np.maximum(z, 0.0)
    if name == "leaky_relu":
        return np.where(z > 0, z, alpha * z)
    if name == "gelu":
        return 0.5 * z * (1.0 + _erf(z / math.sqrt(2.0)))
    if name == "gelu_tanh":
        return 0.5 * z * (1.0 + np.tanh(_GELU_K * (z + 0.044715 * z ** 3)))
    raise EngineError(f"activation must be one of {', '.join(ACTIVATIONS)}")


def activation_derivative(name: str, z, *, alpha: float = 0.01) -> np.ndarray:
    """Elementwise derivative (ReLU'(0) = 0, leaky ReLU'(0) = alpha)."""
    z = _arr(z)
    if name == "identity":
        return np.ones_like(z)
    if name == "sigmoid":
        s = sigmoid(z)
        return s * (1.0 - s)
    if name == "tanh":
        return 1.0 - np.tanh(z) ** 2
    if name == "relu":
        return (z > 0).astype(float)
    if name == "leaky_relu":
        return np.where(z > 0, 1.0, alpha)
    if name == "gelu":
        return 0.5 * (1.0 + _erf(z / math.sqrt(2.0))) + z * np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    if name == "gelu_tanh":
        u = _GELU_K * (z + 0.044715 * z ** 3)
        t = np.tanh(u)
        return 0.5 * (1.0 + t) + 0.5 * z * (1.0 - t * t) * _GELU_K * (1.0 + 3 * 0.044715 * z * z)
    raise EngineError(f"activation must be one of {', '.join(ACTIVATIONS)}")


def stable_softmax(z, axis: int = -1) -> np.ndarray:
    return softmax(_arr(z), axis=axis)


def softmax_jacobian(z) -> np.ndarray:
    """``diag(s) - s s^T`` for a single logit vector."""
    s = softmax(as_vector(z, max_len=MAX_UNITS, name="logits"))
    return np.diag(s) - np.outer(s, s)


# ----------------------------------------------------------------------------- computational graph


@dataclass
class GraphNode:
    id: int
    op: str
    inputs: tuple[int, ...]
    label: str
    value: np.ndarray
    grad: np.ndarray | None = None
    attrs: dict = field(default_factory=dict)


def _unbroadcast(g: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    while g.ndim > len(shape):
        g = g.sum(axis=0)
    for ax, size in enumerate(shape):
        if size == 1 and g.shape[ax] != 1:
            g = g.sum(axis=ax, keepdims=True)
    return g


class ComputationGraph:
    """Tiny reverse-mode autodiff graph. Nodes are created in topological order; ``backward``
    walks them in reverse, filling ``grad`` (d output / d node) on every node so a lesson can
    display forward values and backward gradients side by side."""

    def __init__(self) -> None:
        self.nodes: list[GraphNode] = []

    def _new(self, op: str, inputs: tuple[int, ...], value, label: str | None, **attrs) -> int:
        if len(self.nodes) >= MAX_GRAPH_NODES:
            raise EngineError(f"graph exceeds {MAX_GRAPH_NODES} nodes")
        for i in inputs:
            if type(i) is not int or not 0 <= i < len(self.nodes):
                raise EngineError("unknown input node")
        v = _arr(value)
        node = GraphNode(len(self.nodes), op, inputs, label or f"{op}{len(self.nodes)}", v, None, attrs)
        self.nodes.append(node)
        return node.id

    def value(self, i: int) -> np.ndarray:
        return self.nodes[i].value

    def grad(self, i: int) -> np.ndarray:
        g = self.nodes[i].grad
        if g is None:
            raise EngineError("call backward() first")
        return g

    def input(self, value, label: str | None = None) -> int:
        return self._new("input", (), value, label)

    def parameter(self, value, label: str | None = None) -> int:
        return self._new("param", (), value, label)

    def add(self, a: int, b: int, label: str | None = None) -> int:
        return self._new("add", (a, b), self.value(a) + self.value(b), label)

    def mul(self, a: int, b: int, label: str | None = None) -> int:
        return self._new("mul", (a, b), self.value(a) * self.value(b), label)

    def matmul(self, a: int, b: int, label: str | None = None) -> int:
        A, B = self.value(a), self.value(b)
        if A.ndim not in (1, 2) or B.ndim not in (1, 2) or A.shape[-1] != B.shape[0]:
            raise EngineError(f"matmul shape mismatch {A.shape} @ {B.shape}")
        return self._new("matmul", (a, b), A @ B, label)

    def activation(self, a: int, name: str, label: str | None = None, *, alpha: float = 0.01) -> int:
        return self._new("act", (a,), activate(name, self.value(a), alpha=alpha), label or name, name=name, alpha=alpha)

    def sum(self, a: int, label: str | None = None) -> int:
        return self._new("sum", (a,), np.sum(self.value(a)), label)

    def mse_loss(self, pred: int, target: int, label: str | None = None) -> int:
        p, t = self.value(pred), self.value(target)
        if p.shape != t.shape:
            raise EngineError("prediction and target shapes differ")
        return self._new("mse", (pred, target), np.mean((p - t) ** 2), label or "mse")

    def bce_with_logits_loss(self, logits: int, target: int, label: str | None = None) -> int:
        z, t = self.value(logits), self.value(target)
        if z.shape != t.shape:
            raise EngineError("logit and target shapes differ")
        return self._new("bce", (logits, target), np.mean(np.logaddexp(0.0, z) - t * z), label or "bce")

    def softmax_cross_entropy_loss(self, logits: int, labels, label: str | None = None) -> int:
        z = self.value(logits)
        if z.ndim != 2:
            raise EngineError("logits must be (n, classes)")
        lab = as_labels(np.asarray(labels), z.shape[0])
        if lab.min() < 0 or lab.max() >= z.shape[1]:
            raise EngineError("labels must index the logit columns")
        v = np.mean(logsumexp(z, axis=1) - z[np.arange(z.shape[0]), lab])
        return self._new("softmax_ce", (logits,), v, label or "cross_entropy", labels=lab)

    def backward(self, out: int) -> None:
        if self.value(out).size != 1:
            raise EngineError("backward starts from a scalar node")
        for node in self.nodes:
            node.grad = np.zeros_like(node.value)
        self.nodes[out].grad = np.ones_like(self.nodes[out].value)
        for node in reversed(self.nodes[:out + 1]):
            g = node.grad
            ins = [self.nodes[i] for i in node.inputs]
            if node.op == "add":
                ins[0].grad = ins[0].grad + _unbroadcast(g, ins[0].value.shape)
                ins[1].grad = ins[1].grad + _unbroadcast(g, ins[1].value.shape)
            elif node.op == "mul":
                ins[0].grad = ins[0].grad + _unbroadcast(g * ins[1].value, ins[0].value.shape)
                ins[1].grad = ins[1].grad + _unbroadcast(g * ins[0].value, ins[1].value.shape)
            elif node.op == "matmul":
                A, B = ins[0].value, ins[1].value
                if A.ndim == 2 and B.ndim == 2:
                    ga, gb = g @ B.T, A.T @ g
                elif A.ndim == 2:            # matrix @ vector
                    ga, gb = np.outer(g, B), A.T @ g
                elif B.ndim == 2:            # vector @ matrix
                    ga, gb = B @ g, np.outer(A, g)
                else:                        # dot product
                    ga, gb = g * B, g * A
                ins[0].grad = ins[0].grad + ga
                ins[1].grad = ins[1].grad + gb
            elif node.op == "act":
                ins[0].grad = ins[0].grad + g * activation_derivative(node.attrs["name"], ins[0].value,
                                                                      alpha=node.attrs["alpha"])
            elif node.op == "sum":
                ins[0].grad = ins[0].grad + g * np.ones_like(ins[0].value)
            elif node.op == "mse":
                d = 2.0 * (ins[0].value - ins[1].value) / ins[0].value.size * g
                ins[0].grad = ins[0].grad + d
                ins[1].grad = ins[1].grad - d
            elif node.op == "bce":
                z, t = ins[0].value, ins[1].value
                ins[0].grad = ins[0].grad + g * (sigmoid(z) - t) / z.size
                ins[1].grad = ins[1].grad - g * z / z.size
            elif node.op == "softmax_ce":
                z = ins[0].value
                oh = np.zeros_like(z)
                oh[np.arange(z.shape[0]), node.attrs["labels"]] = 1.0
                ins[0].grad = ins[0].grad + g * (softmax(z, axis=1) - oh) / z.shape[0]

    def records(self) -> list[dict]:
        return [{"id": n.id, "op": n.op, "inputs": list(n.inputs), "label": n.label, "value": n.value,
                 "grad": n.grad} for n in self.nodes]


# ----------------------------------------------------------------------------- MLP


def init_weights(fan_in: int, fan_out: int, scheme: str, gen: np.random.Generator) -> np.ndarray:
    """zeros; uniform U(-1/sqrt(fan_in), 1/sqrt(fan_in)); normal N(0, 1);
    xavier (Glorot uniform) U(-a, a), a = sqrt(6/(fan_in + fan_out)); he N(0, 2/fan_in)."""
    if scheme == "zeros":
        return np.zeros((fan_in, fan_out))
    if scheme == "uniform":
        a = 1.0 / math.sqrt(fan_in)
        return gen.uniform(-a, a, (fan_in, fan_out))
    if scheme == "normal":
        return gen.standard_normal((fan_in, fan_out))
    if scheme == "xavier":
        a = math.sqrt(6.0 / (fan_in + fan_out))
        return gen.uniform(-a, a, (fan_in, fan_out))
    if scheme == "he":
        return gen.standard_normal((fan_in, fan_out)) * math.sqrt(2.0 / fan_in)
    raise EngineError(f"init scheme must be one of {', '.join(INIT_SCHEMES)}")


def _check_sizes(layer_sizes, max_layers: int) -> list[int]:
    sizes = [int(s) for s in as_vector(layer_sizes, max_len=max_layers + 1, name="layer sizes")]
    if len(sizes) < 2 or list(layer_sizes) != sizes:
        raise EngineError(f"layer sizes must be 2 to {max_layers + 1} integers")
    if sizes[0] > 12 or sizes[-1] > MAX_OUTPUTS or any(not 1 <= s <= MAX_UNITS for s in sizes):
        raise EngineError(f"layers need 1..{MAX_UNITS} units (inputs <= 12, outputs <= {MAX_OUTPUTS})")
    return sizes


def init_mlp(layer_sizes, *, scheme: str = "he", seed: int = 0, max_layers: int = MAX_LAYERS) -> list[dict]:
    """``[{"W": (n_in, n_out), "b": (n_out,)}]`` with seeded weights and zero biases."""
    if max_layers not in (MAX_LAYERS, MAX_PROBE_DEPTH):
        raise EngineError("max_layers must be MAX_LAYERS or MAX_PROBE_DEPTH")
    sizes = _check_sizes(layer_sizes, max_layers)
    gen = rng(seed)
    return [{"W": init_weights(a, b, scheme, gen), "b": np.zeros(b)} for a, b in zip(sizes[:-1], sizes[1:])]


def _check_params(params) -> None:
    if not isinstance(params, list) or not 1 <= len(params) <= MAX_PROBE_DEPTH:
        raise EngineError("params must be a list of layers")
    for i, layer in enumerate(params):
        W, b = layer.get("W"), layer.get("b")
        if not isinstance(W, np.ndarray) or W.ndim != 2 or not isinstance(b, np.ndarray) or b.shape != (W.shape[1],):
            raise EngineError(f"layer {i} must hold W (n_in, n_out) and b (n_out,)")
        if i and W.shape[0] != params[i - 1]["W"].shape[1]:
            raise EngineError(f"layer {i} input size does not match the previous layer")


def mlp_forward(params, X, *, activation: str = "relu", alpha: float = 0.01) -> tuple[np.ndarray, list[dict]]:
    """Returns the output pre-activation (logits / regression output) and per-layer caches
    ``{"A_prev", "Z", "A"}`` (hidden layers apply ``activation``; the last layer is linear)."""
    _check_params(params)
    A = as_features(X, max_n=MAX_POINTS * 26)
    if A.shape[1] != params[0]["W"].shape[0]:
        raise EngineError("X does not match the input layer")
    caches = []
    for i, layer in enumerate(params):
        Z = A @ layer["W"] + layer["b"]
        out = Z if i == len(params) - 1 else activate(activation, Z, alpha=alpha)
        caches.append({"A_prev": A, "Z": Z, "A": out})
        A = out
    return A, caches


def mlp_backward(params, caches, d_out, *, activation: str = "relu", alpha: float = 0.01) -> list[dict]:
    """Backprop from ``d_out = dL/dZ_last``: ``dW = A_prev^T dZ``, ``db = sum dZ``,
    ``dZ_prev = (dZ W^T) * act'(Z_prev)``."""
    dZ = np.asarray(d_out, dtype=float)
    grads: list[dict] = [{} for _ in params]
    for i in range(len(params) - 1, -1, -1):
        c = caches[i]
        grads[i] = {"W": c["A_prev"].T @ dZ, "b": dZ.sum(axis=0)}
        if i:
            dZ = (dZ @ params[i]["W"].T) * activation_derivative(activation, caches[i - 1]["Z"], alpha=alpha)
    return grads


def _targets(y, n: int, n_out: int, loss: str) -> np.ndarray:
    if loss == "mse":
        t = np.asarray(y, dtype=float).reshape(n, -1) if np.asarray(y).size == n * n_out else None
        if t is None or not np.all(np.isfinite(t)):
            raise EngineError("regression targets must be finite with one value per output")
        return t
    lab = as_labels(np.asarray(y).reshape(-1), n)
    if loss == "bce":
        if n_out != 1 or not np.all((lab == 0) | (lab == 1)):
            raise EngineError("bce needs one output unit and 0/1 labels")
        return lab.astype(float)[:, None]
    if lab.min() < 0 or lab.max() >= n_out or n_out < 2:
        raise EngineError("cross-entropy labels must index the output units")
    return lab


def mlp_loss_and_grads(params, X, y, *, loss: str = "mse", activation: str = "relu", l2: float = 0.0,
                       alpha: float = 0.01) -> dict:
    """``mse`` on linear outputs, ``bce`` on one logit, ``ce`` softmax cross-entropy on logits;
    plus ``l2/2 sum ||W||^2``. Returns loss, grads, caches and output."""
    if loss not in LOSSES:
        raise EngineError(f"loss must be one of {', '.join(LOSSES)}")
    out, caches = mlp_forward(params, X, activation=activation, alpha=alpha)
    n = out.shape[0]
    t = _targets(y, n, out.shape[1], loss)
    if loss == "mse":
        L = float(np.mean((out - t) ** 2))
        d = 2.0 * (out - t) / out.size
    elif loss == "bce":
        L = float(np.mean(np.logaddexp(0.0, out) - t * out))
        d = (sigmoid(out) - t) / n
    else:
        L = float(np.mean(logsumexp(out, axis=1) - out[np.arange(n), t]))
        oh = np.zeros_like(out)
        oh[np.arange(n), t] = 1.0
        d = (softmax(out, axis=1) - oh) / n
    grads = mlp_backward(params, caches, d, activation=activation, alpha=alpha)
    if l2:
        L += 0.5 * l2 * sum(float(np.sum(p["W"] ** 2)) for p in params)
        for g, p in zip(grads, params):
            g["W"] = g["W"] + l2 * p["W"]
    return {"loss": L, "grads": grads, "caches": caches, "output": out,
            "layer_grad_norms": [float(np.linalg.norm(g["W"])) for g in grads]}


def flatten_params(params) -> np.ndarray:
    return np.concatenate([np.concatenate([p["W"].ravel(), p["b"]]) for p in params])


def unflatten_params(vector, template) -> list[dict]:
    v = np.asarray(vector, dtype=float).reshape(-1)
    out, k = [], 0
    for p in template:
        nw, nb = p["W"].size, p["b"].size
        out.append({"W": v[k:k + nw].reshape(p["W"].shape).copy(), "b": v[k + nw:k + nw + nb].copy()})
        k += nw + nb
    if k != v.size:
        raise EngineError("parameter vector does not match the network shape")
    return out


def mlp_predict(params, X, *, loss: str = "mse", activation: str = "relu", alpha: float = 0.01) -> dict:
    out, _ = mlp_forward(params, X, activation=activation, alpha=alpha)
    if loss == "mse":
        return {"output": out}
    if loss == "bce":
        p = sigmoid(out[:, 0])
        return {"output": out, "probabilities": p, "labels": (p >= 0.5).astype(int)}
    p = softmax(out, axis=1)
    return {"output": out, "probabilities": p, "labels": np.argmax(p, axis=1)}


def train_mlp(X, y, layer_sizes, *, activation: str = "relu", loss: str = "mse", method: str = "adam",
              lr: float = 0.01, steps: int = 300, scheme: str = "he", seed: int = 0, batch_size: int | None = None,
              l2: float = 0.0, alpha: float = 0.01, **opt_kwargs) -> dict:
    """Train an MLP (<= ``MAX_LAYERS`` weight layers) with an ``optimize`` method.
    With ``batch_size`` training is mini-batch (``steps`` = epochs, batch order from ``seed``)."""
    Xm = as_features(X)
    params0 = init_mlp(layer_sizes, scheme=scheme, seed=seed)
    if Xm.shape[1] != params0[0]["W"].shape[0]:
        raise EngineError("X does not match the input layer")
    if isinstance(l2, bool) or not isinstance(l2, (int, float)) or not 0 <= l2 <= 10:
        raise EngineError("l2 must lie in [0, 10]")
    yv = np.asarray(y)
    yrows = yv.reshape(Xm.shape[0], -1) if yv.size and yv.size % Xm.shape[0] == 0 else None
    if yrows is None:
        raise EngineError("y must have one row per sample")
    _targets(yrows if loss == "mse" else yrows.reshape(-1), Xm.shape[0], params0[-1]["W"].shape[1], loss)

    def lg(theta, idx=None):
        p = unflatten_params(theta, params0)
        Xi, yi = (Xm, yrows) if idx is None else (Xm[idx], yrows[idx])
        return mlp_loss_and_grads(p, Xi, yi if loss == "mse" else yi.reshape(-1), loss=loss, activation=activation,
                                  l2=l2, alpha=alpha)

    def val(theta, idx=None):
        return lg(theta, idx)["loss"]

    def grad(theta, idx=None):
        return flatten_params(lg(theta, idx)["grads"])

    theta0 = flatten_params(params0)
    if batch_size is None:
        trace = opt.minimize(val, grad, theta0, method=method, lr=lr, steps=steps, **opt_kwargs)
    else:
        trace = opt.stochastic_minimize(val, grad, theta0, Xm.shape[0], batch_size=batch_size, epochs=steps,
                                        seed=seed, method=method, lr=lr, **opt_kwargs)
    params = unflatten_params(trace.final, params0)
    pred = mlp_predict(params, Xm, loss=loss, activation=activation, alpha=alpha)
    result = {"params": params, "initial_params": params0, "trace": trace, "final_loss": trace.final_loss,
              "prediction": pred}
    if loss != "mse":
        result["accuracy"] = float(np.mean(pred["labels"] == yrows.reshape(-1).astype(int)))
    return result


def gradient_flow(depth: int, *, width: int = 16, activation: str = "sigmoid", scheme: str = "xavier",
                  n_inputs: int = 4, n_samples: int = 64, seed: int = 0) -> dict:
    """Per-layer ``||dL/dW_l||`` for one random regression batch through ``depth`` weight layers.
    Vanishing (sigmoid, small init) or exploding (normal init, deep) gradients show up as a
    geometric trend from the output layer back to layer 1."""
    check_size(depth, MAX_PROBE_DEPTH, "depth")
    check_size(width, MAX_UNITS, "width")
    check_size(n_inputs, 12, "n_inputs")
    check_size(n_samples, MAX_POINTS, "n_samples")
    params = init_mlp([n_inputs] + [width] * (depth - 1) + [1], scheme=scheme, seed=seed, max_layers=MAX_PROBE_DEPTH)
    gen = rng(seed + 1 if seed + 1 < 2**32 else 0)
    X = gen.standard_normal((n_samples, n_inputs))
    y = gen.standard_normal((n_samples, 1))
    r = mlp_loss_and_grads(params, X, y, loss="mse", activation=activation)
    norms = r["layer_grad_norms"]
    ratio = norms[0] / norms[-1] if norms[-1] > 0 else math.inf
    return {"depth": depth, "activation": activation, "scheme": scheme, "layer_grad_norms": norms,
            "first_to_last_ratio": ratio,
            "activation_std": [float(np.std(c["A"])) for c in r["caches"]]}


# ----------------------------------------------------------------------------- layers


def dropout_forward(X, p: float, *, seed: int, training: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Inverted dropout: keep with probability ``1 - p`` and scale kept units by ``1/(1 - p)``."""
    a = _arr(X)
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not 0 <= p < 1:
        raise EngineError("dropout probability must lie in [0, 1)")
    gen = rng(seed)
    if not training or p == 0:
        return a.copy(), np.ones_like(a)
    mask = (gen.random(a.shape) >= p).astype(float) / (1.0 - p)
    return a * mask, mask


def dropout_backward(dout, mask) -> np.ndarray:
    return _arr(dout) * np.asarray(mask, dtype=float)


def _norm_forward(X, gamma, beta, eps: float, axis: int) -> tuple[np.ndarray, dict]:
    x = _arr(X)
    if x.ndim != 2:
        raise EngineError("normalization input must be (n, d)")
    d = x.shape[1]
    g = as_vector(gamma, max_len=MAX_UNITS, name="gamma")
    b = as_vector(beta, max_len=MAX_UNITS, name="beta")
    if g.size != d or b.size != d:
        raise EngineError("gamma and beta need one entry per feature")
    if not isinstance(eps, (int, float)) or not 0 < eps < 1:
        raise EngineError("eps must lie in (0, 1)")
    mean = x.mean(axis=axis, keepdims=True)
    var = x.var(axis=axis, keepdims=True)
    inv = 1.0 / np.sqrt(var + eps)
    xhat = (x - mean) * inv
    return g * xhat + b, {"xhat": xhat, "mean": mean, "var": var, "inv_std": inv, "gamma": g, "axis": axis}


def _norm_backward(dout, cache) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = _arr(dout)
    xhat, inv, g, ax = cache["xhat"], cache["inv_std"], cache["gamma"], cache["axis"]
    if d.shape != xhat.shape:
        raise EngineError("upstream gradient shape mismatch")
    m = xhat.shape[ax]
    dxhat = d * g
    dx = inv / m * (m * dxhat - dxhat.sum(axis=ax, keepdims=True) - xhat * np.sum(dxhat * xhat, axis=ax, keepdims=True))
    return dx, np.sum(d * xhat, axis=0), np.sum(d, axis=0)


def batch_norm_forward(X, gamma, beta, eps: float = 1e-5) -> tuple[np.ndarray, dict]:
    """Training-mode batch norm: statistics per feature over the batch (biased variance)."""
    return _norm_forward(X, gamma, beta, eps, axis=0)


def gelu(z) -> np.ndarray:
    """Exact GELU activation: ``x * Phi(x) = 0.5 x (1 + erf(x / sqrt 2))``."""
    return activate("gelu", z)


def layer_norm(X, gamma=None, beta=None, eps: float = 1e-5) -> dict:
    """Per-sample feature normalization using ``layer_norm_forward``."""
    m = np.asarray(X, dtype=float)
    if m.ndim == 1:
        m = m.reshape(1, -1)
    d = m.shape[1]
    g = np.ones(d) if gamma is None else np.asarray(gamma, dtype=float).reshape(-1)
    b = np.zeros(d) if beta is None else np.asarray(beta, dtype=float).reshape(-1)
    out, cache = layer_norm_forward(m, g, b, eps)
    return {"mean": cache["mean"].ravel(), "variance": cache["var"].ravel(),
            "normalized": cache["xhat"], "output": out}


def batch_norm_backward(dout, cache) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns ``(dX, dgamma, dbeta)``."""
    return _norm_backward(dout, cache)


def layer_norm_forward(X, gamma, beta, eps: float = 1e-5) -> tuple[np.ndarray, dict]:
    """Layer norm: statistics per sample over its features."""
    return _norm_forward(X, gamma, beta, eps, axis=1)


def layer_norm_backward(dout, cache) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return _norm_backward(dout, cache)


def residual_block_forward(x, W1, b1, W2, b2, *, activation: str = "relu") -> tuple[np.ndarray, dict]:
    """``out = x + act(x W1 + b1) W2 + b2`` (identity skip connection)."""
    xv = as_features(x, max_d=MAX_UNITS, name="x")
    W1, W2 = _arr(W1), _arr(W2)
    b1, b2 = _arr(b1).reshape(-1), _arr(b2).reshape(-1)
    d = xv.shape[1]
    if W1.ndim != 2 or W1.shape[0] != d or W2.ndim != 2 or W2.shape != (W1.shape[1], d) \
            or b1.size != W1.shape[1] or b2.size != d:
        raise EngineError("residual weights must be W1 (d, h), b1 (h,), W2 (h, d), b2 (d,)")
    z = xv @ W1 + b1
    h = activate(activation, z)
    f = h @ W2 + b2
    return xv + f, {"x": xv, "z": z, "h": h, "f": f, "W1": W1, "W2": W2, "activation": activation}


def residual_block_backward(dout, cache) -> dict:
    """Gradients of the block; ``dx = dout (identity path) + residual-branch contribution``."""
    d = _arr(dout)
    dh = d @ cache["W2"].T
    dz = dh * activation_derivative(cache["activation"], cache["z"])
    branch = dz @ cache["W1"].T
    return {"dx": d + branch, "identity_path": d, "residual_path": branch, "dW1": cache["x"].T @ dz,
            "db1": dz.sum(axis=0), "dW2": cache["h"].T @ d, "db2": d.sum(axis=0)}


# ----------------------------------------------------------------------------- perceptron and neuron


def perceptron(X, y, *, lr: float = 1.0, epochs: int = 20, seed: int | None = None) -> dict:
    """Rosenblatt rule: on a mistake (``y (w.x + b) <= 0``) set ``w += lr y x``, ``b += lr y``.
    Every update is recorded. Samples go in index order or a seeded permutation per epoch."""
    Xm = as_features(X)
    ys = as_signed(y, Xm.shape[0])
    check_size(epochs, 50, "epochs")
    if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not 0 < lr <= 100:
        raise EngineError("lr must lie in (0, 100]")
    gen = rng(seed) if seed is not None else None
    w, b = np.zeros(Xm.shape[1]), 0.0
    updates, mistakes, converged = [], [], False
    for ep in range(epochs):
        m = 0
        for i in (gen.permutation(Xm.shape[0]) if gen is not None else range(Xm.shape[0])):
            if ys[i] * (Xm[i] @ w + b) <= 0:
                nw, nb = w + lr * ys[i] * Xm[i], b + lr * ys[i]
                updates.append({"epoch": ep, "index": int(i), "w_before": w, "b_before": b, "w_after": nw, "b_after": nb})
                w, b = nw, nb
                m += 1
        mistakes.append(m)
        if m == 0:
            converged = True
            break
    return {"weights": w, "bias": float(b), "updates": updates, "mistakes_per_epoch": mistakes, "converged": converged}


def neuron(x, w, b: float, *, activation: str = "sigmoid") -> dict:
    """Single neuron ``a = act(w.x + b)`` with its local derivatives."""
    xv = as_vector(x, name="x")
    wv = as_vector(w, name="w")
    if xv.size != wv.size:
        raise EngineError("x and w must have the same length")
    if isinstance(b, bool) or not isinstance(b, (int, float)) or not math.isfinite(b):
        raise EngineError("b must be a finite number")
    z = float(xv @ wv + b)
    a = float(activate(activation, z))
    da = float(activation_derivative(activation, z))
    return {"z": z, "a": a, "da_dz": da, "da_dw": da * xv, "da_db": da, "da_dx": da * wv}

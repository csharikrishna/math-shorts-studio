"""Attention and transformer mechanics on tiny, fully recorded tensors.

Everything is an educational model: sequences of at most ``MAX_SEQ`` tokens, ``d_model`` at
most ``MAX_MODEL_DIM``, float64 NumPy. Each function returns every intermediate (scores,
masks, softmax weights, per-head outputs, residual streams) so lessons can animate the real
computation. Weights come from ``init_*`` helpers seeded explicitly via ``rng(seed)``.

``softmax``, ``gelu`` and ``layer_norm`` keep their public names here (sibling ``text``, ``vision``,
``generative`` and ``retrieval`` engines import them), but the arithmetic is delegated to the single
implementations in ``studio.mathcore.ml.neural`` / ``studio.mathcore.ml.models``; this module only
adds the attention-specific contract (temperature, ``-inf`` masking, sequence-shape validation).
"""

from __future__ import annotations

import math

import numpy as np

from studio.mathcore._util import EngineError, check_size, require_finite, rng
from studio.mathcore.ml.neural import (
    activate,
    gelu,
    layer_norm as _neural_layer_norm,
    layer_norm_forward,
    sigmoid,
    softmax as _softmax_core,
)

MAX_SEQ = 12
MAX_MODEL_DIM = 16
MAX_HEADS = 8
MAX_VOCAB = 64
MAX_EXPERTS = 8
MAX_CONTEXT_TOKENS = 512   # context-window truncation works on plain token lists


# ---------------------------------------------------------------------------- validation

def as_sequence(x, *, name: str = "sequence", max_len: int = MAX_SEQ, max_dim: int = MAX_MODEL_DIM) -> np.ndarray:
    """Validate a (tokens x features) matrix within the educational bounds."""
    m = np.asarray(x, dtype=float)
    if m.ndim == 1:
        m = m.reshape(1, -1)
    if m.ndim != 2 or m.shape[0] < 1 or m.shape[1] < 1:
        raise EngineError(f"{name} must be a non-empty (tokens x features) array")
    if m.shape[0] > max_len:
        raise EngineError(f"{name} has {m.shape[0]} tokens; the bound is {max_len}")
    if m.shape[1] > max_dim:
        raise EngineError(f"{name} has {m.shape[1]} features; the bound is {max_dim}")
    if not np.all(np.isfinite(m)):
        raise EngineError(f"{name} contains non-finite values")
    return m


def _weight(w, rows: int, cols: int | None, name: str) -> np.ndarray:
    m = np.asarray(w, dtype=float)
    if m.ndim != 2 or m.shape[0] != rows or (cols is not None and m.shape[1] != cols):
        want = f"{rows}x{cols}" if cols is not None else f"{rows}x*"
        raise EngineError(f"{name} must have shape {want}, got {tuple(m.shape)}")
    if m.shape[1] > max(MAX_MODEL_DIM * 4, MAX_VOCAB) or not np.all(np.isfinite(m)):
        raise EngineError(f"{name} is too large or non-finite")
    return m


# ---------------------------------------------------------------------------- elementwise pieces

def softmax(x, axis: int = -1, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable softmax(x / T): subtract the row maximum before exponentiating.

    ``-inf`` entries (masked positions) receive exactly zero weight.
    """
    a = np.asarray(x, dtype=float)
    if not (isinstance(temperature, (int, float)) and math.isfinite(temperature) and temperature > 0):
        raise EngineError("temperature must be a positive finite number")
    if np.any(np.isnan(a)) or np.any(a == np.inf):
        raise EngineError("softmax input must not contain NaN or +inf")
    z = a / float(temperature)
    if np.any(~np.isfinite(np.max(z, axis=axis))):
        raise EngineError("softmax row is fully masked")
    return _softmax_core(z, axis=axis)  # max-shifted exp / sum; exp(-inf) = 0 for masked entries


def gelu(x) -> np.ndarray:
    """Exact GELU: x * Phi(x) = 0.5 x (1 + erf(x / sqrt 2))."""
    return activate("gelu", x)


def layer_norm(x, gamma=None, beta=None, eps: float = 1e-5) -> dict:
    """Per-token normalization: (x - mean) / sqrt(var + eps) * gamma + beta (biased variance)."""
    m = as_sequence(x, name="layer-norm input")
    d = m.shape[1]
    g = np.ones(d) if gamma is None else np.asarray(gamma, dtype=float).reshape(-1)
    b = np.zeros(d) if beta is None else np.asarray(beta, dtype=float).reshape(-1)
    if g.size != d or b.size != d:
        raise EngineError("gamma and beta must match the feature dimension")
    return _neural_layer_norm(m, g, b, eps)


def causal_mask(n: int) -> np.ndarray:
    """Boolean (n x n) mask; True marks an allowed (j <= i) position."""
    check_size(n, MAX_SEQ, "sequence length")
    return np.tril(np.ones((n, n), dtype=bool))


# ---------------------------------------------------------------------------- weights

def init_attention_params(d_model: int, seed: int, *, d_k: int | None = None) -> dict:
    """Seeded Q/K/V/O projections scaled by 1/sqrt(d_model) (Xavier-like)."""
    check_size(d_model, MAX_MODEL_DIM, "d_model")
    d_k = d_model if d_k is None else check_size(d_k, MAX_MODEL_DIM, "d_k")
    g = rng(seed)
    s = 1.0 / math.sqrt(d_model)
    return {"w_q": g.normal(0, s, (d_model, d_k)), "w_k": g.normal(0, s, (d_model, d_k)),
            "w_v": g.normal(0, s, (d_model, d_k)), "w_o": g.normal(0, 1.0 / math.sqrt(d_k), (d_k, d_model))}


def init_ffn_params(d_model: int, d_ff: int, seed: int) -> dict:
    check_size(d_model, MAX_MODEL_DIM, "d_model")
    check_size(d_ff, 4 * MAX_MODEL_DIM, "d_ff")
    g = rng(seed)
    return {"w1": g.normal(0, 1 / math.sqrt(d_model), (d_model, d_ff)), "b1": g.normal(0, 0.1, d_ff),
            "w2": g.normal(0, 1 / math.sqrt(d_ff), (d_ff, d_model)), "b2": g.normal(0, 0.1, d_model)}


def init_transformer_params(d_model: int, d_ff: int, seed: int, *, cross: bool = False) -> dict:
    """Parameters of one pre-LN block (``cross=True`` adds a cross-attention sub-layer)."""
    g = rng(seed)
    seeds = [int(v) for v in g.integers(0, 2**31, size=3)]
    p = {"ln1_gamma": np.ones(d_model), "ln1_beta": np.zeros(d_model),
         "ln2_gamma": np.ones(d_model), "ln2_beta": np.zeros(d_model),
         "attn": init_attention_params(d_model, seeds[0]), "ffn": init_ffn_params(d_model, d_ff, seeds[1])}
    if cross:
        p.update({"lnc_gamma": np.ones(d_model), "lnc_beta": np.zeros(d_model),
                  "cross_attn": init_attention_params(d_model, seeds[2])})
    return p


# ---------------------------------------------------------------------------- attention

def qkv_projections(x, w_q, w_k, w_v, *, context=None) -> dict:
    """Q = X W_q; K = C W_k; V = C W_v where C = X (self) or the encoder output (cross)."""
    xs = as_sequence(x, name="queries input")
    cs = xs if context is None else as_sequence(context, name="context")
    d = xs.shape[1]
    if cs.shape[1] != d:
        raise EngineError("context must share the model dimension")
    wq, wk, wv = _weight(w_q, d, None, "w_q"), _weight(w_k, d, None, "w_k"), _weight(w_v, d, None, "w_v")
    if wq.shape[1] != wk.shape[1]:
        raise EngineError("w_q and w_k must project to the same d_k")
    return {"Q": xs @ wq, "K": cs @ wk, "V": cs @ wv}


def scaled_dot_product_attention(q, k, v, *, causal: bool = False, mask=None) -> dict:
    """softmax(Q K^T / sqrt(d_k) + mask) V with every stage recorded.

    ``mask`` is boolean (True = allowed). ``causal`` requires square scores (self-attention).
    """
    Q = as_sequence(q, name="Q")
    K = as_sequence(k, name="K")
    V = as_sequence(v, name="V")
    if Q.shape[1] != K.shape[1]:
        raise EngineError("Q and K must share d_k")
    if K.shape[0] != V.shape[0]:
        raise EngineError("K and V must have the same number of tokens")
    d_k = Q.shape[1]
    scores = Q @ K.T
    scaled = scores / math.sqrt(d_k)
    allowed = np.ones(scaled.shape, dtype=bool)
    if causal:
        if Q.shape[0] != K.shape[0]:
            raise EngineError("a causal mask needs as many queries as keys")
        allowed &= causal_mask(Q.shape[0])
    if mask is not None:
        mk = np.asarray(mask, dtype=bool)
        if mk.shape != scaled.shape:
            raise EngineError("mask shape must match the score matrix")
        allowed &= mk
    if not np.all(allowed.any(axis=1)):
        raise EngineError("every query must be allowed to attend to at least one key")
    masked = np.where(allowed, scaled, -np.inf)
    weights = softmax(masked, axis=1)
    # Recorded softmax numerator exp(s - row max over allowed keys); masked keys are exactly 0.
    row_max = np.max(masked, axis=1, keepdims=True)
    unnormalized = np.where(allowed, np.exp(np.where(allowed, scaled - row_max, 0.0)), 0.0)
    out = weights @ V
    require_finite(out, "attention output")
    return {"d_k": d_k, "scale": 1 / math.sqrt(d_k), "scores": scores, "scaled_scores": scaled,
            "allowed": allowed, "unnormalized": unnormalized, "row_sums": unnormalized.sum(axis=1),
            "weights": weights, "output": out}  # masked entries: allowed == False (-inf)


def self_attention(x, params: dict, *, causal: bool = False) -> dict:
    proj = qkv_projections(x, params["w_q"], params["w_k"], params["w_v"])
    att = scaled_dot_product_attention(proj["Q"], proj["K"], proj["V"], causal=causal)
    return {"kind": "self", **proj, **att}


def cross_attention(x, context, params: dict) -> dict:
    """Queries from the decoder stream ``x``; keys/values from the encoder ``context``."""
    proj = qkv_projections(x, params["w_q"], params["w_k"], params["w_v"], context=context)
    att = scaled_dot_product_attention(proj["Q"], proj["K"], proj["V"])
    return {"kind": "cross", **proj, **att}


def multi_head_attention(x, params: dict, n_heads: int, *, context=None, causal: bool = False) -> dict:
    """Split d_k columns into ``n_heads`` heads, attend per head, concatenate, project by W_o."""
    check_size(n_heads, MAX_HEADS, "n_heads")
    proj = qkv_projections(x, params["w_q"], params["w_k"], params["w_v"], context=context)
    d_k = proj["Q"].shape[1]
    if d_k % n_heads:
        raise EngineError("d_k must be divisible by n_heads")
    dh = d_k // n_heads
    heads = []
    for h in range(n_heads):
        sl = slice(h * dh, (h + 1) * dh)
        heads.append(scaled_dot_product_attention(proj["Q"][:, sl], proj["K"][:, sl], proj["V"][:, sl],
                                                  causal=causal))
    concat = np.concatenate([hd["output"] for hd in heads], axis=1)
    w_o = _weight(params["w_o"], d_k, None, "w_o")
    out = concat @ w_o
    return {"n_heads": n_heads, "d_head": dh, **proj, "heads": heads, "concat": concat, "output": out}


# ---------------------------------------------------------------------------- positions

def sinusoidal_positional_encoding(n: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """PE[p, 2i] = sin(p / base^(2i/d)), PE[p, 2i+1] = cos(p / base^(2i/d))."""
    check_size(n, MAX_CONTEXT_TOKENS, "positions")
    check_size(d_model, MAX_MODEL_DIM * 4, "d_model")
    pe = np.zeros((n, d_model))
    for i in range(0, d_model, 2):
        freq = base ** (-i / d_model)
        pe[:, i] = np.sin(np.arange(n) * freq)
        if i + 1 < d_model:
            pe[:, i + 1] = np.cos(np.arange(n) * freq)
    return pe


def rope(x, positions=None, base: float = 10000.0) -> dict:
    """Rotary embedding: rotate feature pairs (2i, 2i+1) by angle p * base^(-2i/d).

    Because each pair is a planar rotation R(p theta), <R(m)q, R(n)k> = <q, R(n-m)k>: the score
    depends on positions only through the offset n - m.
    """
    m = as_sequence(x, name="RoPE input")
    n, d = m.shape
    if d % 2:
        raise EngineError("RoPE needs an even feature dimension")
    pos = np.arange(n, dtype=float) if positions is None else np.asarray(positions, dtype=float).reshape(-1)
    if pos.size != n or not np.all(np.isfinite(pos)):
        raise EngineError("positions must give one finite position per token")
    theta = base ** (-np.arange(0, d, 2) / d)
    angles = np.outer(pos, theta)
    c, s = np.cos(angles), np.sin(angles)
    out = np.empty_like(m)
    out[:, 0::2] = m[:, 0::2] * c - m[:, 1::2] * s
    out[:, 1::2] = m[:, 0::2] * s + m[:, 1::2] * c
    return {"theta": theta, "angles": angles, "output": out}


def rope_relative_scores(q, k, position_pairs, base: float = 10000.0) -> list[dict]:
    """Score <RoPE(q, m), RoPE(k, n)> for each (m, n); equal offsets give equal scores."""
    qv = as_sequence(q, name="q", max_len=1)
    kv = as_sequence(k, name="k", max_len=1)
    out = []
    for m_pos, n_pos in position_pairs:
        rq = rope(qv, [m_pos], base)["output"][0]
        rk = rope(kv, [n_pos], base)["output"][0]
        out.append({"m": m_pos, "n": n_pos, "offset": n_pos - m_pos, "score": float(rq @ rk)})
    return out


# ---------------------------------------------------------------------------- blocks

def feedforward(x, params: dict) -> dict:
    """Position-wise FFN: GELU(x W1 + b1) W2 + b2 applied to every token independently."""
    m = as_sequence(x, name="FFN input")
    w1 = _weight(params["w1"], m.shape[1], None, "w1")
    pre = m @ w1 + np.asarray(params["b1"], dtype=float)
    act = gelu(pre)
    w2 = _weight(params["w2"], w1.shape[1], m.shape[1], "w2")
    out = act @ w2 + np.asarray(params["b2"], dtype=float)
    return {"pre_activation": pre, "activation": act, "output": out}


def transformer_block(x, params: dict, n_heads: int = 1, *, causal: bool = False) -> dict:
    """Pre-LN block: h = x + MHA(LN1(x)); y = h + FFN(LN2(h)). Every stream is recorded."""
    m = as_sequence(x, name="block input")
    ln1 = layer_norm(m, params["ln1_gamma"], params["ln1_beta"])
    attn = multi_head_attention(ln1["output"], params["attn"], n_heads, causal=causal)
    h = m + attn["output"]
    ln2 = layer_norm(h, params["ln2_gamma"], params["ln2_beta"])
    ffn = feedforward(ln2["output"], params["ffn"])
    y = h + ffn["output"]
    require_finite(y, "transformer block output")
    return {"input": m, "ln1": ln1, "attention": attn, "residual_1": h, "ln2": ln2, "ffn": ffn, "output": y}


def encoder_block(x, params: dict, n_heads: int = 1) -> dict:
    """Bidirectional (unmasked) self-attention block."""
    return {"role": "encoder", **transformer_block(x, params, n_heads, causal=False)}


def decoder_block(x, encoder_output, params: dict, n_heads: int = 1) -> dict:
    """Causal self-attention, then cross-attention to the encoder, then FFN (all pre-LN)."""
    m = as_sequence(x, name="decoder input")
    ln1 = layer_norm(m, params["ln1_gamma"], params["ln1_beta"])
    self_att = multi_head_attention(ln1["output"], params["attn"], n_heads, causal=True)
    h1 = m + self_att["output"]
    lnc = layer_norm(h1, params["lnc_gamma"], params["lnc_beta"])
    cross = multi_head_attention(lnc["output"], params["cross_attn"], n_heads, context=encoder_output)
    h2 = h1 + cross["output"]
    ln2 = layer_norm(h2, params["ln2_gamma"], params["ln2_beta"])
    ffn = feedforward(ln2["output"], params["ffn"])
    y = h2 + ffn["output"]
    return {"role": "decoder", "input": m, "self_attention": self_att, "residual_1": h1,
            "cross_attention": cross, "residual_2": h2, "ffn": ffn, "output": y}


def next_token_head(hidden, w_vocab, targets=None) -> dict:
    """Logits = H W_vocab; probabilities by softmax; mean cross-entropy -log p(target).

    ``grad_logits`` = (softmax - onehot) / n is the exact gradient of the mean loss.
    """
    h = as_sequence(hidden, name="hidden states")
    w = _weight(w_vocab, h.shape[1], None, "w_vocab")
    if w.shape[1] > MAX_VOCAB:
        raise EngineError(f"vocabulary exceeds {MAX_VOCAB}")
    logits = h @ w
    probs = softmax(logits, axis=1)
    out = {"logits": logits, "probabilities": probs, "predicted": [int(i) for i in np.argmax(probs, axis=1)]}
    if targets is not None:
        t = [int(v) for v in targets]
        if len(t) != h.shape[0] or any(not 0 <= v < w.shape[1] for v in t):
            raise EngineError("targets must give one valid token id per position")
        logp = logits - logits.max(axis=1, keepdims=True)
        logp = logp - np.log(np.exp(logp).sum(axis=1, keepdims=True))
        nll = np.array([-logp[i, v] for i, v in enumerate(t)])
        onehot = np.zeros_like(probs)
        onehot[np.arange(len(t)), t] = 1.0
        out.update({"token_losses": nll, "loss": float(nll.mean()), "perplexity": float(np.exp(nll.mean())),
                    "grad_logits": (probs - onehot) / len(t)})
    return out


# ---------------------------------------------------------------------------- KV cache & cost

def kv_cache_decode(x, params: dict, n_heads: int = 1) -> dict:
    """Incremental causal decoding: each step projects only the new token, appends K/V to the cache.

    Returns per-step outputs, the full-recompute output for comparison, and FLOP / memory counts
    (multiply-add = 2 FLOPs; projections + attention only, softmax ignored).
    """
    m = as_sequence(x, name="decoder tokens")
    n, d = m.shape
    full = multi_head_attention(m, params, n_heads, causal=True)
    d_k = full["Q"].shape[1]
    dh = d_k // n_heads
    w_o = np.asarray(params["w_o"], dtype=float)
    k_cache = np.zeros((0, d_k))
    v_cache = np.zeros((0, d_k))
    steps, outputs = [], []
    flops_cached = flops_recompute = 0
    for t in range(n):
        xt = m[t:t + 1]
        q = xt @ params["w_q"]
        k_cache = np.vstack([k_cache, xt @ params["w_k"]])
        v_cache = np.vstack([v_cache, xt @ params["w_v"]])
        head_out = []
        for h in range(n_heads):
            sl = slice(h * dh, (h + 1) * dh)
            w = softmax((q[:, sl] @ k_cache[:, sl].T) / math.sqrt(dh), axis=1)
            head_out.append(w @ v_cache[:, sl])
        o = np.concatenate(head_out, axis=1) @ w_o
        outputs.append(o[0])
        L = t + 1
        step_cached = 2 * 3 * d * d_k + 2 * 2 * L * d_k + 2 * d_k * d
        step_full = 2 * 3 * L * d * d_k + 2 * 2 * L * L * d_k + 2 * L * d_k * d
        flops_cached += step_cached
        flops_recompute += step_full
        steps.append({"step": t, "cache_length": L, "flops_cached": step_cached, "flops_recompute": step_full,
                      "cache_floats": 2 * L * d_k})
    inc = np.array(outputs)
    return {"incremental_output": inc, "full_output": full["output"],
            "max_abs_difference": float(np.max(np.abs(inc - full["output"]))), "steps": steps,
            "total_flops_cached": flops_cached, "total_flops_recompute": flops_recompute,
            "cache_floats": 2 * n * d_k}


def attention_complexity(n: int, d_model: int, *, n_heads: int = 1, n_layers: int = 1,
                         bytes_per_value: int = 2) -> dict:
    """Arithmetic cost of self-attention (counting model, not a benchmark).

    Scores Q K^T and weights x V each cost 2 n^2 d FLOPs (O(n^2 d)); the four projections cost
    8 n d^2; the attention matrices hold n_heads * n^2 values per layer.
    """
    for val, nm, lim in ((n, "n", 1_000_000), (d_model, "d_model", 65_536), (n_heads, "n_heads", 256),
                         (n_layers, "n_layers", 1024), (bytes_per_value, "bytes_per_value", 8)):
        check_size(val, lim, nm)
    score = 2 * n * n * d_model
    weighted = 2 * n * n * d_model
    proj = 8 * n * d_model * d_model
    per_layer = score + weighted + proj
    attn_values = n_heads * n * n
    return {"score_flops": score, "weighted_sum_flops": weighted, "projection_flops": proj,
            "flops_per_layer": per_layer, "total_flops": per_layer * n_layers,
            "attention_matrix_values": attn_values * n_layers,
            "attention_matrix_bytes": attn_values * n_layers * bytes_per_value,
            "quadratic_fraction": (score + weighted) / per_layer}


def truncate_context(tokens, window: int, *, strategy: str = "keep_last", keep_first: int = 0) -> dict:
    """Fit a token list into a context window.

    ``keep_last`` drops the oldest tokens; ``keep_first`` keeps the first tokens; ``sink`` keeps
    ``keep_first`` leading tokens plus the most recent ones (attention-sink style).
    """
    toks = list(tokens)
    if len(toks) > MAX_CONTEXT_TOKENS:
        raise EngineError(f"at most {MAX_CONTEXT_TOKENS} tokens")
    check_size(window, MAX_CONTEXT_TOKENS, "window")
    if len(toks) <= window:
        return {"kept": toks, "dropped": [], "kept_indices": list(range(len(toks))), "truncated": False}
    if strategy == "keep_last":
        idx = list(range(len(toks) - window, len(toks)))
    elif strategy == "keep_first":
        idx = list(range(window))
    elif strategy == "sink":
        if not 0 <= keep_first < window:
            raise EngineError("keep_first must be smaller than the window")
        idx = list(range(keep_first)) + list(range(len(toks) - (window - keep_first), len(toks)))
    else:
        raise EngineError("strategy must be keep_last, keep_first or sink")
    kept = set(idx)
    return {"kept": [toks[i] for i in idx], "dropped": [toks[i] for i in range(len(toks)) if i not in kept],
            "kept_indices": idx, "truncated": True}


# ---------------------------------------------------------------------------- mixture of experts

def init_moe_params(d_model: int, d_ff: int, n_experts: int, seed: int) -> dict:
    check_size(n_experts, MAX_EXPERTS, "n_experts")
    g = rng(seed)
    seeds = [int(v) for v in g.integers(0, 2**31, size=n_experts)]
    return {"gate": g.normal(0, 1 / math.sqrt(d_model), (d_model, n_experts)),
            "experts": [init_ffn_params(d_model, d_ff, s) for s in seeds]}


def mixture_of_experts(x, params: dict, top_k: int = 2) -> dict:
    """Top-k routing: gate probs = softmax(x W_g); keep the k largest (ties -> lower index),
    renormalize them, and combine y = sum_e w_e FFN_e(x). Records per-expert load."""
    m = as_sequence(x, name="MoE input")
    experts = params["experts"]
    E = len(experts)
    check_size(E, MAX_EXPERTS, "n_experts")
    check_size(top_k, E, "top_k")
    gate_w = _weight(params["gate"], m.shape[1], E, "gate")
    logits = m @ gate_w
    probs = softmax(logits, axis=1)
    out = np.zeros_like(m)
    routes = []
    load = np.zeros(E, dtype=int)
    for i in range(m.shape[0]):
        order = sorted(range(E), key=lambda e: (-probs[i, e], e))[:top_k]
        w = probs[i, order] / probs[i, order].sum()
        contrib = []
        for e, we in zip(order, w):
            y = feedforward(m[i:i + 1], experts[e])["output"][0]
            out[i] += we * y
            load[e] += 1
            contrib.append({"expert": e, "weight": float(we)})
        routes.append({"token": i, "experts": contrib})
    return {"gate_logits": logits, "gate_probabilities": probs, "routes": routes, "load": load,
            "importance": probs.sum(axis=0), "output": out}

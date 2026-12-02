"""Independent oracles for the vision / text / attention / generative / retrieval ML engines.

Nothing here imports ``studio.mathcore.ml``. Methods are deliberately different from the
engines: explicit scalar loops, pixel-mask rasterization, brute-force enumeration, exact SymPy
or mpmath arithmetic, completing-the-square derivations, finite differences and seeded Monte
Carlo. Inputs are plain Python lists (numpy arrays are accepted and converted).
"""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
from itertools import permutations
import math

import mpmath as mp
import numpy as np
import sympy as sp


def _lst(a):
    return np.asarray(a, dtype=float).tolist()


# ---------------------------------------------------------------------------- vision

def loop_conv2d(image, kernel, padding: int = 0, stride: int = 1, bias: float = 0.0) -> list[list[float]]:
    """Cross-correlation with explicit index arithmetic (out-of-range pixels read as zero)."""
    img = _lst(image)
    if not isinstance(img[0][0], list):
        img = [[[v] for v in row] for row in img]
    k = _lst(kernel)
    if not isinstance(k[0][0], list):
        k = [[[v] * len(img[0][0]) for v in row] for row in k]
    H, W, C = len(img), len(img[0]), len(img[0][0])
    kh, kw = len(k), len(k[0])
    out = []
    r = -padding
    while r + kh <= H + padding:
        row = []
        c = -padding
        while c + kw <= W + padding:
            total = bias
            for i in range(kh):
                for j in range(kw):
                    for ch in range(C):
                        y, x = r + i, c + j
                        if 0 <= y < H and 0 <= x < W:
                            total += img[y][x][ch] * k[i][j][ch]
            row.append(total)
            c += stride
        out.append(row)
        r += stride
    return out


def count_windows(n: int, k: int, padding: int, stride: int, dilation: int = 1) -> int:
    """Number of window placements by enumeration."""
    span = dilation * (k - 1) + 1
    return sum(1 for start in range(0, n + 2 * padding) if start % stride == 0 and start + span <= n + 2 * padding)


def loop_max_pool(image2d, size: int) -> list[list[float]]:
    a = _lst(image2d)
    out = []
    for r in range(0, len(a) - size + 1, size):
        out.append([max(a[r + i][c + j] for i in range(size) for j in range(size))
                    for c in range(0, len(a[0]) - size + 1, size)])
    return out


def brute_receptive_field(layers) -> int:
    """Propagate the set of input positions that reach output position 0 (1D, no padding)."""
    positions = {0}
    for L in reversed(layers):
        k, s, d = L["kernel"], L.get("stride", 1), L.get("dilation", 1)
        positions = {p * s + d * i for p in positions for i in range(k)}
    return max(positions) - min(positions) + 1


def box_iou(box_a, box_b) -> float:
    """Independent scalar box IoU from corner intersection and union areas."""
    ax1, ay1, ax2, ay2 = (float(v) for v in box_a)
    bx1, by1, bx2, by2 = (float(v) for v in box_b)
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return 0.0 if union <= 0.0 else inter / union


def mask_iou(box_a, box_b, cells_per_unit: int = 4) -> float:
    """IoU by rasterizing both boxes onto a fine pixel grid (exact for multiples of 1/cells_per_unit)."""
    def cells(b):
        x1, y1, x2, y2 = (round(v * cells_per_unit) for v in b)
        return {(x, y) for x in range(x1, x2) for y in range(y1, y2)}
    a, b = cells(box_a), cells(box_b)
    return len(a & b) / len(a | b)


def brute_segmentation_iou(pred, gt, cls: int):
    inter = union = 0
    for pr, gr in zip(_lst(pred), _lst(gt)):
        for p, g in zip(pr, gr):
            inter += (p == cls and g == cls)
            union += (p == cls or g == cls)
    return None if union == 0 else inter / union


# ---------------------------------------------------------------------------- softmax / attention

def exact_softmax(logits, temperature=1) -> list[float]:
    """softmax via exact SymPy exponentials of rationals, evaluated to 30 digits."""
    T = sp.nsimplify(temperature)
    z = [sp.nsimplify(v) for v in logits]
    e = [sp.exp(v / T) for v in z]
    s = sum(e)
    return [float(sp.N(v / s, 30)) for v in e]


def loop_attention(Q, K, V, causal: bool = False) -> dict:
    """Per-element loops: s_ij = sum_d q_id k_jd / sqrt(d_k), masked j > i, softmax, weighted sum."""
    q, k, v = _lst(Q), _lst(K), _lst(V)
    dk = len(q[0])
    W, O = [], []
    for i in range(len(q)):
        scores = []
        for j in range(len(k)):
            if causal and j > i:
                scores.append(None)
            else:
                scores.append(sum(q[i][d] * k[j][d] for d in range(dk)) / math.sqrt(dk))
        m = max(s for s in scores if s is not None)
        ex = [0.0 if s is None else math.exp(s - m) for s in scores]
        tot = sum(ex)
        w = [x / tot for x in ex]
        W.append(w)
        O.append([sum(w[j] * v[j][c] for j in range(len(v))) for c in range(len(v[0]))])
    return {"weights": W, "output": O}


def _matmul(a, b):
    return [[sum(a[i][t] * b[t][j] for t in range(len(b))) for j in range(len(b[0]))] for i in range(len(a))]


def loop_multihead(X, w_q, w_k, w_v, w_o, n_heads: int, causal: bool = False, context=None) -> list[list[float]]:
    x = _lst(X)
    c = x if context is None else _lst(context)
    Q, K, V = _matmul(x, _lst(w_q)), _matmul(c, _lst(w_k)), _matmul(c, _lst(w_v))
    dh = len(Q[0]) // n_heads
    concat = [[] for _ in Q]
    for h in range(n_heads):
        sl = slice(h * dh, (h + 1) * dh)
        r = loop_attention([row[sl] for row in Q], [row[sl] for row in K], [row[sl] for row in V], causal)
        for i, row in enumerate(r["output"]):
            concat[i].extend(row)
    return _matmul(concat, _lst(w_o))


def recompute_prefix_outputs(X, w_q, w_k, w_v, w_o, n_heads: int) -> list[list[float]]:
    """Output at step t = full (unmasked) attention over the prefix x_0..x_t, recomputed from scratch."""
    x = _lst(X)
    return [loop_multihead(x[:t + 1], w_q, w_k, w_v, w_o, n_heads)[-1] for t in range(len(x))]


def loop_layer_norm(X, eps: float = 1e-5) -> list[list[float]]:
    out = []
    for row in _lst(X):
        mu = sum(row) / len(row)
        var = sum((v - mu) ** 2 for v in row) / len(row)
        out.append([(v - mu) / math.sqrt(var + eps) for v in row])
    return out


def exact_gelu(x: float) -> float:
    t = sp.nsimplify(x)
    return float(sp.N(t * (1 + sp.erf(t / sp.sqrt(2))) / 2, 30))


def sinusoid(p: int, i: int, d: int, base: float = 10000.0) -> float:
    pair = i - (i % 2)
    ang = p / base ** (pair / d)
    return math.sin(ang) if i % 2 == 0 else math.cos(ang)


def rope_rotate(vec, pos: float, base: float = 10000.0) -> list[float]:
    """Apply an explicit 2x2 rotation matrix to each feature pair."""
    v = _lst(vec)
    d = len(v)
    out = []
    for i in range(0, d, 2):
        th = pos * base ** (-i / d)
        R = [[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]]
        out += [R[0][0] * v[i] + R[0][1] * v[i + 1], R[1][0] * v[i] + R[1][1] * v[i + 1]]
    return out


# ---------------------------------------------------------------------------- calculus helpers

def central_difference(f, x, h: float = 1e-6) -> np.ndarray:
    """Numerical gradient of scalar f at array x by central differences."""
    x = np.array(x, dtype=float)
    g = np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        xp, xm = x.copy(), x.copy()
        xp[idx] += h
        xm[idx] -= h
        g[idx] = (f(xp) - f(xm)) / (2 * h)
    return g


# ---------------------------------------------------------------------------- probability

def kl_monte_carlo(mu_q, var_q, mu_p, var_p, n: int = 200_000, seed: int = 0) -> float:
    """E_q[log q(z) - log p(z)] for independent Gaussians, seeded Monte Carlo."""
    g = np.random.default_rng(seed)
    total = 0.0
    for mq, vq, mpp, vp in zip(mu_q, var_q, mu_p, var_p):
        z = mq + math.sqrt(vq) * g.standard_normal(n)
        lq = -0.5 * np.log(2 * math.pi * vq) - (z - mq) ** 2 / (2 * vq)
        lp = -0.5 * np.log(2 * math.pi * vp) - (z - mpp) ** 2 / (2 * vp)
        total += float(np.mean(lq - lp))
    return total


def js_divergence_quad(data, gen) -> float:
    """JS divergence of two Gaussians by adaptive mpmath quadrature."""
    mp.mp.dps = 30
    pd = lambda x: mp.npdf(x, data[0], data[1])  # noqa: E731
    pg = lambda x: mp.npdf(x, gen[0], gen[1])  # noqa: E731

    def integrand(x):
        a, b = pd(x), pg(x)
        m = (a + b) / 2
        t = mp.mpf(0)
        if a > 0:
            t += a * mp.log(a / m)
        if b > 0:
            t += b * mp.log(b / m)
        return t / 2
    lo = min(data[0] - 12 * data[1], gen[0] - 12 * gen[1])
    hi = max(data[0] + 12 * data[1], gen[0] + 12 * gen[1])
    pts = sorted({lo, data[0], gen[0], hi})
    return float(mp.quad(integrand, pts))


def posterior_by_completing_square(x_t: float, x0: float, beta_t: float, ab_prev: float) -> tuple[float, float]:
    """q(x_{t-1} | x_t, x_0) ∝ N(x_{t-1}; sqrt(ab_prev) x0, 1-ab_prev) N(x_t; sqrt(1-beta) x_{t-1}, beta)."""
    alpha = 1 - beta_t
    if ab_prev == 1.0:
        return x0, 0.0
    prec = 1 / (1 - ab_prev) + alpha / beta_t
    mean = (math.sqrt(ab_prev) * x0 / (1 - ab_prev) + math.sqrt(alpha) * x_t / beta_t) / prec
    return mean, 1 / prec


def mixture_log_density_loops(x, weights, means, stds, alpha_bar: float) -> float:
    """log p_t(x) of a diffused isotropic mixture with explicit loops (for finite-difference scores)."""
    x = list(map(float, np.asarray(x).reshape(-1)))
    D = len(x)
    tot = 0.0
    for w, mu, s in zip(weights, np.asarray(means, dtype=float).reshape(len(weights), -1).tolist(), stds):
        v = alpha_bar * s * s + (1 - alpha_bar)
        sq = sum((xi - math.sqrt(alpha_bar) * mi) ** 2 for xi, mi in zip(x, mu))
        tot += w / sum(weights) * math.exp(-sq / (2 * v)) / (2 * math.pi * v) ** (D / 2)
    return math.log(tot)


# ---------------------------------------------------------------------------- text & retrieval

def loop_tfidf(docs) -> tuple[list[str], list[list[float]]]:
    vocab = sorted({t for d in docs for t in d})
    N = len(docs)
    rows = []
    for d in docs:
        row = []
        for t in vocab:
            tf = sum(1 for w in d if w == t)
            df = sum(1 for dd in docs if t in dd)
            row.append(tf * (math.log((1 + N) / (1 + df)) + 1))
        n = math.sqrt(sum(v * v for v in row))
        rows.append([v / n if n else 0.0 for v in row])
    return vocab, rows


def bigram_probability(sentences, prev: str, word: str, alpha: float = 0.0) -> Fraction | float:
    """Exact count ratio (Fraction when alpha = 0)."""
    pair = ctx = 0
    vocab = {t for s in sentences for t in s} | {"</s>"}
    for s in sentences:
        seq = ["<s>"] + list(s) + ["</s>"]
        for a, b in zip(seq, seq[1:]):
            if a == prev:
                ctx += 1
                pair += (b == word)
    if alpha == 0:
        return Fraction(pair, ctx)
    return (pair + alpha) / (ctx + alpha * len(vocab))


def loop_bm25(query, docs, k1: float = 1.5, b: float = 0.75) -> list[float]:
    N = len(docs)
    avgdl = sum(len(d) for d in docs) / N
    scores = []
    for d in docs:
        s = 0.0
        for t in query:
            n_t = 0
            for dd in docs:
                if t in dd:
                    n_t += 1
            idf = math.log(1 + (N - n_t + 0.5) / (n_t + 0.5))
            f = d.count(t)
            s += idf * (f * (k1 + 1)) / (f + k1 * (1 - b + b * len(d) / avgdl))
        scores.append(s)
    return scores


def brute_precision_recall(ranked, relevant, k: int) -> tuple[float, float]:
    hits = 0
    for i in range(k):
        if i < len(ranked) and ranked[i] in relevant:
            hits += 1
    return hits / k, hits / len(relevant)


def brute_reciprocal_rank(ranked, relevant) -> float:
    for i in range(len(ranked)):
        if ranked[i] in relevant:
            return 1 / (i + 1)
    return 0.0


def brute_ndcg(ranked, gains: dict, k: int) -> float:
    """Ideal DCG by maximizing over every ordering of the graded documents (<= 7 items)."""
    def dcg(order):
        return sum(gains.get(d, 0) / math.log2(i + 2) for i, d in enumerate(order[:k]))
    items = list(gains)
    best = max(dcg(list(p)) for p in permutations(items))
    return dcg(list(ranked)) / best


def counter_rrf(rankings, k: int = 60) -> dict:
    scores = Counter()
    for r in rankings:
        for i in range(len(r)):
            scores[r[i]] += Fraction(1, k + i + 1)
    return {d: float(v) for d, v in scores.items()}


def loop_lora_merge(W, A, B, scale: float) -> list[list[float]]:
    W, A, B = _lst(W), _lst(A), _lst(B)
    return [[W[i][j] + scale * sum(B[i][r] * A[r][j] for r in range(len(A))) for j in range(len(W[0]))]
            for i in range(len(W))]


def loop_kl(p, q) -> float:
    return sum(pi * math.log(pi / qi) for pi, qi in zip(p, q) if pi > 0)

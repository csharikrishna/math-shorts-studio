"""Retrieval, RAG and model-efficiency arithmetic on tiny corpora (explicitly toy models).

Embeddings here are deterministic hashed character n-grams or TF-IDF + SVD -- *not* learned
neural embeddings. The grounded-answer check is a token-overlap heuristic, the tool-calling
agent is a fixed rule-based planner, and the throughput model is simple arithmetic. They show
the mathematics (similarities, BM25, rank fusion, rank metrics, LoRA / quantization counts,
distillation KL) exactly, at a scale where every number can be shown on screen.
"""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
import math
import re
import zlib

import numpy as np

from studio.mathcore._util import EngineError, check_size, rng
from studio.mathcore.ml.attention import softmax
from studio.mathcore.ml.text import normalize_text, tfidf, word_tokenize

MAX_CHUNKS = 64
MAX_EMBED_DIM = 64
MAX_MATRIX = 64
STOPWORDS = frozenset("a an the of to in on at is are was were be by for and or with as it its this that".split())


def _words(text: str) -> list[str]:
    return word_tokenize(normalize_text(text)["normalized"])


def _word_count(text: str) -> int:
    """Words only (punctuation marks are not counted)."""
    return sum(1 for t in word_tokenize(text) if any(ch.isalnum() for ch in t))


def _matrix(x, name: str, max_rows: int = MAX_CHUNKS, max_cols: int = MAX_EMBED_DIM) -> np.ndarray:
    m = np.asarray(x, dtype=float)
    if m.ndim != 2 or not 1 <= m.shape[0] <= max_rows or not 1 <= m.shape[1] <= max_cols:
        raise EngineError(f"{name} must be (1..{max_rows}) x (1..{max_cols})")
    if not np.all(np.isfinite(m)):
        raise EngineError(f"{name} contains non-finite values")
    return m


# ---------------------------------------------------------------------------- chunking

def chunk_fixed(text: str, size: int, overlap: int = 0) -> list[dict]:
    """Fixed windows of ``size`` words advancing by ``size - overlap`` (the last window may be short)."""
    words = word_tokenize(text)
    check_size(size, 512, "size")
    if type(overlap) is not int or not 0 <= overlap < size:
        raise EngineError("overlap must be an integer in [0, size)")
    if not words:
        raise EngineError("text has no words")
    chunks, start = [], 0
    while True:
        end = min(start + size, len(words))
        chunks.append({"id": len(chunks), "start": start, "end": end, "text": " ".join(words[start:end])})
        if end == len(words):
            break
        start += size - overlap
        if len(chunks) >= MAX_CHUNKS:
            raise EngineError(f"more than {MAX_CHUNKS} chunks")
    return chunks


def chunk_sentences(text: str, max_words: int) -> list[dict]:
    """Split at sentence ends (. ! ?) and greedily pack whole sentences up to ``max_words``.
    A single sentence longer than the budget becomes its own chunk."""
    check_size(max_words, 512, "max_words")
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    if not sentences:
        raise EngineError("text has no sentences")
    chunks, cur, cur_n = [], [], 0
    for s in sentences:
        n = _word_count(s)
        if cur and cur_n + n > max_words:
            chunks.append(cur)
            cur, cur_n = [], 0
        cur.append(s)
        cur_n += n
    chunks.append(cur)
    if len(chunks) > MAX_CHUNKS:
        raise EngineError(f"more than {MAX_CHUNKS} chunks")
    return [{"id": i, "sentences": c, "text": " ".join(c), "words": _word_count(" ".join(c))}
            for i, c in enumerate(chunks)]


# ---------------------------------------------------------------------------- toy embeddings

def hashed_ngram_embedding(text: str, dim: int = 32, n: int = 3) -> np.ndarray:
    """Deterministic feature hashing of character n-grams (CRC32 bucket, CRC32 sign), L2-normalized.
    A toy lexical embedding -- similar spellings, not meanings, end up close."""
    check_size(dim, MAX_EMBED_DIM, "dim")
    check_size(n, 6, "n")
    s = f" {normalize_text(text)['normalized']} "
    v = np.zeros(dim)
    for i in range(max(len(s) - n + 1, 0)):
        gram = s[i:i + n].encode("utf-8")
        h = zlib.crc32(gram)
        v[h % dim] += 1.0 if (zlib.crc32(gram, 0x9E3779B9) & 1) else -1.0
    norm = np.linalg.norm(v)
    if norm == 0:
        raise EngineError("text too short to embed")
    return v / norm


def tfidf_svd_embeddings(documents, k: int) -> dict:
    """Latent semantic analysis: TF-IDF matrix X = U S V^T, document embeddings U_k S_k (rows
    L2-normalized); queries embed as normalize(tfidf(q) V_k) using the corpus idf."""
    docs = [_words(d) for d in documents]
    tf = tfidf(docs)
    X = tf["tfidf"]
    check_size(k, min(X.shape), "k")
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    for i in range(len(S)):                 # deterministic signs
        j = int(np.argmax(np.abs(Vt[i])))
        if Vt[i, j] < 0:
            Vt[i], U[:, i] = -Vt[i], -U[:, i]
    E = U[:, :k] * S[:k]
    E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-300)
    return {"vocab": tf["vocab"], "idf": tf["idf"], "components": Vt[:k].T, "singular_values": S, "embeddings": E}


def embed_query_lsa(query: str, model: dict) -> np.ndarray:
    idx = {t: j for j, t in enumerate(model["vocab"])}
    v = np.zeros(len(idx))
    for t in _words(query):
        if t in idx:
            v[idx[t]] += 1
    v = v * model["idf"]
    e = v @ model["components"]
    n = np.linalg.norm(e)
    if n == 0:
        raise EngineError("query shares no vocabulary with the corpus")
    return e / n


# ---------------------------------------------------------------------------- similarity & search

def similarity(a, b, metric: str = "cosine") -> float:
    """cosine = a.b/(|a||b|); dot = a.b; euclidean = -||a - b|| (negated so larger = closer)."""
    u, v = np.asarray(a, dtype=float).reshape(-1), np.asarray(b, dtype=float).reshape(-1)
    if u.shape != v.shape or u.size == 0 or not np.all(np.isfinite(np.r_[u, v])):
        raise EngineError("vectors must be finite and the same length")
    if metric == "dot":
        return float(u @ v)
    if metric == "euclidean":
        return -float(np.linalg.norm(u - v))
    if metric == "cosine":
        nu, nv = np.linalg.norm(u), np.linalg.norm(v)
        if nu == 0 or nv == 0:
            raise EngineError("cosine is undefined for zero vectors")
        return float(u @ v / (nu * nv))
    raise EngineError("metric must be cosine, dot or euclidean")


def exact_nearest_neighbors(query, matrix, k: int, metric: str = "cosine") -> dict:
    """Brute-force k-NN: score every row, sort descending (ties -> lower index)."""
    M = _matrix(matrix, "matrix")
    check_size(k, M.shape[0], "k")
    scores = np.array([similarity(query, row, metric) for row in M])
    order = sorted(range(M.shape[0]), key=lambda i: (-scores[i], i))
    return {"scores": scores, "indices": order[:k], "comparisons": M.shape[0]}


def lsh_index(matrix, n_planes: int, *, seed: int) -> dict:
    """Random-hyperplane LSH (SimHash): bit_j(x) = [h_j . x >= 0] with seeded Gaussian h_j.
    P(bits agree) = 1 - angle(x, y)/pi, so cosine neighbours tend to share buckets."""
    M = _matrix(matrix, "matrix")
    check_size(n_planes, 16, "n_planes")
    planes = rng(seed).standard_normal((n_planes, M.shape[1]))
    bits = (M @ planes.T >= 0).astype(int)
    buckets: dict[str, list[int]] = {}
    for i, row in enumerate(bits):
        buckets.setdefault("".join(map(str, row)), []).append(i)
    return {"planes": planes, "codes": bits, "buckets": buckets, "matrix": M}


def lsh_query(index: dict, query, k: int, *, max_hamming: int = 0) -> dict:
    """Candidates = rows whose code is within ``max_hamming`` bits of the query code; rank them
    by exact cosine. Recall@k is measured against brute force."""
    q = np.asarray(query, dtype=float).reshape(-1)
    M = index["matrix"]
    if q.size != M.shape[1]:
        raise EngineError("query dimension mismatch")
    code = (index["planes"] @ q >= 0).astype(int)
    ham = np.sum(index["codes"] != code[None, :], axis=1)
    cands = [i for i in range(M.shape[0]) if ham[i] <= max_hamming]
    scored = sorted(cands, key=lambda i: (-similarity(q, M[i]), i))[:k]
    exact = exact_nearest_neighbors(q, M, k)["indices"]
    return {"query_code": code, "hamming": ham, "candidates": cands, "indices": scored,
            "comparisons": len(cands), "recall": len(set(scored) & set(exact)) / k, "exact": exact}


def bm25(query, documents, *, k1: float = 1.5, b: float = 0.75) -> dict:
    """Okapi BM25 over token lists (or raw strings, tokenized):

    idf(t) = ln((N - df + 0.5) / (df + 0.5) + 1)
    score(d) = sum_t idf(t) * tf(t,d) (k1 + 1) / (tf(t,d) + k1 (1 - b + b |d| / avgdl))
    Per-term contributions are recorded.
    """
    q = _words(query) if isinstance(query, str) else list(query)
    docs = [_words(d) if isinstance(d, str) else list(d) for d in documents]
    if not docs or len(docs) > MAX_CHUNKS or not q:
        raise EngineError(f"need a non-empty query and 1..{MAX_CHUNKS} documents")
    if not (0 <= k1 <= 10 and 0 <= b <= 1):
        raise EngineError("need 0 <= k1 <= 10 and 0 <= b <= 1")
    N = len(docs)
    avgdl = sum(len(d) for d in docs) / N
    if avgdl == 0:
        raise EngineError("documents are empty")
    terms = list(dict.fromkeys(q))
    df = {t: sum(1 for d in docs if t in d) for t in terms}
    idf = {t: math.log((N - df[t] + 0.5) / (df[t] + 0.5) + 1) for t in terms}
    contrib = []
    for d in docs:
        tf = Counter(d)
        row = {}
        for t in terms:
            f = tf[t]
            row[t] = idf[t] * f * (k1 + 1) / (f + k1 * (1 - b + b * len(d) / avgdl)) if f else 0.0
        contrib.append(row)
    mult = Counter(q)  # a term repeated in the query counts once per occurrence
    scores = [sum(mult[t] * row[t] for t in terms) for row in contrib]
    order = sorted(range(N), key=lambda i: (-scores[i], i))
    return {"idf": idf, "avgdl": avgdl, "contributions": contrib, "scores": np.array(scores), "ranking": order}


def normalize_scores(scores, method: str = "minmax") -> np.ndarray:
    s = np.asarray(scores, dtype=float).reshape(-1)
    if s.size == 0 or not np.all(np.isfinite(s)):
        raise EngineError("scores must be finite")
    if method == "minmax":
        span = s.max() - s.min()
        return np.zeros_like(s) if span == 0 else (s - s.min()) / span
    if method == "zscore":
        sd = s.std()
        return np.zeros_like(s) if sd == 0 else (s - s.mean()) / sd
    raise EngineError("method must be minmax or zscore")


def weighted_fusion(score_lists: dict, weights: dict, method: str = "minmax") -> dict:
    """Hybrid score = sum_r w_r * normalize(scores_r) over the same document ids."""
    names = sorted(score_lists)
    if not names or set(weights) != set(names):
        raise EngineError("give one weight per score list")
    normed = {n: normalize_scores(score_lists[n], method) for n in names}
    sizes = {v.size for v in normed.values()}
    if len(sizes) != 1:
        raise EngineError("score lists must cover the same documents")
    fused = sum(float(weights[n]) * normed[n] for n in names)
    return {"normalized": normed, "fused": fused, "ranking": sorted(range(fused.size), key=lambda i: (-fused[i], i))}


def reciprocal_rank_fusion(rankings, k: int = 60) -> dict:
    """RRF(d) = sum_r 1 / (k + rank_r(d)) with 1-based ranks; absent documents contribute 0."""
    check_size(k, 1000, "k")
    scores: dict = {}
    for ranking in rankings:
        if len(set(ranking)) != len(ranking):
            raise EngineError("a ranking lists a document twice")
        for pos, d in enumerate(ranking, start=1):
            scores[d] = scores.get(d, 0.0) + 1.0 / (k + pos)
    order = sorted(scores, key=lambda d: (-scores[d], str(d)))
    return {"scores": scores, "ranking": order}


RERANK_WEIGHTS = {"coverage": 2.0, "bigram": 1.0, "proximity": 1.0, "length": -0.2}


def rerank(query: str, candidates, weights: dict | None = None) -> dict:
    """Deterministic cross-feature reranker (a fixed linear scorer, not a learned cross-encoder).

    coverage = fraction of query content words present; bigram = fraction of query bigrams present;
    proximity = |matched| / (span of the shortest window containing them); length = log(1 + words)/10.
    """
    w = RERANK_WEIGHTS if weights is None else weights
    q = [t for t in _words(query) if t not in STOPWORDS]
    if not q:
        raise EngineError("query has no content words")
    qb = set(zip(q, q[1:]))
    rows = []
    for i, c in enumerate(candidates):
        d = _words(c)
        ds = set(d)
        matched = sorted({t for t in q if t in ds})
        coverage = len(matched) / len(set(q))
        bigram = len(qb & set(zip(d, d[1:]))) / len(qb) if qb else 0.0
        positions = sorted(p for p, t in enumerate(d) if t in matched)
        proximity = 0.0
        if matched:
            best = len(d)
            need = len(matched)
            for s in range(len(positions)):
                seen = set()
                for e in range(s, len(positions)):
                    seen.add(d[positions[e]])
                    if len(seen) == need:
                        best = min(best, positions[e] - positions[s] + 1)
                        break
            proximity = need / best
        feats = {"coverage": coverage, "bigram": bigram, "proximity": proximity, "length": math.log1p(len(d)) / 10}
        rows.append({"candidate": i, "features": feats, "score": sum(w[k] * feats[k] for k in w)})
    order = sorted(range(len(rows)), key=lambda i: (-rows[i]["score"], i))
    return {"rows": rows, "ranking": order}


# ---------------------------------------------------------------------------- evaluation

def _check_ranked(ranked, k):
    check_size(k, max(len(ranked), 1), "k")


def precision_at_k(ranked, relevant, k: int) -> float:
    _check_ranked(ranked, k)
    rel = set(relevant)
    return sum(1 for d in list(ranked)[:k] if d in rel) / k


def recall_at_k(ranked, relevant, k: int) -> float:
    _check_ranked(ranked, k)
    rel = set(relevant)
    if not rel:
        raise EngineError("recall needs at least one relevant document")
    return sum(1 for d in list(ranked)[:k] if d in rel) / len(rel)


def reciprocal_rank(ranked, relevant) -> float:
    rel = set(relevant)
    for i, d in enumerate(ranked, start=1):
        if d in rel:
            return 1.0 / i
    return 0.0


def mean_reciprocal_rank(runs) -> float:
    """MRR over (ranked, relevant) pairs."""
    runs = list(runs)
    if not runs:
        raise EngineError("need at least one query")
    return sum(reciprocal_rank(r, rel) for r, rel in runs) / len(runs)


def ndcg_at_k(ranked, gains: dict, k: int) -> float:
    """nDCG@k with linear gains: DCG = sum_{i=1..k} g(d_i) / log2(i + 1), divided by the ideal DCG."""
    _check_ranked(ranked, k)
    dcg = sum(float(gains.get(d, 0.0)) / math.log2(i + 1) for i, d in enumerate(list(ranked)[:k], start=1))
    ideal = sorted((float(g) for g in gains.values()), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 1) for i, g in enumerate(ideal, start=1))
    if idcg == 0:
        raise EngineError("nDCG needs at least one positive gain")
    return dcg / idcg


def evaluate_retrieval(ranked, relevant, k: int) -> dict:
    rel = list(relevant)
    return {"precision": precision_at_k(ranked, rel, k), "recall": recall_at_k(ranked, rel, k),
            "reciprocal_rank": reciprocal_rank(ranked, rel), "ndcg": ndcg_at_k(ranked, {d: 1 for d in rel}, k)}


# ---------------------------------------------------------------------------- RAG assembly

def build_context(chunks, token_budget: int, *, separator_tokens: int = 1) -> dict:
    """Greedy context packing in rank order: add a chunk if its word count (+ separator) fits the
    remaining budget, otherwise skip it and continue. Every decision is recorded."""
    check_size(token_budget, 100_000, "token_budget")
    used, kept, trace = 0, [], []
    for rank, c in enumerate(chunks):
        text = c["text"] if isinstance(c, dict) else str(c)
        cost = len(word_tokenize(text)) + (separator_tokens if kept else 0)
        if used + cost <= token_budget:
            used += cost
            kept.append(rank)
            trace.append({"rank": rank, "tokens": cost, "action": "kept", "used": used})
        else:
            trace.append({"rank": rank, "tokens": cost, "action": "skipped", "used": used})
    return {"kept": kept, "tokens_used": used, "trace": trace}


def grounded_support_check(answer: str, chunks, *, threshold: float = 0.6) -> dict:
    """HEURISTIC grounding check: each answer sentence's content words must be covered (fraction
    >= threshold) by a single retrieved chunk. Token overlap is not entailment -- a negated or
    reordered claim can pass; this only flags obviously unsupported sentences."""
    if not 0 < threshold <= 1:
        raise EngineError("threshold must be in (0, 1]")
    chunk_sets = [set(_words(c["text"] if isinstance(c, dict) else c)) for c in chunks]
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", answer.strip()) if s.strip()]
    if not sentences:
        raise EngineError("answer has no sentences")
    rows = []
    for s in sentences:
        content = sorted({t for t in _words(s) if t not in STOPWORDS})
        best, best_i = 0.0, None
        for i, cs in enumerate(chunk_sets):
            cov = (sum(1 for t in content if t in cs) / len(content)) if content else 1.0
            if cov > best:
                best, best_i = cov, i
        rows.append({"sentence": s, "content_words": content, "coverage": best, "chunk": best_i,
                     "supported": best >= threshold})
    return {"method": "token-overlap heuristic", "sentences": rows,
            "unsupported": [r["sentence"] for r in rows if not r["supported"]],
            "all_supported": all(r["supported"] for r in rows)}


_CALC = {
    "add": lambda xs: sum(xs, Fraction(0)),
    "multiply": lambda xs: math.prod(xs, start=Fraction(1)),
    "subtract": lambda xs: xs[0] - sum(xs[1:], Fraction(0)),
    "divide": lambda xs: xs[0] / xs[1],
    "mean": lambda xs: sum(xs, Fraction(0)) / len(xs),
}


def tool_agent(query: dict, knowledge: dict) -> dict:
    """Rule-based planner (no LLM): query = {"lookup": [keys], "operation": op, "operands": [numbers]}.

    Plan: one ``lookup`` tool call per key against ``knowledge`` (a dict of numeric facts), then a
    ``calculator`` call (exact Fractions; add/subtract/multiply/divide/mean) on the operands
    followed by the looked-up values. The full trace of tool calls is returned.
    """
    if not isinstance(query, dict) or not isinstance(knowledge, dict):
        raise EngineError("query and knowledge must be dicts")
    keys = list(query.get("lookup", []))
    op = query.get("operation")
    extra = list(query.get("operands", []))
    if op is not None and op not in _CALC:
        raise EngineError(f"operation must be one of {sorted(_CALC)}")
    if len(keys) + len(extra) > 16:
        raise EngineError("at most 16 values")
    trace, values = [], []
    for v in extra:
        if isinstance(v, bool) or not isinstance(v, (int, float, str)):
            raise EngineError("operands must be numbers")
        values.append(Fraction(str(v)))
    for kk in keys:
        if kk in knowledge:
            val = Fraction(str(knowledge[kk]))
            trace.append({"tool": "lookup", "input": kk, "output": str(val), "ok": True})
            values.append(val)
        else:
            trace.append({"tool": "lookup", "input": kk, "output": None, "ok": False})
            return {"plan": ["lookup"] * len(keys) + (["calculator"] if op else []), "trace": trace,
                    "answer": None, "status": f"cannot answer: no fact for {kk!r}"}
    if op is None:
        if len(values) != 1:
            raise EngineError("without an operation the query must resolve to exactly one value")
        return {"plan": ["lookup"] * len(keys), "trace": trace, "answer": values[0], "status": "ok"}
    need = 2 if op == "divide" else 1
    if (op == "divide" and len(values) != 2) or len(values) < need:
        raise EngineError(f"{op} needs {'exactly 2' if op == 'divide' else 'at least 1'} values")
    if op == "divide" and values[1] == 0:
        trace.append({"tool": "calculator", "input": [op, *map(str, values)], "output": None, "ok": False})
        return {"plan": ["lookup"] * len(keys) + ["calculator"], "trace": trace, "answer": None,
                "status": "cannot answer: division by zero"}
    result = _CALC[op](values)
    trace.append({"tool": "calculator", "input": [op, *map(str, values)], "output": str(result), "ok": True})
    return {"plan": ["lookup"] * len(keys) + ["calculator"], "trace": trace, "answer": result, "status": "ok"}


# ---------------------------------------------------------------------------- efficient adaptation

def init_lora(d_out: int, d_in: int, rank: int, *, seed: int, zero_b: bool = True) -> dict:
    """A ~ N(0, 1/r) (r x d_in); B = 0 (d_out x r) by default so training starts at W."""
    check_size(d_out, MAX_MATRIX, "d_out")
    check_size(d_in, MAX_MATRIX, "d_in")
    check_size(rank, min(d_out, d_in), "rank")
    g = rng(seed)
    A = g.normal(0, 1 / math.sqrt(rank), (rank, d_in))
    B = np.zeros((d_out, rank)) if zero_b else g.normal(0, 0.1, (d_out, rank))
    return {"A": A, "B": B}


def lora(weight, A, B, *, alpha: float | None = None, x=None) -> dict:
    """LoRA: W' = W + (alpha / r) B A. Parameter counts: full d_out d_in vs adapter r (d_in + d_out).
    If ``x`` is given, both the merged and the two-path forward (W x + s B (A x)) are returned."""
    W = _matrix(weight, "weight", MAX_MATRIX, MAX_MATRIX)
    Am = np.asarray(A, dtype=float)
    Bm = np.asarray(B, dtype=float)
    d_out, d_in = W.shape
    r = Am.shape[0] if Am.ndim == 2 else 0
    if Am.shape != (r, d_in) or Bm.shape != (d_out, r) or r < 1:
        raise EngineError("A must be r x d_in and B d_out x r")
    s = 1.0 if alpha is None else float(alpha) / r
    delta = s * (Bm @ Am)
    out = {"rank": r, "scale": s, "delta": delta, "merged": W + delta, "full_params": d_out * d_in,
           "lora_params": r * (d_in + d_out), "param_fraction": r * (d_in + d_out) / (d_out * d_in),
           "delta_rank": int(np.linalg.matrix_rank(delta)) if np.any(delta) else 0}
    if x is not None:
        xv = np.asarray(x, dtype=float)
        out["merged_output"] = xv @ out["merged"].T
        out["two_path_output"] = xv @ W.T + s * ((xv @ Am.T) @ Bm.T)
    return out


def quantize(weight, *, bits: int = 8, scheme: str = "symmetric", granularity: str = "per_tensor") -> dict:
    """Uniform integer quantization with round-to-nearest.

    symmetric : scale = max|w| / (2^(b-1) - 1), q = clip(round(w / scale), -qmax, qmax), w_hat = q scale
    asymmetric: range [min(w,0), max(w,0)], scale = range / (2^b - 1), zp = round(-min/scale),
                q = clip(round(w / scale) + zp, 0, 2^b - 1), w_hat = (q - zp) scale
    per_channel uses one scale (and zero point) per row. |w - w_hat| <= scale / 2 elementwise.
    """
    W = _matrix(weight, "weight", MAX_MATRIX, MAX_MATRIX)
    if bits not in (2, 4, 8):
        raise EngineError("bits must be 2, 4 or 8")
    if granularity not in ("per_tensor", "per_channel"):
        raise EngineError("granularity must be per_tensor or per_channel")
    groups = [W] if granularity == "per_tensor" else [W[i:i + 1] for i in range(W.shape[0])]
    qs, scales, zps, deq = [], [], [], []
    for gW in groups:
        if scheme == "symmetric":
            qmax = 2 ** (bits - 1) - 1
            m = float(np.max(np.abs(gW)))
            scale = m / qmax if m > 0 else 1.0
            q = np.clip(np.round(gW / scale), -qmax, qmax)
            zp = 0
            w_hat = q * scale
        elif scheme == "asymmetric":
            qmax = 2 ** bits - 1
            lo, hi = min(float(gW.min()), 0.0), max(float(gW.max()), 0.0)
            scale = (hi - lo) / qmax if hi > lo else 1.0
            zp = int(np.clip(round(-lo / scale), 0, qmax))
            q = np.clip(np.round(gW / scale) + zp, 0, qmax)
            w_hat = (q - zp) * scale
        else:
            raise EngineError("scheme must be symmetric or asymmetric")
        qs.append(q.astype(int))
        scales.append(scale)
        zps.append(zp)
        deq.append(w_hat)
    Q = np.vstack(qs)
    W_hat = np.vstack(deq)
    err = np.abs(W - W_hat)
    scale_per_entry = np.full(W.shape, scales[0]) if len(scales) == 1 else np.repeat(np.array(scales)[:, None], W.shape[1], 1)
    return {"bits": bits, "scheme": scheme, "granularity": granularity, "q": Q, "scales": np.array(scales),
            "zero_points": np.array(zps), "dequantized": W_hat, "abs_error": err, "max_abs_error": float(err.max()),
            "mse": float(np.mean(err ** 2)), "error_bound_ok": bool(np.all(err <= scale_per_entry / 2 + 1e-12)),
            "storage_bits": W.size * bits + len(scales) * 32 * (2 if scheme == "asymmetric" else 1),
            "fp32_bits": W.size * 32}


def qlora(weight, A, B, *, bits: int = 4, alpha: float | None = None, granularity: str = "per_channel") -> dict:
    """QLoRA arithmetic: frozen base stored quantized, LoRA adapters in 16-bit.

    effective W = dequant(Q(W)) + (alpha/r) B A. Reports memory (bits) and the error relative to
    the full-precision merged weight (it equals the base quantization error)."""
    qz = quantize(weight, bits=bits, scheme="symmetric", granularity=granularity)
    full = lora(weight, A, B, alpha=alpha)
    eff = qz["dequantized"] + full["delta"]
    base_bits = qz["storage_bits"]
    adapter_bits = full["lora_params"] * 16
    return {"effective_weight": eff, "full_precision_merged": full["merged"],
            "max_abs_error": float(np.max(np.abs(eff - full["merged"]))), "base_bits": base_bits,
            "adapter_bits": adapter_bits, "total_bits": base_bits + adapter_bits, "fp16_full_bits": full["full_params"] * 16,
            "trainable_params": full["lora_params"], "frozen_params": full["full_params"]}


def distillation_loss(teacher_logits, student_logits, temperature: float = 2.0) -> dict:
    """L = T^2 KL(p_T || q_T), p_T = softmax(z_teacher / T), q_T = softmax(z_student / T).
    dL/dz_student = T (q_T - p_T) (exact)."""
    zt = np.asarray(teacher_logits, dtype=float).reshape(-1)
    zs = np.asarray(student_logits, dtype=float).reshape(-1)
    if zt.shape != zs.shape or zt.size < 2 or zt.size > 1000:
        raise EngineError("teacher and student logits must match (2..1000 classes)")
    p = softmax(zt, temperature=temperature)
    q = softmax(zs, temperature=temperature)
    kl = float(np.sum(p * (np.log(p) - np.log(q))))
    return {"teacher_soft": p, "student_soft": q, "kl": kl, "loss": temperature ** 2 * kl,
            "grad_student_logits": temperature * (q - p)}


def serving_throughput(*, requests: int, batch_size: int, prompt_tokens: int, output_tokens: int,
                       prefill_ms_per_token: float = 0.5, decode_ms_per_step: float = 20.0,
                       batch_overhead_ms: float = 5.0, prefix_cache_hit_rate: float = 0.0) -> dict:
    """ILLUSTRATIVE arithmetic model (not a benchmark): a batch costs
    overhead + prefill_ms * prompt_tokens * batch * (1 - hit) + output_tokens * decode_ms_per_step,
    where decoding one step for the whole batch costs the same as for one request (memory-bound
    assumption). Throughput = generated tokens / total time."""
    for v, nm in ((requests, "requests"), (batch_size, "batch_size"), (prompt_tokens, "prompt_tokens"),
                  (output_tokens, "output_tokens")):
        check_size(v, 1_000_000, nm)
    if not 0 <= prefix_cache_hit_rate <= 1:
        raise EngineError("prefix_cache_hit_rate must be in [0, 1]")
    batches = math.ceil(requests / batch_size)
    rows = []
    total_ms = 0.0
    remaining = requests
    for _ in range(batches):
        bsz = min(batch_size, remaining)
        remaining -= bsz
        prefill = prefill_ms_per_token * prompt_tokens * bsz * (1 - prefix_cache_hit_rate)
        decode = output_tokens * decode_ms_per_step
        total_ms += batch_overhead_ms + prefill + decode
        rows.append({"batch_size": bsz, "prefill_ms": prefill, "decode_ms": decode})
    gen = requests * output_tokens
    return {"model": "illustrative arithmetic", "batches": batches, "total_ms": total_ms,
            "generated_tokens": gen, "tokens_per_second": gen / (total_ms / 1000),
            "mean_latency_ms": total_ms / batches, "per_batch": rows if batches <= 64 else rows[:64]}


def synthetic_adaptation_task(d_out: int, d_in: int, n: int, true_rank: int, *, shift: float = 1.0,
                              seed: int) -> dict:
    """Toy fine-tuning task: a seeded base W, inputs X (n x d_in) and targets Y = X (W + D)^T
    where the task shift D = shift * U V^T / sqrt(true_rank) has rank ``true_rank``."""
    check_size(d_out, MAX_MATRIX, "d_out")
    check_size(d_in, MAX_MATRIX, "d_in")
    check_size(n, MAX_CHUNKS, "n")
    check_size(true_rank, min(d_out, d_in), "true_rank")
    if not (math.isfinite(shift) and 0 < shift <= 10):
        raise EngineError("shift must be in (0, 10]")
    g = rng(seed)
    W = g.normal(0, 1 / math.sqrt(d_in), (d_out, d_in))
    D = shift * (g.normal(size=(d_out, true_rank)) @ g.normal(size=(true_rank, d_in))) / math.sqrt(true_rank * d_in)
    X = g.normal(size=(n, d_in))
    return {"weight": W, "shift": D, "x": X, "y": X @ (W + D).T}


def adapter_loss_and_grads(weight, x, y, A, B, *, scale: float = 1.0) -> dict:
    """L = (1/n) ||X (W + s B A)^T - Y||_F^2 with the base W frozen.

    G = dL/dW' = (2/n) R^T X (R = residual), dL/dB = s G A^T, dL/dA = s B^T G."""
    W = _matrix(weight, "weight", MAX_MATRIX, MAX_MATRIX)
    X = _matrix(x, "x", MAX_CHUNKS, MAX_MATRIX)
    Y = _matrix(y, "y", MAX_CHUNKS, MAX_MATRIX)
    Am, Bm = np.asarray(A, dtype=float), np.asarray(B, dtype=float)
    d_out, d_in = W.shape
    r = Am.shape[0] if Am.ndim == 2 else 0
    if X.shape[1] != d_in or Y.shape != (X.shape[0], d_out) or r < 1 or Am.shape != (r, d_in) or Bm.shape != (d_out, r):
        raise EngineError("shapes: W d_out x d_in, X n x d_in, Y n x d_out, A r x d_in, B d_out x r")
    n = X.shape[0]
    R = X @ (W + scale * Bm @ Am).T - Y
    G = 2 / n * R.T @ X
    return {"loss": float(np.sum(R ** 2) / n), "grad_W": G, "grad_A": scale * Bm.T @ G, "grad_B": scale * G @ Am.T}


def lora_finetune(weight, x, y, rank: int, *, alpha: float | None = None, steps: int = 200,
                  learning_rate: float = 0.05, seed: int = 0) -> dict:
    """Adapter-only fine-tuning by full-batch gradient descent: W stays frozen, only A and B move.

    Starts from ``init_lora`` (B = 0, so W' = W and dL/dA = 0 at step 0). Records the loss each step.
    """
    W = _matrix(weight, "weight", MAX_MATRIX, MAX_MATRIX)
    check_size(steps, 2000, "steps")
    if not (math.isfinite(learning_rate) and 0 < learning_rate <= 1):
        raise EngineError("learning_rate must be in (0, 1]")
    ad = init_lora(W.shape[0], W.shape[1], rank, seed=seed)
    A, B = ad["A"], ad["B"]
    s = 1.0 if alpha is None else float(alpha) / rank
    first = adapter_loss_and_grads(W, x, y, A, B, scale=s)
    history = []
    for _ in range(steps):
        r = adapter_loss_and_grads(W, x, y, A, B, scale=s)
        history.append(r["loss"])
        A, B = A - learning_rate * r["grad_A"], B - learning_rate * r["grad_B"]
        if not (np.all(np.isfinite(A)) and np.all(np.isfinite(B))):
            raise EngineError("fine-tuning diverged; lower the learning rate")
    final = adapter_loss_and_grads(W, x, y, A, B, scale=s)["loss"]
    history.append(final)
    return {"A": A, "B": B, "scale": s, "merged": W + s * B @ A, "loss_history": history, "final_loss": final,
            "initial_grad_A": first["grad_A"], "initial_grad_B": first["grad_B"],
            "trainable_params": rank * (W.shape[0] + W.shape[1]), "frozen_params": W.size}


# ---------------------------------------------------------------------------- sliced evaluation

def sliced_binary_metrics(y_true, y_pred, groups, *, min_metric: float = 0.8, max_gap: float = 0.1,
                          gate_metric: str = "recall") -> dict:
    """Binary confusion counts overall and per group, with accuracy, recall (TPR), FPR, precision and
    selection rate (0 when undefined). A deployment gate passes only if every group's ``gate_metric``
    is >= ``min_metric`` and the largest between-group gap is <= ``max_gap``."""
    yt = [int(v) for v in np.asarray(y_true).reshape(-1)]
    yp = [int(v) for v in np.asarray(y_pred).reshape(-1)]
    gs = [str(v) for v in groups]
    if not (len(yt) == len(yp) == len(gs)) or not 1 <= len(yt) <= 10_000:
        raise EngineError("y_true, y_pred and groups must have the same length (1..10000)")
    if any(v not in (0, 1) for v in yt + yp):
        raise EngineError("labels must be 0 or 1")
    if gate_metric not in ("accuracy", "recall", "precision", "selection_rate"):
        raise EngineError("gate_metric must be accuracy, recall, precision or selection_rate")
    if not (0 <= min_metric <= 1 and 0 <= max_gap <= 1):
        raise EngineError("min_metric and max_gap must be in [0, 1]")

    def stats(idx):
        c = Counter((yt[i], yp[i]) for i in idx)
        tp, fp, fn, tn = c[(1, 1)], c[(0, 1)], c[(1, 0)], c[(0, 0)]
        n = tp + fp + fn + tn
        div = lambda a, b: a / b if b else 0.0  # noqa: E731
        return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "n": n, "accuracy": div(tp + tn, n), "recall": div(tp, tp + fn),
                "fpr": div(fp, fp + tn), "precision": div(tp, tp + fp), "selection_rate": div(tp + fp, n)}

    names = sorted(set(gs))
    if len(names) > 8:
        raise EngineError("at most 8 groups")
    per = {g: stats([i for i, v in enumerate(gs) if v == g]) for g in names}
    vals = [per[g][gate_metric] for g in names]
    gap = max(vals) - min(vals)
    reasons = [f"{g}: {gate_metric} below threshold" for g in names if per[g][gate_metric] < min_metric]
    if gap > max_gap:
        reasons.append(f"{gate_metric} gap exceeds limit")
    return {"overall": stats(range(len(yt))), "groups": per, "group_names": names, "gate_metric": gate_metric,
            "gap": gap, "worst_group": names[int(np.argmin(vals))], "gate_passed": not reasons, "reasons": reasons}

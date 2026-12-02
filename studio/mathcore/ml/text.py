"""Text-processing and sequence-model engines on tiny corpora (educational, fully recorded).

Covers normalization, word/character tokenization, byte-pair encoding training, vocabularies,
bag of words, TF-IDF, skip-gram word2vec with negative sampling, static vs contextual
embeddings, RNN/LSTM/GRU cells, n-gram language models, sampling (temperature, top-k, top-p)
and a fixed-weight seq2seq encoder-decoder. Corpora, vocabularies and dimensions are bounded;
none of this is a production NLP stack.
"""

from __future__ import annotations

from collections import Counter
import math
import re
import unicodedata

import numpy as np

from studio.mathcore._util import EngineError, check_size, require_finite, rng
from studio.mathcore.ml.attention import (
    MAX_MODEL_DIM, init_attention_params, self_attention, sinusoidal_positional_encoding, softmax,
)
from studio.mathcore.ml.neural import gelu, layer_norm, sigmoid, softmax as _neural_softmax
_sigmoid = sigmoid

MAX_TEXT_CHARS = 4000
MAX_DOCS = 64
MAX_TEXT_VOCAB = 1000
MAX_MERGES = 200
MAX_SEQ_STEPS = 24
MAX_HIDDEN = 16
MAX_EPOCHS = 300

_WORD_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)?|[^\w\s]", re.UNICODE)


def _text(s, name: str = "text") -> str:
    if not isinstance(s, str):
        raise EngineError(f"{name} must be a string")
    if len(s) > MAX_TEXT_CHARS:
        raise EngineError(f"{name} exceeds {MAX_TEXT_CHARS} characters")
    return s


def _corpus(docs, name: str = "corpus") -> list[str]:
    if isinstance(docs, str) or not isinstance(docs, (list, tuple)) or not docs:
        raise EngineError(f"{name} must be a non-empty list of strings")
    if len(docs) > MAX_DOCS:
        raise EngineError(f"{name} has more than {MAX_DOCS} documents")
    return [_text(d, name) for d in docs]


def _token_docs(docs, name: str = "documents") -> list[list[str]]:
    if isinstance(docs, str) or not isinstance(docs, (list, tuple)) or not docs or len(docs) > MAX_DOCS:
        raise EngineError(f"{name} must be 1 to {MAX_DOCS} token lists")
    out = []
    for d in docs:
        if isinstance(d, str) or not isinstance(d, (list, tuple)) or not all(isinstance(t, str) for t in d):
            raise EngineError(f"each of {name} must be a list of string tokens")
        if len(d) > MAX_TEXT_CHARS:
            raise EngineError(f"a document in {name} is too long")
        out.append(list(d))
    return out


# ---------------------------------------------------------------------------- preprocessing

def normalize_text(text: str, *, lowercase: bool = True, strip_punctuation: bool = True) -> dict:
    """Unicode NFKC -> optional lowercase -> optional punctuation removal -> collapse whitespace."""
    s = _text(text)
    steps = [{"step": "input", "text": s}]
    s = unicodedata.normalize("NFKC", s)
    steps.append({"step": "unicode_nfkc", "text": s})
    if lowercase:
        s = s.lower()
        steps.append({"step": "lowercase", "text": s})
    if strip_punctuation:
        s = "".join(" " if unicodedata.category(ch).startswith("P") and ch != "'" else ch for ch in s)
        steps.append({"step": "strip_punctuation", "text": s})
    s = " ".join(s.split())
    steps.append({"step": "collapse_whitespace", "text": s})
    return {"normalized": s, "steps": steps}


def word_tokenize(text: str) -> list[str]:
    """Words (letters/digits, optional internal apostrophe) and single punctuation marks."""
    return _WORD_RE.findall(_text(text))


def char_tokenize(text: str, *, include_spaces: bool = True) -> list[str]:
    s = _text(text)
    return [c for c in s if include_spaces or not c.isspace()]


# ---------------------------------------------------------------------------- byte-pair encoding

END_OF_WORD = "</w>"


def _merge_word(symbols: tuple, pair: tuple) -> tuple:
    out, i = [], 0
    while i < len(symbols):
        if i + 1 < len(symbols) and (symbols[i], symbols[i + 1]) == pair:
            out.append(symbols[i] + symbols[i + 1])
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return tuple(out)


def bpe_train(corpus, num_merges: int) -> dict:
    """Learn BPE merges: repeatedly merge the most frequent adjacent symbol pair.

    Words come from ``normalize_text`` + ``word_tokenize``; each word is split into characters
    plus ``</w>``. Ties break on the lexicographically smallest pair. Stops early when no pair
    occurs at least twice. Every merge records the pair, its count and the new symbol.
    """
    docs = _corpus(corpus)
    check_size(num_merges, MAX_MERGES, "num_merges")
    freq = Counter()
    for d in docs:
        freq.update(word_tokenize(normalize_text(d)["normalized"]))
    if not freq:
        raise EngineError("corpus has no words")
    words = {w: tuple(w) + (END_OF_WORD,) for w in freq}
    initial_vocab = sorted({s for seg in words.values() for s in seg})
    merges = []
    for step in range(num_merges):
        pairs = Counter()
        for w, seg in words.items():
            for a, b in zip(seg, seg[1:]):
                pairs[(a, b)] += freq[w]
        if not pairs:
            break
        best = min(pairs.items(), key=lambda kv: (-kv[1], kv[0]))
        if best[1] < 2:
            break
        words = {w: _merge_word(seg, best[0]) for w, seg in words.items()}
        merges.append({"step": step, "pair": best[0], "count": best[1], "new_symbol": best[0][0] + best[0][1]})
    vocab = sorted(set(initial_vocab) | {m["new_symbol"] for m in merges})
    return {"word_frequencies": dict(sorted(freq.items())), "initial_vocab": initial_vocab, "merges": merges,
            "vocab": vocab, "segmentation": {w: list(seg) for w, seg in sorted(words.items())}}


def bpe_encode(word: str, merges) -> list[str]:
    """Segment one word by replaying the learned merges in order."""
    w = _text(word, "word")
    if not w or any(c.isspace() for c in w):
        raise EngineError("word must be non-empty without spaces")
    seg = tuple(w) + (END_OF_WORD,)
    for m in merges:
        pair = tuple(m["pair"]) if isinstance(m, dict) else tuple(m)
        seg = _merge_word(seg, pair)
    return list(seg)


# ---------------------------------------------------------------------------- vocabulary & counts

def build_vocabulary(token_docs, *, min_freq: int = 1, max_size: int | None = None,
                     specials=("<pad>", "<unk>")) -> dict:
    """Count tokens, drop those below ``min_freq``, keep the ``max_size`` most frequent
    (ties alphabetical), and prepend special tokens. Unknown tokens map to ``<unk>``."""
    docs = _token_docs(token_docs)
    check_size(min_freq, 10_000, "min_freq")
    counts = Counter(t for d in docs for t in d)
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    kept = [t for t, c in ranked if c >= min_freq and t not in specials]
    if max_size is not None:
        check_size(max_size, MAX_TEXT_VOCAB, "max_size")
        kept = kept[:max_size]
    itos = list(specials) + kept
    if len(itos) > MAX_TEXT_VOCAB:
        raise EngineError(f"vocabulary exceeds {MAX_TEXT_VOCAB}")
    kept_set = set(kept)
    return {"itos": itos, "stoi": {t: i for i, t in enumerate(itos)}, "counts": dict(ranked),
            "dropped": sorted(t for t in counts if t not in kept_set and t not in specials)}


def encode_tokens(tokens, vocabulary: dict) -> list[int]:
    stoi = vocabulary["stoi"]
    if "<unk>" not in stoi:
        missing = [t for t in tokens if t not in stoi]
        if missing:
            raise EngineError(f"token {missing[0]!r} is out of vocabulary and there is no <unk>")
    return [stoi.get(t, stoi.get("<unk>")) for t in tokens]


def bag_of_words(token_docs, vocab=None) -> dict:
    """Document-term count matrix (rows = documents, columns = sorted vocabulary)."""
    docs = _token_docs(token_docs)
    terms = sorted({t for d in docs for t in d}) if vocab is None else list(vocab)
    if not terms or len(terms) > MAX_TEXT_VOCAB:
        raise EngineError(f"vocabulary must have 1 to {MAX_TEXT_VOCAB} terms")
    index = {t: j for j, t in enumerate(terms)}
    m = np.zeros((len(docs), len(terms)))
    for i, d in enumerate(docs):
        for t in d:
            if t in index:
                m[i, index[t]] += 1
    return {"vocab": terms, "counts": m}


def tfidf(token_docs, *, normalize: bool = True, vocab=None) -> dict:
    """TF-IDF with smooth idf (the scikit-learn convention).

    tf(t, d) = raw count of t in d
    idf(t)   = ln((1 + N) / (1 + df(t))) + 1          (N documents, df = documents containing t)
    w(t, d)  = tf(t, d) * idf(t), each row optionally L2-normalized.
    """
    docs = _token_docs(token_docs)
    bow = bag_of_words(docs, vocab)
    tf = bow["counts"]
    n = len(docs)
    df = np.array([sum(1 for d in docs if t in set(d)) for t in bow["vocab"]], dtype=float)
    idf = np.log((1 + n) / (1 + df)) + 1
    w = tf * idf
    if normalize:
        norms = np.linalg.norm(w, axis=1, keepdims=True)
        w = np.divide(w, norms, out=np.zeros_like(w), where=norms > 0)
    return {"vocab": bow["vocab"], "tf": tf, "df": df, "idf": idf, "tfidf": w}


def cosine_similarity(a, b) -> float:
    u = np.asarray(a, dtype=float).reshape(-1)
    v = np.asarray(b, dtype=float).reshape(-1)
    if u.shape != v.shape or u.size == 0:
        raise EngineError("vectors must be non-empty and the same length")
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu == 0 or nv == 0:
        raise EngineError("cosine similarity is undefined for a zero vector")
    return float(u @ v / (nu * nv))


# ---------------------------------------------------------------------------- word2vec (SGNS)

def sgns_pair_loss(center, context, negatives) -> dict:
    """Skip-gram negative-sampling loss for one (center, context) pair and its gradients.

    L = -log s(u_o . v_c) - sum_k log s(-u_k . v_c)
    dL/dv_c = (s(u_o.v_c) - 1) u_o + sum_k s(u_k.v_c) u_k ; dL/du_o = (s - 1) v_c ; dL/du_k = s(u_k.v_c) v_c
    """
    vc = np.asarray(center, dtype=float).reshape(-1)
    uo = np.asarray(context, dtype=float).reshape(-1)
    un = np.asarray(negatives, dtype=float).reshape(-1, vc.size)
    if uo.size != vc.size:
        raise EngineError("center and context vectors must share a dimension")
    sp = _sigmoid(uo @ vc)
    sn = _sigmoid(un @ vc)
    loss = -math.log(max(float(sp), 1e-300)) - float(np.sum(np.log(np.maximum(1 - sn, 1e-300))))
    return {"loss": loss, "grad_center": (sp - 1) * uo + sn @ un, "grad_context": (sp - 1) * vc,
            "grad_negatives": sn[:, None] * vc[None, :]}


def word2vec_skipgram(corpus, *, dim: int = 8, window: int = 2, negatives: int = 3, epochs: int = 50,
                      learning_rate: float = 0.05, seed: int = 0, record_every: int | None = None) -> dict:
    """Train skip-gram with negative sampling (SGD, seeded). Negatives ~ unigram^0.75.

    Returns center (input) and context (output) embeddings, the vocabulary and the mean loss per
    epoch. Tiny-corpus toy: vectors reflect co-occurrence in this corpus only. ``record_every = k``
    also returns ``snapshots``: the center embeddings at epoch 0 (initial), every k-th epoch and
    the final epoch (training is unchanged by recording).
    """
    docs = _corpus(corpus)
    check_size(dim, MAX_MODEL_DIM, "dim")
    check_size(window, 5, "window")
    check_size(negatives, 10, "negatives")
    check_size(epochs, MAX_EPOCHS, "epochs")
    if not (0 < learning_rate <= 1):
        raise EngineError("learning_rate must be in (0, 1]")
    sents = [word_tokenize(normalize_text(d)["normalized"]) for d in docs]
    counts = Counter(t for s in sents for t in s)
    vocab = sorted(counts)
    if len(vocab) < 2 or len(vocab) > 64:
        raise EngineError("word2vec toy needs 2 to 64 distinct words")
    idx = {w: i for i, w in enumerate(vocab)}
    pairs = [(idx[s[i]], idx[s[j]]) for s in sents for i in range(len(s))
             for j in range(max(0, i - window), min(len(s), i + window + 1)) if j != i]
    if not pairs:
        raise EngineError("corpus produced no (center, context) pairs")
    if len(pairs) * epochs > 200_000:
        raise EngineError("corpus x epochs is too large for the toy trainer")
    noise = np.array([counts[w] for w in vocab], dtype=float) ** 0.75
    noise /= noise.sum()
    g = rng(seed)
    V = g.normal(0, 0.5 / dim, (len(vocab), dim))
    U = np.zeros((len(vocab), dim))
    if record_every is not None:
        check_size(record_every, MAX_EPOCHS, "record_every")
    history = []
    snapshots = [{"epoch": 0, "center_embeddings": V.copy()}] if record_every is not None else []
    for epoch in range(epochs):
        order = g.permutation(len(pairs))
        total = 0.0
        for p in order:
            c, o = pairs[int(p)]
            neg = g.choice(len(vocab), size=negatives, p=noise)
            r = sgns_pair_loss(V[c], U[o], U[neg])
            total += r["loss"]
            V[c] -= learning_rate * r["grad_center"]
            U[o] -= learning_rate * r["grad_context"]
            np.subtract.at(U, neg, learning_rate * r["grad_negatives"])
        history.append(total / len(pairs))
        if record_every is not None and ((epoch + 1) % record_every == 0 or epoch + 1 == epochs):
            snapshots.append({"epoch": epoch + 1, "center_embeddings": V.copy()})
    require_finite(V, "word2vec embeddings")
    out = {"vocab": vocab, "center_embeddings": V, "context_embeddings": U, "loss_history": history,
           "pair_count": len(pairs)}
    if record_every is not None:
        out["snapshots"] = snapshots
    return out


def nearest_words(embeddings, vocab, word: str, k: int = 3) -> list[tuple[str, float]]:
    E = np.asarray(embeddings, dtype=float)
    if word not in vocab:
        raise EngineError(f"{word!r} is not in the vocabulary")
    i = list(vocab).index(word)
    sims = [(w, cosine_similarity(E[i], E[j])) for j, w in enumerate(vocab) if j != i]
    return sorted(sims, key=lambda kv: (-kv[1], kv[0]))[:check_size(k, len(sims), "k")]


def static_vs_contextual(sentences, word: str, *, dim: int = 8, seed: int = 0) -> dict:
    """One static vector per word vs contextual vectors from one self-attention layer.

    Static: a seeded lookup table (same vector in every sentence). Contextual: the attention
    output (plus residual) over static + sinusoidal position vectors of each sentence, read at
    the word's position -- different neighbours give different vectors.
    """
    docs = _corpus(sentences, "sentences")
    check_size(dim, MAX_MODEL_DIM, "dim")
    toks = [word_tokenize(normalize_text(s)["normalized"]) for s in docs]
    vocab = sorted({t for s in toks for t in s})
    if word not in vocab:
        raise EngineError(f"{word!r} does not occur in the sentences")
    g = rng(seed)
    table = g.normal(0, 1, (len(vocab), dim))
    params = init_attention_params(dim, int(g.integers(0, 2**31)))
    idx = {w: i for i, w in enumerate(vocab)}
    static = table[idx[word]]
    contextual = []
    for s_i, s in enumerate(toks):
        if word not in s:
            continue
        if len(s) > 12:
            raise EngineError("sentences are limited to 12 tokens")
        pe = sinusoidal_positional_encoding(len(s), dim)
        x = table[[idx[t] for t in s]] + pe
        att = self_attention(x, params)
        pos = s.index(word)
        contextual.append({"sentence": s_i, "position": pos, "tokens": list(s), "vector": x[pos] + att["output"][pos],
                           "position_encoding": pe[pos], "attention_output": att["output"][pos],
                           "attention_weights": att["weights"][pos]})
    sims = [[cosine_similarity(a["vector"], b["vector"]) for b in contextual] for a in contextual]
    return {"word": word, "static_vector": static, "contextual": contextual, "contextual_cosine": np.array(sims)}


# ---------------------------------------------------------------------------- recurrent cells

def init_recurrent_params(kind: str, input_dim: int, hidden_dim: int, seed: int) -> dict:
    """Seeded weights acting on the concatenation [x_t, h_{t-1}] (shape H x (D+H))."""
    check_size(input_dim, MAX_MODEL_DIM, "input_dim")
    check_size(hidden_dim, MAX_HIDDEN, "hidden_dim")
    gates = {"rnn": ["h"], "lstm": ["i", "f", "o", "g"], "gru": ["z", "r", "n"]}.get(kind)
    if gates is None:
        raise EngineError("kind must be rnn, lstm or gru")
    g = rng(seed)
    s = 1 / math.sqrt(input_dim + hidden_dim)
    p = {"kind": kind, "input_dim": input_dim, "hidden_dim": hidden_dim}
    for name in gates:
        p[f"W_{name}"] = g.normal(0, s, (hidden_dim, input_dim + hidden_dim))
        p[f"b_{name}"] = np.zeros(hidden_dim) if name != "f" else np.ones(hidden_dim)
    return p


def _seq_inputs(xs, d: int) -> np.ndarray:
    m = np.asarray(xs, dtype=float)
    if m.ndim != 2 or m.shape[1] != d or not 1 <= m.shape[0] <= MAX_SEQ_STEPS or not np.all(np.isfinite(m)):
        raise EngineError(f"inputs must be (1..{MAX_SEQ_STEPS}) x {d} finite")
    return m


def recurrent_forward(xs, params: dict, h0=None, c0=None) -> dict:
    """Run an RNN / LSTM / GRU cell over a sequence, recording every state and gate.

    RNN : h = tanh(W_h [x, h] + b_h)
    LSTM: i, f, o = sigmoid(W [x, h] + b); g = tanh(W_g [x, h] + b_g); c = f*c + i*g; h = o*tanh(c)
    GRU : z, r = sigmoid(W [x, h] + b); n = tanh(W_n [x, r*h] + b_n); h = (1 - z)*n + z*h
    """
    kind, D, H = params["kind"], params["input_dim"], params["hidden_dim"]
    X = _seq_inputs(xs, D)
    h = np.zeros(H) if h0 is None else np.asarray(h0, dtype=float).reshape(H)
    c = np.zeros(H) if c0 is None else np.asarray(c0, dtype=float).reshape(H)
    steps = []
    for t, x in enumerate(X):
        xh = np.concatenate([x, h])
        rec = {"t": t}
        if kind == "rnn":
            h = np.tanh(params["W_h"] @ xh + params["b_h"])
        elif kind == "lstm":
            i = _sigmoid(params["W_i"] @ xh + params["b_i"])
            f = _sigmoid(params["W_f"] @ xh + params["b_f"])
            o = _sigmoid(params["W_o"] @ xh + params["b_o"])
            gg = np.tanh(params["W_g"] @ xh + params["b_g"])
            c = f * c + i * gg
            h = o * np.tanh(c)
            rec.update({"input_gate": i, "forget_gate": f, "output_gate": o, "candidate": gg, "cell": c.copy()})
        else:
            z = _sigmoid(params["W_z"] @ xh + params["b_z"])
            r = _sigmoid(params["W_r"] @ xh + params["b_r"])
            n = np.tanh(params["W_n"] @ np.concatenate([x, r * h]) + params["b_n"])
            h = (1 - z) * n + z * h
            rec.update({"update_gate": z, "reset_gate": r, "candidate": n})
        rec["hidden"] = h.copy()
        steps.append(rec)
    require_finite(h, "recurrent state")
    return {"kind": kind, "steps": steps, "hidden_states": np.array([s["hidden"] for s in steps]),
            "final_hidden": h, "final_cell": c if kind == "lstm" else None}


# ---------------------------------------------------------------------------- n-gram language models

BOS, EOS = "<s>", "</s>"


def ngram_model(token_sentences, n: int = 2, *, alpha: float = 0.0) -> dict:
    """Count n-grams (with ``<s>`` padding and ``</s>``) and define add-alpha probabilities:

    P(w | ctx) = (count(ctx, w) + alpha) / (count(ctx) + alpha * |V|),  V = vocabulary incl. </s>.
    """
    docs = _token_docs(token_sentences, "sentences")
    check_size(n, 4, "n")
    if not (isinstance(alpha, (int, float)) and 0 <= alpha <= 10):
        raise EngineError("alpha must be in [0, 10]")
    counts: dict[tuple, Counter] = {}
    for s in docs:
        padded = [BOS] * (n - 1) + list(s) + [EOS]
        for i in range(n - 1, len(padded)):
            ctx = tuple(padded[i - n + 1:i])
            counts.setdefault(ctx, Counter())[padded[i]] += 1
    vocab = sorted({t for s in docs for t in s} | {EOS})
    return {"n": n, "alpha": float(alpha), "vocab": vocab,
            "counts": {ctx: dict(sorted(c.items())) for ctx, c in sorted(counts.items())}}


def ngram_distribution(model: dict, context) -> dict:
    n, alpha, vocab = model["n"], model["alpha"], model["vocab"]
    ctx = tuple(([BOS] * (n - 1) + list(context))[-(n - 1):]) if n > 1 else ()
    c = model["counts"].get(ctx, {})
    total = sum(c.values()) + alpha * len(vocab)
    if total == 0:
        raise EngineError(f"context {ctx} was never observed and alpha = 0")
    return {w: (c.get(w, 0) + alpha) / total for w in vocab}


def sentence_log_probability(model: dict, tokens) -> dict:
    """Chain rule: log P(w_1..w_m </s>) = sum_i log P(w_i | previous n-1 tokens)."""
    toks = list(tokens) + [EOS]
    terms = []
    for i, w in enumerate(toks):
        p = ngram_distribution(model, toks[:i]).get(w, 0.0)
        terms.append({"token": w, "probability": p})
    logp = sum(math.log(t["probability"]) if t["probability"] > 0 else -math.inf for t in terms)
    return {"terms": terms, "log_probability": logp,
            "perplexity": math.exp(-logp / len(toks)) if math.isfinite(logp) else math.inf}


# ---------------------------------------------------------------------------- sampling

def filter_distribution(logits, *, temperature: float = 1.0, top_k: int | None = None,
                        top_p: float | None = None) -> dict:
    """softmax(logits / T), then keep the top-k tokens, then the smallest descending-probability
    prefix whose cumulative mass reaches top_p; renormalize. Ties break on lower token id."""
    z = np.asarray(logits, dtype=float).reshape(-1)
    if z.size < 1 or z.size > MAX_TEXT_VOCAB:
        raise EngineError("logits must have 1 to 1000 entries")
    probs = softmax(z, temperature=temperature)
    order = sorted(range(z.size), key=lambda i: (-probs[i], i))
    keep = [i for i in order if probs[i] > 0]
    if top_k is not None:
        keep = keep[:check_size(top_k, z.size, "top_k")]
    if top_p is not None:
        if not (isinstance(top_p, (int, float)) and 0 < top_p <= 1):
            raise EngineError("top_p must be in (0, 1]")
        mass = np.array([probs[i] for i in keep])
        cum = np.cumsum(mass / mass.sum())
        cut = int(np.searchsorted(cum, top_p - 1e-12)) + 1
        keep = keep[:cut]
    filtered = np.zeros_like(probs)
    filtered[keep] = probs[keep]
    filtered /= filtered.sum()
    return {"probabilities": probs, "kept": sorted(keep), "filtered": filtered}


def _draw(p: np.ndarray, g: np.random.Generator) -> tuple[int, float]:
    u = float(g.random())
    cum = np.cumsum(p)
    return int(min(np.searchsorted(cum, u, side="right"), p.size - 1)), u


def sample_next_token(logits, *, temperature: float = 1.0, top_k: int | None = None,
                      top_p: float | None = None, seed: int = 0) -> dict:
    """Inverse-CDF draw from the filtered distribution with an explicit seed."""
    f = filter_distribution(logits, temperature=temperature, top_k=top_k, top_p=top_p)
    tok, u = _draw(f["filtered"], rng(seed))
    return {**f, "uniform": u, "token": tok}


def generate_from_ngram(model: dict, prompt, *, max_new_tokens: int = 8, temperature: float = 1.0,
                        top_k: int | None = None, top_p: float | None = None, seed: int = 0) -> dict:
    """Autoregressive generation: repeatedly sample P(w | context) and append until ``</s>``."""
    check_size(max_new_tokens, MAX_SEQ_STEPS, "max_new_tokens")
    g = rng(seed)
    toks = list(prompt)
    vocab = model["vocab"]
    trace = []
    for _ in range(max_new_tokens):
        dist = ngram_distribution(model, toks)
        p = np.array([dist[w] for w in vocab])
        logits = np.where(p > 0, np.log(np.where(p > 0, p, 1)), -np.inf)
        f = filter_distribution(logits, temperature=temperature, top_k=top_k, top_p=top_p)
        i, u = _draw(f["filtered"], g)
        trace.append({"context": list(toks), "kept": [vocab[k] for k in f["kept"]], "uniform": u, "token": vocab[i]})
        if vocab[i] == EOS:
            break
        toks.append(vocab[i])
    return {"tokens": toks, "trace": trace}


# ---------------------------------------------------------------------------- seq2seq

def seq2seq_toy(source_ids, *, source_vocab: int, target_vocab: int, hidden_dim: int = 6,
                max_target_len: int = 6, bos_id: int = 0, eos_id: int = 1, seed: int = 0) -> dict:
    """Encoder-decoder with fixed (seeded) tanh-RNN weights and greedy decoding.

    The encoder's final hidden state is the only bridge (context vector) to the decoder; the
    decoder feeds back its previous argmax token. Untrained: shows the data flow, not a translation.
    """
    check_size(source_vocab, 64, "source_vocab")
    check_size(target_vocab, 64, "target_vocab")
    check_size(max_target_len, MAX_SEQ_STEPS, "max_target_len")
    src = [int(i) for i in source_ids]
    if not 1 <= len(src) <= MAX_SEQ_STEPS or any(not 0 <= i < source_vocab for i in src):
        raise EngineError("source_ids must be 1..24 valid token ids")
    if not (0 <= bos_id < target_vocab and 0 <= eos_id < target_vocab):
        raise EngineError("bos_id / eos_id must be valid target ids")
    g = rng(seed)
    d = hidden_dim
    s1, s2, s3 = (int(v) for v in g.integers(0, 2**31, size=3))
    emb_src = rng(s1).normal(0, 1, (source_vocab, d))
    emb_tgt = rng(s2).normal(0, 1, (target_vocab, d))
    enc = init_recurrent_params("rnn", d, d, s3)
    dec = init_recurrent_params("rnn", d, d, s3 + 1)
    w_out = g.normal(0, 1 / math.sqrt(d), (d, target_vocab))
    enc_run = recurrent_forward(emb_src[src], enc)
    h = enc_run["final_hidden"]
    prev, out_ids, dec_steps = bos_id, [], []
    for t in range(max_target_len):
        h = np.tanh(dec["W_h"] @ np.concatenate([emb_tgt[prev], h]) + dec["b_h"])
        logits = h @ w_out
        nxt = int(np.argmax(logits))
        dec_steps.append({"t": t, "input_token": prev, "hidden": h.copy(), "logits": logits, "output_token": nxt})
        out_ids.append(nxt)
        prev = nxt
        if nxt == eos_id:
            break
    return {"encoder_states": enc_run["hidden_states"], "context_vector": enc_run["final_hidden"],
            "decoder_steps": dec_steps, "output_ids": out_ids}

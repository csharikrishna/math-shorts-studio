"""SDPA, self/cross-attention, multi-head, sinusoidal PE, RoPE, and transformer block."""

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
    p_bool,
    p_choice,
    p_int,
    p_matrix,
    p_vector,
)
from studio.advanced.visuals import (
    BarsView,
    Beat,
    HeatmapView,
    MatrixView,
    MovingVector,
    NetworkView,
    PlotView,
    Segment,
)
from studio.mathcore.ml import attention as at
from studio.mathcore.reference import ml_seq_ref as ref
from studio.ai_ml.transformers.common import (
    CAT,
    TOY,
    UNTRAINED,
    _grid,
    _flat,
    _vec,
    _labels,
    _mat_str,
    _row_sums_one,
    _proj,
)


# ============================================================================ scaled dot-product attention


def _sdpa_compute(p):
    r = at.scaled_dot_product_attention(p["Q"], p["K"], p["V"], causal=p["causal"])
    f = p["focus"] - 1
    w = r["weights"][f]
    top = int(np.argmax(w))
    return {"scores": r["scores"], "scaled": r["scaled_scores"], "unnormalized": r["unnormalized"],
            "row_sums": r["row_sums"], "weights": r["weights"], "output": r["output"], "sqrt_dk": 1 / r["scale"],
            "masked_count": int(np.sum(~r["allowed"])), "focus_weights": w, "focus_output": r["output"][f],
            "focus_terms": w[:, None] * np.asarray(p["V"], dtype=float), "focus_top": top + 1,
            "focus_top_weight": float(w[top])}


def _sdpa_oracle(p, e):
    Q, K, V, causal, f = p["Q"], p["K"], p["V"], p["causal"], p["focus"] - 1
    lo = ref.loop_attention(Q, K, V, causal)
    dk = len(Q[0])
    keys = range(f + 1) if causal else range(len(K))
    row = [sum(Q[f][d] * K[j][d] for d in range(dk)) / math.sqrt(dk) for j in keys]
    out = [all_close("weights_by_loops", e["weights"], lo["weights"], tol=1e-9, method="explicit per-element loops"),
           all_close("output_by_loops", e["output"], lo["output"], tol=1e-9, method="explicit weighted sums"),
           all_close("focus_row_exact_softmax", [e["focus_weights"][j] for j in keys], ref.exact_softmax(row),
                     tol=1e-9, method="SymPy exact exponentials"),
           _row_sums_one("rows_sum_to_one", e["weights"])]
    if causal:
        upper = [e["weights"][i][j] for i in range(len(Q)) for j in range(i + 1, len(K))]
        out.append(holds("future_weights_zero", all(v == 0 for v in upper), "every j > i weight is exactly 0"))
    return out


def _sdpa_teach(p, e):
    n, f, causal = len(p["Q"]), p["focus"], p["causal"]
    top, top_w = e["focus_top"], e["focus_top_weight"]
    masked = tuple(i * n + j for i in range(n) for j in range(i + 1, n)) if causal else ()
    frames = ((0.0, _flat(e["scores"]), ()), (1.0, _flat(e["scaled"]), ()),
              (2.0, _flat(e["unnormalized"]), masked),
              (3.0, _flat(e["weights"]), tuple((f - 1) * n + j for j in range(n))))
    mask_say = ("Apply the causal mask: a query may not look at later keys. Those cells become minus infinity, "
                "so after exponentiating score minus row maximum they are exactly zero."
                if causal else
                "Exponentiate each score minus its row maximum, so the largest entry in every row becomes exactly 1.")
    heat = HeatmapView(
        title="From scores to attention weights", values=_grid(e["weights"]), digits=2,
        row_labels=_labels("q", n), col_labels=_labels("k", n), frames=frames,
        beats=(Beat(f"Rows are queries, columns are keys, and each cell is one dot product. Query {f} against "
                    f"key 1 scores {fmt(e['scores'][f - 1][0], 3)}.", step="S = Q·Kᵀ (raw scores)"),
               Beat(f"Divide every score by the square root of d_k, which is {fmt(e['sqrt_dk'])}, so softmax does "
                    "not saturate as dimensions grow.", animate=("heatmap", 0, 1), step=f"S / √d_k, √d_k = {fmt(e['sqrt_dk'])}"),
               Beat(mask_say, animate=("heatmap", 1, 2),
                    step="exp(s − row max), future keys → 0" if causal else "exp(s − row max)"),
               Beat(f"Divide each row by its sum. Query {f}'s row summed to {fmt(e['row_sums'][f - 1], 3)}; now every "
                    "row sums to 1.", animate=("heatmap", 2, 3), step="÷ row sum → attention weights"),
               Beat(f"Query {f} gives its largest weight, {fmt(top_w, 3)}, to key {top}.")),
        panel_title="softmax(QKᵀ/√d_k + M)", evidence=("scores", "scaled", "unnormalized", "weights"))
    terms = e["focus_terms"]
    bars = BarsView(
        title=f"Query {f}: weights and the weighted sum", values=tuple(float(v) for v in e["focus_weights"]),
        labels=_labels("k", n), normalized=True,
        beats=(Beat(f"Zoom in on query {f}. These {n} weights are a probability distribution over keys."),
               Beat(f"Key {top} contributes its value row scaled by {fmt(top_w, 3)}, giving {_vec(terms[top - 1])}.",
                    step=f"w{top}·v{top} = {_vec(terms[top - 1])}"),
               Beat(f"Adding every weighted value row gives the output {_vec(e['focus_output'])}: a blend of values, "
                    "not a copy of one.", step=f"o = Σ wⱼ vⱼ = {_vec(e['focus_output'])}")),
        panel_title="Weighted sum of values", evidence=("focus_weights", "focus_output"))
    return Teaching(
        hook="How does a word decide which other words matter to it, using nothing but multiplication?",
        intuition="Each token asks a question (query), every token advertises a label (key); matching labels earn "
                  "weight, and the answer is a weighted average of what those tokens carry (values).",
        steps=(Step("scores = Q Kᵀ / √d_k", "Compare every query with every key by a dot product, then scale."),
               Step("weights = softmax(scores + M), M = −∞ on blocked keys", "Softmax turns each row into weights; a mask blocks keys."),
               Step("output = weights · V", "Each output row is a weighted average of value rows.")),
        visuals=(heat, bars),
        takeaway="Attention is a soft lookup: dot-product similarity, scaled, masked and softmaxed into weights that "
                 "average the values.",
        misconception=("attention picks the single most relevant token",
                       "it blends every allowed value with softmax weights; one key rarely gets all the weight"),
        result_lines=(f"query {f}: top key {top} with weight {fmt(top_w, 3)}",
                      f"output row {f} = {_vec(e['focus_output'])}"),
        practice=(Practice(f"What weight does query {f} give key {top}?", fmt(top_w, 3),
                           "Exponentiate the scaled scores of that row and divide by their sum."),
                  Practice(f"What is the output vector of query {f}?", _vec(e["focus_output"]),
                           "Weight each value row and add.")),
        formal_note="Dividing by √d_k keeps the variance of the scores near 1 when query and key entries have unit "
                    "variance, so the softmax stays in its sensitive range.",
        application="Every transformer layer in language, vision and speech models computes this exact formula, "
                    "only with many more tokens and dimensions.")


SDPA = Capability(
    id="ml.transformers.scaled_dot_product_attention", domain="ai_ml", category=CAT,
    title="Scaled dot-product attention",
    summary="Compute QKᵀ, scale by √d_k, apply a causal mask, softmax each row and average the values.",
    objectives=("Read Q, K and V as queries, keys and values", "Compute scaled scores and softmax weights",
                "Apply a causal mask", "Form the weighted sum of values"),
    topics=("Attention intuition", "Query, key and value vectors", "Dot-product attention",
            "Scaled dot-product attention", "Softmax attention", "Attention matrices", "Causal masking"),
    params=(p_matrix("Q", [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 0.5]], -3, 3, "Queries (4 tokens x d_k = 2)", shape=(4, 2)),
            p_matrix("K", [[1.0, 0.5], [0.0, 1.0], [-1.0, 0.0], [0.5, 0.5]], -3, 3, "Keys (4 tokens x d_k = 2)", shape=(4, 2)),
            p_matrix("V", [[1.0, 0.0], [0.0, 2.0], [-1.0, 1.0], [2.0, 2.0]], -5, 5, "Values (4 tokens x 2)", shape=(4, 2)),
            p_bool("causal", True, "Block each query from attending to later keys"),
            p_int("focus", 4, 1, 4, "Query row to zoom in on")),
    examples=({},
              {"causal": False, "focus": 1},
              {"Q": [[2.0, 1.0], [0.5, -1.0], [1.5, 1.5], [0.0, 2.0]], "K": [[1.0, 1.0], [2.0, -1.0], [0.0, 1.0], [-1.0, 2.0]],
               "V": [[0.5, 1.0], [3.0, 0.0], [-2.0, 1.0], [1.0, -1.0]], "focus": 3},
              {"Q": [[0.0, 3.0], [3.0, 0.0], [1.0, -1.0], [2.0, 2.0]], "causal": False, "focus": 2}),
    invalid_examples=({"Q": [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]]}, {"focus": 5},
                      {"V": [[9.0, 0.0], [0.0, 2.0], [-1.0, 1.0], [2.0, 2.0]]}),
    assumptions=("One head, four tokens, d_k = 2", "Q, K and V are typed in directly (no learned projections)"),
    limitations=(TOY, "Shows one attention operation, not a full transformer; real models learn Q, K, V by projection",
                 "Replaces the retired one-query softmax-attention lesson (the bar chart is that single query)"),
    compute=_sdpa_compute, oracle=_sdpa_oracle, teach=_sdpa_teach,
    oracle_method="Explicit per-element attention loops, exact SymPy softmax of one row, row-sum and mask invariants",
    result_kind="numerical", difficulty="introductory", visual_family="heatmap")


# ============================================================================ self vs cross attention


def _sx_params(seed):
    return at.init_attention_params(4, seed), at.init_attention_params(4, seed + 1)


def _sx_compute(p):
    ps, pc = _sx_params(p["seed"])
    s = at.self_attention(p["X"], ps)
    c = at.cross_attention(p["X"], p["C"], pc)
    st, ct = int(np.argmax(s["weights"][0])), int(np.argmax(c["weights"][0]))
    return {"self_weights": s["weights"], "cross_weights": c["weights"], "self_output": s["output"],
            "cross_output": c["output"], "self_top": st + 1, "self_top_weight": float(s["weights"][0][st]),
            "cross_top": ct + 1, "cross_top_weight": float(c["weights"][0][ct]),
            "self_shape": list(s["weights"].shape), "cross_shape": list(c["weights"].shape)}


def _sx_oracle(p, e):
    ps, pc = _sx_params(p["seed"])
    X, C = p["X"], p["C"]
    ls = ref.loop_attention(_proj(X, ps["w_q"]), _proj(X, ps["w_k"]), _proj(X, ps["w_v"]))
    lc = ref.loop_attention(_proj(X, pc["w_q"]), _proj(C, pc["w_k"]), _proj(C, pc["w_v"]))
    ident = np.eye(4).tolist()
    return [all_close("self_weights_by_loops", e["self_weights"], ls["weights"], tol=1e-9, method="loop attention"),
            all_close("cross_weights_by_loops", e["cross_weights"], lc["weights"], tol=1e-9, method="loop attention"),
            all_close("cross_output_by_loops", e["cross_output"],
                      ref.loop_multihead(X, pc["w_q"], pc["w_k"], pc["w_v"], ident, 1, context=C), tol=1e-9,
                      method="loop projection + attention with identity output map"),
            holds("shapes", e["self_shape"] == [3, 3] and e["cross_shape"] == [3, 4],
                  "self is tokens x tokens, cross is tokens x context"),
            _row_sums_one("rows_sum_to_one", e["cross_weights"])]


def _sx_teach(p, e):
    self_view = HeatmapView(
        title="Self-attention: X attends to X", values=_grid(e["self_weights"]), digits=2,
        row_labels=_labels("x", 3), col_labels=_labels("x", 3), id="self_heat",
        beats=(Beat("In self-attention, queries, keys and values are all projections of the same three tokens.",
                    step="Q = X W_Q, K = X W_K, V = X W_V"),
               Beat("So the weight grid is three by three: every token scores every token, itself included.",
                    step="weights: 3 × 3"),
               Beat(f"Token 1 puts its largest weight, {fmt(e['self_top_weight'], 3)}, on token {e['self_top']}.")),
        panel_title="Self-attention", evidence=("self_weights",))
    cross_view = HeatmapView(
        title="Cross-attention: X attends to C", values=_grid(e["cross_weights"]), digits=2,
        row_labels=_labels("x", 3), col_labels=_labels("c", 4), id="cross_heat",
        beats=(Beat("In cross-attention the queries still come from X, but keys and values come from a second "
                    "sequence C, such as an encoder's output.", step="Q = X W_Q, K = C W_K, V = C W_V"),
               Beat("The grid becomes three by four: each of our tokens spreads its weight over the four context tokens.",
                    step="weights: 3 × 4"),
               Beat(f"Token 1 looks mostly at context token {e['cross_top']}, with weight {fmt(e['cross_top_weight'], 3)}.")),
        panel_title="Cross-attention", evidence=("cross_weights",))
    return Teaching(
        hook="A translator reads the French sentence while writing the English one. Where do its questions point?",
        intuition="Same machinery, different sources: self-attention looks around inside one sequence; cross-attention "
                  "lets one sequence query another.",
        steps=(Step("self: Q, K, V all from X", "Self-attention mixes information within one sequence."),
               Step("cross: Q from X; K, V from C", "Cross-attention reads from a different sequence."),
               Step("weights shape = (queries) × (keys)", "The grid shape tells you which kind you are looking at.")),
        visuals=(self_view, cross_view),
        takeaway="Self- and cross-attention are the same formula; only the source of keys and values differs.",
        misconception=("cross-attention is a different mathematical operation",
                       "it is identical attention with keys and values from another sequence"),
        result_lines=(f"self: token 1 → token {e['self_top']} ({fmt(e['self_top_weight'], 3)})",
                      f"cross: token 1 → context {e['cross_top']} ({fmt(e['cross_top_weight'], 3)})"),
        practice=(Practice("What shape is the cross-attention weight matrix here?", "3 × 4",
                           "Rows are the 3 queries from X; columns are the 4 keys from C."),),
        application="Encoder-decoder translation and speech models, and text-to-image models that attend to a prompt, "
                    "use cross-attention.")


SELF_CROSS = Capability(
    id="ml.transformers.self_and_cross_attention", domain="ai_ml", category=CAT,
    title="Self-attention and cross-attention",
    summary="Compare attention within one sequence to attention from one sequence into another.",
    objectives=("Build Q, K, V by projecting token vectors", "Distinguish self- from cross-attention",
                "Read the shape of an attention matrix"),
    topics=("Self-attention", "Cross-attention"),
    params=(p_matrix("X", [[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0], [1.0, 1.0, 0.0, 0.0]], -2, 2,
                     "Three query-side token vectors (d_model = 4)", shape=(3, 4)),
            p_matrix("C", [[0.5, 0.5, 0.0, 1.0], [1.0, -1.0, 0.5, 0.0], [0.0, 0.0, 1.0, 1.0], [-1.0, 0.5, 0.5, 0.5]], -2, 2,
                     "Four context (encoder) token vectors", shape=(4, 4)),
            p_int("seed", 7, 0, 9999, "Seed for the random projection weights")),
    examples=({}, {"seed": 11},
              {"X": [[2.0, 0.0, -1.0, 0.5], [0.0, 1.5, 1.0, -1.0], [1.0, -1.0, 1.0, 1.0]], "seed": 3}),
    invalid_examples=({"X": [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]}, {"seed": -1}),
    assumptions=("d_model = d_k = 4, one head", "Separate seeded projections for the self and cross layers"),
    limitations=(TOY, UNTRAINED),
    compute=_sx_compute, oracle=_sx_oracle, teach=_sx_teach,
    oracle_method="Projections by matrix product then explicit loop attention; identity-output loop multi-head",
    result_kind="numerical", difficulty="intermediate",
    prerequisites=("ml.transformers.scaled_dot_product_attention",), visual_family="heatmap")


# ============================================================================ multi-head attention


def _mh_compute(p):
    params = at.init_attention_params(4, p["seed"])
    m = at.multi_head_attention(p["X"], params, p["n_heads"])
    heads = [h["weights"] for h in m["heads"]]
    tops = [int(np.argmax(w[0])) + 1 for w in heads]
    return {"head_weights": heads, "head_top": tops, "head_top_weight": [float(np.max(w[0])) for w in heads],
            "d_head": m["d_head"], "concat": m["concat"], "output": m["output"]}


def _mh_oracle(p, e):
    params = at.init_attention_params(4, p["seed"])
    X, h = p["X"], p["n_heads"]
    Q, K, V = _proj(X, params["w_q"]), _proj(X, params["w_k"]), _proj(X, params["w_v"])
    dh = 4 // h
    checks = [all_close("output_by_loops", e["output"],
                        ref.loop_multihead(X, params["w_q"], params["w_k"], params["w_v"], params["w_o"], h), tol=1e-9,
                        method="explicit per-head loops, concat, W_O")]
    for i in range(h):
        sl = slice(i * dh, (i + 1) * dh)
        checks.append(all_close(f"head_{i + 1}_weights", e["head_weights"][i],
                                ref.loop_attention(Q[:, sl], K[:, sl], V[:, sl])["weights"], tol=1e-9,
                                method="loop attention on the head's column slice"))
    checks.append(holds("head_width", e["d_head"] * h == 4, "heads partition d_k"))
    return checks


def _mh_teach(p, e):
    h, dh = p["n_heads"], e["d_head"]
    hw = e["head_weights"]
    frames = tuple((float(i + 1), _flat(w), tuple(range(4))) for i, w in enumerate(hw)) if h > 1 else ()
    beats = [Beat(f"Project the four tokens once, then split the four query and key columns into {h} heads of "
                  f"{dh} columns each.", step=f"d_head = d_k / h = {dh}")]
    for i in range(h):
        say = f"Head {i + 1}: token 1 attends most to token {e['head_top'][i]}, weight {fmt(e['head_top_weight'][i], 3)}."
        if i == 0:
            beats.append(Beat(say, step="each head: its own softmax(QKᵀ/√d_head)"))
        else:
            beats.append(Beat(say, animate=("heatmap", i - 1, i)))
    beats.append(Beat("Each head produces its own weighted values; concatenate them and mix with the output matrix.",
                      step="MHA = concat(head₁ … head_h) W_O"))
    heat = HeatmapView(title="One attention pattern per head", values=_grid(hw[0]), digits=2,
                       row_labels=_labels("t", 4), col_labels=_labels("t", 4), frames=frames, beats=tuple(beats),
                       panel_title="Multi-head attention", evidence=("head_weights",))
    out = MatrixView(title="Multi-head output (4 tokens × 4)", rows=_mat_str(e["output"]),
                     beats=(Beat("The result has the same shape as the input, so blocks can be stacked."),),
                     evidence=("output",))
    return Teaching(
        hook="Why run attention several times side by side instead of once?",
        intuition="Several smaller heads can each form a different pattern, like several readers each tracking "
                  "a different relationship, for the same total width.",
        steps=(Step("Q, K, V split into h column blocks", "Heads work on separate slices of the projections."),
               Step("headᵢ = softmax(QᵢKᵢᵀ/√d_head) Vᵢ", "Each head runs ordinary scaled dot-product attention."),
               Step("output = concat(heads) W_O", "An output projection mixes the heads back together.")),
        visuals=(heat, out),
        takeaway="Multi-head attention splits the width into parallel heads, each with its own weight pattern, then "
                 "recombines them.",
        misconception=("more heads means more computation",
                       "with fixed width, heads only partition it; projection cost is unchanged"),
        result_lines=(f"{h} heads of width {dh}",
                      f"head 1, token 1 → token {e['head_top'][0]} ({fmt(e['head_top_weight'][0], 3)})"),
        practice=(Practice(f"With d_k = 4 and {h} heads, how wide is each head?", str(dh), "Divide d_k by the head count."),),
        application="Every modern transformer uses multi-head (or grouped-query) attention.")


MULTIHEAD = Capability(
    id="ml.transformers.multi_head_attention", domain="ai_ml", category=CAT,
    title="Multi-head attention", summary="Split attention into parallel heads, compare their patterns, recombine.",
    objectives=("Split projections into heads", "Compare per-head attention patterns", "Recombine heads with W_O"),
    topics=("Multihead attention",),
    params=(p_matrix("X", [[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0], [1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]], -2, 2,
                     "Four token vectors (d_model = 4)", shape=(4, 4)),
            p_int("n_heads", 2, 1, 4, "Number of heads (must divide 4)"),
            p_int("seed", 5, 0, 9999, "Seed for the projection weights")),
    examples=({}, {"n_heads": 4, "seed": 2}, {"n_heads": 1},
              {"X": [[2.0, -1.0, 0.0, 1.0], [0.5, 0.5, 1.5, -1.0], [-1.0, 2.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]], "seed": 9}),
    invalid_examples=({"n_heads": 3}, {"n_heads": 8}),
    assumptions=("d_model = d_k = 4", "No causal mask"),
    limitations=(TOY, UNTRAINED, "Production models use 8 to 128 heads, often grouped-query attention"),
    compute=_mh_compute, oracle=_mh_oracle, teach=_mh_teach,
    oracle_method="Explicit loop multi-head attention and per-slice loop attention",
    result_kind="numerical", difficulty="intermediate",
    prerequisites=("ml.transformers.scaled_dot_product_attention",),
    cross_check=lambda p: _divides(p["n_heads"]), visual_family="heatmap")


def _divides(h):
    if 4 % h:
        raise ValueError("n_heads must divide d_k = 4 (choose 1, 2 or 4)")


# ============================================================================ sinusoidal positional encoding


def _pe_compute(p):
    n, d = p["positions"], p["d_model"]
    pe = at.sinusoidal_positional_encoding(n, d)
    gram = pe @ pe.T
    return {"pe": pe, "gram": gram, "norm_sq": float(gram[0][0]), "near_a": float(gram[0][2]),
            "near_b": float(gram[1][3]), "far": float(gram[0][n - 1])}


def _pe_oracle(p, e):
    n, d = p["positions"], p["d_model"]
    exact = [[ref.sinusoid(q, i, d) for i in range(d)] for q in range(n)]
    closed = [[sum(math.cos((a - b) * 10000.0 ** (-i / d)) for i in range(0, d, 2)) for b in range(n)] for a in range(n)]
    toeplitz = all(abs(e["gram"][a][b] - e["gram"][a + 1][b + 1]) < 1e-12 for a in range(n - 1) for b in range(n - 1))
    return [all_close("entries_by_formula", e["pe"], exact, tol=1e-9, method="scalar sin/cos per entry"),
            all_close("dot_depends_on_offset", e["gram"], closed, tol=1e-9,
                      method="closed form Σ cos((p-q)ω_i) from sin a sin b + cos a cos b = cos(a - b)"),
            holds("constant_diagonals", toeplitz, "Gram matrix is Toeplitz (offset only)"),
            close("norm_is_half_width", e["norm_sq"], d / 2, tol=1e-9, method="sin^2 + cos^2 = 1 per pair")]


def _pe_teach(p, e):
    n, d = p["positions"], p["d_model"]
    pe_view = HeatmapView(
        title="Sinusoidal position codes", values=_grid(e["pe"]), digits=2, diverging=True,
        row_labels=tuple(f"p{i}" for i in range(n)), col_labels=tuple(f"f{i + 1}" for i in range(d)), id="pe_heat",
        beats=(Beat(f"Row p is the code added to the token at position p; there are {n} positions and {d} columns.",
                    step="PE[p, 2i] = sin(p·ωᵢ), PE[p, 2i+1] = cos(p·ωᵢ)"),
               Beat("Each column pair is a sine and cosine wave. The first pair turns fastest; later pairs turn ever "
                    "more slowly, like the hands of a clock.", step="ωᵢ = 10000^(−2i/d)"),
               Beat(f"Every row has the same squared length, {fmt(e['norm_sq'])}, so the code marks position without "
                    "inflating any token.", step=f"‖PE[p]‖² = d/2 = {fmt(e['norm_sq'])}")),
        panel_title="Positional encoding", evidence=("pe",))
    gram_view = HeatmapView(
        title="Similarity of position codes", values=_grid(e["gram"]), digits=2,
        row_labels=tuple(f"p{i}" for i in range(n)), col_labels=tuple(f"p{i}" for i in range(n)), id="gram_heat",
        beats=(Beat(f"Dot products between codes depend only on the distance. Positions 0 and 2 give {fmt(e['near_a'], 3)}; "
                    f"positions 1 and 3 give the same {fmt(e['near_b'], 3)}.", step="PE[p]·PE[q] = Σ cos((p − q)ωᵢ)"),
               Beat(f"Far-apart positions 0 and {n - 1} give {fmt(e['far'], 3)}: the diagonals are constant, which is "
                    "what lets attention reason about relative offsets.")),
        panel_title="Offsets, not absolute positions", evidence=("gram",))
    return Teaching(
        hook="Attention treats its inputs as a set: shuffle the words and the weights just shuffle. So how does it know order?",
        intuition="Add a unique wave pattern to every position, like a clock with many hands at different speeds; "
                  "together the hands identify the time.",
        steps=(Step("x_p ← x_p + PE[p]", "The code is added to the token embedding."),
               Step("PE[p, 2i] = sin(p·ωᵢ), PE[p, 2i+1] = cos(p·ωᵢ)", "Pairs of sine and cosine waves at falling frequencies."),
               Step("PE[p]·PE[q] = Σᵢ cos((p − q)ωᵢ)", "Similarity of two codes depends only on their offset.")),
        visuals=(pe_view, gram_view),
        takeaway="Sinusoidal codes give each position a fixed signature whose similarities depend only on relative distance.",
        misconception=("transformers read tokens in order like an RNN",
                       "without position codes attention ignores order; positions must be injected"),
        result_lines=(f"‖PE[p]‖² = {fmt(e['norm_sq'])} for every p", f"PE[0]·PE[2] = PE[1]·PE[3] = {fmt(e['near_a'], 3)}"),
        practice=(Practice("What is PE[1]·PE[3] given PE[0]·PE[2]?", fmt(e["near_b"], 3), "Same offset, same similarity."),),
        application="The original transformer used these codes; many later models use learned or rotary positions instead.")


POS_ENC = Capability(
    id="ml.transformers.sinusoidal_positional_encoding", domain="ai_ml", category=CAT,
    title="Sinusoidal positional encodings", summary="Build sine/cosine position codes and see that similarity depends on offset.",
    objectives=("Explain why attention needs position information", "Construct sinusoidal codes",
                "Show the dot product depends only on the offset"),
    topics=("Positional encodings",),
    params=(p_int("positions", 8, 4, 12, "Number of positions"), p_int("d_model", 6, 2, 12, "Code width (even)")),
    examples=({}, {"positions": 12, "d_model": 4}, {"positions": 6, "d_model": 12}),
    invalid_examples=({"d_model": 5}, {"positions": 40}),
    assumptions=("Base 10000 as in the original transformer",),
    limitations=("Widths up to 12 instead of hundreds or thousands", "Shows the code only, not its effect inside a trained model"),
    compute=_pe_compute, oracle=_pe_oracle, teach=_pe_teach,
    oracle_method="Per-entry sin/cos formula, closed-form cosine sum for every dot product, Toeplitz invariant",
    result_kind="exact", difficulty="introductory", visual_family="heatmap",
    cross_check=lambda p: _even(p["d_model"]))


def _even(d):
    if d % 2:
        raise ValueError("d_model must be even (sine/cosine pairs)")


# ============================================================================ rotary embeddings


def _rope_compute(p):
    q, k, m, n, s = p["q"], p["k"], p["m"], p["n"], p["shift"]
    rq = at.rope([q] * 8, list(range(8)))["output"]
    k_at = at.rope([k, k], [n, n + s])["output"]
    scores = at.rope_relative_scores([q], [k], [(m, n), (m + s, n + s)])
    return {"rotated_q": rq, "k_n": k_at[0], "k_shift": k_at[1], "q_m": rq[m], "q_shift": rq[m + s],
            "score": scores[0]["score"], "score_shift": scores[1]["score"], "offset": n - m,
            "plain_score": float(np.dot(q, k)), "base": 10000.0}


def _rope_oracle(p, e):
    q, k, m, n, s = p["q"], p["k"], p["m"], p["n"], p["shift"]
    rot = [ref.rope_rotate(q, t) for t in range(8)]
    rk = ref.rope_rotate(k, n - m)
    return [all_close("rotation_matrices", e["rotated_q"], rot, tol=1e-9, method="explicit 2x2 rotation per position"),
            close("score_is_relative", e["score"], q[0] * rk[0] + q[1] * rk[1], tol=1e-9,
                  method="<R(m)q, R(n)k> = <q, R(n-m)k>"),
            close("shift_invariant", e["score_shift"], e["score"], tol=1e-9, method="same offset, same score"),
            close("norm_preserved", math.hypot(*e["q_m"]), math.hypot(*q), tol=1e-9, method="rotations preserve length")]


def _rope_teach(p, e):
    q, m, n, s = p["q"], p["m"], p["n"], p["shift"]
    r = max(1.0, math.hypot(*q), math.hypot(*p["k"])) * 1.3
    r = math.ceil(r * 2) / 2
    view = PlotView(
        title="Rotary embedding turns vectors by position", x_range=(-r, r), y_range=(-r, r), equal_aspect=True,
        x_label="feature 1", y_label="feature 2",
        vectors=(MovingVector("q_rot", tuple((float(t), tuple(v)) for t, v in enumerate(e["rotated_q"])), role="primary",
                              label="R(p)q"),),
        segments=(Segment("k_n", (0, 0), tuple(e["k_n"]), role="secondary", label="R(n)k"),
                  Segment("k_shift", (0, 0), tuple(e["k_shift"]), role="tertiary", label="R(n+s)k")),
        beats=(Beat(f"At position 0 the query {_vec(q)} is not rotated. Each later position turns it by one more radian here.",
                    step="R(p): rotate by angle p·θ"),
               Beat(f"Move the query to position {m}.", animate=("q_rot", 0, m) if m > 0 else None),
               Beat(f"The key sits at position {n}, rotated the same way. Their dot product is {fmt(e['score'], 4)}.",
                    show=("k_n",), step=f"⟨R(m)q, R(n)k⟩ = {fmt(e['score'], 4)}"),
               Beat(f"Shift both by {s} positions: both arrows turn by the same extra angle.", show=("k_shift",),
                    animate=("q_rot", m, m + s)),
               Beat(f"The angle between them is unchanged, so the score is still {fmt(e['score_shift'], 4)}: it depends only "
                    f"on the offset, {e['offset']}.", step="score depends on n − m only")),
        panel_title="RoPE", evidence=("rotated_q", "score", "score_shift"))
    return Teaching(
        hook="Can a model know how far apart two words are without ever storing their absolute positions?",
        intuition="Spin every query and key by an angle proportional to its position; the angle between two spun "
                  "arrows depends only on how far apart they are.",
        steps=(Step("RoPE(x, p) = R(p·θ) x on each feature pair", "Each feature pair is rotated by a position-dependent angle."),
               Step("⟨R(m)q, R(n)k⟩ = ⟨q, R(n − m)k⟩", "Rotations cancel except for the difference."),
               Step("so scores depend on n − m", "Attention scores become relative-position aware.")),
        visuals=(view,),
        takeaway="Rotary embeddings encode position as rotation, making attention scores depend on relative offset.",
        misconception=("RoPE adds a position vector to the token",
                       "it multiplies, rotating queries and keys; nothing is added and lengths are preserved"),
        result_lines=(f"score at ({m}, {n}) = {fmt(e['score'], 4)}", f"score at ({m + s}, {n + s}) = {fmt(e['score_shift'], 4)}"),
        practice=(Practice(f"If both positions shift by {s}, what is the new score?", fmt(e["score_shift"], 4),
                           "Only the offset matters."),),
        formal_note="With d features, pair i rotates at frequency 10000^(−2i/d); this lesson uses one pair, so θ is 1 radian.",
        application="RoPE is the position scheme in many open LLMs, and its frequencies are rescaled to extend context length.")


ROPE = Capability(
    id="ml.transformers.rotary_positional_embeddings", domain="ai_ml", category=CAT,
    title="Rotary positional embeddings (RoPE)", summary="Rotate a query and key by position and show the score depends only on the offset.",
    objectives=("Apply a position-dependent rotation", "Show RoPE scores depend only on relative offset"),
    topics=("Rotary positional embeddings",),
    params=(p_vector("q", [1.5, 0.5], -2, 2, 2, 2, "Query feature pair"), p_vector("k", [1.0, 1.0], -2, 2, 2, 2, "Key feature pair"),
            p_int("m", 1, 0, 6, "Query position"), p_int("n", 3, 0, 6, "Key position"),
            p_int("shift", 2, 1, 5, "Shift applied to both positions")),
    examples=({}, {"q": [0.0, 1.8], "k": [1.5, -0.5], "m": 0, "n": 2, "shift": 3},
              {"q": [-1.0, 1.0], "k": [2.0, 0.0], "m": 4, "n": 1, "shift": 1}),
    invalid_examples=({"m": 6, "shift": 5}, {"q": [1.0, 2.0, 3.0]}),
    assumptions=("One feature pair (d = 2) so θ = 1 radian per position",),
    limitations=("Production models rotate d/2 pairs at different frequencies", "Shows one query-key pair, not a trained model"),
    compute=_rope_compute, oracle=_rope_oracle, teach=_rope_teach,
    oracle_method="Explicit 2x2 rotation matrices; relative-offset identity; norm preservation",
    result_kind="exact", difficulty="intermediate",
    prerequisites=("ml.transformers.sinusoidal_positional_encoding",),
    cross_check=lambda p: _rope_bounds(p), visual_family="vector_plot")


def _rope_bounds(p):
    if p["m"] + p["shift"] > 7 or p["n"] + p["shift"] > 7:
        raise ValueError("positions after the shift must stay within 0..7")


# ============================================================================ transformer block


def _block_params(seed):
    return at.init_transformer_params(4, 8, seed)


def _block_compute(p):
    b = at.transformer_block(p["X"], _block_params(p["seed"]), 1, causal=p["block"] == "decoder")
    return {"input": b["input"], "ln1": b["ln1"]["output"], "ln1_mean": b["ln1"]["mean"], "ln1_var": b["ln1"]["variance"],
            "attention_weights": b["attention"]["heads"][0]["weights"], "attention_out": b["attention"]["output"],
            "residual_1": b["residual_1"], "ln2": b["ln2"]["output"], "ffn_pre": b["ffn"]["pre_activation"],
            "ffn_act": b["ffn"]["activation"], "ffn_out": b["ffn"]["output"], "output": b["output"],
            "input_norm": float(np.linalg.norm(b["input"][0])), "output_norm": float(np.linalg.norm(b["output"][0]))}


def _block_oracle(p, e):
    pr = _block_params(p["seed"])
    a = pr["attn"]
    causal = p["block"] == "decoder"
    x = np.asarray(p["X"], dtype=float)
    out = [all_close("layer_norm_loops", e["ln1"], ref.loop_layer_norm(x), tol=1e-9, method="explicit mean/variance loops"),
           all_close("attention_by_loops", e["attention_out"],
                     ref.loop_multihead(e["ln1"], a["w_q"], a["w_k"], a["w_v"], a["w_o"], 1, causal), tol=1e-9,
                     method="loop attention on the normalized stream"),
           all_close("residual_1", np.asarray(e["residual_1"]) - x - np.asarray(e["attention_out"]), np.zeros((3, 4)),
                     tol=1e-9, method="h - x - A = 0"),
           all_close("gelu_exact_row", e["ffn_act"][0], [ref.exact_gelu(v) for v in e["ffn_pre"][0]], tol=1e-9,
                     method="SymPy erf"),
           all_close("residual_2", np.asarray(e["output"]) - np.asarray(e["residual_1"]) - np.asarray(e["ffn_out"]),
                     np.zeros((3, 4)), tol=1e-9, method="y - h - F = 0")]
    if causal:
        w = e["attention_weights"]
        out.append(holds("causal", all(w[i][j] == 0 for i in range(3) for j in range(i + 1, 3)), "no future weight"))
    return out


def _block_teach(p, e):
    dec = p["block"] == "decoder"
    stages = (e["input"], e["ln1"], e["attention_out"], e["residual_1"], e["ln2"], e["ffn_out"], e["output"])
    frames = tuple((float(i), _flat(s), ()) for i, s in enumerate(stages))
    heat = HeatmapView(
        title=("Decoder-only block" if dec else "Encoder block") + ": the residual stream", values=_grid(e["output"]),
        digits=2, diverging=True, row_labels=_labels("t", 3), col_labels=_labels("d", 4), frames=frames,
        beats=(Beat("Each row is one token's vector travelling up the residual stream."),
               Beat(f"Layer norm rescales every row to mean 0 and variance 1. Token 1 had mean {fmt(e['ln1_mean'][0], 3)} "
                    f"and variance {fmt(e['ln1_var'][0], 3)}.", animate=("heatmap", 0, 1), step="LN(x) = (x − μ)/σ · γ + β"),
               Beat("Self-attention mixes information across tokens" +
                    (", with a causal mask so no token sees the future." if dec else ", in both directions."),
                    animate=("heatmap", 1, 2), step="A = Attn(LN(x))" + (" causal" if dec else "")),
               Beat("The residual pathway adds this update onto the original vectors instead of replacing them.",
                    animate=("heatmap", 2, 3), step="h = x + A"),
               Beat("Normalize again before the feedforward network.", animate=("heatmap", 3, 4), step="LN(h)"),
               Beat("The feedforward network acts on each token separately: expand, apply GELU, project back.",
                    animate=("heatmap", 4, 5), step="F = W₂·GELU(W₁·LN(h) + b₁) + b₂"),
               Beat(f"Add again. Token 1's vector length went from {fmt(e['input_norm'], 3)} to "
                    f"{fmt(e['output_norm'], 3)}; both sublayers only wrote updates into the stream.",
                    animate=("heatmap", 5, 6), step="y = h + F")),
        panel_title="Pre-LN transformer block", evidence=("input", "ln1", "attention_out", "residual_1", "ffn_out", "output"))
    diagram = NetworkView(
        title="Block wiring", conceptual=True,
        nodes=((-2.6, 0.0), (-1.7, 1.2), (-0.8, 1.2), (0.0, 0.0), (0.8, 1.2), (1.7, 1.2), (2.4, 0.0), (2.9, -1.2)),
        labels=("x", "LayerNorm", "Self-attn" + (" (causal)" if dec else ""), "add", "LayerNorm", "FFN", "add", "y"),
        edges=((0, 1), (1, 2), (2, 3), (0, 3), (3, 4), (4, 5), (5, 6), (3, 6), (6, 7)),
        beats=(Beat("Two sublayers, each wrapped as normalize, transform, add. The straight edges are the residual "
                    "pathways that let gradients flow through deep stacks."),
               Beat("A decoder-only model stacks causal blocks like this; an encoder-decoder decoder also inserts "
                    "a cross-attention sublayer between them." if dec else
                    "An encoder stacks unmasked blocks like this; every token sees every other token.")))
    return Teaching(
        hook="Large language models stack dozens of identical blocks. What does one block actually do to a vector?",
        intuition="Think of the residual stream as a shared notebook: attention writes notes gathered from other tokens, "
                  "the feedforward net writes notes computed per token, and nothing is erased.",
        steps=(Step("h = x + Attn(LN(x))", "First sublayer: normalize, attend, add."),
               Step("y = h + FFN(LN(h))", "Second sublayer: normalize, feedforward, add."),
               Step("encoder: no mask; decoder-only: causal mask", "The mask is the only difference here.")),
        visuals=(heat, diagram),
        takeaway="A transformer block is two residual updates, attention then feedforward, each preceded by layer normalization.",
        misconception=("each layer replaces the token's representation",
                       "residual connections add updates; the original signal is carried forward unchanged"),
        result_lines=(f"token 1 norm: {fmt(e['input_norm'], 3)} → {fmt(e['output_norm'], 3)}",
                      "verified: h = x + A, y = h + F, LN rows have mean 0"),
        practice=(Practice("What is token 1's mean after the first layer norm?", "0",
                           f"Layer norm subtracts the row mean, {fmt(e['ln1_mean'][0], 3)}."),),
        application="GPT-style decoders, BERT-style encoders and vision transformers all repeat this block.")


BLOCK = Capability(
    id="ml.transformers.transformer_block", domain="ai_ml", category=CAT,
    title="Inside a transformer block",
    summary="Follow three token vectors through layer norm, attention, residual adds and the feedforward network.",
    objectives=("Trace the residual stream through a block", "Apply layer normalization", "Explain the feedforward sublayer",
                "Contrast encoder and decoder-only blocks"),
    topics=("Encoder architecture", "Decoder architecture", "Feedforward blocks", "Residual pathways",
            "Layer normalization (transformers)"),
    params=(p_matrix("X", [[1.0, 0.0, 2.0, -1.0], [0.5, 1.5, 0.0, 1.0], [-1.0, 1.0, 1.0, 0.0]], -2, 2,
                     "Three token vectors (d_model = 4)", shape=(3, 4)),
            p_choice("block", "decoder", ("encoder", "decoder"), "Encoder (bidirectional) or decoder-only (causal)"),
            p_int("seed", 4, 0, 9999, "Seed for the block weights")),
    examples=({}, {"block": "encoder"},
              {"X": [[0.0, 2.0, -1.0, 1.0], [1.0, 1.0, 1.0, -2.0], [2.0, -1.0, 0.5, 0.5]], "seed": 12}),
    invalid_examples=({"block": "bidirectional"}, {"X": [[1.0, 0.0, 2.0], [0.5, 1.5, 0.0], [-1.0, 1.0, 1.0]]}),
    assumptions=("Pre-LN block, d_model = 4, FFN width 8, one head", "γ = 1 and β = 0 in layer norm"),
    limitations=(TOY, UNTRAINED, "One block, not a stack; no dropout",
                 "The encoder-decoder cross-attention sublayer is covered in the cross-attention lesson"),
    compute=_block_compute, oracle=_block_oracle, teach=_block_teach,
    oracle_method="Loop layer norm, loop attention, exact SymPy GELU, residual reconstruction identities",
    result_kind="numerical", difficulty="intermediate",
    prerequisites=("ml.transformers.scaled_dot_product_attention",), visual_family="heatmap")

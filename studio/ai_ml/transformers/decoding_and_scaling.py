"""Next-token distribution, temperature/top-p sampling, KV cache complexity, and MoE."""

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
from studio.advanced.visuals import BarsView, Beat, HeatmapView, TableView
from studio.mathcore._util import rng
from studio.mathcore.ml import attention as at
from studio.mathcore.ml import text as tx
from studio.mathcore.reference import ml_seq_ref as ref
from studio.ai_ml.transformers.common import (
    CAT,
    TOY,
    UNTRAINED,
    _grid,
    _flat,
    _labels,
)


# ============================================================================ next-token prediction


VOCAB = ("the", "cat", "sat", "on", "mat", "down")


def _ntp_compute(p):
    ids = p["token_ids"]
    g = rng(p["seed"])
    emb = g.normal(0, 1, (len(VOCAB), 4))
    w_vocab = g.normal(0, 0.5, (4, len(VOCAB)))
    inp, tgt = ids[:-1], ids[1:]
    x = emb[inp] + at.sinusoidal_positional_encoding(len(inp), 4)
    hidden = at.transformer_block(x, at.init_transformer_params(4, 8, p["seed"]), 1, causal=True)["output"]
    head = at.next_token_head(hidden, w_vocab, tgt)
    tp = [float(head["probabilities"][i][t]) for i, t in enumerate(tgt)]
    return {"input_words": [VOCAB[i] for i in inp], "target_words": [VOCAB[i] for i in tgt], "targets": list(tgt),
            "logits": head["logits"], "probabilities": head["probabilities"], "target_probs": tp,
            "token_losses": head["token_losses"], "loss": head["loss"], "perplexity": head["perplexity"],
            "grad_logits": head["grad_logits"], "ln_vocab": math.log(len(VOCAB)),
            "predicted": [VOCAB[i] for i in head["predicted"]]}


def _ntp_oracle(p, e):
    tgt = e["targets"]
    n = len(tgt)
    probs = [ref.exact_softmax(row) for row in e["logits"]]

    def mean_ce(z):
        tot = 0.0
        for i, t in enumerate(tgt):
            m = max(z[i])
            tot += m + math.log(sum(math.exp(v - m) for v in z[i])) - z[i][t]
        return tot / n

    loss = -sum(math.log(probs[i][t]) for i, t in enumerate(tgt)) / n
    return [all_close("softmax_exact", e["probabilities"], probs, tol=1e-9, method="SymPy exact exponentials"),
            close("loss_mean_neg_log", e["loss"], loss, tol=1e-9, method="mean -log p(target)"),
            close("perplexity", e["perplexity"], math.exp(loss), tol=1e-9, method="exp(mean loss)"),
            all_close("grad_finite_difference", e["grad_logits"], ref.central_difference(mean_ce, e["logits"]), tol=1e-6,
                      method="central differences of the cross-entropy"),
            all_close("grad_rows_sum_zero", np.asarray(e["grad_logits"]).sum(axis=1), np.zeros(n), tol=1e-9,
                      method="p - onehot sums to 0")]


def _ntp_teach(p, e):
    n, V = len(e["targets"]), len(VOCAB)
    hi = tuple(i * V + t for i, t in enumerate(e["targets"]))
    w0, t0 = e["input_words"][0], e["target_words"][0]
    heat = HeatmapView(
        title="Next-word probabilities at every position", values=_grid(e["probabilities"]), digits=2,
        row_labels=tuple(f"after '{w}'" for w in e["input_words"]), col_labels=VOCAB,
        frames=((0.0, _flat(e["logits"]), ()), (1.0, _flat(e["probabilities"]), hi)),
        beats=(Beat("At every position the model predicts the next word from everything up to there; the target is "
                    "simply the sequence shifted by one.", step="targetₜ = tokenₜ₊₁"),
               Beat(f"Softmax turns each row of logits into a distribution over the {V} words. Highlighted cells are "
                    "the true next words.", animate=("heatmap", 0, 1), step="p = softmax(h·W_vocab)"),
               Beat(f"After '{w0}' the true next word '{t0}' gets probability {fmt(e['target_probs'][0], 3)}, so its "
                    f"loss is minus the log of that, {fmt(e['token_losses'][0], 3)}.", step="ℓₜ = −ln p(targetₜ)")),
        panel_title="Next-token prediction", evidence=("probabilities", "target_probs"))
    bars = BarsView(
        title="Loss at each position", values=tuple(float(v) for v in e["token_losses"]),
        labels=tuple(f"→ {w}" for w in e["target_words"]),
        beats=(Beat(f"Averaging over the {n} positions gives the training loss, {fmt(e['loss'], 3)}. This untrained toy "
                    f"sits near the guessing level, ln {V}, which is {fmt(e['ln_vocab'], 3)}.", step=f"L = mean ℓₜ = {fmt(e['loss'], 3)}"),
               Beat(f"Training lowers this loss. Its gradient with respect to each logit is p minus one-hot, divided by "
                    f"{n}: push the target up, push the rest down.", step="∂L/∂z = (p − onehot)/T"),
               Beat("The causal mask lets all positions be trained in one parallel pass, called teacher forcing.")),
        panel_title="Cross-entropy training signal", evidence=("token_losses", "loss"))
    return Teaching(
        hook="A chatbot writes one word at a time. What exactly is it trained to do?",
        intuition="Cover the rest of the sentence and guess the next word; the loss is how surprised the model was by "
                  "the word that actually came next.",
        steps=(Step("p(·|tokens ≤ t) = softmax(hₜ W_vocab)", "Final hidden states become a distribution over the vocabulary."),
               Step("L = −(1/T) Σₜ ln p(tokenₜ₊₁ | tokens ≤ t)", "Training minimizes the average surprise, the cross-entropy."),
               Step("∂L/∂zₜ = (pₜ − onehotₜ)/T", "The gradient that backpropagation starts from.")),
        visuals=(heat, bars),
        takeaway="Language-model training is next-token classification at every position, scored by cross-entropy.",
        misconception=("the model is trained to produce whole answers",
                       "it only predicts each next token; longer behaviour emerges by repeating"),
        result_lines=(f"mean loss = {fmt(e['loss'], 3)}, perplexity = {fmt(e['perplexity'], 3)}",
                      f"guessing level ln {V} = {fmt(e['ln_vocab'], 3)}"),
        practice=(Practice(f"What is the loss for predicting '{t0}' after '{w0}'?", fmt(e["token_losses"][0], 3),
                           f"Minus the natural log of {fmt(e['target_probs'][0], 3)}."),
                  Practice("What is the perplexity?", fmt(e["perplexity"], 3), "The exponential of the mean loss.")),
        application="Pretraining every GPT-style model minimizes exactly this loss over trillions of tokens.")


NEXT_TOKEN = Capability(
    id="ml.transformers.next_token_prediction", domain="ai_ml", category=CAT,
    title="Next-token prediction and the training loss",
    summary="Shift a sentence by one, score each next word with softmax, and compute cross-entropy and its gradient.",
    objectives=("Form shifted next-token targets", "Compute per-position cross-entropy and perplexity",
                "State the logit gradient p − onehot"),
    topics=("Next-token prediction", "Transformer training"),
    params=(p_int_vector("token_ids", [0, 1, 2, 3, 0, 4], 0, 5, 3, 7,
                         "Sentence as word ids into (the, cat, sat, on, mat, down)"),
            p_int("seed", 1, 0, 9999, "Seed for the toy embeddings and weights")),
    examples=({}, {"token_ids": [1, 2, 5], "seed": 3}, {"token_ids": [0, 4, 2, 3, 0, 1, 5], "seed": 8}),
    invalid_examples=({"token_ids": [0, 9, 2]}, {"token_ids": [1, 2]}),
    assumptions=("Vocabulary of 6 words; one causal block of width 4",),
    limitations=(TOY, UNTRAINED, "Shows the loss and its output-layer gradient, not a full optimizer run",
                 "Production vocabularies have tens of thousands of subword tokens"),
    compute=_ntp_compute, oracle=_ntp_oracle, teach=_ntp_teach,
    oracle_method="Exact SymPy softmax, mean −log p, exp for perplexity, central-difference gradient",
    result_kind="numerical", difficulty="intermediate",
    prerequisites=("ml.transformers.transformer_block",), visual_family="heatmap")


# ============================================================================ sampling & decoding


SAMPLE_WORDS = ("cat", "dog", "bird", "fish", "tree", "star")


def _samp_compute(p):
    logits = np.asarray(p["logits"], dtype=float)
    plain = tx.filter_distribution(logits, temperature=1.0)
    temp = tx.filter_distribution(logits, temperature=p["temperature"])
    topk = tx.filter_distribution(logits, temperature=p["temperature"], top_k=p["top_k"])
    topp = tx.filter_distribution(logits, temperature=p["temperature"], top_p=p["top_p"])
    both = tx.filter_distribution(logits, temperature=p["temperature"], top_k=p["top_k"], top_p=p["top_p"])
    return {"logits": logits, "plain": plain["filtered"], "temp": temp["filtered"],
            "topk": topk["filtered"], "topp": topp["filtered"], "both": both["filtered"],
            "kept_k": topk["kept"], "kept_p": topp["kept"], "kept_both": both["kept"],
            "n_kept_k": len(topk["kept"]), "n_kept_p": len(topp["kept"]),
            "top_word": SAMPLE_WORDS[int(np.argmax(plain["filtered"]))],
            "top_plain": float(np.max(plain["filtered"])),
            "top_temp": float(np.max(temp["filtered"])),
            "top_both": float(np.max(both["filtered"]))}


def _samp_oracle(p, e):
    logits, T = p["logits"], p["temperature"]
    ex_plain = ref.exact_softmax(logits, 1)
    ex_temp = ref.exact_softmax(logits, T)
    order = sorted(range(len(logits)), key=lambda i: (-ex_temp[i], i))
    pre_mass_p = sum(ex_temp[i] for i in e["kept_p"])
    return [all_close("plain_softmax_exact", e["plain"], ex_plain, tol=1e-9, method="SymPy exact exponentials"),
            all_close("temp_softmax_exact", e["temp"], ex_temp, tol=1e-9, method="SymPy softmax(z/T)"),
            holds("topk_count", e["n_kept_k"] == p["top_k"] and set(e["kept_k"]) == set(order[:p["top_k"]]),
                  f"kept {e['n_kept_k']} top tokens", "sorted logits"),
            holds("topp_mass_reached", pre_mass_p >= p["top_p"] - 1e-9,
                  f"cumulative pre-truncation mass {pre_mass_p:.4f} >= {p['top_p']}", "nucleus threshold"),
            close("filtered_sums_to_one", sum(e["both"]), 1.0, tol=1e-9, method="renormalized probabilities sum to 1")]


def _samp_teach(p, e):
    frames = ((0.0, tuple(e["plain"]), ()),
              (1.0, tuple(e["temp"]), ()),
              (2.0, tuple(e["topk"]), tuple(e["kept_k"])),
              (3.0, tuple(e["topp"]), tuple(e["kept_p"])))
    bars = BarsView(
        title="Next-token probabilities under decoding filters",
        values=tuple(e["plain"]), labels=SAMPLE_WORDS, frames=frames, normalized=True,
        beats=(Beat(f"Start from raw softmax over six words: '{e['top_word']}' leads at {fmt(e['top_plain'], 3)}.",
                    step="T = 1: raw softmax"),
               Beat(f"Divide logits by temperature {fmt(p['temperature'])}; the top probability becomes {fmt(e['top_temp'], 3)}.",
                    animate=("bars", 0, 1), step=f"T = {fmt(p['temperature'])}: softmax(z/T)"),
               Beat(f"Top-k keeps only the {p['top_k']} highest tokens and renormalizes.",
                    animate=("bars", 1, 2), step=f"top-k = {p['top_k']} tokens"),
               Beat(f"Top-p keeps the smallest nucleus reaching {fmt(p['top_p'], 2)} mass: here {e['n_kept_p']} tokens.",
                    animate=("bars", 2, 3), step=f"top-p = {fmt(p['top_p'], 2)} ({e['n_kept_p']} kept)")),
        panel_title="Decoding filters", evidence=("plain", "temp", "topk", "topp"))
    rows = tuple((w, fmt(p["logits"][i], 2), fmt(e["plain"][i], 3), fmt(e["temp"][i], 3), fmt(e["both"][i], 3))
                 for i, w in enumerate(SAMPLE_WORDS))
    table = TableView(
        title="Combined filter effect", headers=("word", "logit", "T=1", f"T={fmt(p['temperature'])}", "filtered"), rows=rows,
        beats=(Beat(f"Combining temperature, top-k and top-p gives '{e['top_word']}' probability {fmt(e['top_both'], 3)}."),),
        evidence=("both",))
    return Teaching(
        hook="If a language model always picks the single likeliest word, it repeats itself. How do we add controlled variety?",
        intuition="Temperature reshapes the peaks and tails; top-k and top-p clip away the unlikely tail so wild choices cannot slip through.",
        steps=(Step("p = softmax(z / T)", "Low T sharpens peaks; high T flattens the distribution."),
               Step("top-k: keep the k likeliest tokens, renormalize", "Hard count cutoff on the tail."),
               Step("top-p: keep smallest prefix with sum p >= top_p", "Dynamic nucleus adapts to confidence.")),
        visuals=(bars, table),
        takeaway="Temperature scales confidence, while top-k and top-p truncate the tail before sampling.",
        misconception=("temperature changes which token is ranked first",
                       "positive temperature preserves logit order; it only scales the gaps"),
        result_lines=(f"top word '{e['top_word']}': {fmt(e['top_plain'], 3)} → {fmt(e['top_both'], 3)}",
                      f"nucleus size at p={fmt(p['top_p'], 2)}: {e['n_kept_p']} tokens"),
        practice=(Practice(f"With temperature {fmt(p['temperature'])}, what is the probability of '{e['top_word']}' before truncation?",
                           fmt(e["top_temp"], 3), "Apply softmax to logits divided by T."),),
        application="Chat APIs expose temperature, top_k and top_p to trade determinism against creativity.")


SAMPLING_DECODING = Capability(
    id="ml.transformers.sampling_decoding", domain="ai_ml", category=CAT,
    title="Temperature, top-k and top-p sampling",
    summary="Reshape next-token probabilities with temperature and truncate the tail with top-k and top-p.",
    objectives=("Scale logits by temperature", "Truncate with top-k and top-p nucleus filtering", "Renormalize filtered probabilities"),
    topics=("Temperature", "Top-k sampling", "Top-p sampling"),
    params=(p_vector("logits", [3.0, 2.2, 1.4, 0.5, -0.4, -1.5], -6, 6, 6, 6, "Six candidate token logits"),
            p_float("temperature", 0.7, 0.2, 2.5, "Sampling temperature T"),
            p_int("top_k", 3, 1, 6, "Top-k cutoff"),
            p_float("top_p", 0.85, 0.3, 1.0, "Nucleus cumulative probability p")),
    examples=({},
              {"logits": [2.0, 1.9, 1.8, 0.0, -1.0, -2.0], "temperature": 1.5, "top_k": 4, "top_p": 0.9},
              {"logits": [4.0, 1.0, 0.5, 0.2, -1.0, -2.0], "temperature": 0.5, "top_k": 2, "top_p": 0.8}),
    invalid_examples=({"temperature": 0.0}, {"top_k": 9}, {"top_p": 1.2}),
    assumptions=("Fixed 6-word vocabulary", "Positive finite temperature"),
    limitations=(TOY, "Shows the probability filter; random drawing uses a seeded generator"),
    compute=_samp_compute, oracle=_samp_oracle, teach=_samp_teach,
    oracle_method="Exact SymPy softmax(z/T), sorted top-k set, cumulative nucleus mass and sum-to-1 invariant",
    result_kind="exact", difficulty="introductory",
    prerequisites=("ml.transformers.next_token_prediction",), visual_family="bars")


# ============================================================================ KV cache, context windows & complexity


def _kv_compute(p):
    X = np.asarray(p["X"], dtype=float)
    n, d = X.shape
    params = at.init_attention_params(d, p["seed"])
    kv = at.kv_cache_decode(X, params, n_heads=1)
    comp_cur = at.attention_complexity(n, d, n_heads=1, n_layers=1)
    comp_long = at.attention_complexity(p["long_n"], 64, n_heads=4, n_layers=1)
    comp_double = at.attention_complexity(2 * p["long_n"], 64, n_heads=4, n_layers=1)
    toks = [f"t{i}" for i in range(1, 13)]
    trunc = at.truncate_context(toks, p["window"], strategy=p["strategy"], keep_first=1)
    return {"incremental": kv["incremental_output"], "full": kv["full_output"],
            "max_diff": kv["max_abs_difference"],
            "cached_flops": [s["flops_cached"] for s in kv["steps"]],
            "recompute_flops": [s["flops_recompute"] for s in kv["steps"]],
            "total_cached": kv["total_flops_cached"], "total_recompute": kv["total_flops_recompute"],
            "speedup": kv["total_flops_recompute"] / kv["total_flops_cached"],
            "cache_floats": kv["cache_floats"],
            "n_tokens": n, "long_n": p["long_n"], "double_n": 2 * p["long_n"],
            "long_quad_pct": 100.0 * comp_long["quadratic_fraction"],
            "double_ratio": comp_double["score_flops"] / comp_long["score_flops"],
            "attn_mem_kib": comp_double["attention_matrix_bytes"] / 1024.0,
            "cur_flops": comp_cur["total_flops"],
            "kept_tokens": trunc["kept"], "dropped_tokens": trunc["dropped"],
            "n_kept": len(trunc["kept"]), "n_dropped": len(trunc["dropped"])}


def _kv_oracle(p, e):
    X = np.asarray(p["X"], dtype=float)
    n, d = X.shape
    params = at.init_attention_params(d, p["seed"])
    ref_out = ref.recompute_prefix_outputs(X, params["w_q"], params["w_k"], params["w_v"], params["w_o"], 1)
    score_ratio = (2 * p["long_n"]) ** 2 / (p["long_n"] ** 2)
    return [all_close("incremental_matches_prefix_recompute", e["incremental"], ref_out, tol=1e-9,
                      method="independent full prefix recomputation per step"),
            close("max_diff_near_zero", e["max_diff"], 0.0, tol=1e-9, method="cached equals full causal"),
            holds("kv_saves_work", e["total_cached"] < e["total_recompute"],
                  f"cached {e['total_cached']} < recompute {e['total_recompute']} FLOPs", "FLOP comparison"),
            close("quadratic_scaling_4x", e["double_ratio"], score_ratio, tol=1e-9,
                  method="doubling n quadruples n^2 attention FLOPs"),
            holds("window_size_respected", e["n_kept"] == min(12, p["window"]) and e["n_kept"] + e["n_dropped"] == 12,
                  f"kept {e['n_kept']}, dropped {e['n_dropped']} of 12 tokens", "window partition")]


def _kv_teach(p, e):
    n = e["n_tokens"]
    labels = tuple(f"step {i + 1}" for i in range(n))
    bars = BarsView(
        title="Decoding cost per token: full recompute vs KV cache",
        values=tuple(float(v) for v in e["recompute_flops"]), labels=labels,
        frames=((0.0, tuple(float(v) for v in e["recompute_flops"]), ()),
                (1.0, tuple(float(v) for v in e["cached_flops"]), ())),
        beats=(Beat(f"Generating {n} tokens by recomputing all past keys and values every step costs {e['total_recompute']} FLOPs.",
                    step="without cache: O(n^3) total over n steps"),
               Beat(f"Caching past K and V drops total work to {e['total_cached']} FLOPs, a {fmt(e['speedup'], 3)}x speedup.",
                    animate=("bars", 0, 1), step=f"KV cache: {fmt(e['speedup'], 3)}x fewer FLOPs"),
               Beat(f"The cached outputs match full recomputation to {fmt(e['max_diff'], 2)}; nothing is approximated.",
                    step=f"cache holds {e['cache_floats']} floats")),
        panel_title="KV caching", evidence=("recompute_flops", "cached_flops", "speedup"))
    table = TableView(
        title="Context windows and quadratic scaling",
        headers=("quantity", "value"),
        rows=(("attention share at n=" + str(p["long_n"]), f"{fmt(e['long_quad_pct'], 3)}%"),
              ("doubling n -> score FLOPs", f"{fmt(e['double_ratio'], 2)}x"),
              ("window kept / dropped (of 12)", f"{e['n_kept']} / {e['n_dropped']}"),
              ("strategy", p["strategy"])),
        beats=(Beat(f"At context length {p['long_n']}, quadratic QK^T and weight-sum terms take {fmt(e['long_quad_pct'], 3)}% of attention FLOPs.",
                    step="attention FLOPs = 4 n^2 d + 8 n d^2"),
               Beat(f"Doubling the context multiplies score FLOPs by {fmt(e['double_ratio'], 2)}.",
                    step="cost grows as n^2"),
               Beat(f"When a 12-token prompt exceeds window {p['window']}, {p['strategy']} keeps {e['n_kept']} tokens and drops {e['n_dropped']}.",
                    step=f"kept: {' '.join(e['kept_tokens'][:4])}...")),
        panel_title="Context limits", evidence=("long_quad_pct", "double_ratio", "n_kept"))
    return Teaching(
        hook="Writing a long reply one word at a time: why doesn't a chatbot re-read the entire prompt from scratch for every word?",
        intuition="Past tokens never change in causal attention, so store their K and V vectors once in a cache and only project the new token.",
        steps=(Step("step t: project only x_t, append k_t and v_t to cache", "Avoids re-projecting 1..t-1."),
               Step("attention cost per layer: 4 n^2 d + 8 n d^2", "The n^2 term dominates long contexts."),
               Step("context window W: truncate excess tokens", "Keep recent tokens or an initial sink token.")),
        visuals=(bars, table),
        takeaway="KV caching makes autoregressive decoding linear per step instead of quadratic, while context windows bound the n^2 attention cost.",
        misconception=("KV caching is a lossy approximation",
                       "under causal masking it gives identical outputs, trading memory for FLOPs"),
        result_lines=(f"KV cache speedup: {fmt(e['speedup'], 3)}x ({e['total_cached']} vs {e['total_recompute']} FLOPs)",
                      f"doubling n={p['long_n']} multiplies score FLOPs by {fmt(e['double_ratio'], 2)}x"),
        practice=(Practice(f"When context length doubles from {p['long_n']} to {e['double_n']}, by what factor do QK^T FLOPs grow?",
                           fmt(e["double_ratio"], 2), "Attention scores scale quadratically with n."),),
        application="Every LLM inference engine (vLLM, TensorRT-LLM) relies on KV caching and paged memory.")


KV_CACHE_COMPLEXITY = Capability(
    id="ml.transformers.kv_cache_and_complexity", domain="ai_ml", category=CAT,
    title="KV caching, complexity and context windows",
    summary="Reuse past keys and values during decoding, measure O(n^2) scaling, and truncate over-long prompts.",
    objectives=("Compare cached vs uncached decoding FLOPs", "Identify quadratic O(n^2) attention scaling",
                "Apply context window truncation strategies"),
    topics=("KV caching", "Context windows", "Attention computational complexity"),
    params=(p_matrix("X", [[1.0, 0.0, 1.0, -0.5], [0.5, 1.0, 0.0, 0.5], [-0.5, 1.0, 1.0, 0.0],
                           [1.0, -0.5, 0.5, 1.0], [0.0, 1.0, -1.0, 0.5], [0.5, 0.5, 0.5, 0.5]], -2, 2,
                     "Six decoder tokens (d_model = 4)", shape=(6, 4)),
            p_int("long_n", 512, 64, 4096, "Context length for FLOP scaling"),
            p_int("window", 6, 3, 10, "Context window size (out of 12 tokens)"),
            p_choice("strategy", "keep_last", ("keep_last", "keep_first", "sink"), "Truncation strategy"),
            p_int("seed", 3, 0, 9999, "Projection seed")),
    examples=({},
              {"long_n": 1024, "window": 5, "strategy": "sink", "seed": 8},
              {"long_n": 256, "window": 8, "strategy": "keep_first", "seed": 1}),
    invalid_examples=({"window": 20}, {"strategy": "random"}),
    assumptions=("Single-head causal attention of width 4 for the KV trace", "Multiply-add counted as 2 FLOPs"),
    limitations=(TOY, UNTRAINED, "FLOP counts exclude softmax and FFN layers"),
    compute=_kv_compute, oracle=_kv_oracle, teach=_kv_teach,
    oracle_method="Independent prefix recomputation per step, closed-form FLOP scaling, token partition count",
    result_kind="exact", difficulty="intermediate",
    prerequisites=("ml.transformers.scaled_dot_product_attention",), visual_family="bars")


# ============================================================================ Mixture of Experts


def _moe_compute(p):
    X = np.asarray(p["X"], dtype=float)
    params = at.init_moe_params(4, 6, p["n_experts"], p["seed"])
    r = at.mixture_of_experts(X, params, top_k=p["top_k"])
    t0_experts = [x["expert"] for x in r["routes"][0]["experts"]]
    t0_weights = [x["weight"] for x in r["routes"][0]["experts"]]
    return {"gate_logits": r["gate_logits"], "gate_probs": r["gate_probabilities"],
            "load": r["load"], "importance": r["importance"], "output": r["output"],
            "t0_experts": t0_experts, "t0_weights": t0_weights,
            "n_tokens": X.shape[0], "total_routed": int(np.sum(r["load"]))}


def _moe_oracle(p, e):
    X = np.asarray(p["X"], dtype=float)
    params = at.init_moe_params(4, 6, p["n_experts"], p["seed"])
    probs0 = ref.exact_softmax(e["gate_logits"][0])
    # Independently recompute token 0 output from the selected expert FFNs.
    y0 = np.zeros(4)
    for ex_idx, w in zip(e["t0_experts"], e["t0_weights"]):
        y0 += w * at.feedforward(X[0:1], params["experts"][ex_idx])["output"][0]
    return [all_close("token0_gate_softmax", e["gate_probs"][0], probs0, tol=1e-9, method="SymPy exact softmax"),
            close("token0_routed_weights_sum_one", sum(e["t0_weights"]), 1.0, tol=1e-9, method="renormalized top-k weights"),
            holds("total_assignments", e["total_routed"] == e["n_tokens"] * p["top_k"],
                  f"{e['total_routed']} assignments = {e['n_tokens']} * {p['top_k']}", "token-expert routing count"),
            all_close("token0_moe_output", e["output"][0], y0, tol=1e-9, method="weighted sum of chosen expert FFNs")]


def _moe_teach(p, e):
    E = p["n_experts"]
    n_tok = e["n_tokens"]
    hi = tuple(e["t0_experts"])
    heat = HeatmapView(
        title="Router gate probabilities (tokens x experts)", values=_grid(e["gate_probs"]), digits=2,
        row_labels=_labels("t", n_tok), col_labels=_labels("E", E),
        frames=((0.0, _flat(e["gate_logits"]), ()), (1.0, _flat(e["gate_probs"]), hi)),
        beats=(Beat(f"Each token vector enters a tiny linear router that scores {E} candidate feedforward experts.",
                    step="g = x · W_gate"),
               Beat(f"Softmax turns scores into routing weights; token 1 activates its top {p['top_k']} experts.",
                    animate=("heatmap", 0, 1), step=f"top-{p['top_k']} experts per token"),
               Beat(f"Token 1 routes to experts {', '.join(str(x + 1) for x in e['t0_experts'])} with weights "
                    f"{', '.join(fmt(w, 3) for w in e['t0_weights'])}.",
                    step="y = sum_e w_e FFN_e(x)")),
        panel_title="Sparse routing", evidence=("gate_logits", "gate_probs", "t0_weights"))
    bars = BarsView(
        title="Tokens handled per expert", values=tuple(float(v) for v in e["load"]),
        labels=_labels("E", E),
        beats=(Beat(f"Across {n_tok} tokens with top-{p['top_k']}, total active expert calls are {e['total_routed']} instead of {n_tok * E}.",
                    step=f"active compute = {p['top_k']}/{E} of dense"),
               Beat("Balanced routers spread load across experts so no single expert becomes a bottleneck.")),
        panel_title="Expert load", evidence=("load", "total_routed"))
    return Teaching(
        hook="How can a model hold hundreds of billions of parameters while using only a fraction of them per word?",
        intuition="Replace one giant feedforward layer with several smaller experts and a lightweight router that wakes up only the top k per token.",
        steps=(Step("p = softmax(x · W_gate)", "Score every expert for each token."),
               Step("keep top k experts, renormalize their weights", "Only k experts actually run."),
               Step("y = sum_{e in top-k} w_e FFN_e(x)", "Blend the chosen experts' outputs.")),
        visuals=(heat, bars),
        takeaway="Mixture-of-experts decouples parameter count from per-token FLOPs by sparsely routing each token to k experts.",
        misconception=("every expert runs on every token in MoE",
                       "only the top-k routed experts execute per token; the rest are skipped"),
        result_lines=(f"token 1 top-{p['top_k']} experts: {', '.join('E' + str(x + 1) for x in e['t0_experts'])}",
                      f"active expert calls: {e['total_routed']} of {n_tok * E}"),
        practice=(Practice(f"With {n_tok} tokens, {E} experts and top-{p['top_k']} routing, how many expert evaluations run?",
                           str(e["total_routed"]), "Multiply tokens by top_k."),),
        application="Sparse frontier LLMs (Mixtral, DeepSeek) scale capacity without proportional inference cost.")


MOE = Capability(
    id="ml.transformers.mixture_of_experts", domain="ai_ml", category=CAT,
    title="Mixture-of-experts (MoE) routing",
    summary="Route tokens to top-k feedforward experts via softmax gating and inspect expert load.",
    objectives=("Compute router gate probabilities", "Select and renormalize top-k experts per token",
                "Compare sparse MoE compute to dense execution"),
    topics=("Mixture-of-experts fundamentals",),
    params=(p_matrix("X", [[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, -1.0, 0.5], [-1.0, 0.5, 0.5, 1.0], [0.5, -1.0, 1.0, -0.5]],
                     -2, 2, "Four token vectors (d_model = 4)", shape=(4, 4)),
            p_int("n_experts", 4, 3, 6, "Number of experts"),
            p_int("top_k", 2, 1, 3, "Experts activated per token"),
            p_int("seed", 4, 0, 9999, "Router and expert weight seed")),
    examples=({}, {"n_experts": 6, "top_k": 2, "seed": 9}, {"n_experts": 4, "top_k": 1, "seed": 2}),
    invalid_examples=({"top_k": 5, "n_experts": 4}, {"n_experts": 9}),
    assumptions=("Four tokens of width 4", "Normalized top-k gating without capacity drop"),
    limitations=(TOY, UNTRAINED, "Auxiliary load-balancing loss is omitted"),
    compute=_moe_compute, oracle=_moe_oracle, teach=_moe_teach,
    oracle_method="Exact SymPy softmax gate, top-k weight sum = 1, and direct weighted sum of chosen expert FFNs",
    result_kind="numerical", difficulty="intermediate",
    prerequisites=("ml.transformers.transformer_block",), visual_family="heatmap")

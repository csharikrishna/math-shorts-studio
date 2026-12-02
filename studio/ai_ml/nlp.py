"""NLP & sequence modeling capabilities: thin teaching layers over ``studio.mathcore.ml.text``.

No tokenizer, embedding trainer, or sequence model is implemented here. ``compute`` calls
``studio.mathcore.ml.text``, ``oracle`` verifies against ``studio.mathcore.reference.ml_seq_ref``
(central-difference SGNS gradients, Fraction bigram probabilities, loop TF-IDF) and exact step
invariants, and ``teach`` visualizes verified tokens, vectors and recurrent gates.
"""

from __future__ import annotations

import math

import numpy as np

from studio.advanced.capability import (
    Capability, Practice, Step, Teaching, all_close, close, fmt, holds, p_choice, p_float, p_int,
)
from studio.advanced.visuals import (
    BarsView, Beat, Curve, HeatmapView, PlotView, TableView, padded_range,
)
from studio.mathcore.ml import text as txt
from studio.mathcore.reference import ml_seq_ref as seq_ref

CAT = "nlp"


# ============================================================================ preprocessing, tokenization, BPE, vocab


BPE_CORPORA = {
    "morph_low": ("low low low lowest newer wider new", "lower"),
    "token_stem": ("play player playing played play", "playing"),
    "prefix_sub": ("train trainer training retrain train", "retrain"),
}


def _bpe_compute(p):
    raw, probe_word = BPE_CORPORA[p["corpus"]]
    norm = txt.normalize_text(raw, lowercase=True, strip_punctuation=True)
    toks = txt.word_tokenize(norm["normalized"])
    bpe = txt.bpe_train([raw], num_merges=p["num_merges"])
    seg_probe = txt.bpe_encode(probe_word, bpe["merges"])
    seg_clean = [s.replace("</w>", "") for s in seg_probe]
    vocab = txt.build_vocabulary([toks], min_freq=1, specials=("<pad>", "<unk>"))
    enc = txt.encode_tokens(toks + ["oovword"], vocab)
    avg_len_char = sum(len(w) + 1 for w in toks) / len(toks)
    avg_len_bpe = sum(len(txt.bpe_encode(w, bpe["merges"])) for w in toks) / len(toks)
    return {"raw": raw, "normalized": norm["normalized"], "tokens": toks, "probe_word": probe_word,
            "merges": [{"step": m["step"], "pair": [m["pair"][0].replace("</w>", "_"), m["pair"][1].replace("</w>", "_")],
                        "count": m["count"], "new_symbol": m["new_symbol"].replace("</w>", "_")}
                       for m in bpe["merges"]],
            "n_merges": len(bpe["merges"]), "init_vocab_size": len(bpe["initial_vocab"]),
            "bpe_vocab_size": len(bpe["vocab"]), "seg_probe": seg_clean, "probe_pieces": len(seg_probe),
            "vocab_itos": vocab["itos"], "vocab_size": len(vocab["itos"]), "encoded_sample": enc,
            "oov_id": enc[-1], "unk_id": vocab["stoi"]["<unk>"],
            "avg_len_char": avg_len_char, "avg_len_bpe": avg_len_bpe}


def _bpe_oracle(p, e):
    vocab_growth_ok = e["bpe_vocab_size"] == e["init_vocab_size"] + e["n_merges"]
    counts_non_inc = all(e["merges"][i]["count"] >= e["merges"][i + 1]["count"]
                         for i in range(len(e["merges"]) - 1))
    return [holds("vocab_grows_by_merges", vocab_growth_ok,
                  f"{e['init_vocab_size']} + {e['n_merges']} = {e['bpe_vocab_size']}", "exact merge count balance"),
            holds("merge_frequencies_non_increasing", counts_non_inc,
                  "top pair counts decrease or tie", "greedy frequency selection"),
            holds("bpe_compresses_sequences", e["avg_len_bpe"] <= e["avg_len_char"] + 1e-9,
                  f"avg tokens {e['avg_len_char']:.2f} -> {e['avg_len_bpe']:.2f}", "compression invariant"),
            holds("oov_maps_to_unk", e["oov_id"] == e["unk_id"],
                  f"OOV mapped to <unk> id {e['unk_id']}", "vocabulary fallback")]


def _bpe_teach(p, e):
    rows = tuple((str(m["step"] + 1), f"{m['pair'][0]} + {m['pair'][1]}", str(m["count"]), m["new_symbol"])
                 for m in e["merges"][:6])
    tbl = TableView(
        title=f"Learned BPE merges ({e['n_merges']} merges; probe '{e['probe_word']}' splits to {e['seg_probe']})",
        headers=("step", "pair", "freq", "merged symbol"), rows=rows,
        beats=(Beat(f"Normalize and split '{e['normalized']}' into words and character tokens; initial vocab has {e['init_vocab_size']} symbols.",
                    step=f"initial vocab = {e['init_vocab_size']}"),
               Beat(f"Greedily merge the most frequent adjacent pairs {e['n_merges']} times; vocab grows to {e['bpe_vocab_size']} and '{e['probe_word']}' splits into {e['probe_pieces']} subwords.",
                    step=f"probe: {e['seg_probe']}")),
        panel_title="BPE merges", evidence=("n_merges", "bpe_vocab_size", "probe_pieces"))
    bars = BarsView(
        title="Mean tokens per word before vs after BPE",
        values=(e["avg_len_char"], e["avg_len_bpe"]), labels=("characters", "BPE subwords"),
        beats=(Beat(f"Merging common stems cuts average sequence length from {fmt(e['avg_len_char'], 2)} to {fmt(e['avg_len_bpe'], 2)} tokens per word.",
                    step=f"{fmt(e['avg_len_char'], 2)} to {fmt(e['avg_len_bpe'], 2)}"),),
        evidence=("avg_len_char", "avg_len_bpe"))
    return Teaching(
        hook="Word vocabularies blow up on rare typos, while character sequences are painfully long. How does BPE hit the sweet spot?",
        intuition="Byte-pair encoding starts with characters and iteratively glues together the single most frequent adjacent pair into a subword vocabulary.",
        steps=(Step("preprocess text -> lowercase, normalize Unicode, tokenize words", "Consistent token boundary rules."),
               Step("BPE: count adjacent symbol pairs and merge highest-frequency pair", "Common stems become single tokens."),
               Step("build vocabulary mapping symbols to integer IDs with PAD and UNK", "Out-of-vocab words degrade gracefully.")),
        visuals=(tbl, bars),
        takeaway="BPE learns frequency-driven subword units that compress frequent words while backing off to characters on unseen words.",
        misconception=("tokenizers split strictly on spaces into whole dictionary words",
                       "subword tokenizers like BPE split rare words into smaller reusable pieces"),
        result_lines=(f"vocab size: {e['init_vocab_size']} to {e['bpe_vocab_size']} after {e['n_merges']} merges",
                      f"'{e['probe_word']}' splits to {e['seg_probe']}"),
        practice=(Practice(f"How many merges grew the BPE vocabulary from {e['init_vocab_size']} to {e['bpe_vocab_size']}?",
                           str(e["n_merges"]), "Each merge adds one new symbol to the vocabulary."),),
        application="GPT/LLaMA BPE tokenizers, multilingual subword vocabularies and OOV handling.")


TOKENIZATION_BPE = Capability(
    id="ml.nlp.text_tokenization_bpe", domain="ai_ml", category=CAT,
    title="Text preprocessing, tokenization, BPE and vocabulary",
    summary="Normalize text, train greedy byte-pair encoding merges and construct indexed vocabularies.",
    objectives=("Normalize and tokenize raw text", "Trace BPE merge frequency updates",
                "Construct ID vocabularies with UNK fallback"),
    topics=("Text preprocessing", "Tokenization", "Byte-pair encoding", "Vocabulary construction"),
    params=(p_choice("corpus", "morph_low", tuple(BPE_CORPORA), "Mini text corpus"),
            p_int("num_merges", 5, 2, 10, "Maximum BPE merges")),
    examples=({}, {"corpus": "token_stem", "num_merges": 6}, {"corpus": "prefix_sub", "num_merges": 4}),
    invalid_examples=({"corpus": "empty"}, {"num_merges": 0}),
    assumptions=("Word-initial tokenization followed by end-of-word boundary markers",),
    limitations=("Small illustrative corpus so every merge count is inspectable",),
    compute=_bpe_compute, oracle=_bpe_oracle, teach=_bpe_teach,
    oracle_method="Exact merge-count vocabulary conservation, frequency order and compression invariants",
    result_kind="exact", difficulty="introductory", visual_family="table")


# ============================================================================ BoW & TF-IDF


DOC_SETS = {
    "science": [["linear", "algebra", "matrix", "eigen"],
                ["linear", "regression", "gradient"],
                ["matrix", "gradient", "loss"],
                ["neural", "network", "gradient", "linear"]],
    "weather": [["rain", "storm", "cloud"],
                ["sun", "clear", "sky", "sun"],
                ["cloud", "rain", "wind"],
                ["storm", "wind", "rain", "rain"]],
    "ocean":   [["wave", "tide", "coral"],
                ["wave", "surf", "reef", "wave"],
                ["coral", "fish", "reef"],
                ["tide", "surf", "ocean"]],
}


def _tfidf_compute(p):
    docs = DOC_SETS[p["corpus"]]
    bow = txt.bag_of_words(docs)
    tf = txt.tfidf(docs, normalize=True)
    norms = np.linalg.norm(tf["tfidf"], axis=1).tolist()
    return {"docs": docs, "vocab": tf["vocab"], "counts": bow["counts"].tolist(),
            "idf": tf["idf"].tolist(), "tfidf": tf["tfidf"].tolist(), "norms": norms,
            "n_docs": len(docs), "n_vocab": len(tf["vocab"]),
            "rare_idx": int(np.argmax(tf["idf"])), "common_idx": int(np.argmin(tf["idf"]))}


def _tfidf_oracle(p, e):
    v_ref, mat_ref = seq_ref.loop_tfidf(e["docs"])
    return [holds("vocab_matches_sorted", e["vocab"] == v_ref, "sorted vocabulary match", "deterministic ordering"),
            all_close("tfidf_matches_loop", e["tfidf"], mat_ref, tol=1e-9, method="independent log-IDF + L2 normalize loop"),
            all_close("rows_unit_norm", e["norms"], [1.0] * e["n_docs"], tol=1e-9, method="L2 normalized document vectors")]


def _tfidf_teach(p, e):
    vocab = e["vocab"]
    bow_h = HeatmapView(
        title="Bag-of-words term counts",
        values=tuple(tuple(float(v) for v in row) for row in e["counts"]), digits=0,
        row_labels=tuple(f"D{i}" for i in range(e["n_docs"])), col_labels=tuple(vocab),
        beats=(Beat(f"Bag-of-words counts how often each of {e['n_vocab']} terms appears per document, discarding word order.",
                    step=f"{e['n_docs']} docs x {e['n_vocab']} terms"),),
        evidence=("counts",))
    tf_h = HeatmapView(
        title="L2-normalized TF-IDF document-term weights",
        values=tuple(tuple(float(v) for v in row) for row in e["tfidf"]), digits=2,
        row_labels=tuple(f"D{i}" for i in range(e["n_docs"])), col_labels=tuple(vocab),
        beats=(Beat(f"Multiplying counts by smooth IDF downweights common words ('{vocab[e['common_idx']]}', idf={fmt(e['idf'][e['common_idx']], 2)}) and boosts rarer ones ('{vocab[e['rare_idx']]}', idf={fmt(e['idf'][e['rare_idx']], 2)}).",
                    step=f"max idf term = '{vocab[e['rare_idx']]}'"),),
        panel_title="TF-IDF weighting", evidence=("tfidf", "idf"))
    return Teaching(
        hook="Words like 'the' or 'linear' appear in almost every document. How do sparse representations highlight the words that actually distinguish a page?",
        intuition="TF-IDF multiplies local term frequency by log inverse document frequency so ubiquitous words shrink while specific terms pop out.",
        steps=(Step("Bag of words: M[d, t] = count of word t in document d", "Order-invariant count vector."),
               Step("idf(t) = ln((1 + N)/(1 + df(t))) + 1", "Rare terms get larger IDF weight."),
               Step("w[d, t] = tf(t, d) * idf(t), normalized to unit L2 length", "Ready for cosine retrieval.")),
        visuals=(bow_h, tf_h),
        takeaway="Bag-of-words counts tokens per document; TF-IDF reweights counts by inverse document rarity and L2 normalizes.",
        misconception=("TF-IDF gives high scores to words that appear frequently across all documents",
                       "words appearing in many documents have small IDF and are downweighted"),
        result_lines=(f"highest IDF term: '{vocab[e['rare_idx']]}' ({fmt(e['idf'][e['rare_idx']], 3)})",
                      f"lowest IDF term: '{vocab[e['common_idx']]}' ({fmt(e['idf'][e['common_idx']], 3)})"),
        practice=(Practice(f"In this corpus, which word has the lowest IDF weight?", vocab[e["common_idx"]],
                           "Lower IDF belongs to the word occurring in the most documents."),),
        application="Classical search indexes, BM25 baselines and sparse hybrid retrieval.")


BOW_TFIDF = Capability(
    id="ml.nlp.bag_of_words_and_tfidf", domain="ai_ml", category=CAT,
    title="Bag of words and TF-IDF representations",
    summary="Construct document-term count matrices, compute smooth IDF weights and verify L2-normalized TF-IDF.",
    objectives=("Build bag-of-words count vectors", "Compute smooth inverse document frequency",
                "Verify normalized TF-IDF against an independent loop"),
    topics=("Bag of words", "TF-IDF"),
    params=(p_choice("corpus", "science", tuple(DOC_SETS), "Document collection"),),
    examples=({"corpus": "science"}, {"corpus": "weather"}, {"corpus": "ocean"}),
    invalid_examples=({"corpus": "novels"},),
    assumptions=("Four short tokenized documents with at most 8 distinct terms",),
    limitations=("Unordered term representations; syntax/position ignored",),
    compute=_tfidf_compute, oracle=_tfidf_oracle, teach=_tfidf_teach,
    oracle_method="Independent Python loop TF-IDF and unit L2-norm check",
    result_kind="exact", difficulty="introductory",
    prerequisites=("ml.nlp.text_tokenization_bpe",), visual_family="heatmap")


# ============================================================================ word embeddings, cosine, Word2Vec SGNS, contextual


def _emb_compute(p):
    corpus = [
        "cat drinks warm milk in the bowl",
        "dog drinks cold water in the yard",
        "cat chases mouse across the floor",
        "dog chases ball across the yard",
    ]
    w2v = txt.word2vec_skipgram(corpus, dim=4, window=2, negatives=2, epochs=p["epochs"],
                                learning_rate=0.06, seed=p["seed"])
    E = w2v["center_embeddings"]
    sim_cat_dog = txt.cosine_similarity(E[w2v["vocab"].index("cat")], E[w2v["vocab"].index("dog")])
    # Exact SGNS gradient check on a small pair
    vc = np.array([0.4, -0.2, 0.7, -0.1])
    uo = np.array([-0.3, 0.5, 0.2, 0.4])
    un = np.array([[0.6, 0.1, -0.4, 0.2], [-0.2, -0.5, 0.3, 0.1]])
    sg = txt.sgns_pair_loss(vc, uo, un)
    grad_fd = seq_ref.central_difference(lambda v: txt.sgns_pair_loss(v, uo, un)["loss"], vc, h=1e-6)
    ctx_sents = ["river bank overflowed water", "bank approved home loan"]
    ctx = txt.static_vs_contextual(ctx_sents, word="bank", dim=6, seed=p["seed"])
    static_cos = txt.cosine_similarity(ctx["static_vector"], ctx["static_vector"])
    ctx_mat = ctx["contextual_cosine"]
    ctx_cross = float(ctx_mat[0, 1])
    return {"loss_hist": w2v["loss_history"], "loss_start": w2v["loss_history"][0],
            "loss_end": w2v["loss_history"][-1], "sim_cat_dog": sim_cat_dog,
            "sg_grad": sg["grad_center"].tolist(), "sg_grad_fd": grad_fd.tolist(),
            "static_cos": static_cos, "ctx_mat": ctx_mat.tolist(), "ctx_cross": ctx_cross,
            "pair_count": w2v["pair_count"], "epochs": p["epochs"],
            "vec_cat": E[w2v["vocab"].index("cat")].tolist(), "vec_dog": E[w2v["vocab"].index("dog")].tolist()}


def _emb_oracle(p, e):
    va, vb = np.asarray(e["vec_cat"], dtype=float), np.asarray(e["vec_dog"], dtype=float)
    cos_ref = float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb)))
    return [all_close("sgns_gradient_matches_fd", e["sg_grad"], e["sg_grad_fd"], tol=1e-6,
                      method="central-difference SGNS center gradient"),
            close("cosine_formula_exact", e["sim_cat_dog"], cos_ref, tol=1e-9, method="dot / (||u|| ||v||)"),
            close("static_vector_identical", e["static_cos"], 1.0, tol=1e-9, method="static lookup invariance"),
            holds("contextual_differs_across_senses", e["ctx_cross"] < 0.999,
                  f"contextual cosine('river bank', 'loan bank') = {e['ctx_cross']:.4f} < 1", "self-attention context shift")]


def _emb_teach(p, e):
    eps = list(range(1, e["epochs"] + 1))
    loss_v = PlotView(
        title=f"Word2Vec skip-gram negative sampling loss ({e['epochs']} epochs)",
        x_range=(1.0, float(e["epochs"])), y_range=padded_range(e["loss_hist"], 0.1),
        x_label="epoch", y_label="SGNS loss",
        curves=(Curve("sgns", points=tuple((float(ep), float(l)) for ep, l in zip(eps, e["loss_hist"])),
                      role="primary", label="mean SGNS loss"),),
        beats=(Beat(f"Train skip-gram on {e['pair_count']} pairs: SGNS pushes co-occurring embeddings together, lowering loss from {fmt(e['loss_start'], 3)} to {fmt(e['loss_end'], 3)}.",
                    show=("sgns",), step=f"cat-dog cos = {fmt(e['sim_cat_dog'], 3)}"),),
        panel_title="Skip-gram objective", evidence=("loss_start", "loss_end", "sim_cat_dog"))
    hm = HeatmapView(
        title="'bank' cosine similarity: static = 1.0 vs contextual",
        values=tuple(tuple(float(v) for v in row) for row in e["ctx_mat"]), digits=3,
        row_labels=("river bank", "loan bank"), col_labels=("river bank", "loan bank"),
        beats=(Beat(f"A static lookup gives 'bank' cosine {fmt(e['static_cos'], 2)} everywhere; one self-attention layer shifts its cosine between 'river bank' and 'loan bank' to {fmt(e['ctx_cross'], 3)}.",
                    step=f"contextual cos = {fmt(e['ctx_cross'], 3)}"),),
        panel_title="Contextual disambiguation", evidence=("static_cos", "ctx_cross"))
    return Teaching(
        hook="Static Word2Vec assigns one fixed vector to the word 'bank'. How do modern encoders separate a river bank from a money bank?",
        intuition="Word2Vec learns static co-occurrence directions via cosine similarity and negative sampling; self-attention mixes neighbor tokens to build context-dependent embeddings.",
        steps=(Step("cosine similarity: cos(u, v) = (u . v) / (||u|| ||v||)", "Measures semantic direction alignment."),
               Step("SGNS: pull real (center, context) pairs up, push random noise down", "Efficient contrastive objective."),
               Step("contextual embeddings: add self-attention output from surrounding sentence", "Disambiguates polysemy.")),
        visuals=(loss_v, hm),
        takeaway="Word2Vec learns dense directional vectors from co-occurrence, while contextual layers adapt vectors to each sentence.",
        misconception=("cosine similarity depends on vector magnitude as well as angle",
                       "dividing by ||u|| ||v|| normalizes length out, leaving purely angular similarity"),
        result_lines=(f"SGNS loss: {fmt(e['loss_start'], 3)} to {fmt(e['loss_end'], 3)} (cat-dog cos {fmt(e['sim_cat_dog'], 3)})",
                      f"contextual cos('river bank', 'loan bank') = {fmt(e['ctx_cross'], 3)}"),
        practice=(Practice("What happens to cosine similarity if both embeddings are doubled in length?", "stays unchanged",
                           "Normalization cancels positive scalar multiples."),),
        application="Semantic search, dense passage retrieval and transformer token encoders.")


WORD_EMBEDDINGS = Capability(
    id="ml.nlp.word_embeddings_word2vec_contextual", domain="ai_ml", category=CAT,
    title="Word embeddings, cosine similarity, Word2Vec and context",
    summary="Train skip-gram negative sampling embeddings, verify gradients and contrast static vs contextual vectors.",
    objectives=("Compute directional cosine similarity", "Verify skip-gram negative-sampling gradients",
                "Contrast static Word2Vec with contextual self-attention"),
    topics=("Word embeddings", "Cosine similarity", "Word2Vec principles", "Contextual embeddings"),
    params=(p_int("epochs", 25, 10, 40, "Skip-gram SGD epochs"),
            p_int("seed", 2, 0, 9999, "Random seed")),
    examples=({}, {"epochs": 35, "seed": 4}, {"epochs": 15, "seed": 9}),
    invalid_examples=({"epochs": 3},),
    assumptions=("Tiny 4-sentence corpus for fast exact skip-gram SGD",),
    limitations=("Contextual comparison uses a seeded untuned self-attention layer",),
    compute=_emb_compute, oracle=_emb_oracle, teach=_emb_teach,
    oracle_method="Central-difference SGNS gradient check, cosine identity and static vs contextual cosine gap",
    result_kind="exact", difficulty="intermediate",
    prerequisites=("ml.nlp.bag_of_words_and_tfidf",), visual_family="plot")


# ============================================================================ RNN, LSTM, GRU cells


def _rnn_compute(p):
    T = p["seq_len"]
    gen = np.random.default_rng(p["seed"])
    xs = gen.normal(0.0, 1.0, (T, 2))
    out = {}
    for kind in ("rnn", "lstm", "gru"):
        prms = txt.init_recurrent_params(kind, 2, 3, seed=p["seed"])
        res = txt.recurrent_forward(xs, prms)
        out[kind] = res
    steps = list(range(T))
    norms = {k: [float(np.linalg.norm(h)) for h in out[k]["hidden_states"]] for k in ("rnn", "lstm", "gru")}
    lstm_gates = [[float(s["input_gate"].mean()), float(s["forget_gate"].mean()), float(s["output_gate"].mean())]
                  for s in out["lstm"]["steps"]]
    gru_gates = [[float(s["update_gate"].mean()), float(s["reset_gate"].mean())] for s in out["gru"]["steps"]]
    return {"xs": xs.tolist(), "T": T, "steps": steps, "norms": norms,
            "lstm_final": out["lstm"]["final_hidden"].tolist(), "lstm_cell": out["lstm"]["final_cell"].tolist(),
            "rnn_final": out["rnn"]["final_hidden"].tolist(), "gru_final": out["gru"]["final_hidden"].tolist(),
            "lstm_gates": lstm_gates, "gru_gates": gru_gates,
            "min_gate": float(min(min(row) for row in lstm_gates + gru_gates)),
            "max_gate": float(max(max(row) for row in lstm_gates + gru_gates))}


def _rnn_oracle(p, e):
    T = p["seq_len"]
    max_tanh_norm = math.sqrt(3.0) + 1e-9
    bounded = all(max(e["norms"][k]) <= max_tanh_norm for k in ("rnn", "lstm", "gru"))
    xs = np.asarray(e["xs"], dtype=float)
    prms = txt.init_recurrent_params("lstm", 2, 3, seed=p["seed"])
    h, c = np.zeros(3), np.zeros(3)
    sig = lambda z: 1.0 / (1.0 + np.exp(-z))
    for x in xs:
        xh = np.concatenate([x, h])
        ig = sig(prms["W_i"] @ xh + prms["b_i"])
        fg = sig(prms["W_f"] @ xh + prms["b_f"])
        og = sig(prms["W_o"] @ xh + prms["b_o"])
        gg = np.tanh(prms["W_g"] @ xh + prms["b_g"])
        c = fg * c + ig * gg
        h = og * np.tanh(c)
    return [all_close("lstm_matches_equations", e["lstm_final"], h, tol=1e-9, method="step-by-step LSTM gate equations"),
            holds("gates_strictly_in_unit_interval", 0.0 < e["min_gate"] and e["max_gate"] < 1.0,
                  f"mean sigmoid gates in [{e['min_gate']:.3f}, {e['max_gate']:.3f}]", "sigmoid gate bounds"),
            holds("hidden_norms_bounded", bounded,
                  f"max ||h_t|| <= sqrt(hidden_dim) = {max_tanh_norm:.3f}", "tanh range invariant")]


def _rnn_teach(p, e):
    ts = e["steps"]
    pv = PlotView(
        title=f"Recurrent hidden-state norms over {e['T']} steps (hidden_dim = 3)",
        x_range=(0.0, float(e["T"] - 1)),
        y_range=padded_range(e["norms"]["rnn"] + e["norms"]["lstm"] + e["norms"]["gru"] + [0.0], 0.12),
        x_label="step t", y_label="||h_t||",
        curves=(Curve("rnn", points=tuple((float(t), v) for t, v in zip(ts, e["norms"]["rnn"])), role="primary", label="RNN"),
                Curve("lstm", points=tuple((float(t), v) for t, v in zip(ts, e["norms"]["lstm"])), role="highlight", label="LSTM"),
                Curve("gru", points=tuple((float(t), v) for t, v in zip(ts, e["norms"]["gru"])), role="secondary", label="GRU")),
        beats=(Beat("Plain RNNs squash h_t through tanh at every step, making long-range gradients decay or blow up through repeated W multiplication.",
                    show=("rnn",), step=f"RNN final ||h|| = {fmt(e['norms']['rnn'][-1], 3)}"),
               Beat("LSTM introduces a gated cell highway (c_t = f*c + i*g), while GRU combines forget and input into a single update gate z.",
                    show=("lstm", "gru"), step=f"LSTM ||h||={fmt(e['norms']['lstm'][-1], 3)}, GRU ||h||={fmt(e['norms']['gru'][-1], 3)}")),
        panel_title="RNN vs LSTM vs GRU", evidence=("norms", "min_gate", "max_gate"))
    gh = HeatmapView(
        title="Mean LSTM gate activations across sequence steps",
        values=tuple(tuple(row) for row in e["lstm_gates"]), digits=2,
        row_labels=tuple(f"t={t}" for t in ts), col_labels=("input i", "forget f", "output o"),
        beats=(Beat("Initialized forget bias = 1 starts the LSTM forget gate near 0.73 so memory carries cleanly across early steps."),),
        evidence=("lstm_gates",))
    return Teaching(
        hook="Why do plain recurrent nets lose memories from ten words ago, while LSTM and GRU preserve long-range context?",
        intuition="Multiplicative sigmoid gates let LSTM and GRU selectively keep, update or expose memory along an additive residual highway instead of overwriting every step.",
        steps=(Step("RNN: h_t = tanh(W_h [x_t, h_{t-1}] + b_h)", "Every step multiplies and squashes the state."),
               Step("LSTM: c_t = f_t * c_{t-1} + i_t * g_t,  h_t = o_t * tanh(c_t)", "Forget gate bias initializes near 1."),
               Step("GRU: h_t = (1 - z_t) * n_t + z_t * h_{t-1}", "Two gates replace three without separate cell state.")),
        visuals=(pv, gh),
        takeaway="LSTM and GRU stabilize sequential memory using learned sigmoid gates and additive state highways.",
        misconception=("LSTM gates decide zero or one memory like hard binary switches",
                       "sigmoid gates output continuous fractions in (0, 1) so gradients still flow smoothly"),
        result_lines=(f"final ||h_T||: RNN {fmt(e['norms']['rnn'][-1], 3)}, LSTM {fmt(e['norms']['lstm'][-1], 3)}, GRU {fmt(e['norms']['gru'][-1], 3)}",),
        practice=(Practice("Which gate lets an LSTM retain its previous cell memory c_{t-1} unchanged?", "forget gate f_t",
                           "Notice c_t = f_t * c_{t-1} + i_t * g_t when f_t is near 1 and i_t near 0."),),
        application="Streaming speech recognition, edge time-series forecasting and stateful signal trackers.")


RECURRENT_CELLS = Capability(
    id="ml.nlp.rnn_lstm_gru_cells", domain="ai_ml", category=CAT,
    title="Recurrent architectures: RNN, LSTM and GRU",
    summary="Step sequence inputs through RNN, LSTM and GRU cells and inspect hidden-state norms and gate activations.",
    objectives=("Compare plain tanh RNN vs gated cells", "Verify LSTM cell and forget/input/output equations",
                "Inspect GRU update and reset gating"),
    topics=("Recurrent neural networks", "LSTM", "GRU"),
    params=(p_int("seq_len", 5, 3, 8, "Sequence length T"),
            p_int("seed", 3, 0, 9999, "Weight and input seed")),
    examples=({}, {"seq_len": 4, "seed": 7}, {"seq_len": 7, "seed": 1}),
    invalid_examples=({"seq_len": 2}, {"seq_len": 12}),
    assumptions=("Input dim 2, hidden dim 3 with seeded Xavier-like scaling",),
    limitations=("Forward-pass cell dynamics on short sequences (3..8 steps)",),
    compute=_rnn_compute, oracle=_rnn_oracle, teach=_rnn_teach,
    oracle_method="Independent manual LSTM gate evaluation and sigmoid/tanh range invariants",
    result_kind="exact", difficulty="intermediate",
    prerequisites=("ml.nlp.word_embeddings_word2vec_contextual",), visual_family="plot")


# ============================================================================ Seq2Seq encoder-decoder


def _s2s_compute(p):
    src = [2, 5, 3, 6]
    res = txt.seq2seq_toy(src, source_vocab=8, target_vocab=8, hidden_dim=p["hidden_dim"],
                          max_target_len=p["max_target_len"], bos_id=0, eos_id=1, seed=p["seed"])
    enc_norms = [float(np.linalg.norm(h)) for h in res["encoder_states"]]
    dec_norms = [float(np.linalg.norm(s["hidden"])) for s in res["decoder_steps"]]
    dec_rows = [{"t": s["t"], "in": s["input_token"], "out": s["output_token"],
                 "max_logit": float(np.max(s["logits"]))} for s in res["decoder_steps"]]
    ctx_norm = float(np.linalg.norm(res["context_vector"]))
    return {"src": src, "enc_norms": enc_norms, "dec_norms": dec_norms, "ctx_norm": ctx_norm,
            "ctx_vec": res["context_vector"].tolist(), "enc_last": res["encoder_states"][-1].tolist(),
            "output_ids": res["output_ids"], "dec_steps": res["decoder_steps"], "dec_rows": dec_rows,
            "n_dec": len(res["decoder_steps"])}


def _s2s_oracle(p, e):
    argmax_ok = all(int(np.argmax(s["logits"])) == s["output_token"] for s in e["dec_steps"])
    return [all_close("context_equals_final_encoder_state", e["ctx_vec"], e["enc_last"], tol=1e-9,
                      method="encoder final hidden state passed directly to decoder"),
            holds("greedy_argmax_matches", argmax_ok,
                  f"all {e['n_dec']} greedy argmax decoding steps consistent", "greedy projection check"),
            holds("decoder_respects_budget", 1 <= e["n_dec"] <= p["max_target_len"],
                  f"decoded {e['n_dec']} tokens (cap {p['max_target_len']})", "EOS / max length bound")]


def _s2s_teach(p, e):
    rows = tuple((str(r["t"]), str(r["in"]), fmt(r["max_logit"], 3), str(r["out"])) for r in e["dec_rows"])
    tbl = TableView(
        title=f"Encoder context (||c||={fmt(e['ctx_norm'], 3)}) -> autoregressive decoder trace",
        headers=("step", "input ID", "max logit", "predicted ID"), rows=rows,
        beats=(Beat(f"The encoder reads source tokens {e['src']} into a single fixed-size context vector of norm {fmt(e['ctx_norm'], 3)}.",
                    step=f"context norm = {fmt(e['ctx_norm'], 3)}"),
               Beat(f"Starting from BOS=0, the decoder generates {e['n_dec']} tokens {e['output_ids']}, feeding each prediction back as next input.",
                    step=f"decoded = {e['output_ids']}")),
        panel_title="Seq2Seq bottleneck", evidence=("ctx_norm", "output_ids", "n_dec"))
    pv = PlotView(
        title="Hidden state norm across encoder then decoder",
        x_range=(0.0, float(len(e["enc_norms"]) + e["n_dec"] - 1)),
        y_range=padded_range(e["enc_norms"] + e["dec_norms"] + [0.0], 0.1),
        x_label="sequence position", y_label="||h||",
        curves=(Curve("enc", points=tuple((float(i), v) for i, v in enumerate(e["enc_norms"])),
                      role="primary", label="encoder"),
                Curve("dec", points=tuple((float(len(e["enc_norms"]) - 1 + i), v)
                                          for i, v in enumerate([e["ctx_norm"]] + e["dec_norms"])),
                      role="highlight", label="decoder")),
        beats=(Beat("Notice the single bridge connecting encoder and decoder: the information bottleneck that motivated cross-attention."),),
        evidence=("enc_norms", "dec_norms"))
    return Teaching(
        hook="How can an encoder-decoder translate a 10-word English sentence into a 14-word French sentence when input and output lengths differ?",
        intuition="One recurrent encoder compresses the entire source sequence into a context vector, and a second decoder autoregressively unrolls target tokens one step at a time.",
        steps=(Step("encoder consumes x_1..x_S -> final hidden h_S = context", "Fixed-width summary of variable input."),
               Step("decoder initializes h = context and starts from BOS token", "Crosses sequence boundary."),
               Step("at each step t: sample argmax(W_out h_t), feed back until EOS", "Autoregressive output loop.")),
        visuals=(tbl, pv),
        takeaway="Classical seq2seq decouples variable-length input and output sequences across a fixed context bridge, creating an information bottleneck.",
        misconception=("seq2seq requires input and output sequences to have equal length",
                       "the encoder compresses the entire source first, so the decoder generates until EOS"),
        result_lines=(f"context ||h_enc|| = {fmt(e['ctx_norm'], 3)}", f"decoded IDs = {e['output_ids']}"),
        practice=(Practice("What single vector links the classic RNN encoder to the decoder?", "final encoder hidden state",
                           "Also called the context vector (before attention was introduced)."),),
        application="Neural machine translation history and encoder-decoder T5/BART concepts.")


SEQ2SEQ = Capability(
    id="ml.nlp.seq2seq_encoder_decoder", domain="ai_ml", category=CAT,
    title="Sequence-to-sequence encoder-decoder architecture",
    summary="Trace source encoding into a context vector followed by autoregressive greedy decoding.",
    objectives=("Track variable-length encoding into a fixed context vector", "Step autoregressive decoder feedback",
                "Identify the fixed-context bottleneck"),
    topics=("Sequence-to-sequence models",),
    params=(p_int("hidden_dim", 6, 4, 10, "Hidden state size"),
            p_int("max_target_len", 5, 3, 8, "Maximum decoded tokens"),
            p_int("seed", 1, 0, 9999, "Seeded model weights")),
    examples=({}, {"hidden_dim": 8, "max_target_len": 6, "seed": 4},
              {"hidden_dim": 4, "max_target_len": 4, "seed": 9}),
    invalid_examples=({"hidden_dim": 2}, {"max_target_len": 12}),
    assumptions=("Untrained seeded tanh encoder-decoder demonstrating architecture data flow",),
    limitations=("Shows exact tensor bridge rather than trained translation fluency",),
    compute=_s2s_compute, oracle=_s2s_oracle, teach=_s2s_teach,
    oracle_method="Exact context-vector identity and greedy argmax step consistency",
    result_kind="exact", difficulty="intermediate",
    prerequisites=("ml.nlp.rnn_lstm_gru_cells",), visual_family="table")


# ============================================================================ Language modeling & autoregressive prediction


LM_SENTENCES = [
    ["the", "cat", "sat", "on", "the", "mat"],
    ["the", "dog", "sat", "on", "the", "rug"],
    ["the", "cat", "slept", "on", "the", "mat"],
]


def _lm_compute(p):
    mod = txt.ngram_model(LM_SENTENCES, n=2, alpha=p["alpha"])
    ctx = p["context"]
    dist = txt.ngram_distribution(mod, [ctx])
    words = sorted(dist.keys())
    probs = [float(dist[w]) for w in words]
    sent_eval = txt.sentence_log_probability(mod, ["the", "cat", "sat"])
    gen = txt.generate_from_ngram(mod, [ctx], max_new_tokens=4, temperature=p["temperature"], seed=p["seed"])
    return {"vocab": words, "probs": probs, "ctx": ctx, "alpha": p["alpha"],
            "sent_logp": sent_eval["log_probability"], "sent_ppl": sent_eval["perplexity"],
            "n_terms": len(sent_eval["terms"]),
            "gen_tokens": gen["tokens"], "trace": gen["trace"], "n_vocab": len(words)}


def _lm_oracle(p, e):
    checks = [close("next_token_sums_to_one", sum(e["probs"]), 1.0, tol=1e-9, method="sum_w P(w | context) = 1"),
              close("perplexity_chain_rule", e["sent_ppl"], math.exp(-e["sent_logp"] / e["n_terms"]), tol=1e-9,
                    method="exp(-logP / length)")]
    for w, pv in zip(e["vocab"], e["probs"]):
        if w in ("cat", "dog", "sat", "on", "</s>"):
            exact_p = float(seq_ref.bigram_probability(LM_SENTENCES, p["context"], w, alpha=p["alpha"]))
            checks.append(close(f"bigram_{w}", pv, exact_p, tol=1e-9, method="exact Fraction bigram count"))
    return checks


def _lm_teach(p, e):
    bars = BarsView(
        title=f"Next-token distribution P(w | '{e['ctx']}') (add-alpha = {fmt(p['alpha'], 2)})",
        values=tuple(e["probs"]), labels=tuple(e["vocab"]), normalized=True,
        beats=(Beat(f"Count bigrams with Laplace smoothing alpha = {fmt(p['alpha'], 2)}: no unseen token drops to exact zero probability.",
                    step=f"sample perplexity = {fmt(e['sent_ppl'], 3)}"),),
        panel_title="Next-token probability", evidence=("probs", "sent_ppl", "sent_logp"))
    rows = tuple((str(i + 1), " ".join(tr["context"]), tr["token"], str(len(tr["kept"])))
                 for i, tr in enumerate(e["trace"]))
    tbl = TableView(
        title=f"Autoregressive rollout from '{e['ctx']}' (T = {fmt(p['temperature'], 2)})",
        headers=("step", "context", "sampled", "candidates"), rows=rows,
        beats=(Beat(f"Each newly sampled word immediately becomes the context for predicting the next token, yielding {e['gen_tokens']}.",
                    step=f"output: {' '.join(e['gen_tokens'])}"),),
        evidence=("gen_tokens",))
    return Teaching(
        hook="How does the simple question 'what word comes next?' generate entire coherent paragraphs one token at a time?",
        intuition="By the probability chain rule, any joint sentence probability decomposes into step-by-step next-token conditionals, letting an autoregressive loop extend prompts sequentially.",
        steps=(Step("P(w_1..w_m) = prod_t P(w_t | w_<t)", "Chain rule factors text into next-token predictions."),
               Step("Laplace add-alpha: (count(ctx, w) + alpha) / (count(ctx) + alpha |V|)", "Prevents zero-probability traps."),
               Step("autoregressive sampling: draw w_t ~ P(. | prompt + w_{1..t-1})", "Stop when EOS or cap hit.")),
        visuals=(bars, tbl),
        takeaway="Language modeling predicts next-token probabilities via the chain rule and generates text autoregressively.",
        misconception=("perplexity is bounded between 0 and 1 like accuracy",
                       "perplexity equals exp(-mean log P) and acts as a branching factor of at least 1"),
        result_lines=(f"eval perplexity('the cat sat') = {fmt(e['sent_ppl'], 3)}",
                      f"autoregressive sample: {' '.join(e['gen_tokens'])}"),
        practice=(Practice("What happens to smoothed unseen bigrams if add-alpha drops to 0.0?", "probability becomes 0",
                           "Zero count yields zero probability and infinite perplexity."),),
        application="Autocomplete, speech recognition lattices and foundation LLM autoregressive decoding.")


LANGUAGE_MODEL_NGRAM = Capability(
    id="ml.nlp.ngram_language_modeling", domain="ai_ml", category=CAT,
    title="Language modeling and autoregressive prediction",
    summary="Compute smoothed bigram next-token distributions, perplexity and autoregressive token rollouts.",
    objectives=("Apply the probability chain rule to sentences", "Prevent zero probabilities with add-alpha smoothing",
                "Generate sequences autoregressively"),
    topics=("Language modeling", "Autoregressive prediction"),
    params=(p_choice("context", "the", ("the", "on", "cat"), "Conditioning word"),
            p_float("alpha", 0.5, 0.05, 2.0, "Add-alpha smoothing"),
            p_float("temperature", 1.0, 0.3, 1.5, "Sampling temperature"),
            p_int("seed", 5, 0, 9999, "Sampling RNG seed")),
    examples=({}, {"context": "cat", "alpha": 1.0, "temperature": 0.6, "seed": 2},
              {"context": "on", "alpha": 0.1, "temperature": 1.2, "seed": 8}),
    invalid_examples=({"context": "zzz"}, {"alpha": -0.1}),
    assumptions=("Bigram Markov assumption over a 3-sentence corpus",),
    limitations=("Small bigram vocabulary so exact Fraction conditionals are transparent",),
    compute=_lm_compute, oracle=_lm_oracle, teach=_lm_teach,
    oracle_method="Exact Fraction bigram probabilities, sum-to-1 simplex and chain-rule perplexity",
    result_kind="exact", difficulty="introductory",
    prerequisites=("ml.nlp.text_tokenization_bpe",), visual_family="bars")


CAPABILITIES = (
    TOKENIZATION_BPE, BOW_TFIDF, WORD_EMBEDDINGS, RECURRENT_CELLS, SEQ2SEQ, LANGUAGE_MODEL_NGRAM,
)

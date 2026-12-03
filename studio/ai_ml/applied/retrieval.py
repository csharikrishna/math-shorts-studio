"""Chunking, embeddings, ANN indexing, BM25, hybrid retrieval, and reranking."""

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
)
from studio.advanced.visuals import BarsView, Beat, Marker, PlotView, Segment, TableView
from studio.mathcore.ml import retrieval as rt
from studio.mathcore.ml import text as tx
from studio.mathcore.reference import ml_seq_ref as ref
from studio.ai_ml.applied.common import (
    CAT,
    TOY,
    DOCS,
    DOC_LABELS,
    SHORT,
    QUERIES,
    _tokens,
    _doc_tokens,
    _ids,
    _cos,
    PASSAGES,
)


def _chunk_compute(p):
    text = PASSAGES[p["passage"]]
    fixed = rt.chunk_fixed(text, p["size"], p["overlap"])
    sent = rt.chunk_sentences(text, p["sentence_budget"])
    words = tx.word_tokenize(text)
    return {"n_tokens": len(words), "fixed": [{"start": c["start"], "end": c["end"]} for c in fixed],
            "fixed_count": len(fixed), "fixed_first": fixed[0]["text"], "stride": p["size"] - p["overlap"],
            "sentence_chunks": [{"words": c["words"], "n_sentences": len(c["sentences"]), "text": c["text"]} for c in sent],
            "sentence_count": len(sent), "tokens": words,
            "duplicated_tokens": sum(c["end"] - c["start"] for c in fixed) - len(words)}


def _chunk_oracle(p, e):
    n, size, ov = e["n_tokens"], p["size"], p["overlap"]
    expected = 1 + max(0, math.ceil((n - size) / (size - ov)))
    covered = set()
    for c in e["fixed"]:
        covered.update(range(c["start"], c["end"]))
    joined = " ".join(c["text"] for c in e["sentence_chunks"])
    over = [c for c in e["sentence_chunks"] if c["words"] > p["sentence_budget"] and c["n_sentences"] > 1]
    return [holds("chunk_count_formula", e["fixed_count"] == expected, f"{e['fixed_count']} vs 1 + ⌈(n − size)/stride⌉ = {expected}",
                  "closed-form window count"),
            holds("full_coverage", covered == set(range(n)), "every token lies in some chunk", "set union"),
            holds("overlap_exact", all(a["end"] - b["start"] == ov for a, b in zip(e["fixed"], e["fixed"][1:])),
                  f"consecutive windows share {ov} tokens", "interval arithmetic"),
            holds("sentences_preserved", " ".join(joined.split()) == " ".join(PASSAGES[p["passage"]].split()),
                  "sentence chunks rebuild the passage", "reconstruction"),
            holds("budget_respected", not over, "no multi-sentence chunk exceeds the budget", "budget check")]


def _chunk_teach(p, e):
    n = e["n_tokens"]
    segs = tuple(Segment(f"c{i}", (float(c["start"]), float(i % 4) + 1), (float(c["end"]), float(i % 4) + 1),
                         role=("primary", "secondary", "highlight", "tertiary")[i % 4], arrow=False, label=f"C{i}")
                 for i, c in enumerate(e["fixed"]))
    view = PlotView(
        title="Fixed windows with overlap", x_range=(-1.0, float(n) + 1.0), y_range=(0.0, 5.0), x_label="token position",
        y_label="chunk lane", segments=segs,
        beats=(Beat(f"The passage has {n} tokens. A window of {p['size']} tokens slides along it."),
               Beat(f"Each window advances by {e['stride']} tokens, so neighbours share {p['overlap']} tokens.",
                    show=tuple(s.id for s in segs[:2]), step=f"stride = size − overlap = {e['stride']}"),
               Beat(f"That gives {e['fixed_count']} chunks; overlap duplicates {e['duplicated_tokens']} tokens in the index.",
                    show=tuple(s.id for s in segs[2:]), step=f"chunks = {e['fixed_count']}")),
        panel_title="Fixed-size chunking", evidence=("fixed",))
    rows = tuple((f"S{i}", str(c["words"]), str(c["n_sentences"]), " ".join(c["text"].split()[:6]) + " …")
                 for i, c in enumerate(e["sentence_chunks"]))
    table = TableView(
        title="Sentence-aware packing", headers=("chunk", "words", "sentences", "starts with"), rows=rows,
        beats=(Beat(f"Alternatively, pack whole sentences until a budget of {p['sentence_budget']} words would be exceeded."),
               Beat(f"This gives {e['sentence_count']} chunks that never cut a sentence in half.",
                    step=f"{e['sentence_count']} sentence chunks")),
        panel_title="Sentence chunking", evidence=("sentence_chunks",))
    return Teaching(
        hook="A retriever can only return the pieces you cut. Where should the cuts go?",
        intuition="Chunks are the unit of search: too big and they dilute the match, too small and they lose context; overlap protects ideas that straddle a cut.",
        steps=(Step("window i covers tokens [i·s, i·s + size), s = size − overlap", "Fixed windows slide by the stride."),
               Step("count = 1 + ⌈(n − size)/s⌉", "So the number of chunks is predictable."),
               Step("sentence packing: add whole sentences while words ≤ budget", "Semantic boundaries are kept intact.")),
        visuals=(view, table),
        takeaway="Chunking trades context per chunk against precision of matching; overlap and sentence boundaries reduce cut-off ideas.",
        misconception=("more overlap is always better", "overlap duplicates tokens, growing the index and redundant results"),
        result_lines=(f"{e['fixed_count']} fixed chunks, {e['sentence_count']} sentence chunks",),
        practice=(Practice(f"How many windows of {p['size']} with stride {e['stride']} cover {n} tokens?", str(e["fixed_count"]),
                           "Use 1 + ⌈(n − size)/stride⌉."),),
        application="Every retrieval-augmented system chunks documents before embedding and indexing them.")


def _chunk_check(p):
    if not 0 <= p["overlap"] <= p["size"] // 2:
        raise ValueError("overlap must be between 0 and half the window size")


CHUNKING = Capability(
    id="ml.applied_ai.document_chunking", domain="ai_ml", category=CAT, title="Document chunking",
    summary="Split a passage into overlapping fixed windows or sentence-packed chunks.",
    objectives=("Compute window counts from size and overlap", "Compare fixed and sentence-aware chunking"),
    topics=("Document chunking",),
    params=(p_choice("passage", "garden", tuple(PASSAGES), "Passage to chunk"),
            p_int("size", 12, 8, 40, "Window size in tokens"), p_int("overlap", 4, 0, 20, "Overlap in tokens"),
            p_int("sentence_budget", 20, 8, 40, "Word budget for sentence packing")),
    examples=({"passage": "garden", "size": 12, "overlap": 4, "sentence_budget": 20},
              {"passage": "pests", "size": 16, "overlap": 0, "sentence_budget": 12},
              {"passage": "garden", "size": 20, "overlap": 10, "sentence_budget": 30}),
    invalid_examples=({"size": 10, "overlap": 8}, {"size": 2}),
    assumptions=("Tokens are words and punctuation marks", "Sentences end with . ! or ?"),
    limitations=(TOY, "Token counts here are word-level, not model subword tokens"),
    compute=_chunk_compute, oracle=_chunk_oracle, teach=_chunk_teach,
    oracle_method="Closed-form window count, set coverage, interval overlaps and passage reconstruction",
    result_kind="exact", difficulty="introductory", cross_check=_chunk_check, visual_family="plot",
    tags=("rag", "chunking"))


# ============================================================================ dense embeddings & similarity


def _emb_compute(p):
    q = QUERIES[p["query"]][0]
    lsa = rt.tfidf_svd_embeddings(DOCS, 2)
    qv = rt.embed_query_lsa(q, lsa)
    E = lsa["embeddings"]
    nn = rt.exact_nearest_neighbors(qv, E, 3, metric=p["metric"])
    sims = {m: [rt.similarity(qv, row, m) for row in E] for m in ("cosine", "dot", "euclidean")}
    return {"query": q, "embeddings": E, "query_vec": qv, "scores": nn["scores"], "top": nn["indices"],
            "cosine": sims["cosine"], "dot": sims["dot"], "euclidean": sims["euclidean"],
            "singular_values": lsa["singular_values"][:2], "doc_tokens": _doc_tokens(),
            "best_score": float(nn["scores"][nn["indices"][0]])}


def _emb_oracle(p, e):
    vocab, X = ref.loop_tfidf(e["doc_tokens"])
    s = np.linalg.svd(np.array(X), compute_uv=False)[:2]
    E, q = e["embeddings"], e["query_vec"]
    cos = [_cos(q, r) for r in E]
    dot = [sum(a * b for a, b in zip(q, r)) for r in E]
    euc = [-math.sqrt(sum((a - b) ** 2 for a, b in zip(q, r))) for r in E]
    chosen = {"cosine": cos, "dot": dot, "euclidean": euc}[p["metric"]]
    brute = sorted(range(len(E)), key=lambda i: (-chosen[i], i))[:3]
    return [all_close("singular_values", e["singular_values"], s, tol=1e-9, method="numpy SVD of a loop-built TF-IDF matrix"),
            all_close("cosine_by_loops", e["cosine"], cos, tol=1e-10, method="explicit sums"),
            all_close("dot_by_loops", e["dot"], dot, tol=1e-10, method="explicit sums"),
            all_close("euclid_by_loops", e["euclidean"], euc, tol=1e-10, method="explicit sums"),
            holds("top3_brute_force", e["top"] == brute, f"top-3 {brute}", "brute-force sort"),
            all_close("unit_norm", [math.hypot(*r) for r in E], [1.0] * len(E), tol=1e-9, method="row normalization"),
            holds("cosine_equals_dot_on_unit_vectors", max(abs(a - b) for a, b in zip(cos, dot)) < 1e-9,
                  "unit vectors: cosine = dot", "invariant")]


def _emb_teach(p, e):
    E, q = e["embeddings"], e["query_vec"]
    top = e["top"]
    segs = tuple(Segment(f"d{i}", (0.0, 0.0), (float(v[0]), float(v[1])),
                         role="highlight" if i == top[0] else ("secondary" if i in top else "tertiary"), label=SHORT[i])
                 for i, v in enumerate(E))
    qs = Segment("q", (0.0, 0.0), (float(q[0]), float(q[1])), role="primary", label="query")
    view = PlotView(
        title="Documents and a query as directions", x_range=(-1.3, 1.3), y_range=(-1.3, 1.3), equal_aspect=True,
        x_label="latent 1", y_label="latent 2", segments=segs + (qs,),
        beats=(Beat("Each document becomes a short vector: TF-IDF word weights compressed to two latent directions.",
                    show=tuple(s.id for s in segs), step="doc → TF-IDF → SVD → unit vector"),
               Beat(f"The query, {e['query']}, is embedded the same way.", show=("q",)),
               Beat(f"Similarity is the cosine of the angle between arrows; the closest is {SHORT[top[0]]}, at {fmt(e['cosine'][top[0]], 3)}.",
                    step=f"cos(q, {SHORT[top[0]]}) = {fmt(e['cosine'][top[0]], 3)}"),
               Beat(f"Ranked by {p['metric']}, the top three are {_ids(top)}.", step=f"top-3: {_ids(top)}")),
        panel_title="Vector similarity", evidence=("embeddings", "query_vec", "top"))
    rows = tuple((DOC_LABELS[i], fmt(e["cosine"][i], 3), fmt(e["dot"][i], 3), fmt(e["euclidean"][i], 3)) for i in range(len(E)))
    table = TableView(
        title="Three similarity measures", headers=("document", "cosine", "dot", "−distance"), rows=rows,
        beats=(Beat("Cosine ignores length, the dot product rewards it, and negative distance measures closeness of tips."),
               Beat("Because every vector here has length one, cosine and dot product agree and all three give the same ranking.")),
        evidence=("cosine", "dot", "euclidean"))
    return Teaching(
        hook="How can a computer tell that two sentences are about the same thing without reading them?",
        intuition="Turn each text into an arrow so that related texts point in similar directions; then compare angles.",
        steps=(Step("x_d = TF-IDF weights of document d", "Words become weighted counts."),
               Step("X ≈ U₂ S₂ V₂ᵀ;  e_d = normalize(row d of U₂S₂)", "SVD keeps the two strongest latent directions."),
               Step("cos(q, d) = q·d / (‖q‖‖d‖)", "Similarity is the cosine of the angle.")),
        visuals=(view, table),
        takeaway="Dense embeddings map texts to vectors; nearest-neighbour search by cosine finds related texts.",
        misconception=("the embedding dimensions have human-readable meanings",
                       "they are directions that compress co-occurrence patterns, not named features"),
        result_lines=(f"top match: {DOC_LABELS[top[0]]}", f"cosine = {fmt(e['cosine'][top[0]], 3)}"),
        practice=(Practice("Which document is the nearest neighbour of the query?", DOC_LABELS[top[0]],
                           "Pick the largest cosine."),),
        formal_note="Latent semantic analysis (truncated SVD of TF-IDF) stands in for a neural sentence encoder.",
        application="Semantic search, recommendation and the retrieval step of RAG pipelines.")


EMBEDDINGS = Capability(
    id="ml.applied_ai.embedding_similarity", domain="ai_ml", category=CAT, title="Dense embeddings and vector similarity",
    summary="Embed a corpus and a query with TF-IDF + SVD and rank documents by cosine, dot or distance.",
    objectives=("Build dense vectors for texts", "Compare cosine, dot-product and Euclidean similarity",
                "Rank documents by similarity"),
    topics=("Dense embeddings", "Vector similarity"),
    params=(p_choice("query", "water_tomatoes", tuple(QUERIES), "Query"),
            p_choice("metric", "cosine", ("cosine", "dot", "euclidean"), "Similarity measure for ranking")),
    examples=({"query": "water_tomatoes", "metric": "cosine"}, {"query": "aphids", "metric": "dot"},
              {"query": "warm_soil", "metric": "euclidean"}, {"query": "weeds", "metric": "cosine"}),
    invalid_examples=({"metric": "manhattan"}, {"query": "mars"}),
    assumptions=("Two-dimensional LSA embeddings of an eight-document corpus",),
    limitations=(TOY, "LSA embeddings capture word co-occurrence, not meaning the way neural encoders do"),
    compute=_emb_compute, oracle=_emb_oracle, teach=_emb_teach,
    oracle_method="Singular values of a loop-built TF-IDF matrix; similarities and ranking by explicit sums",
    result_kind="numerical", difficulty="introductory", visual_family="vector_plot", tags=("embeddings", "similarity"))


# ============================================================================ vector index & ANN


def _ann_compute(p):
    g = np.random.default_rng(p["seed"])
    data = g.standard_normal((p["n_points"], 2))
    idx = rt.lsh_index(data, p["n_planes"], seed=p["seed"] + 1)
    q = g.standard_normal(2)
    r = rt.lsh_query(idx, q, p["k"], max_hamming=p["max_hamming"])
    recalls, comps = [], []
    for j in range(20):
        qq = np.random.default_rng(p["seed"] + 100 + j).standard_normal(2)
        rr = rt.lsh_query(idx, qq, p["k"], max_hamming=p["max_hamming"])
        recalls.append(rr["recall"])
        comps.append(rr["comparisons"])
    return {"data": data, "planes": idx["planes"], "codes": idx["codes"], "query": q, "query_code": r["query_code"],
            "candidates": r["candidates"], "found": r["indices"], "exact": r["exact"], "recall": r["recall"],
            "comparisons": r["comparisons"], "n_buckets": len(idx["buckets"]),
            "mean_recall": float(np.mean(recalls)), "mean_comparisons": float(np.mean(comps)),
            "speedup": p["n_points"] / max(float(np.mean(comps)), 1.0)}


def _ann_oracle(p, e):
    D, P, q = e["data"], e["planes"], e["query"]
    codes = [[1 if sum(h[j] * x[j] for j in range(2)) >= 0 else 0 for h in P] for x in D]
    qc = [1 if sum(h[j] * q[j] for j in range(2)) >= 0 else 0 for h in P]
    cands = [i for i, c in enumerate(codes) if sum(a != b for a, b in zip(c, qc)) <= p["max_hamming"]]
    exact = sorted(range(len(D)), key=lambda i: (-_cos(q, D[i]), i))[:p["k"]]
    found = sorted(cands, key=lambda i: (-_cos(q, D[i]), i))[:p["k"]]
    return [holds("codes_by_sign", codes == e["codes"], "bits = [h·x ≥ 0] recomputed", "explicit dot products"),
            holds("candidates_by_hamming", cands == e["candidates"], f"{len(cands)} candidates", "explicit Hamming distance"),
            holds("exact_neighbours", exact == e["exact"], f"brute force {exact}", "brute-force cosine sort"),
            holds("ann_result", found == e["found"], "ranked candidates match", "brute-force over candidates"),
            close("recall", e["recall"], len(set(found) & set(exact)) / p["k"], method="set overlap")]


def _ann_teach(p, e):
    D, q = e["data"], e["query"]
    r = max(1.0, max(abs(v) for x in list(D) + [q] for v in x)) * 1.15
    lim = (-r, r)
    cset = set(e["candidates"])
    pts = tuple(Marker(f"p{i}", tuple(x), role="tertiary") for i, x in enumerate(D))
    hi = tuple(Marker(f"h{i}", tuple(D[i]), role="highlight") for i in sorted(cset))
    lines = tuple(Segment(f"l{j}", (-r * h[1] / math.hypot(*h), r * h[0] / math.hypot(*h)),
                          (r * h[1] / math.hypot(*h), -r * h[0] / math.hypot(*h)), role="secondary", arrow=False, dashed=True)
                  for j, h in enumerate(e["planes"]))
    qm = Marker("q", tuple(q), role="primary", label="query")
    view = PlotView(
        title="Hashing directions into buckets", x_range=lim, y_range=lim, equal_aspect=True, markers=pts + hi + (qm,),
        segments=lines,
        beats=(Beat(f"A vector index holds {p['n_points']} stored vectors. Brute force would compare the query with every one.",
                    show=tuple(m.id for m in pts)),
               Beat(f"Draw {p['n_planes']} random lines through the origin. Each point gets one bit per line: which side it is on.",
                    show=tuple(s.id for s in lines), step="bit_j(x) = [h_j · x ≥ 0]"),
               Beat(f"Points with the same bits share a bucket; here there are {e['n_buckets']} buckets.", show=("q",)),
               Beat(f"Only the {e['comparisons']} points within Hamming distance {p['max_hamming']} of the query's code are compared.",
                    show=tuple(m.id for m in hi), step=f"compared {e['comparisons']} of {p['n_points']}"),
               Beat(f"For this query, recall at {p['k']} is {fmt(e['recall'], 3)}; over twenty queries it averages {fmt(e['mean_recall'], 3)}.",
                    step=f"mean recall@{p['k']} = {fmt(e['mean_recall'], 3)}")),
        panel_title="Locality-sensitive hashing", evidence=("codes", "candidates", "recall"))
    table = TableView(
        title="Exact versus approximate", headers=("search", "comparisons", "recall"),
        rows=(("brute force", str(p["n_points"]), "1"), ("LSH (mean)", fmt(e["mean_comparisons"], 3), fmt(e["mean_recall"], 3))),
        beats=(Beat(f"On average the index compares {fmt(e['mean_comparisons'], 3)} vectors instead of {p['n_points']}, about {fmt(e['speedup'], 3)} times fewer.",
                    step=f"≈ {fmt(e['speedup'], 3)}× fewer comparisons"),
               Beat("The price is recall: a true neighbour on the other side of a line can be missed.")),
        evidence=("mean_comparisons", "mean_recall"))
    return Teaching(
        hook="A vector database holds millions of embeddings. How can it answer in milliseconds without checking them all?",
        intuition="Pre-sort vectors into buckets so that similar directions usually land together; then only search the query's bucket.",
        steps=(Step("bit_j(x) = [h_j · x ≥ 0], h_j random", "Random hyperplanes give each vector a binary code."),
               Step("P(bit agrees) = 1 − θ/π", "Vectors at a small angle usually agree on every bit."),
               Step("search only codes within Hamming radius r", "Compare a few candidates instead of all."),
               Step("recall@k = |found ∩ exact| / k", "Measure what the shortcut misses.")),
        visuals=(view, table),
        takeaway="Approximate nearest-neighbour indexes trade a little recall for far fewer comparisons.",
        misconception=("a vector database returns the exact nearest neighbours", "most use approximate indexes; recall below one is expected"),
        result_lines=(f"mean recall@{p['k']} = {fmt(e['mean_recall'], 3)}", f"mean comparisons = {fmt(e['mean_comparisons'], 3)}"),
        practice=(Practice("How many stored vectors were compared for this query?", str(e["comparisons"]),
                           "Count the points in buckets within the Hamming radius."),),
        formal_note="SimHash (Charikar); production indexes typically use graph (HNSW) or quantization (IVF-PQ) methods.",
        application="Vector databases behind semantic search and RAG.")


ANN = Capability(
    id="ml.applied_ai.vector_index_ann", domain="ai_ml", category=CAT, title="Vector databases and approximate nearest neighbours",
    summary="Index 2D vectors with random-hyperplane LSH and compare recall and work with brute force.",
    objectives=("Explain what a vector index stores", "Hash vectors with random hyperplanes", "Measure recall versus comparisons"),
    topics=("Vector databases", "Approximate nearest-neighbor search"),
    params=(p_int("n_points", 20, 10, 24, "Stored vectors"), p_int("n_planes", 4, 2, 8, "Random hyperplanes (bits)"),
            p_int("max_hamming", 0, 0, 2, "Hamming search radius"), p_int("k", 2, 1, 4, "Neighbours requested"),
            p_int("seed", 3, 0, 9999, "Seed for data and hyperplanes")),
    examples=({"n_points": 20, "n_planes": 4, "max_hamming": 0, "k": 2, "seed": 3},
              {"n_points": 24, "n_planes": 6, "max_hamming": 1, "k": 3, "seed": 8},
              {"n_points": 14, "n_planes": 3, "max_hamming": 0, "k": 1, "seed": 21}),
    invalid_examples=({"n_planes": 30}, {"k": 0}),
    assumptions=("Cosine similarity", "Vectors in the plane so the hyperplanes can be drawn"),
    limitations=(TOY, "Real embeddings have hundreds of dimensions and indexes hold millions of vectors"),
    compute=_ann_compute, oracle=_ann_oracle, teach=_ann_teach,
    oracle_method="Hash bits, Hamming candidates and exact neighbours recomputed with explicit loops",
    result_kind="sampled", difficulty="intermediate", prerequisites=("ml.applied_ai.embedding_similarity",),
    visual_family="plot", tags=("vector database", "ann", "lsh"))


# ============================================================================ BM25


def _bm25_compute(p):
    q = QUERIES[p["query"]][0]
    r = rt.bm25(q, DOCS, k1=p["k1"], b=p["b"])
    terms = list(r["idf"])
    cum, frames = np.zeros(len(DOCS)), []
    for j, t in enumerate(terms):
        cum = cum + np.array([row[t] for row in r["contributions"]])
        frames.append((float(j + 1), cum.tolist()))
    return {"query": q, "terms": terms, "idf": [r["idf"][t] for t in terms], "scores": r["scores"], "ranking": r["ranking"],
            "frames": frames, "avgdl": r["avgdl"], "doc_tokens": _doc_tokens(), "query_tokens": _tokens(q),
            "top_score": float(r["scores"][r["ranking"][0]]),
            "top_contrib": [r["contributions"][r["ranking"][0]][t] for t in terms]}


def _bm25_oracle(p, e):
    s = ref.loop_bm25(e["query_tokens"], e["doc_tokens"], p["k1"], p["b"])
    N = len(DOCS)
    idf = [math.log((N - sum(1 for d in e["doc_tokens"] if t in d) + 0.5) / (sum(1 for d in e["doc_tokens"] if t in d) + 0.5) + 1)
           for t in e["terms"]]
    rank = sorted(range(N), key=lambda i: (-s[i], i))
    return [all_close("bm25_loops", e["scores"], s, tol=1e-9, method="explicit-loop Okapi BM25"),
            all_close("idf", e["idf"], idf, tol=1e-9, method="document-frequency count"),
            holds("ranking", rank == e["ranking"], f"ranking {rank}", "sort of loop scores"),
            close("contributions_sum", sum(e["top_contrib"]), e["top_score"], tol=1e-9, method="score = sum of term contributions")]


def _bm25_teach(p, e):
    frames = e["frames"]
    top = e["ranking"][0]
    bars = BarsView(
        title="BM25 adds up one query term at a time", values=tuple(frames[-1][1]), labels=SHORT,
        frames=((0.0, tuple([0.0] * len(DOCS)), ()),) + tuple((t, tuple(v), ()) for t, v in frames),
        beats=(Beat(f"The query is: {e['query']}. Each word adds evidence to every document that contains it."),
               Beat(f"Rare words weigh more: inverse document frequency of {e['terms'][int(np.argmax(e['idf']))]} is {fmt(max(e['idf']), 3)}.",
                    step="idf(t) = ln((N − df + ½)/(df + ½) + 1)"),
               Beat("Add the terms one by one and watch the scores grow.", animate=("bars", 0, len(frames)),
                    step="score = Σ idf · tf(k₁+1)/(tf + k₁(1 − b + b·|d|/avgdl))"),
               Beat(f"The winner is {SHORT[top]} with {fmt(e['top_score'], 3)}.", step=f"top: {SHORT[top]} = {fmt(e['top_score'], 3)}")),
        panel_title="Okapi BM25", evidence=("scores", "frames"))
    rows = tuple((t, fmt(i, 3), fmt(c, 3)) for t, i, c in zip(e["terms"], e["idf"], e["top_contrib"]))
    table = TableView(
        title=f"Why {SHORT[top]} wins", headers=("term", "idf", f"contribution to {SHORT[top]}"), rows=rows,
        beats=(Beat(f"Here is each query term's weight and what it contributed to {SHORT[top]}."),
               Beat(f"Term frequency saturates through k one equal to {fmt(p['k1'], 3)}, and long documents are discounted by b equal to {fmt(p['b'], 3)}.")),
        evidence=("idf", "top_contrib"))
    return Teaching(
        hook="Before neural search, how did search engines rank pages? The answer is still a strong baseline.",
        intuition="Reward documents that contain rare query words, with diminishing returns for repeats and a penalty for long documents.",
        steps=(Step("idf(t) = ln((N − df + ½)/(df + ½) + 1)", "Rare terms are informative."),
               Step("tf part = tf(k₁ + 1)/(tf + k₁(1 − b + b|d|/avgdl))", "Repeats saturate; long documents are normalized."),
               Step("score(d) = Σ_t idf(t) · tf part", "Sum over the query terms.")),
        visuals=(bars, table),
        takeaway="BM25 is a weighted, saturated word-match score; it is exact, fast and hard to beat on keyword queries.",
        misconception=("BM25 understands synonyms", "it only matches exact tokens; 'tomato' does not match 'tomatoes'"),
        result_lines=(f"top document: {DOC_LABELS[top]}", f"score = {fmt(e['top_score'], 3)}"),
        practice=(Practice("Which document ranks first for this query?", DOC_LABELS[top], "Sum the term contributions."),),
        application="Elasticsearch, Lucene and the sparse half of hybrid retrieval.")


BM25 = Capability(
    id="ml.applied_ai.bm25_ranking", domain="ai_ml", category=CAT, title="BM25 ranking",
    summary="Score documents term by term with Okapi BM25 and see how k₁ and b shape the ranking.",
    objectives=("Compute inverse document frequency", "Explain term-frequency saturation and length normalization",
                "Rank documents with BM25"),
    topics=("BM25",),
    params=(p_choice("query", "water_tomatoes", tuple(QUERIES), "Query"),
            p_float("k1", 1.5, 0.5, 3.0, "Term-frequency saturation k₁"), p_float("b", 0.75, 0.0, 1.0, "Length normalization b")),
    examples=({"query": "water_tomatoes", "k1": 1.5, "b": 0.75}, {"query": "aphids", "k1": 1.2, "b": 0.0},
              {"query": "warm_soil", "k1": 2.0, "b": 1.0}),
    invalid_examples=({"k1": 9.0}, {"b": 1.5}),
    assumptions=("Lower-cased word tokens without stemming",), limitations=(TOY,),
    compute=_bm25_compute, oracle=_bm25_oracle, teach=_bm25_teach,
    oracle_method="Explicit-loop BM25 reference and document-frequency recount", result_kind="exact",
    difficulty="introductory", visual_family="bars", tags=("retrieval", "bm25"))


# ============================================================================ hybrid retrieval


def _dense_scores(q: str) -> np.ndarray:
    lsa = rt.tfidf_svd_embeddings(DOCS, 2)
    qv = rt.embed_query_lsa(q, lsa)
    return np.array([rt.similarity(qv, row) for row in lsa["embeddings"]])


def _hyb_compute(p):
    q, rel = QUERIES[p["query"]]
    sparse = rt.bm25(q, DOCS)["scores"]
    dense = _dense_scores(q)
    rs = sorted(range(len(DOCS)), key=lambda i: (-sparse[i], i))
    rd = sorted(range(len(DOCS)), key=lambda i: (-dense[i], i))
    rrf = rt.reciprocal_rank_fusion([rs, rd], k=p["rrf_k"])
    wf = rt.weighted_fusion({"bm25": sparse, "dense": dense}, {"bm25": 1 - p["dense_weight"], "dense": p["dense_weight"]})
    sweep = []
    for w in np.linspace(0, 1, 6):
        f = rt.weighted_fusion({"bm25": sparse, "dense": dense}, {"bm25": 1 - w, "dense": w})
        sweep.append((float(w), f["fused"].tolist()))
    k = len(rel)
    return {"query": q, "relevant": list(rel), "bm25": sparse, "dense": dense, "rank_bm25": rs, "rank_dense": rd,
            "rrf_scores": [rrf["scores"][i] for i in range(len(DOCS))], "rank_rrf": rrf["ranking"],
            "rrf_max_score": 2.0 / (p["rrf_k"] + 1),
            "fused": wf["fused"], "rank_fused": wf["ranking"], "sweep": sweep,
            "recall_bm25": rt.recall_at_k(rs, rel, k), "recall_dense": rt.recall_at_k(rd, rel, k),
            "recall_rrf": rt.recall_at_k(rrf["ranking"], rel, k), "recall_fused": rt.recall_at_k(wf["ranking"], rel, k)}


def _hyb_oracle(p, e):
    rrf = ref.counter_rrf([e["rank_bm25"], e["rank_dense"]], p["rrf_k"])
    mm = lambda s: [(x - min(s)) / (max(s) - min(s)) if max(s) > min(s) else 0.0 for x in s]  # noqa: E731
    w = p["dense_weight"]
    fused = [(1 - w) * a + w * b for a, b in zip(mm(e["bm25"]), mm(e["dense"]))]
    k = len(e["relevant"])
    return [all_close("rrf_exact", e["rrf_scores"], [rrf[i] for i in range(len(DOCS))], tol=1e-9, method="exact Fraction RRF"),
            all_close("weighted_fusion", e["fused"], fused, tol=1e-9, method="min-max normalization by hand"),
            holds("rrf_ranking", e["rank_rrf"] == sorted(range(len(DOCS)), key=lambda i: (-rrf[i], str(i))),
                  "ranking sorted by RRF score", "sort"),
            close("recall_rrf", e["recall_rrf"], ref.brute_precision_recall(e["rank_rrf"], set(e["relevant"]), k)[1],
                  method="brute-force recall")]


def _hyb_teach(p, e):
    sw = e["sweep"]
    bars = BarsView(
        title="Blending keyword and dense scores", values=tuple(e["fused"]), labels=SHORT,
        frames=tuple((w, tuple(v), tuple(e["relevant"])) for w, v in sw),
        beats=(Beat(f"Query: {e['query']}. BM25 matches exact words; the dense model matches overall direction.",
                    step="normalize each score list to [0, 1]"),
               Beat("Slide the blend weight from pure keyword to pure dense; highlighted bars are the truly relevant documents.",
                    animate=("bars", 0, len(sw) - 1), step="fused = (1 − w)·bm25 + w·dense"),
               Beat(f"At weight {fmt(p['dense_weight'], 3)}, the top three are {_ids(e['rank_fused'][:3])}.",
                    step=f"top-3: {_ids(e['rank_fused'][:3])}")),
        panel_title="Weighted fusion", evidence=("fused", "sweep"))
    k = len(e["relevant"])
    table = TableView(
        title="Reciprocal rank fusion", headers=("method", "top three", f"recall@{k}"),
        rows=(("BM25", _ids(e["rank_bm25"][:3]), fmt(e["recall_bm25"], 3)),
              ("dense", _ids(e["rank_dense"][:3]), fmt(e["recall_dense"], 3)),
              ("RRF", _ids(e["rank_rrf"][:3]), fmt(e["recall_rrf"], 3)),
              ("weighted", _ids(e["rank_fused"][:3]), fmt(e["recall_fused"], 3))),
        beats=(Beat(f"Reciprocal rank fusion ignores raw scores and adds one over k plus rank, with k equal to {p['rrf_k']}.",
                    step="RRF(d) = Σ_r 1/(k + rank_r(d))"),
               Beat(f"Recall at {k}: BM25 {fmt(e['recall_bm25'], 3)}, dense {fmt(e['recall_dense'], 3)}, fused by rank {fmt(e['recall_rrf'], 3)}.")),
        panel_title="Hybrid retrieval", evidence=("rrf_scores", "recall_rrf"))
    return Teaching(
        hook="Keyword search misses paraphrases; embedding search misses exact names. Can you have both?",
        intuition="Run both retrievers and merge their lists so each covers the other's blind spots.",
        steps=(Step("normalize: s' = (s − min)/(max − min)", "Put both score lists on a common scale."),
               Step("weighted: (1 − w)·s'_bm25 + w·s'_dense", "Blend with one weight."),
               Step("RRF(d) = Σ_r 1/(k + rank_r(d))", "Or fuse ranks only, which needs no calibration.")),
        visuals=(bars, table),
        takeaway="Hybrid retrieval fuses sparse and dense rankings, either by normalized scores or by reciprocal ranks.",
        misconception=("dense retrieval makes keyword search obsolete", "exact-match signals still win on names, codes and rare words"),
        result_lines=(f"RRF top-3: {_ids(e['rank_rrf'][:3])}", f"recall@{k}: RRF {fmt(e['recall_rrf'], 3)}"),
        practice=(Practice(f"What is the RRF score of the document ranked first by both lists with k = {p['rrf_k']}?",
                           fmt(e["rrf_max_score"], 4), "Add 1/(k + 1) twice."),),
        application="Production RAG search stacks combine BM25 with vector search, often by RRF.")


HYBRID = Capability(
    id="ml.applied_ai.hybrid_retrieval", domain="ai_ml", category=CAT, title="Hybrid retrieval",
    summary="Fuse BM25 and dense rankings by weighted scores and by reciprocal rank fusion.",
    objectives=("Normalize and blend score lists", "Compute reciprocal rank fusion", "Compare recall of fused rankings"),
    topics=("Hybrid retrieval",),
    params=(p_choice("query", "water_tomatoes", tuple(QUERIES), "Query"),
            p_float("dense_weight", 0.5, 0.0, 1.0, "Weight on the dense score"), p_int("rrf_k", 60, 1, 100, "RRF constant k")),
    examples=({"query": "water_tomatoes", "dense_weight": 0.5, "rrf_k": 60}, {"query": "weeds", "dense_weight": 0.3, "rrf_k": 10},
              {"query": "warm_soil", "dense_weight": 0.7, "rrf_k": 60}),
    invalid_examples=({"dense_weight": 1.5}, {"rrf_k": 0}),
    assumptions=("Sparse = BM25 (k₁ = 1.5, b = 0.75); dense = 2D LSA cosine",), limitations=(TOY,),
    compute=_hyb_compute, oracle=_hyb_oracle, teach=_hyb_teach,
    oracle_method="Exact Fraction RRF reference, hand min-max fusion, brute-force recall",
    result_kind="exact", difficulty="intermediate",
    prerequisites=("ml.applied_ai.bm25_ranking", "ml.applied_ai.embedding_similarity"), visual_family="bars",
    tags=("retrieval", "fusion"))


# ============================================================================ reranking

_STOP = frozenset("a an the of to in on at is are was were be by for and or with as it its this that".split())


def _rr_compute(p):
    q = QUERIES[p["query"]][0]
    first = rt.bm25(q, DOCS)["ranking"][:p["candidates"]]
    rr = rt.rerank(q, [DOCS[i] for i in first])
    order = [first[i] for i in rr["ranking"]]
    feats = [r["features"] for r in rr["rows"]]
    return {"query": q, "first_stage": first, "reranked": order, "scores": [r["score"] for r in rr["rows"]],
            "coverage": [f["coverage"] for f in feats], "bigram": [f["bigram"] for f in feats],
            "proximity": [f["proximity"] for f in feats], "length": [f["length"] for f in feats],
            "weights": [rt.RERANK_WEIGHTS[k] for k in ("coverage", "bigram", "proximity", "length")],
            "query_terms": [t for t in _tokens(q) if t not in _STOP],
            "cand_tokens": [_tokens(DOCS[i]) for i in first]}


def _rr_oracle(p, e):
    q = e["query_terms"]
    qb = set(zip(q, q[1:]))
    checks, scores = [], []
    for j, d in enumerate(e["cand_tokens"]):
        matched = {t for t in q if t in d}
        cov = len(matched) / len(set(q))
        big = len(qb & set(zip(d, d[1:]))) / len(qb) if qb else 0.0
        best = len(d)
        for s in range(len(d)):
            for t in range(s, len(d)):
                if matched and matched <= set(d[s:t + 1]):
                    best = min(best, t - s + 1)
                    break
        prox = len(matched) / best if matched else 0.0
        ln = math.log1p(len(d)) / 10
        w = e["weights"]
        scores.append(w[0] * cov + w[1] * big + w[2] * prox + w[3] * ln)
        checks.append(abs(cov - e["coverage"][j]) + abs(big - e["bigram"][j]) + abs(prox - e["proximity"][j]) < 1e-9)
    order = [e["first_stage"][i] for i in sorted(range(len(scores)), key=lambda i: (-scores[i], i))]
    return [holds("features_brute_force", all(checks), "coverage, bigram and proximity recomputed", "brute-force windows"),
            all_close("scores", e["scores"], scores, tol=1e-9, method="linear score by hand"),
            holds("reranked_order", order == e["reranked"], f"order {order}", "sort")]


def _rr_teach(p, e):
    n = len(e["first_stage"])
    before = [0.0] * len(DOCS)
    after = [0.0] * len(DOCS)
    for j, i in enumerate(e["first_stage"]):
        before[i] = float(n - j)
        after[i] = e["scores"][j]
    bars = BarsView(
        title="Second-stage scores for the shortlist", values=tuple(after), labels=SHORT,
        beats=(Beat(f"Stage one: BM25 shortlists {n} candidates, in order {_ids(e['first_stage'])}.",
                    step=f"shortlist: {_ids(e['first_stage'])}"),
               Beat("Stage two scores each candidate on richer query–document features.",
                    step="score = 2·coverage + bigram + proximity − 0.2·length"),
               Beat(f"The new order is {_ids(e['reranked'])}.", step=f"reranked: {_ids(e['reranked'])}")),
        panel_title="Rerank the shortlist", evidence=("scores", "reranked"))
    rows = tuple((SHORT[i], fmt(e["coverage"][j], 3), fmt(e["bigram"][j], 3), fmt(e["proximity"][j], 3), fmt(e["scores"][j], 3))
                 for j, i in enumerate(e["first_stage"]))
    table = TableView(
        title="Features behind the new order", headers=("doc", "coverage", "bigram", "proximity", "score"), rows=rows,
        beats=(Beat("Coverage is the share of query words present, bigram the share of query word pairs, proximity how tightly they cluster."),
               Beat("A learned cross-encoder would replace this fixed formula, but the two-stage shape is the same.")),
        evidence=("coverage", "bigram", "proximity"))
    return Teaching(
        hook="The first retriever is fast but crude. How do search systems fix its top results without slowing down?",
        intuition="Retrieve a small shortlist cheaply, then spend more computation per document only on that shortlist.",
        steps=(Step("stage 1: top-k by a cheap scorer (BM25)", "Fast recall over the whole corpus."),
               Step("stage 2: score(q, d) from joint query–document features", "Slower, more precise scoring of k items."),
               Step("here: 2·coverage + 1·bigram + 1·proximity − 0.2·length", "A fixed linear scorer stands in for a cross-encoder.")),
        visuals=(bars, table),
        takeaway="Reranking applies an expensive, more precise scorer to a cheap retriever's shortlist.",
        misconception=("reranking can recover documents the first stage missed", "it only reorders the shortlist; recall is set by stage one"),
        result_lines=(f"reranked top: {DOC_LABELS[e['reranked'][0]]}",),
        practice=(Practice("Which document is first after reranking?", DOC_LABELS[e["reranked"][0]], "Take the highest stage-two score."),),
        application="Cross-encoder rerankers in RAG and web search.")


RERANK = Capability(
    id="ml.applied_ai.reranking", domain="ai_ml", category=CAT, title="Two-stage reranking",
    summary="Rerank a BM25 shortlist with query–document features and compare the orders.",
    objectives=("Explain retrieve-then-rerank", "Compute pairwise query–document features"),
    topics=("Reranking",),
    params=(p_choice("query", "water_tomatoes", tuple(QUERIES), "Query"), p_int("candidates", 4, 2, 6, "Shortlist size")),
    examples=({"query": "water_tomatoes", "candidates": 4}, {"query": "warm_soil", "candidates": 5},
              {"query": "weeds", "candidates": 3}),
    invalid_examples=({"candidates": 1}, {"query": "rockets"}),
    assumptions=("Fixed feature weights",),
    limitations=(TOY, "The reranker is a fixed linear scorer, not a learned cross-encoder"),
    compute=_rr_compute, oracle=_rr_oracle, teach=_rr_teach,
    oracle_method="Features recomputed by brute-force window enumeration and a hand-written linear score",
    result_kind="exact", difficulty="intermediate", prerequisites=("ml.applied_ai.bm25_ranking",), visual_family="bars",
    tags=("retrieval", "rerank"))

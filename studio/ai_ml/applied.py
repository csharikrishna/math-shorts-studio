"""Applied AI capabilities: thin teaching layers over ``studio.mathcore.ml.retrieval``.

Retrieval, RAG, adaptation, compression and serving lessons on a tiny fixed gardening corpus.
Embeddings are LSA (TF-IDF + SVD), not neural; the grounding check is a token-overlap heuristic;
the agent is a fixed rule-based planner; the serving model is illustrative arithmetic. Each
limitation is stated in the capability. ``compute`` only arranges inputs and calls the engine;
``oracle`` re-derives results with ``studio.mathcore.reference.ml_seq_ref``, exact arithmetic,
brute force, or invariants.
"""

from __future__ import annotations

from fractions import Fraction
import math

import numpy as np

from studio.advanced.capability import (
    Capability, Practice, Step, Teaching, all_close, close, fmt, holds, p_bool, p_choice, p_float, p_int,
    p_int_vector, p_vector,
)
from studio.advanced.visuals import (
    BarsView, Beat, Curve, HeatmapView, Marker, Mover, NetworkView, PlotView, Segment, TableView, padded_range,
)
from studio.mathcore.ml import retrieval as rt
from studio.mathcore.ml import text as tx
from studio.mathcore.reference import ml_seq_ref as ref

CAT = "applied_ai"
TOY = "Simplified educational model on a tiny fixed corpus; production systems use learned models at scale."

DOCS = (
    "Tomato plants need full sun and warm soil. Water tomatoes deeply at the base twice a week.",
    "Basil grows quickly in warm weather. Pinch the flowers so the basil keeps producing leaves.",
    "Compost improves soil structure and feeds earthworms. Turn the compost pile every few weeks.",
    "Overwatering causes root rot in most potted plants. Let the soil dry between waterings.",
    "Aphids suck sap from young leaves. Spray aphids with soapy water or invite ladybugs.",
    "Mulch keeps soil moist and blocks weeds. Spread mulch around tomatoes after planting.",
    "Seeds sprout faster in warm soil. A heat mat helps tomato and pepper seeds sprout.",
    "Pruning tomato suckers sends energy to the fruit. Remove suckers below the first flowers.",
)
DOC_LABELS = ("D0 tomato sun", "D1 basil", "D2 compost", "D3 overwater", "D4 aphids", "D5 mulch", "D6 seeds",
              "D7 pruning")
SHORT = tuple(f"D{i}" for i in range(len(DOCS)))
QUERIES = {
    "water_tomatoes": ("how often should I water tomatoes", (0, 3)),
    "aphids": ("how do I remove aphids from leaves", (4,)),
    "warm_soil": ("why does warm soil help seeds sprout", (6, 0)),
    "weeds": ("what keeps soil moist and stops weeds", (5, 2)),
}


def _tokens(text: str) -> list[str]:
    return tx.word_tokenize(tx.normalize_text(text)["normalized"])


def _doc_tokens() -> list[list[str]]:
    return [_tokens(d) for d in DOCS]


def _pt(v) -> str:
    return "(" + ", ".join(fmt(x, 3) for x in v) + ")"


def _ids(xs) -> str:
    return ", ".join(SHORT[i] for i in xs)


def _cos(a, b) -> float:
    num = sum(x * y for x, y in zip(a, b))
    return num / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


# ============================================================================ chunking

PASSAGES = {"garden": " ".join(DOCS[:4]), "pests": " ".join(DOCS[4:])}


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


# ============================================================================ retrieval evaluation


def _eval_compute(p):
    rows = []
    for name, (q, rel) in QUERIES.items():
        rank = rt.bm25(q, DOCS, k1=p["k1"], b=p["b"])["ranking"]
        m = rt.evaluate_retrieval(rank, rel, p["k"])
        rows.append({"query": name, "ranking": rank, "relevant": list(rel), **m})
    return {"rows": rows, "map_precision": float(np.mean([r["precision"] for r in rows])),
            "mean_recall": float(np.mean([r["recall"] for r in rows])),
            "mrr": rt.mean_reciprocal_rank([(r["ranking"], r["relevant"]) for r in rows]),
            "mean_ndcg": float(np.mean([r["ndcg"] for r in rows]))}


def _eval_oracle(p, e):
    out = []
    for r in e["rows"]:
        pr, rc = ref.brute_precision_recall(r["ranking"], set(r["relevant"]), p["k"])
        nd = ref.brute_ndcg(r["ranking"], {d: 1 for d in r["relevant"]}, p["k"])
        out.append(abs(pr - r["precision"]) + abs(rc - r["recall"]) + abs(nd - r["ndcg"])
                   + abs(ref.brute_reciprocal_rank(r["ranking"], set(r["relevant"])) - r["reciprocal_rank"]) < 1e-12)
    mrr = sum(ref.brute_reciprocal_rank(r["ranking"], set(r["relevant"])) for r in e["rows"]) / len(e["rows"])
    return [holds("per_query_metrics", all(out), "P@k, R@k, RR and nDCG recomputed", "brute force incl. ideal-order search"),
            close("mrr", e["mrr"], mrr, tol=1e-12, method="mean of brute-force reciprocal ranks")]


def _eval_teach(p, e):
    rows = e["rows"]
    k = p["k"]
    table = TableView(
        title=f"Scoring BM25 on four judged queries (k = {k})", headers=("query", f"P@{k}", f"R@{k}", "RR", f"nDCG@{k}"),
        rows=tuple((r["query"].replace("_", " "), fmt(r["precision"], 3), fmt(r["recall"], 3), fmt(r["reciprocal_rank"], 3),
                    fmt(r["ndcg"], 3)) for r in rows),
        beats=(Beat("Each query comes with human judgements of which documents are relevant."),
               Beat(f"Precision at {k} asks how many of the top {k} are relevant; recall at {k} asks how many relevant ones made it.",
                    step=f"P@k = hits/k,  R@k = hits/|relevant|"),
               Beat("Reciprocal rank rewards putting the first relevant document early; nDCG discounts each hit by its position.",
                    step="nDCG = Σ gᵢ/log₂(i+1) ÷ ideal"),
               Beat(f"Averaged over queries: mean reciprocal rank {fmt(e['mrr'], 3)}, mean nDCG {fmt(e['mean_ndcg'], 3)}.",
                    step=f"MRR = {fmt(e['mrr'], 3)}")),
        panel_title="Retrieval metrics", evidence=("rows", "mrr"))
    bars = BarsView(
        title="Averages over the query set", values=(e["map_precision"], e["mean_recall"], e["mrr"], e["mean_ndcg"]),
        labels=(f"P@{k}", f"R@{k}", "MRR", f"nDCG@{k}"),
        beats=(Beat("No single number tells the whole story: precision and recall pull in opposite directions as k grows."),),
        evidence=("map_precision", "mean_recall", "mrr", "mean_ndcg"))
    first = rows[0]
    return Teaching(
        hook="Your search returns plausible results. How do you prove it is better than yesterday's version?",
        intuition="Fix a set of questions with known right answers, then score where the right answers appear in each ranking.",
        steps=(Step("P@k = |top-k ∩ relevant| / k", "How clean is the top of the list?"),
               Step("R@k = |top-k ∩ relevant| / |relevant|", "How much of what matters was found?"),
               Step("RR = 1 / rank of first relevant;  MRR = mean over queries", "How soon is the first hit?"),
               Step("nDCG@k = DCG@k / ideal DCG@k", "Position-discounted gain, scaled to [0, 1].")),
        visuals=(table, bars),
        takeaway="Retrieval quality is measured against judged queries with rank-aware metrics such as recall@k, MRR and nDCG.",
        misconception=("high precision means the system finds everything", "precision ignores relevant documents that were never retrieved"),
        result_lines=(f"MRR = {fmt(e['mrr'], 3)}", f"mean nDCG@{k} = {fmt(e['mean_ndcg'], 3)}"),
        practice=(Practice(f"What is recall@{k} for the first query?", fmt(first["recall"], 3), "Hits in the top k over relevant documents."),),
        application="Offline evaluation of search and RAG retrievers before deployment.")


EVALUATION = Capability(
    id="ml.applied_ai.retrieval_evaluation", domain="ai_ml", category=CAT, title="Retrieval evaluation",
    summary="Score BM25 on judged queries with precision@k, recall@k, MRR and nDCG.",
    objectives=("Compute precision and recall at k", "Compute reciprocal rank and MRR", "Compute nDCG"),
    topics=("Retrieval evaluation",),
    params=(p_int("k", 2, 1, 5, "Cut-off k"), p_float("k1", 1.5, 0.5, 3.0, "BM25 k₁"), p_float("b", 0.75, 0.0, 1.0, "BM25 b")),
    examples=({"k": 2, "k1": 1.5, "b": 0.75}, {"k": 3, "k1": 1.2, "b": 0.3}, {"k": 1, "k1": 2.0, "b": 1.0}),
    invalid_examples=({"k": 0}, {"k": 9}),
    assumptions=("Binary relevance judgements fixed in advance",), limitations=(TOY, "Four queries are far too few for real conclusions"),
    compute=_eval_compute, oracle=_eval_oracle, teach=_eval_teach,
    oracle_method="Brute-force precision, recall, reciprocal rank and nDCG with ideal order found by enumeration",
    result_kind="exact", difficulty="introductory", prerequisites=("ml.applied_ai.bm25_ranking",), visual_family="table",
    tags=("evaluation", "retrieval"))


# ============================================================================ RAG context construction


def _ctx_compute(p):
    q = QUERIES[p["query"]][0]
    rank = rt.bm25(q, DOCS)["ranking"][:p["top_n"]]
    chunks = [{"text": DOCS[i]} for i in rank]
    c = rt.build_context(chunks, p["token_budget"])
    costs = [t["tokens"] for t in c["trace"]]
    kept_docs = [rank[i] for i in c["kept"]]
    frames, kept = [], set()
    for t in c["trace"]:
        if t["action"] == "kept":
            kept.add(rank[t["rank"]])
        frames.append((float(t["rank"] + 1), [float(len(tx.word_tokenize(DOCS[i]))) if i in kept else 0.0 for i in range(len(DOCS))],
                       [rank[t["rank"]]]))
    return {"query": q, "retrieved": rank, "trace": c["trace"], "costs": costs, "kept_docs": kept_docs,
            "tokens_used": c["tokens_used"], "frames": frames,
            "doc_lengths": [len(tx.word_tokenize(d)) for d in DOCS], "skipped": [rank[t["rank"]] for t in c["trace"] if t["action"] == "skipped"],
            "prompt_docs": _ids(kept_docs)}


def _ctx_oracle(p, e):
    toks = e["query"]
    s = ref.loop_bm25(_tokens(toks), _doc_tokens())
    rank = sorted(range(len(DOCS)), key=lambda i: (-s[i], i))[:p["top_n"]]
    used, ok = 0, True
    for t in e["trace"]:
        if t["action"] == "kept":
            ok &= used + t["tokens"] <= p["token_budget"]
            used += t["tokens"]
        else:
            ok &= used + t["tokens"] > p["token_budget"]
    sep_ok = all(t["tokens"] == e["doc_lengths"][e["retrieved"][t["rank"]]] + (1 if any(
        u["action"] == "kept" for u in e["trace"][:t["rank"]]) else 0) for t in e["trace"])
    return [holds("retrieval_order", rank == e["retrieved"], f"top-{p['top_n']} {rank}", "loop BM25 reference"),
            holds("greedy_decisions", ok, "each kept chunk fit; each skipped chunk did not", "budget arithmetic"),
            holds("costs", sep_ok, "cost = chunk tokens + separator after the first kept chunk", "token count"),
            holds("budget", e["tokens_used"] <= p["token_budget"] and e["tokens_used"] == used,
                  f"{e['tokens_used']} ≤ {p['token_budget']}", "sum of kept costs")]


def _ctx_teach(p, e):
    frames = e["frames"]
    bars = BarsView(
        title="Filling the context window", values=tuple(frames[-1][1]), labels=SHORT,
        frames=((0.0, tuple([0.0] * len(DOCS)), ()),) + tuple((t, tuple(v), tuple(h)) for t, v, h in frames),
        beats=(Beat(f"Question: {e['query']}. The retriever returns, in order, {_ids(e['retrieved'])}.",
                    step=f"retrieved: {_ids(e['retrieved'])}"),
               Beat(f"The prompt has room for {p['token_budget']} tokens of context. Walk down the list and add each chunk that still fits.",
                    animate=("bars", 0, len(frames)), step="keep if used + cost ≤ budget"),
               Beat(f"The context holds {_ids(e['kept_docs']) or 'nothing'}, using {e['tokens_used']} tokens.",
                    step=f"used {e['tokens_used']} / {p['token_budget']}"),
               Beat("The language model then answers using only this assembled context, with each chunk marked so the answer can cite it.")),
        panel_title="Context construction", evidence=("trace", "tokens_used"))
    flow = NetworkView(
        title="Retrieval-augmented generation", nodes=((-2.6, 0.0), (-1.3, 1.2), (0.0, 0.0), (1.3, 1.2), (2.6, 0.0)),
        labels=("question", "retriever", "context builder", "language model", "cited answer"),
        edges=((0, 1), (1, 2), (0, 2), (2, 3), (3, 4)), conceptual=True,
        beats=(Beat("Retrieval-augmented generation is a pipeline: retrieve, assemble context, then generate."),
               Beat("This diagram is a conceptual map of the data flow, not a computed model.")))
    return Teaching(
        hook="A language model does not know your private documents. How can it still answer from them?",
        intuition="Look up the relevant passages first, paste the best ones into the prompt, and ask the model to answer from them.",
        steps=(Step("retrieve: rank chunks by relevance to the question", "Search the knowledge base."),
               Step("pack: add chunks in rank order while tokens ≤ budget", "The prompt has a fixed size."),
               Step("generate: answer conditioned on the packed context", "The model reads the evidence it was given.")),
        visuals=(bars, flow),
        takeaway="RAG grounds generation in retrieved text; context construction decides which chunks fit the token budget.",
        misconception=("more retrieved text always helps", "beyond the budget chunks are dropped, and noisy chunks can mislead the model"),
        result_lines=(f"context: {_ids(e['kept_docs']) or 'none'}", f"{e['tokens_used']} of {p['token_budget']} tokens"),
        practice=(Practice("Which retrieved chunks were skipped for lack of room?", _ids(e["skipped"]) or "none",
                           "A chunk is skipped when its cost exceeds the remaining budget."),),
        application="Chatbots over company documents, code assistants with repository search, and cited question answering.")


CONTEXT = Capability(
    id="ml.applied_ai.rag_context_construction", domain="ai_ml", category=CAT,
    title="Retrieval-augmented generation: building the context",
    summary="Retrieve chunks with BM25 and greedily pack them into a token budget.",
    objectives=("Describe the RAG pipeline", "Pack retrieved chunks under a token budget"),
    topics=("Retrieval-augmented generation", "Context construction"),
    params=(p_choice("query", "water_tomatoes", tuple(QUERIES), "Question"), p_int("top_n", 4, 2, 6, "Chunks retrieved"),
            p_int("token_budget", 40, 10, 90, "Context budget in tokens")),
    examples=({"query": "water_tomatoes", "top_n": 4, "token_budget": 40}, {"query": "aphids", "top_n": 3, "token_budget": 25},
              {"query": "weeds", "top_n": 5, "token_budget": 60}),
    invalid_examples=({"token_budget": 5}, {"top_n": 9}),
    assumptions=("Each document is one chunk", "One separator token between chunks"),
    limitations=(TOY, "The generation step is described, not performed: no language model is called"),
    compute=_ctx_compute, oracle=_ctx_oracle, teach=_ctx_teach,
    oracle_method="Loop BM25 retrieval order and re-checked greedy budget decisions",
    result_kind="exact", difficulty="introductory", prerequisites=("ml.applied_ai.bm25_ranking",), visual_family="bars",
    tags=("rag", "context"))


# ============================================================================ grounding & hallucination checks

ANSWERS = {
    "supported": "Water tomatoes deeply at the base. Overwatering causes root rot in potted plants.",
    "hallucinated": "Water tomatoes deeply at the base. Tomatoes need daily fertilizer and pruning at midnight.",
    "negated": "Water tomatoes deeply at the base. Tomato plants need no sun and cold soil.",
}


def _gr_compute(p):
    q = QUERIES["water_tomatoes"][0]
    rank = rt.bm25(q, DOCS)["ranking"][:3]
    chunks = [{"text": DOCS[i]} for i in rank]
    g = rt.grounded_support_check(ANSWERS[p["answer"]], chunks, threshold=p["threshold"])
    rows = g["sentences"]
    return {"question": q, "retrieved": rank, "sentences": [r["sentence"] for r in rows],
            "coverage": [r["coverage"] for r in rows], "best_chunk": [rank[r["chunk"]] if r["chunk"] is not None else -1 for r in rows],
            "supported": [r["supported"] for r in rows], "all_supported": g["all_supported"],
            "content_words": [r["content_words"] for r in rows], "chunk_tokens": [_tokens(DOCS[i]) for i in rank]}


def _gr_oracle(p, e):
    out = []
    for words, cov, sup in zip(e["content_words"], e["coverage"], e["supported"]):
        best = max((sum(1 for w in words if w in set(ct)) / len(words)) if words else 1.0 for ct in e["chunk_tokens"])
        out.append(abs(best - cov) < 1e-12 and (best >= p["threshold"]) == sup)
    return [holds("coverage_recomputed", all(out), "per-sentence best-chunk coverage recomputed", "set membership by hand"),
            holds("verdict", e["all_supported"] == all(e["supported"]), "answer verdict = all sentences supported", "invariant")]


def _gr_teach(p, e):
    n = len(e["sentences"])
    bars = BarsView(
        title="How much of each answer sentence the sources cover", values=tuple(e["coverage"]),
        labels=tuple(f"sentence {i + 1}" for i in range(n)),
        frames=((0.0, tuple([0.0] * n), ()), (1.0, tuple(e["coverage"]), tuple(i for i, s in enumerate(e["supported"]) if not s))),
        beats=(Beat(f"The model was given {_ids(e['retrieved'])} and wrote an answer. Is every sentence backed by a source?",
                    step=f"sources: {_ids(e['retrieved'])}"),
               Beat("For each sentence, find the source sharing the largest fraction of its content words.",
                    animate=("bars", 0, 1), step="coverage = |words ∩ chunk| / |words|"),
               Beat(f"Sentences below {fmt(p['threshold'], 3)} are flagged as unsupported.",
                    step=f"flag if coverage < {fmt(p['threshold'], 3)}"),
               Beat("Verdict: every sentence is supported." if e["all_supported"] else
                    "Verdict: at least one sentence has no support in the sources, a likely hallucination.")),
        panel_title="Grounding check", evidence=("coverage", "supported"))
    rows = tuple((f"{i + 1}", s[:60], fmt(c, 3), "yes" if ok else "FLAG")
                 for i, (s, c, ok) in enumerate(zip(e["sentences"], e["coverage"], e["supported"])))
    table = TableView(
        title="Sentence-level verdicts", headers=("#", "sentence", "coverage", "supported"), rows=rows,
        beats=(Beat("Here is each sentence with its best coverage and verdict."),
               Beat("Word overlap is not proof: a sentence that negates its source can share all its words and still pass."
                    if p["answer"] == "negated" else
                    "Word overlap is only a first filter: a negated claim could share every word and still pass.")),
        evidence=("sentences",))
    return Teaching(
        hook="A chatbot answers confidently and cites your documents. How would you notice a sentence it made up?",
        intuition="A grounded answer can point to a source for every claim; a claim with no source behind it is a red flag.",
        steps=(Step("split the answer into sentences (claims)", "Check claim by claim, not the whole answer."),
               Step("coverage(s) = max over chunks of |content words ∩ chunk| / |content words|", "Find the best supporting source."),
               Step("unsupported if coverage < threshold", "Flag it for review or regeneration.")),
        visuals=(bars, table),
        takeaway="Grounding checks compare each generated claim with retrieved evidence; lexical overlap flags obvious hallucinations but cannot prove truth.",
        misconception=("if an answer cites sources it cannot hallucinate", "claims must be checked against the cited text; citations can be wrong"),
        result_lines=(f"supported sentences: {sum(e['supported'])} of {n}",),
        practice=(Practice("Is every sentence of this answer supported at this threshold?", "yes" if e["all_supported"] else "no",
                           "Look for any coverage below the threshold."),),
        formal_note="Production systems use entailment (NLI) models or LLM judges; token overlap misses negation and paraphrase.",
        application="Citation checking and hallucination filters in RAG assistants.")


GROUNDING = Capability(
    id="ml.applied_ai.grounding_check", domain="ai_ml", category=CAT, title="Grounded answers and hallucination checks",
    summary="Check each sentence of an answer against retrieved sources and flag unsupported claims.",
    objectives=("Define a grounded answer", "Compute sentence-level support", "Recognize the limits of lexical checks"),
    topics=("Grounded answer generation", "Hallucination detection principles"),
    params=(p_choice("answer", "hallucinated", tuple(ANSWERS), "Which prepared answer to check"),
            p_float("threshold", 0.6, 0.3, 1.0, "Minimum coverage to count as supported")),
    examples=({"answer": "hallucinated", "threshold": 0.6}, {"answer": "supported", "threshold": 0.6},
              {"answer": "negated", "threshold": 0.5}),
    invalid_examples=({"threshold": 0.0}, {"answer": "poem"}),
    assumptions=("Answers are supplied, not generated", "Support is judged by content-word overlap"),
    limitations=(TOY, "Heuristic: overlap is not entailment; negated or reordered claims can pass"),
    compute=_gr_compute, oracle=_gr_oracle, teach=_gr_teach,
    oracle_method="Per-sentence coverage recomputed with explicit set membership",
    result_kind="exact", difficulty="intermediate", prerequisites=("ml.applied_ai.rag_context_construction",),
    visual_family="bars", tags=("rag", "hallucination"))


# ============================================================================ agents & tool calling

FACT_NAMES = ("basil_price", "mint_price", "sage_price")
TASKS = {
    "total": ({"lookup": ["basil_price", "mint_price", "sage_price"], "operation": "add"}, "What do one basil, one mint and one sage plant cost together?"),
    "average": ({"lookup": ["basil_price", "mint_price", "sage_price"], "operation": "mean"}, "What is the average price of the three herbs?"),
    "difference": ({"lookup": ["basil_price", "mint_price"], "operation": "subtract"}, "How much more is basil than mint?"),
    "missing": ({"lookup": ["basil_price", "thyme_price"], "operation": "add"}, "What do basil and thyme cost together?"),
}


def _agent_compute(p):
    kb = dict(zip(FACT_NAMES, p["prices"]))
    query, question = TASKS[p["task"]]
    r = rt.tool_agent(query, kb)
    ans = r["answer"]
    trace_nums = [[Fraction(t["output"]).numerator, Fraction(t["output"]).denominator]
                  for t in r["trace"] if t["ok"] and t["output"] is not None]
    return {"question": question, "plan": r["plan"], "status": r["status"],
            "trace": [{"tool": t["tool"], "input": t["input"] if isinstance(t["input"], str) else " ".join(map(str, t["input"])),
                       "output": t["output"] if t["output"] is not None else "none", "ok": t["ok"]} for t in r["trace"]],
            "trace_nums": trace_nums,
            "answer": None if ans is None else float(ans), "answer_exact": None if ans is None else str(ans),
            "answer_num": None if ans is None else ans.numerator,
            "answer_den": None if ans is None else ans.denominator,
            "answered": ans is not None, "n_calls": len(r["trace"])}


def _agent_oracle(p, e):
    kb = {k: Fraction(str(v)) for k, v in zip(FACT_NAMES, p["prices"])}
    query = TASKS[p["task"]][0]
    keys = query["lookup"]
    if any(k not in kb for k in keys):
        return [holds("refuses_missing_fact", not e["answered"] and "cannot answer" in e["status"],
                      "agent declines instead of inventing a value", "trace invariant"),
                holds("stops_at_failure", e["trace"][-1]["ok"] is False and e["trace"][-1]["tool"] == "lookup",
                      "no calculator call after a failed lookup", "trace invariant")]
    vals = [kb[k] for k in keys]
    op = query["operation"]
    exact = {"add": sum(vals), "mean": sum(vals) / len(vals), "subtract": vals[0] - sum(vals[1:])}[op]
    return [holds("exact_answer", e["answer_exact"] == str(exact), f"{e['answer_exact']} = {exact}", "Fraction arithmetic by hand"),
            holds("lookups_match_facts", all(Fraction(t["output"]) == kb[t["input"]] for t in e["trace"] if t["tool"] == "lookup"),
                  "every lookup returned the stored fact", "trace invariant"),
            holds("plan_matches_trace", [t["tool"] for t in e["trace"]] == e["plan"], "executed calls follow the plan",
                  "trace invariant")]


def _agent_teach(p, e):
    flow = NetworkView(
        title="An agent loop with two tools", nodes=((-2.5, 0.0), (-0.8, 0.0), (0.9, 1.4), (0.9, -1.4), (2.6, 0.0)),
        labels=("question", "planner", "lookup tool", "calculator tool", "answer"),
        edges=((0, 1), (1, 2), (2, 1), (1, 3), (3, 1), (1, 4)), conceptual=True,
        beats=(Beat(f"The question: {e['question']}"),
               Beat("A planner decides which tools to call and in what order; tool results flow back into its next decision.",
                    step="plan → call tool → observe → repeat"),
               Beat("This diagram is conceptual: here the planner is a fixed rule, not a language model.")))
    rows = tuple((str(i + 1), t["tool"], t["input"], t["output"]) for i, t in enumerate(e["trace"]))
    table = TableView(
        title="The tool-call trace", headers=("step", "tool", "input", "output"), rows=rows,
        beats=(Beat(f"The agent made {e['n_calls']} tool calls. Each call has a name, a structured input and an output."),
               (Beat(f"The calculator works in exact fractions, so the answer is exactly {e['answer_exact']}, about {fmt(e['answer'], 4)}.",
                     step=f"answer = {e['answer_exact']}")
                if e["answered"] else
                Beat("A lookup failed, so the agent stops and says it cannot answer instead of guessing.",
                     step="missing fact → refuse"))),
        panel_title="Orchestration trace", evidence=("trace",))
    return Teaching(
        hook="Language models are poor at arithmetic and cannot see your database. How do agents still get exact answers?",
        intuition="Let the model decide what to do, but let tools do it: look facts up, compute exactly, then report.",
        steps=(Step("plan: question → sequence of tool calls", "Break the task into calls."),
               Step("call: tool(name, arguments) → observation", "Each tool returns a checkable result."),
               Step("orchestrate: feed observations into the next step; stop on failure", "The loop ends with an answer or a refusal.")),
        visuals=(table, flow),
        takeaway="An agent orchestrates tool calls; correctness comes from the tools and from refusing when a step fails.",
        misconception=("an agent's answer is right because it called tools", "a wrong plan or a failed call still gives a wrong answer unless checked"),
        result_lines=((f"answer = {e['answer_exact']}" if e["answered"] else "agent declined: missing fact"),),
        practice=(Practice("What answer does the trace produce?", e["answer_exact"] if e["answered"] else "no answer",
                           "Follow the lookups into the calculator."),),
        application="Function calling in assistants, data-analysis agents, and multi-step workflow automation.")


AGENT = Capability(
    id="ml.applied_ai.tool_calling_agent", domain="ai_ml", category=CAT, title="AI agents and tool calling",
    summary="Trace a rule-based agent that orchestrates lookup and exact-calculator tool calls.",
    objectives=("Describe the plan–call–observe loop", "Read a tool-call trace", "Explain refusal on failed steps"),
    topics=("AI agents", "Tool calling", "Agent orchestration"),
    params=(p_vector("prices", [4.5, 3.25, 5.0], 0.5, 20.0, 3, 3, "Prices of basil, mint and sage"),
            p_choice("task", "total", tuple(TASKS), "Question for the agent")),
    examples=({"prices": [4.5, 3.25, 5.0], "task": "total"}, {"prices": [2.0, 3.5, 4.0], "task": "average"},
              {"prices": [6.75, 2.5, 3.0], "task": "difference"}, {"prices": [4.5, 3.25, 5.0], "task": "missing"}),
    invalid_examples=({"prices": [1.0, 2.0]}, {"task": "weather"}),
    assumptions=("The planner is a fixed rule-based policy", "Facts live in a small key-value store"),
    limitations=("Conceptual system lesson: the planner is deterministic rules, not a language model",
                 "Only arithmetic results are exact; the agent architecture is illustrated, not proven"),
    compute=_agent_compute, oracle=_agent_oracle, teach=_agent_teach,
    oracle_method="Exact Fraction arithmetic by hand and trace invariants (plan = calls, lookups = facts, refusal on failure)",
    result_kind="conceptual", difficulty="introductory", visual_family="network", tags=("agents", "tools"))


# ============================================================================ fine-tuning with LoRA


def _lora_compute(p):
    task = rt.synthetic_adaptation_task(p["d_out"], p["d_in"], 48, p["true_rank"], shift=1.0, seed=p["seed"])
    ft = rt.lora_finetune(task["weight"], task["x"], task["y"], p["rank"], steps=p["steps"], learning_rate=p["learning_rate"],
                          seed=p["seed"])
    a0 = rt.init_lora(p["d_out"], p["d_in"], p["rank"], seed=p["seed"])["A"]
    lo = rt.lora(task["weight"], ft["A"], ft["B"])
    h = ft["loss_history"]
    idx = sorted({int(round(i)) for i in np.linspace(0, len(h) - 1, 40)})
    return {"weight": task["weight"], "x": task["x"], "y": task["y"], "A0": a0, "A": ft["A"], "B": ft["B"],
            "merged": ft["merged"], "initial_grad_A": ft["initial_grad_A"], "initial_grad_B": ft["initial_grad_B"],
            "loss_curve": [[float(i), float(h[i])] for i in idx], "initial_loss": h[0], "final_loss": ft["final_loss"],
            "trainable": ft["trainable_params"], "frozen": ft["frozen_params"], "fraction_pct": 100 * lo["param_fraction"],
            "delta_rank": lo["delta_rank"], "shift_rank": p["true_rank"]}


def _lora_oracle(p, e):
    W, X, Y = (np.array(e[k]) for k in ("weight", "x", "y"))
    n = X.shape[0]
    B0 = np.zeros((p["d_out"], p["rank"]))
    A0 = np.array(e["A0"])

    def loss_b(B):
        return float(np.sum((X @ (W + B @ A0).T - Y) ** 2) / n)

    def loss_a(A):
        return float(np.sum((X @ (W + B0 @ A).T - Y) ** 2) / n)

    merged = ref.loop_lora_merge(W, e["A"], e["B"], 1.0)
    checks = [all_close("grad_B_fd", e["initial_grad_B"], ref.central_difference(loss_b, B0), tol=1e-5,
                        method="central differences of an independently written loss"),
              all_close("grad_A_zero_at_start", e["initial_grad_A"], ref.central_difference(loss_a, A0), tol=1e-5,
                        method="B = 0 makes the loss flat in A"),
              all_close("merge", e["merged"], merged, tol=1e-9, method="explicit-loop W + BA"),
              holds("rank_bound", int(np.linalg.matrix_rank(np.array(e["B"]) @ np.array(e["A"]))) <= p["rank"],
                    f"rank(BA) ≤ {p['rank']}", "numpy matrix_rank"),
              holds("loss_decreased", e["final_loss"] < e["initial_loss"], f"{e['initial_loss']:.4g} → {e['final_loss']:.4g}",
                    "training reduced the loss"),
              holds("param_count", e["trainable"] == p["rank"] * (p["d_in"] + p["d_out"]) and e["frozen"] == p["d_in"] * p["d_out"],
                    "r(d_in + d_out) trainable vs d_in·d_out frozen", "closed form")]
    if p["rank"] >= p["true_rank"]:
        checks.append(holds("fits_low_rank_shift", e["final_loss"] < 0.05 * e["initial_loss"],
                            "adapter rank ≥ shift rank: loss falls below 5% of its start", "expressiveness"))
    return checks


def _lora_teach(p, e):
    curve = e["loss_curve"]
    xr = (0.0, curve[-1][0] + 1.0)
    yr = padded_range([c[1] for c in curve] + [0.0])
    view = PlotView(
        title="Training only the adapter", x_range=xr, y_range=yr, x_label="step", y_label="loss",
        curves=(Curve("loss", points=tuple(tuple(c) for c in curve), role="primary", label="adapter-only training"),),
        movers=(Mover("it", tuple((c[0], tuple(c)) for c in curve), role="highlight"),),
        beats=(Beat(f"A pretrained layer with {e['frozen']} weights must adapt to a new task whose correction has rank {p['true_rank']}.",
                    step="W' = W + B A,  W frozen"),
               Beat(f"Freeze W. Train only B and A: {e['trainable']} numbers, {fmt(e['fraction_pct'], 3)} percent of the layer.",
                    show=("loss",), step=f"trainable = r(d_in + d_out) = {e['trainable']}"),
               Beat(f"B starts at zero, so the model starts exactly as pretrained, at loss {fmt(e['initial_loss'], 4)}.",
                    step="B₀ = 0 ⇒ W'₀ = W"),
               Beat(f"Gradient descent drives the loss to {fmt(e['final_loss'], 4)} in {p['steps']} steps.", show=("it",),
                    animate=("it", 0, len(curve) - 1), step=f"loss → {fmt(e['final_loss'], 4)}")),
        panel_title="LoRA fine-tuning", evidence=("loss_curve", "final_loss"))
    bars = BarsView(
        title="Trainable parameters", values=(float(e["frozen"]), float(e["trainable"])), labels=("full fine-tune", f"LoRA r={p['rank']}"),
        beats=(Beat(f"Full fine-tuning would update all {e['frozen']} weights; LoRA updates {e['trainable']}."),
               Beat(f"The learned update B A has rank {e['delta_rank']}, never more than {p['rank']}.")),
        evidence=("trainable", "frozen", "delta_rank"))
    return Teaching(
        hook="Fine-tuning a billion-parameter model means storing a billion new numbers per task. Or does it?",
        intuition="Task adaptations tend to be low-rank, so learn a thin correction B A next to frozen weights.",
        steps=(Step("fine-tuning: continue training pretrained weights on new data", "Adapt a general model to a task."),
               Step("LoRA: W' = W + B A,  B ∈ ℝ^{d×r}, A ∈ ℝ^{r×k}", "Only the low-rank factors are trained."),
               Step("params: r(d + k) instead of d·k", "Far fewer trainable numbers when r is small."),
               Step("B₀ = 0 ⇒ training starts from the pretrained model", "No disruption at step zero.")),
        visuals=(view, bars),
        takeaway="LoRA fine-tunes by learning a low-rank update beside frozen weights, matching low-rank task shifts with a fraction of the parameters.",
        misconception=("LoRA changes the pretrained weights", "W stays frozen; the update B A can be merged or kept separate per task"),
        result_lines=(f"loss {fmt(e['initial_loss'], 4)} → {fmt(e['final_loss'], 4)}",
                      f"trainable {e['trainable']} of {e['frozen']} ({fmt(e['fraction_pct'], 3)}%)"),
        practice=(Practice(f"How many trainable parameters does rank {p['rank']} LoRA need for a {p['d_out']}×{p['d_in']} layer?",
                           str(e["trainable"]), "Compute r(d_in + d_out)."),),
        formal_note="Synthetic task: targets come from W plus a rank-limited shift; one linear layer, full-batch gradient descent.",
        application="Parameter-efficient fine-tuning of language and diffusion models, with one small adapter per task.")


LORA = Capability(
    id="ml.applied_ai.lora_finetuning", domain="ai_ml", category=CAT, title="Fine-tuning with LoRA adapters",
    summary="Fine-tune one linear layer by training only low-rank adapters on a synthetic task.",
    objectives=("Explain fine-tuning", "Count LoRA parameters", "Show why B = 0 initialization preserves the base model"),
    topics=("Fine-tuning", "LoRA"),
    params=(p_int("d_out", 8, 4, 12, "Layer output size"), p_int("d_in", 10, 4, 12, "Layer input size"),
            p_int("rank", 2, 1, 4, "Adapter rank r"), p_int("true_rank", 1, 1, 3, "Rank of the task shift"),
            p_int("steps", 300, 100, 600, "Gradient steps"), p_float("learning_rate", 0.05, 0.01, 0.1, "Learning rate"),
            p_int("seed", 2, 0, 9999, "Seed")),
    examples=({"d_out": 8, "d_in": 10, "rank": 2, "true_rank": 1, "steps": 300, "learning_rate": 0.05, "seed": 2},
              {"d_out": 6, "d_in": 6, "rank": 1, "true_rank": 2, "steps": 200, "learning_rate": 0.05, "seed": 5},
              {"d_out": 12, "d_in": 8, "rank": 3, "true_rank": 2, "steps": 500, "learning_rate": 0.08, "seed": 9}),
    invalid_examples=({"rank": 9}, {"learning_rate": 0.5}),
    assumptions=("One linear layer trained by full-batch gradient descent on 48 examples", "Scale α/r = 1"),
    limitations=(TOY, "Real fine-tuning uses stochastic optimizers on many layers"),
    compute=_lora_compute, oracle=_lora_oracle, teach=_lora_teach,
    oracle_method="Finite-difference gradients of an independently written loss, explicit-loop merge, rank and count formulas",
    result_kind="numerical", difficulty="intermediate", visual_family="plot", tags=("fine-tuning", "lora"))


# ============================================================================ quantization


def _weights(seed: int, rows: int, cols: int, outlier: bool) -> np.ndarray:
    g = np.random.default_rng(seed)
    W = g.normal(0, 0.5, (rows, cols)) * np.linspace(0.4, 1.6, rows)[:, None]
    if outlier:
        W[0, 0] = 4.0
    return np.round(W, 4)


def _ref_quant(W, bits: int, scheme: str, per_channel: bool):
    groups = [list(r) for r in W] if per_channel else [[v for r in W for v in r]]
    out, scales = [], []
    for gvals in groups:
        if scheme == "symmetric":
            qmax = 2 ** (bits - 1) - 1
            m = max(abs(v) for v in gvals)
            sc = m / qmax if m > 0 else 1.0
            deq = [min(max(round(v / sc), -qmax), qmax) * sc for v in gvals]
        else:
            qmax = 2 ** bits - 1
            lo, hi = min(min(gvals), 0.0), max(max(gvals), 0.0)
            sc = (hi - lo) / qmax if hi > lo else 1.0
            zp = min(max(round(-lo / sc), 0), qmax)
            deq = [(min(max(round(v / sc) + zp, 0), qmax) - zp) * sc for v in gvals]
        out.append(deq)
        scales.append(sc)
    flat = [v for gq in out for v in gq]
    cols = len(W[0])
    return [flat[i * cols:(i + 1) * cols] for i in range(len(W))], scales


def _q_compute(p):
    W = _weights(p["seed"], p["rows"], p["cols"], p["outlier"])
    gran = "per_channel" if p["per_channel"] else "per_tensor"
    q = rt.quantize(W, bits=p["bits"], scheme=p["scheme"], granularity=gran)
    by_bits = {b: rt.quantize(W, bits=b, scheme=p["scheme"], granularity=gran)["mse"] for b in (8, 4, 2)}
    other = rt.quantize(W, bits=p["bits"], scheme=p["scheme"], granularity="per_tensor" if p["per_channel"] else "per_channel")
    return {"weight": W, "q": q["q"], "dequantized": q["dequantized"], "error": W - q["dequantized"], "scales": q["scales"],
            "max_abs_error": q["max_abs_error"], "mse": q["mse"], "storage_bits": q["storage_bits"], "fp32_bits": q["fp32_bits"],
            "compression": q["fp32_bits"] / q["storage_bits"], "mse_by_bits": [by_bits[8], by_bits[4], by_bits[2]],
            "mse_other_granularity": other["mse"], "max_scale": float(np.max(q["scales"])),
            "half_max_scale": float(np.max(q["scales"])) / 2.0}


def _q_oracle(p, e):
    W = [list(map(float, r)) for r in e["weight"]]
    deq, scales = _ref_quant(W, p["bits"], p["scheme"], p["per_channel"])
    n_scales = len(W) if p["per_channel"] else 1
    bits = len(W) * len(W[0]) * p["bits"] + n_scales * 32 * (2 if p["scheme"] == "asymmetric" else 1)
    return [all_close("dequantized_loops", e["dequantized"], deq, tol=1e-9, method="scalar round-and-clip loops"),
            all_close("scales", e["scales"], scales, tol=1e-9, method="range / levels by hand"),
            holds("half_step_bound", all(abs(a - b) <= s / 2 + 1e-9 for ra, rb, s in
                                         zip(W, deq, scales * len(W) if n_scales == 1 else scales) for a, b in zip(ra, rb)),
                  "|w - w_hat| <= scale/2 everywhere", "rounding bound"),
            holds("storage_bits", e["storage_bits"] == bits, f"{bits} bits", "closed-form count"),
            holds("fewer_bits_more_error", e["mse_by_bits"][0] <= e["mse_by_bits"][1] <= e["mse_by_bits"][2],
                  "MSE grows as bits shrink", "monotonicity")]


def _q_teach(p, e):
    W, D, E = e["weight"], e["dequantized"], e["error"]
    rows, cols = len(W), len(W[0])
    flat = lambda m: tuple(float(v) for r in m for v in r)  # noqa: E731
    heat = HeatmapView(
        title="Weights, their quantized copy, and the error", values=tuple(tuple(r) for r in W), diverging=True, digits=2,
        row_labels=tuple(f"r{i}" for i in range(rows)), col_labels=tuple(f"c{j}" for j in range(cols)),
        frames=((0.0, flat(W), ()), (1.0, flat(D), ()), (2.0, flat(E), ())),
        beats=(Beat(f"Here is a {rows} by {cols} block of weights stored as 32-bit floats."),
               Beat(f"Snap each weight to one of the levels of a {p['bits']}-bit grid and store only the integer plus a scale.",
                    animate=("heatmap", 0, 1), step=f"ŵ = scale · round(w / scale), scale ≤ {fmt(e['max_scale'], 3)}"),
               Beat(f"What is left is rounding error, never more than half a step: here at most {fmt(e['max_abs_error'], 3)}.",
                    animate=("heatmap", 1, 2), step=f"max |w − ŵ| = {fmt(e['max_abs_error'], 3)}"),
               Beat(f"Storage drops from {e['fp32_bits']} to {e['storage_bits']} bits, {fmt(e['compression'], 3)} times smaller.",
                    step=f"compression = {fmt(e['compression'], 3)}×")),
        panel_title=f"{p['bits']}-bit {p['scheme']} quantization", evidence=("dequantized", "max_abs_error"))
    other = "per-tensor" if p["per_channel"] else "per-channel"
    bars = BarsView(
        title="Mean squared error by bit width", values=tuple(e["mse_by_bits"]), labels=("8-bit", "4-bit", "2-bit"),
        beats=(Beat(f"Each bit removed doubles the step size: errors grow from {fmt(e['mse_by_bits'][0], 3)} at eight bits to {fmt(e['mse_by_bits'][2], 3)} at two."),
               Beat(f"Switching to {other} scales would give error {fmt(e['mse_other_granularity'], 3)} instead of {fmt(e['mse'], 3)}: one large weight inflates a shared scale.")),
        evidence=("mse_by_bits", "mse_other_granularity"))
    return Teaching(
        hook="A model's weights take gigabytes in 32-bit floats. Can they survive being stored in four bits?",
        intuition="Replace each number by the nearest mark on a coarse ruler; a ruler scaled to the data loses little.",
        steps=(Step("symmetric: scale = max|w| / (2^(b−1) − 1)", "Fit the grid to the largest magnitude."),
               Step("q = clip(round(w / scale)),  ŵ = q · scale", "Store small integers, rebuild approximately."),
               Step("|w − ŵ| ≤ scale / 2", "Rounding error is at most half a step."),
               Step("per-channel: one scale per row", "Separate scales stop one outlier ruining every row.")),
        visuals=(heat, bars),
        takeaway="Quantization stores weights as low-bit integers plus scales; error is bounded by half a step, and finer-grained scales handle outliers.",
        misconception=("quantization error is random noise you cannot control", "it is bounded by half the step, which the scale choice sets"),
        result_lines=(f"max error = {fmt(e['max_abs_error'], 3)}", f"compression = {fmt(e['compression'], 3)}×"),
        practice=(Practice("What is the largest possible rounding error per weight?", fmt(e["half_max_scale"], 3),
                           "Half the largest scale."),),
        formal_note="Round-to-nearest uniform quantization; GPTQ/AWQ-style methods choose roundings to minimize output error.",
        application="Running large language models on laptops and phones; int8 and int4 inference kernels.")


QUANT = Capability(
    id="ml.applied_ai.quantization", domain="ai_ml", category=CAT, title="Weight quantization",
    summary="Quantize a weight block to 8, 4 or 2 bits and bound the rounding error.",
    objectives=("Compute scales and zero points", "Bound quantization error", "Compare per-tensor and per-channel scales"),
    topics=("Quantization",),
    params=(p_choice("bits", 4, (8, 4, 2), "Bit width") if False else p_int("bits", 4, 2, 8, "Bit width (2, 4 or 8)"),
            p_choice("scheme", "symmetric", ("symmetric", "asymmetric"), "Quantization scheme"),
            p_bool("per_channel", False, "One scale per row"), p_bool("outlier", True, "Insert one large outlier weight"),
            p_int("rows", 6, 2, 8, "Rows"), p_int("cols", 8, 2, 8, "Columns"), p_int("seed", 1, 0, 9999, "Seed")),
    examples=({"bits": 4, "scheme": "symmetric", "per_channel": False, "outlier": True, "rows": 6, "cols": 8, "seed": 1},
              {"bits": 8, "scheme": "asymmetric", "per_channel": True, "outlier": False, "rows": 4, "cols": 6, "seed": 3},
              {"bits": 2, "scheme": "symmetric", "per_channel": True, "outlier": True, "rows": 5, "cols": 5, "seed": 7}),
    invalid_examples=({"bits": 3}, {"rows": 20}),
    assumptions=("Round-to-nearest uniform grid", "Scales stored as 32-bit floats"),
    limitations=(TOY, "Activation quantization and calibration are not covered"),
    compute=_q_compute, oracle=_q_oracle, teach=_q_teach,
    oracle_method="Scalar round-and-clip loops, half-step bound, closed-form storage count",
    result_kind="exact", difficulty="intermediate", visual_family="heatmap",
    cross_check=lambda p: _bits_ok(p["bits"]), tags=("quantization", "efficiency"))


def _bits_ok(b: int) -> None:
    if b not in (2, 4, 8):
        raise ValueError("bits must be 2, 4 or 8")


# ============================================================================ QLoRA memory


def _ql_compute(p):
    g = np.random.default_rng(p["seed"])
    W = g.normal(0, 0.5, (p["d_out"], p["d_in"]))
    ad = rt.init_lora(p["d_out"], p["d_in"], p["rank"], seed=p["seed"], zero_b=False)
    r = rt.qlora(W, ad["A"], ad["B"], bits=p["bits"])
    base = rt.quantize(W, bits=p["bits"], granularity="per_channel")
    return {"base_bits": r["base_bits"], "adapter_bits": r["adapter_bits"], "total_bits": r["total_bits"],
            "fp16_full_bits": r["fp16_full_bits"], "max_abs_error": r["max_abs_error"], "base_max_error": base["max_abs_error"],
            "trainable": r["trainable_params"], "frozen": r["frozen_params"],
            "saving": r["fp16_full_bits"] / r["total_bits"], "weight": W, "A": ad["A"], "B": ad["B"],
            "effective": r["effective_weight"], "kib_full": r["fp16_full_bits"] / 8192, "kib_total": r["total_bits"] / 8192}


def _ql_oracle(p, e):
    W = [list(map(float, r)) for r in e["weight"]]
    deq, _ = _ref_quant(W, p["bits"], "symmetric", True)
    merged_delta = ref.loop_lora_merge(np.zeros_like(np.array(W)), e["A"], e["B"], 1.0)
    eff = np.array(deq) + np.array(merged_delta)
    d_out, d_in, r = p["d_out"], p["d_in"], p["rank"]
    return [all_close("effective_weight", e["effective"], eff, tol=1e-9, method="loop quantizer + loop LoRA merge"),
            holds("base_bits", e["base_bits"] == d_out * d_in * p["bits"] + d_out * 32, "d_out*d_in*b + d_out*32", "closed form"),
            holds("adapter_bits", e["adapter_bits"] == r * (d_in + d_out) * 16, "r(d_in + d_out)*16", "closed form"),
            holds("full_bits", e["fp16_full_bits"] == d_out * d_in * 16, "d_out*d_in*16", "closed form"),
            close("error_is_base_quantization_error", e["max_abs_error"],
                  float(np.max(np.abs(np.array(W) - np.array(deq)))), tol=1e-9, method="adapters add no error")]


def _ql_teach(p, e):
    bars = BarsView(
        title="Memory for one layer, in kibibytes", values=(e["kib_full"], e["base_bits"] / 8192, e["adapter_bits"] / 8192, e["kib_total"]),
        labels=("16-bit full", f"{p['bits']}-bit base", "16-bit adapters", "QLoRA total"),
        beats=(Beat(f"Fine-tuning this {p['d_out']} by {p['d_in']} layer in 16-bit needs {fmt(e['kib_full'], 4)} kibibytes just for weights.",
                    step="full: d_out·d_in·16 bits"),
               Beat(f"QLoRA freezes the base and stores it in {p['bits']} bits, plus one scale per row.",
                    step=f"base: d_out·d_in·{p['bits']} + d_out·32 bits"),
               Beat(f"Only the rank-{p['rank']} adapters stay in 16-bit and receive gradients: {e['trainable']} numbers.",
                    step="adapters: r(d_in + d_out)·16 bits"),
               Beat(f"Total: {fmt(e['kib_total'], 4)} kibibytes, {fmt(e['saving'], 3)} times less.",
                    step=f"saving = {fmt(e['saving'], 3)}×")),
        panel_title="QLoRA memory", evidence=("base_bits", "adapter_bits", "total_bits"))
    table = TableView(
        title="What does the compression cost?", headers=("quantity", "value"),
        rows=(("max error of effective weight", fmt(e["max_abs_error"], 3)), ("max error of quantized base", fmt(e["base_max_error"], 3)),
              ("trainable parameters", str(e["trainable"])), ("frozen parameters", str(e["frozen"]))),
        beats=(Beat("The only approximation is the base quantization; the adapters are exact, so both errors match."),
               Beat("Training then learns adapters that also compensate for that quantization error.")),
        evidence=("max_abs_error", "base_max_error"))
    return Teaching(
        hook="How do people fine-tune a large language model on a single consumer GPU?",
        intuition="Shrink the frozen part as much as possible, and keep only the small trainable part in higher precision.",
        steps=(Step("W_eff = dequant(Q_b(W)) + B A", "Quantized frozen base plus full-precision adapters."),
               Step("memory ≈ d_out·d_in·b + r(d_in + d_out)·16 bits", "Base memory scales with b, adapters with r."),
               Step("gradients flow only into A and B", "Optimizer state is needed only for the adapters.")),
        visuals=(bars, table),
        takeaway="QLoRA combines low-bit storage of the frozen base with small 16-bit adapters, cutting fine-tuning memory several-fold.",
        misconception=("QLoRA trains a 4-bit model", "the base is stored in low bits and frozen; training happens in the 16-bit adapters"),
        result_lines=(f"memory {fmt(e['kib_full'], 4)} → {fmt(e['kib_total'], 4)} KiB", f"saving {fmt(e['saving'], 3)}×"),
        practice=(Practice("How many bits do the adapters take?", str(e["adapter_bits"]), "r(d_in + d_out) parameters at 16 bits."),),
        formal_note="Dettmers et al. use NF4 with double quantization and paged optimizers; this lesson uses uniform symmetric integers.",
        application="Single-GPU fine-tuning of large language models.")


QLORA = Capability(
    id="ml.applied_ai.qlora_memory", domain="ai_ml", category=CAT, title="QLoRA: quantized base plus adapters",
    summary="Count the memory of a quantized frozen layer with 16-bit LoRA adapters and check the effective weight.",
    objectives=("Combine quantization with LoRA", "Count QLoRA memory", "Locate the approximation error"),
    topics=("QLoRA",),
    params=(p_int("d_out", 32, 8, 64, "Layer output size"), p_int("d_in", 32, 8, 64, "Layer input size"),
            p_int("rank", 4, 1, 8, "Adapter rank"), p_int("bits", 4, 4, 8, "Base bit width (4 or 8)"), p_int("seed", 0, 0, 9999, "Seed")),
    examples=({"d_out": 32, "d_in": 32, "rank": 4, "bits": 4, "seed": 0}, {"d_out": 64, "d_in": 48, "rank": 8, "bits": 4, "seed": 3},
              {"d_out": 16, "d_in": 24, "rank": 2, "bits": 8, "seed": 5}),
    invalid_examples=({"bits": 5}, {"rank": 20}),
    assumptions=("Per-channel symmetric quantization of the base", "Adapters and the full baseline in 16-bit"),
    limitations=(TOY, "Optimizer state and activations, which dominate real memory budgets, are not counted"),
    compute=_ql_compute, oracle=_ql_oracle, teach=_ql_teach,
    oracle_method="Closed-form bit counts; effective weight rebuilt with loop quantizer and loop LoRA merge",
    result_kind="exact", difficulty="advanced", prerequisites=("ml.applied_ai.lora_finetuning", "ml.applied_ai.quantization"),
    visual_family="bars", cross_check=lambda p: _bits48(p["bits"]), tags=("qlora", "efficiency"))


def _bits48(b: int) -> None:
    if b not in (4, 8):
        raise ValueError("bits must be 4 or 8")


# ============================================================================ distillation


def _kd_compute(p):
    zt, zs, T = p["teacher"], p["student"], p["temperature"]
    if len(zt) != len(zs):
        raise ValueError("teacher and student need the same number of classes")
    d = rt.distillation_loss(zt, zs, T)
    temps = sorted({1.0, T, 2.0 * T, 4.0})
    soft = [(t, rt.distillation_loss(zt, zs, t)["teacher_soft"].tolist()) for t in temps]
    hard = rt.distillation_loss(zt, zs, 1.0)
    return {"teacher_soft": d["teacher_soft"], "student_soft": d["student_soft"], "kl": d["kl"], "loss": d["loss"],
            "grad": d["grad_student_logits"], "temps": temps, "soft_frames": soft, "teacher_t1": hard["teacher_soft"],
            "top_class": int(np.argmax(zt)), "second_soft": float(sorted(d["teacher_soft"])[-2]),
            "second_t1": float(sorted(hard["teacher_soft"])[-2])}


def _kd_oracle(p, e):
    zt, zs, T = p["teacher"], p["student"], p["temperature"]
    pt, qs = ref.exact_softmax(zt, T), ref.exact_softmax(zs, T)

    def loss(z):
        m = max(z / T for z in z)
        q = [math.exp(v / T - m) for v in z]
        s = sum(q)
        return T * T * sum(a * math.log(a / (b / s)) for a, b in zip(pt, q) if a > 0)

    return [all_close("teacher_soft", e["teacher_soft"], pt, tol=1e-12, method="exact SymPy softmax"),
            close("kl", e["kl"], ref.loop_kl(pt, qs), tol=1e-10, method="loop KL of exact softmaxes"),
            close("loss", e["loss"], T * T * ref.loop_kl(pt, qs), tol=1e-10, method="T² KL"),
            all_close("gradient", e["grad"], ref.central_difference(lambda z: loss(list(z)), zs), tol=1e-6,
                      method="central differences"),
            holds("gradient_sums_to_zero", abs(sum(e["grad"])) < 1e-12, "Σ ∂L/∂z = 0", "softmax invariance")]


def _kd_teach(p, e):
    labels = tuple(f"class {i}" for i in range(len(p["teacher"])))
    frames = e["soft_frames"]
    bars = BarsView(
        title="Raising the temperature reveals the teacher's hints", values=tuple(e["teacher_soft"]), labels=labels,
        frames=tuple((t, tuple(v), (e["top_class"],)) for t, v in frames), normalized=True,
        beats=(Beat(f"At temperature one the teacher is confident: its runner-up class gets only {fmt(e['second_t1'], 3)}.",
                    step="p_T = softmax(z / T)"),
               Beat("Raise the temperature and probability spreads to the other classes.", animate=("bars", 0, len(frames) - 1)),
               Beat(f"At T equal to {fmt(p['temperature'], 3)} the runner-up gets {fmt(e['second_soft'], 3)}: which wrong answers are nearly right is now visible.",
                    step=f"runner-up at T = {fmt(p['temperature'], 3)}: {fmt(e['second_soft'], 3)}")),
        panel_title="Soft targets", evidence=("soft_frames", "teacher_soft"))
    rows = tuple((labels[i], fmt(a, 3), fmt(b, 3), fmt(g, 3)) for i, (a, b, g) in
                 enumerate(zip(e["teacher_soft"], e["student_soft"], e["grad"])))
    table = TableView(
        title="Matching the student to the teacher", headers=("class", "teacher p_T", "student q_T", "∂L/∂z"), rows=rows,
        beats=(Beat(f"The distillation loss is T squared times the KL divergence: {fmt(e['loss'], 4)}.",
                    step=f"L = T²·KL(p_T ‖ q_T) = {fmt(e['loss'], 4)}"),
               Beat("Its gradient is T times student minus teacher, so each logit moves toward the teacher's soft probability.",
                    step="∂L/∂z_s = T (q_T − p_T)")),
        panel_title="Distillation loss", evidence=("loss", "grad"))
    return Teaching(
        hook="How can a small model learn more from a big model than from the true labels alone?",
        intuition="The teacher's full probability list says which mistakes are reasonable; that is richer than a single right answer.",
        steps=(Step("p_T = softmax(z_teacher / T),  q_T = softmax(z_student / T)", "Soften both distributions."),
               Step("L = T² · KL(p_T ‖ q_T)", "Match the student to the teacher's soft targets."),
               Step("∂L/∂z_student = T (q_T − p_T)", "A simple, exact gradient.")),
        visuals=(bars, table),
        takeaway="Knowledge distillation trains a student on the teacher's temperature-softened probabilities, transferring 'dark knowledge' about similar classes.",
        misconception=("distillation just copies the teacher's top answer", "it matches the whole softened distribution, including runner-up classes"),
        result_lines=(f"KL = {fmt(e['kl'], 4)}", f"loss = {fmt(e['loss'], 4)}"),
        practice=(Practice("What is the distillation loss at this temperature?", fmt(e["loss"], 4), "Multiply the KL divergence by T²."),),
        formal_note="Hinton, Vinyals and Dean: the T² factor keeps gradient magnitudes comparable across temperatures.",
        application="Compressing large models into fast students for phones and low-latency serving.")


KD = Capability(
    id="ml.applied_ai.knowledge_distillation", domain="ai_ml", category=CAT, title="Knowledge distillation",
    summary="Soften teacher and student logits with temperature and compute the distillation loss and gradient.",
    objectives=("Compute temperature-softened probabilities", "Compute the distillation loss", "Interpret its gradient"),
    topics=("Knowledge distillation",),
    params=(p_vector("teacher", [4.0, 1.5, 0.5, -1.0], -8, 8, 3, 6, "Teacher logits"),
            p_vector("student", [2.0, 2.0, 0.0, 0.0], -8, 8, 3, 6, "Student logits"),
            p_float("temperature", 3.0, 1.0, 8.0, "Temperature T")),
    examples=({"teacher": [4.0, 1.5, 0.5, -1.0], "student": [2.0, 2.0, 0.0, 0.0], "temperature": 3.0},
              {"teacher": [6.0, 0.0, 3.0], "student": [1.0, 1.0, 1.0], "temperature": 2.0},
              {"teacher": [2.0, 1.0, 0.0, -1.0, -2.0], "student": [0.0, 0.5, 1.0, 0.0, -1.0], "temperature": 5.0}),
    invalid_examples=({"teacher": [1.0, 2.0, 3.0], "student": [1.0, 2.0]}, {"temperature": 0.5}),
    assumptions=("Single example, soft-target loss only",), limitations=(TOY, "The hard-label loss term is omitted"),
    compute=_kd_compute, oracle=_kd_oracle, teach=_kd_teach,
    oracle_method="Exact SymPy softmax, loop KL and finite-difference gradient",
    result_kind="numerical", difficulty="intermediate", visual_family="bars",
    cross_check=lambda p: _same_len(p["teacher"], p["student"]), tags=("distillation", "compression"))


def _same_len(a, b) -> None:
    if len(a) != len(b):
        raise ValueError("teacher and student need the same number of classes")


# ============================================================================ inference serving


def _srv_compute(p):
    kw = dict(requests=p["requests"], prompt_tokens=p["prompt_tokens"], output_tokens=p["output_tokens"],
              prefill_ms_per_token=p["prefill_ms"], decode_ms_per_step=p["decode_ms"], batch_overhead_ms=5.0)
    sizes = [1, 2, 4, 8, 16, 32]
    sweep = [rt.serving_throughput(batch_size=b, **kw) for b in sizes]
    mine = rt.serving_throughput(batch_size=p["batch_size"], **kw)
    cached = rt.serving_throughput(batch_size=p["batch_size"], prefix_cache_hit_rate=p["cache_hit_rate"], **kw)
    return {"sizes": sizes, "tps": [s["tokens_per_second"] for s in sweep], "latency": [s["mean_latency_ms"] for s in sweep],
            "tps_mine": mine["tokens_per_second"], "total_ms": mine["total_ms"], "batches": mine["batches"],
            "latency_mine": mine["mean_latency_ms"], "tps_cached": cached["tokens_per_second"], "total_ms_cached": cached["total_ms"],
            "cache_gain_pct": 100 * (cached["tokens_per_second"] / mine["tokens_per_second"] - 1),
            "batch_gain": sweep[-1]["tokens_per_second"] / sweep[0]["tokens_per_second"]}


def _srv_total(p, batch: int, hit: float) -> float:
    full, rem = divmod(p["requests"], batch)
    cost = lambda b: 5.0 + p["prefill_ms"] * p["prompt_tokens"] * b * (1 - hit) + p["output_tokens"] * p["decode_ms"]  # noqa: E731
    return full * cost(batch) + (cost(rem) if rem else 0.0)


def _srv_oracle(p, e):
    gen = p["requests"] * p["output_tokens"]
    tps = [gen / (_srv_total(p, b, 0.0) / 1000) for b in e["sizes"]]
    return [all_close("throughput_closed_form", e["tps"], tps, tol=1e-10, method="full batches + remainder by hand"),
            close("total_ms", e["total_ms"], _srv_total(p, p["batch_size"], 0.0), tol=1e-12, method="closed form"),
            close("cached_total_ms", e["total_ms_cached"], _srv_total(p, p["batch_size"], p["cache_hit_rate"]), tol=1e-12,
                  method="closed form with cache hits"),
            holds("batches", e["batches"] == math.ceil(p["requests"] / p["batch_size"]), "⌈requests / batch⌉", "closed form")]


def _srv_teach(p, e):
    labels = tuple(f"batch {b}" for b in e["sizes"])
    bars = BarsView(
        title="Throughput versus batch size (illustrative cost model)", values=tuple(e["tps"]), labels=labels,
        beats=(Beat(f"Serving {p['requests']} requests, each generating {p['output_tokens']} tokens.",
                    step="batch time = overhead + prefill + steps · decode"),
               Beat("Decoding is memory-bound: one decoding step costs about the same for one request or many, so batching shares it.",
                    step="decode cost shared across the batch"),
               Beat(f"In this model, going from batch one to thirty-two multiplies throughput by {fmt(e['batch_gain'], 3)}.",
                    step=f"× {fmt(e['batch_gain'], 3)} tokens per second")),
        panel_title="Batching", evidence=("tps",))
    table = TableView(
        title="Your setting, with and without a prefix cache", headers=("setting", "tokens / s", "total ms"),
        rows=((f"batch {p['batch_size']}", fmt(e["tps_mine"], 4), fmt(e["total_ms"], 4)),
              (f"batch {p['batch_size']} + {fmt(100 * p['cache_hit_rate'], 3)}% cache hits", fmt(e["tps_cached"], 4),
               fmt(e["total_ms_cached"], 4))),
        beats=(Beat("A prefix cache reuses the prompt computation shared by many requests, such as a common system prompt."),
               Beat(f"With {fmt(100 * p['cache_hit_rate'], 3)} percent of prompt tokens cached, throughput rises by {fmt(e['cache_gain_pct'], 3)} percent.",
                    step=f"+{fmt(e['cache_gain_pct'], 3)}% throughput"),
               Beat(f"The cost: each batch now takes {fmt(e['latency_mine'], 4)} milliseconds, so bigger batches raise per-request latency.")),
        panel_title="Inference caching", evidence=("tps_cached", "total_ms_cached"))
    return Teaching(
        hook="Why does a language-model server wait a moment to group requests instead of answering each one immediately?",
        intuition="Each decoding step reads all the weights from memory; reading them once for many requests is much cheaper per request.",
        steps=(Step("inference = prefill (read prompt) + decode (one token per step)", "Two phases with different costs."),
               Step("batch time = overhead + prefill·tokens·batch·(1 − hit) + steps·decode", "Our illustrative cost model."),
               Step("throughput = generated tokens / total time", "Batching amortizes decode; caching removes repeated prefill.")),
        visuals=(bars, table),
        takeaway="In a memory-bound model, batching multiplies throughput and prefix caching removes repeated prompt work, at the cost of latency.",
        misconception=("bigger batches make every request faster", "throughput rises, but each request waits for its whole batch"),
        result_lines=(f"batch {p['batch_size']}: {fmt(e['tps_mine'], 4)} tokens/s", f"with cache: {fmt(e['tps_cached'], 4)} tokens/s"),
        practice=(Practice(f"How many batches are needed for {p['requests']} requests at batch size {p['batch_size']}?",
                           str(e["batches"]), "Round requests / batch size up."),),
        formal_note="Illustrative arithmetic, not a benchmark: real servers use continuous batching and paged KV caches.",
        application="LLM serving systems such as vLLM and TGI; batch inference jobs over large datasets.")


SERVING = Capability(
    id="ml.applied_ai.inference_batching_caching", domain="ai_ml", category=CAT, title="Model inference: batching and caching",
    summary="Use an illustrative cost model to see how batching and prefix caching change throughput and latency.",
    objectives=("Separate prefill and decode costs", "Compute throughput under batching", "Quantify prefix-cache savings"),
    topics=("Model inference", "Batch processing", "Inference caching"),
    params=(p_int("requests", 64, 8, 512, "Requests to serve"), p_int("batch_size", 8, 1, 64, "Batch size"),
            p_int("prompt_tokens", 200, 10, 2000, "Prompt tokens per request"), p_int("output_tokens", 50, 5, 500, "Output tokens"),
            p_float("prefill_ms", 0.5, 0.05, 2.0, "Prefill milliseconds per prompt token"),
            p_float("decode_ms", 20.0, 5.0, 60.0, "Milliseconds per decoding step"),
            p_float("cache_hit_rate", 0.5, 0.0, 1.0, "Fraction of prompt tokens served from the prefix cache")),
    examples=({"requests": 64, "batch_size": 8, "prompt_tokens": 200, "output_tokens": 50, "prefill_ms": 0.5, "decode_ms": 20.0,
               "cache_hit_rate": 0.5},
              {"requests": 100, "batch_size": 16, "prompt_tokens": 1000, "output_tokens": 20, "prefill_ms": 0.3, "decode_ms": 25.0,
               "cache_hit_rate": 0.8},
              {"requests": 30, "batch_size": 4, "prompt_tokens": 50, "output_tokens": 200, "prefill_ms": 1.0, "decode_ms": 15.0,
               "cache_hit_rate": 0.2}),
    invalid_examples=({"batch_size": 0}, {"cache_hit_rate": 1.5}),
    assumptions=("Decode step cost independent of batch size (memory-bound)", "Fixed 5 ms overhead per batch"),
    limitations=("Conceptual system lesson: an illustrative arithmetic cost model, not a measured benchmark",
                 "Ignores KV-cache memory limits, continuous batching and network latency"),
    compute=_srv_compute, oracle=_srv_oracle, teach=_srv_teach,
    oracle_method="Closed-form batch arithmetic (full batches plus remainder) recomputed by hand",
    result_kind="conceptual", difficulty="introductory", visual_family="bars", tags=("inference", "serving"))


# ============================================================================ sliced evaluation & deployment gate


def _expand(counts):
    tp, fp, fn, tn = counts
    yt = [1] * tp + [0] * fp + [1] * fn + [0] * tn
    yp = [1] * tp + [1] * fp + [0] * fn + [0] * tn
    return yt, yp


def _sl_compute(p):
    ya, pa = _expand(p["group_a"])
    yb, pb = _expand(p["group_b"])
    m = rt.sliced_binary_metrics(ya + yb, pa + pb, ["A"] * len(ya) + ["B"] * len(yb), min_metric=p["min_recall"],
                                 max_gap=p["max_gap"], gate_metric="recall")
    ga, gb, ov = m["groups"]["A"], m["groups"]["B"], m["overall"]
    return {"A": ga, "B": gb, "overall": ov, "gap": m["gap"], "worst": m["worst_group"], "gate_passed": m["gate_passed"],
            "reasons": m["reasons"], "share_a_pct": 100 * ga["n"] / ov["n"]}


def _sl_oracle(p, e):
    def stats(c):
        tp, fp, fn, tn = (Fraction(v) for v in c)
        n = tp + fp + fn + tn
        return {"accuracy": (tp + tn) / n, "recall": tp / (tp + fn), "fpr": fp / (fp + tn) if fp + tn else Fraction(0),
                "precision": tp / (tp + fp) if tp + fp else Fraction(0)}
    a, b = stats(p["group_a"]), stats(p["group_b"])
    na, nb = sum(p["group_a"]), sum(p["group_b"])
    acc = (a["accuracy"] * na + b["accuracy"] * nb) / (na + nb)
    gap = abs(a["recall"] - b["recall"])
    gate = min(a["recall"], b["recall"]) >= Fraction(str(p["min_recall"])) and gap <= Fraction(str(p["max_gap"]))
    return [holds("group_metrics_exact", all(abs(float(s[k]) - e[g][k]) < 1e-12 for g, s in (("A", a), ("B", b)) for k in s),
                  "accuracy, recall, FPR and precision from exact fractions", "Fraction arithmetic"),
            close("overall_is_weighted_mean", e["overall"]["accuracy"], float(acc), tol=1e-12, method="n-weighted average of slices"),
            close("recall_gap", e["gap"], float(gap), tol=1e-12, method="exact difference"),
            holds("gate_decision", e["gate_passed"] == gate, f"gate {'passes' if gate else 'fails'}", "threshold logic by hand")]


def _sl_teach(p, e):
    A, B, O = e["A"], e["B"], e["overall"]
    bars = BarsView(
        title="One average hides two very different groups", values=(O["accuracy"], A["accuracy"], B["accuracy"], O["recall"], A["recall"], B["recall"]),
        labels=("acc all", "acc A", "acc B", "recall all", "recall A", "recall B"),
        frames=((0.0, (O["accuracy"], 0.0, 0.0, O["recall"], 0.0, 0.0), (0, 3)),
                (1.0, (O["accuracy"], A["accuracy"], B["accuracy"], O["recall"], A["recall"], B["recall"]), (2, 5))),
        beats=(Beat(f"On the whole test set the model looks fine: accuracy {fmt(O['accuracy'], 3)}, recall {fmt(O['recall'], 3)}.",
                    step=f"overall recall = {fmt(O['recall'], 3)}"),
               Beat(f"Now slice by group. Group A is {fmt(e['share_a_pct'], 3)} percent of the data.", animate=("bars", 0, 1)),
               Beat(f"Recall is {fmt(A['recall'], 3)} for A but {fmt(B['recall'], 3)} for B: the model misses B's positive cases far more often.",
                    step=f"recall gap = {fmt(e['gap'], 3)}")),
        panel_title="Sliced evaluation", evidence=("A", "B", "overall"))
    rows = tuple((g, str(s["tp"]), str(s["fp"]), str(s["fn"]), str(s["tn"]), fmt(s["recall"], 3), fmt(s["fpr"], 3))
                 for g, s in (("A", A), ("B", B), ("all", O)))
    verdict = "PASS" if e["gate_passed"] else "FAIL"
    table = TableView(
        title=f"Deployment gate: {verdict}", headers=("group", "TP", "FP", "FN", "TN", "recall", "FPR"), rows=rows,
        beats=(Beat(f"A release gate requires every group's recall to reach {fmt(p['min_recall'], 3)} and the gap to stay within {fmt(p['max_gap'], 3)}.",
                    step=f"min recall ≥ {fmt(p['min_recall'], 3)}, gap ≤ {fmt(p['max_gap'], 3)}"),
               Beat("The model passes the gate and may ship." if e["gate_passed"] else
                    f"The gate fails, driven by group {e['worst']}: fix the data or model before deploying.",
                    step=f"gate: {verdict}")),
        panel_title="Deployment decision", evidence=("gate_passed", "gap"))
    return Teaching(
        hook="A model scores well on the test set. Is it ready to ship to everyone it will affect?",
        intuition="An average can hide a group the model serves badly; evaluate each group separately before trusting the average.",
        steps=(Step("recall = TP / (TP + FN),  FPR = FP / (FP + TN)", "Per-group error rates from confusion counts."),
               Step("overall accuracy = Σ_g (n_g / n) · accuracy_g", "The average is weighted toward the larger group."),
               Step("gate: min_g recall_g ≥ τ  and  max gap ≤ δ", "Turn the evaluation into an explicit release rule.")),
        visuals=(bars, table),
        takeaway="Responsible deployment evaluates metrics per group and gates release on the worst group and the gap, not only on the average.",
        misconception=("good overall accuracy means the model is fair", "a large group can mask poor performance on a smaller one"),
        result_lines=(f"recall A {fmt(A['recall'], 3)}, B {fmt(B['recall'], 3)}", f"gate: {verdict}"),
        practice=(Practice("What is group B's recall?", fmt(B["recall"], 3), "TP / (TP + FN) for group B."),),
        formal_note="Equal-opportunity style check (recall parity). Which metric and threshold are appropriate is a context-specific policy choice.",
        application="Pre-deployment model cards, fairness audits and release gates in ML pipelines.")


def _sl_check(p):
    for g in ("group_a", "group_b"):
        tp, fp, fn, tn = p[g]
        if tp + fn == 0:
            raise ValueError(f"{g} needs at least one positive example")
        if tp + fp + fn + tn > 2000:
            raise ValueError(f"{g} has more than 2000 examples")


SLICED = Capability(
    id="ml.applied_ai.sliced_evaluation_gate", domain="ai_ml", category=CAT, title="Sliced model evaluation and deployment gates",
    summary="Compute per-group confusion metrics, expose a hidden recall gap, and apply a release gate.",
    objectives=("Compute per-group recall and false-positive rate", "Show how averages hide subgroup errors",
                "Apply an explicit deployment gate"),
    topics=("Model evaluation", "Responsible AI and deployment fundamentals"),
    params=(p_int_vector("group_a", [80, 10, 10, 300], 0, 2000, 4, 4, "Group A counts [TP, FP, FN, TN]"),
            p_int_vector("group_b", [12, 3, 18, 67], 0, 2000, 4, 4, "Group B counts [TP, FP, FN, TN]"),
            p_float("min_recall", 0.7, 0.0, 1.0, "Minimum recall required for every group"),
            p_float("max_gap", 0.1, 0.0, 1.0, "Largest allowed recall gap")),
    examples=({"group_a": [80, 10, 10, 300], "group_b": [12, 3, 18, 67], "min_recall": 0.7, "max_gap": 0.1},
              {"group_a": [45, 5, 5, 145], "group_b": [40, 6, 8, 146], "min_recall": 0.8, "max_gap": 0.1},
              {"group_a": [150, 40, 30, 780], "group_b": [20, 15, 5, 60], "min_recall": 0.75, "max_gap": 0.05}),
    invalid_examples=({"group_a": [0, 5, 0, 10]}, {"group_b": [1, 2, 3]}),
    assumptions=("Binary classifier with known group membership on a labelled test set",),
    limitations=("Covers one measurable slice of responsible AI (subgroup error rates); privacy, security, consent "
                 "and societal impact are not computed here",
                 "Counts are supplied by the user, not produced by a trained model"),
    compute=_sl_compute, oracle=_sl_oracle, teach=_sl_teach,
    oracle_method="Exact Fraction arithmetic for every rate, weighted-average identity and hand-evaluated gate logic",
    result_kind="exact", difficulty="introductory", cross_check=_sl_check, visual_family="bars",
    tags=("evaluation", "responsible ai", "deployment"))


CAPABILITIES = (CHUNKING, EMBEDDINGS, ANN, BM25, HYBRID, RERANK, EVALUATION, CONTEXT, GROUNDING, AGENT, LORA, QUANT, QLORA,
                KD, SERVING, SLICED)

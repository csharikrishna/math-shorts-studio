"""RAG evaluation, context packing, groundedness, and ReAct agent traces."""

from __future__ import annotations

from fractions import Fraction
import numpy as np
from studio.advanced.capability import (
    Capability,
    Practice,
    Step,
    Teaching,
    close,
    fmt,
    holds,
    p_choice,
    p_float,
    p_int,
    p_vector,
)
from studio.advanced.visuals import BarsView, Beat, NetworkView, TableView
from studio.mathcore.ml import retrieval as rt
from studio.mathcore.ml import text as tx
from studio.mathcore.reference import ml_seq_ref as ref
from studio.ai_ml.applied.common import (
    CAT,
    TOY,
    DOCS,
    SHORT,
    QUERIES,
    _tokens,
    _doc_tokens,
    _ids,
)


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

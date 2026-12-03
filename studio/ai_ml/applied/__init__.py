"""Applied AI capabilities: thin teaching layers over ``studio.mathcore.ml.retrieval``.

Retrieval, RAG, adaptation, compression and serving lessons on a tiny fixed gardening corpus.
Embeddings are LSA (TF-IDF + SVD), not neural; the grounding check is a token-overlap heuristic;
the agent is a fixed rule-based planner; the serving model is illustrative arithmetic. Each
limitation is stated in the capability. ``compute`` only arranges inputs and calls the engine;
``oracle`` re-derives results with ``studio.mathcore.reference.ml_seq_ref``, exact arithmetic,
brute force, or invariants."""

from __future__ import annotations

from studio.ai_ml.applied.retrieval import (
    CHUNKING,
    EMBEDDINGS,
    ANN,
    BM25,
    HYBRID,
    RERANK,
)
from studio.ai_ml.applied.agents_and_eval import (
    EVALUATION,
    CONTEXT,
    GROUNDING,
    AGENT,
)
from studio.ai_ml.applied.adaptation_and_serving import (
    LORA,
    QUANT,
    QLORA,
    KD,
    SERVING,
    SLICED,
)

CAPABILITIES = (
    CHUNKING,
    EMBEDDINGS,
    ANN,
    BM25,
    HYBRID,
    RERANK,
    EVALUATION,
    CONTEXT,
    GROUNDING,
    AGENT,
    LORA,
    QUANT,
    QLORA,
    KD,
    SERVING,
    SLICED,
)

__all__ = [
    "CHUNKING",
    "EMBEDDINGS",
    "ANN",
    "BM25",
    "HYBRID",
    "RERANK",
    "EVALUATION",
    "CONTEXT",
    "GROUNDING",
    "AGENT",
    "LORA",
    "QUANT",
    "QLORA",
    "KD",
    "SERVING",
    "SLICED",
    "CAPABILITIES",
]

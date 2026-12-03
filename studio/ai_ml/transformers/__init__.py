"""Transformer capabilities: thin teaching layers over ``studio.mathcore.ml.attention`` / ``text``.

No algorithm is implemented here. ``compute`` arranges inputs and calls the engines, ``oracle``
re-derives the key numbers with ``studio.mathcore.reference.ml_seq_ref`` (explicit loops, exact
SymPy softmax, explicit rotation matrices), a closed form, or a direct invariant, and ``teach``
turns the verified numbers into beats and visuals.

Every model here is a tiny educational toy (a handful of tokens, d_model of 2-4, seeded untrained
weights unless the learner types the numbers in). Each capability's limitations say plainly how
it differs from a production large language model."""

from __future__ import annotations

from studio.ai_ml.transformers.attention_and_pos import (
    SDPA,
    SELF_CROSS,
    MULTIHEAD,
    POS_ENC,
    ROPE,
    BLOCK,
)
from studio.ai_ml.transformers.decoding_and_scaling import (
    NEXT_TOKEN,
    SAMPLING_DECODING,
    KV_CACHE_COMPLEXITY,
    MOE,
)

CAPABILITIES = (
    SDPA,
    SELF_CROSS,
    MULTIHEAD,
    POS_ENC,
    ROPE,
    BLOCK,
    NEXT_TOKEN,
    SAMPLING_DECODING,
    KV_CACHE_COMPLEXITY,
    MOE,
)

__all__ = [
    "SDPA",
    "SELF_CROSS",
    "MULTIHEAD",
    "POS_ENC",
    "ROPE",
    "BLOCK",
    "NEXT_TOKEN",
    "SAMPLING_DECODING",
    "KV_CACHE_COMPLEXITY",
    "MOE",
    "CAPABILITIES",
]

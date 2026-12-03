"""Shared corpora, queries, and vector helpers for applied AI lessons."""

from __future__ import annotations

import math
from studio.advanced.capability import fmt
from studio.mathcore.ml import text as tx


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

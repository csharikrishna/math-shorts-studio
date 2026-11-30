"""Explicit, deterministic learning-objective variants.

One computational capability can answer multiple genuinely different
questions. Never substitute an area question for perimeter or median for mean.
"""
from __future__ import annotations

import re


VARIANTS = {
    "area_perimeter": ("area", "perimeter"),
    "statistics_mean_median": ("median", "mean", "range"),
    "right_triangle_trig": ("sin", "cos", "tan"),
}
_ALIASES = {
    "area": r"\barea\b|\bsquare units\b",
    "perimeter": r"\bperimeter\b|\bboundary length\b",
    "median": r"\bmedian\b",
    "mean": r"\b(?:mean|average)\b",
    "range": r"\brange\b",
    "sin": r"\b(?:sin|sine)\b",
    "cos": r"\b(?:cos|cosine)\b",
    "tan": r"\b(?:tan|tangent)\b",
}


def select_variant(capability_id: str, topic: str = "", explicit: str | None = None) -> str:
    allowed = VARIANTS.get(capability_id, ())
    if explicit is not None:
        if not isinstance(explicit, str) or explicit not in allowed:
            raise ValueError(f"Unsupported objective variant for {capability_id}: {explicit!r}")
        return explicit
    if not allowed:
        return ""
    matched = [v for v in allowed if re.search(_ALIASES[v], topic.lower())]
    # A multi-concept lesson can still have one assessment goal. Default to
    # the established objective if several are named; expose it in preview.
    return matched[0] if len(matched) == 1 else allowed[0]

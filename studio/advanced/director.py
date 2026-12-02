"""Teaching director for advanced lessons: deterministic pedagogy with an optional LLM polish.

The director decides *how* to teach a verified capability:

* the opening strategy (intuition first, worked example first, or formal first),
* which prerequisites to recap, how much derivation detail and rigor to include,
* how many worked examples and practice items fit the requested duration,
* where the misconception correction and real-world application go.

An optional free-tier LLM may choose among the *allowed* strategies and rephrase the
non-numeric pedagogical sentences (hook, intuition, takeaway, application).  It never
writes numbers, formulas, visual states or answers: any rewrite that introduces a digit,
markup or an unsupported length is rejected and the deterministic text is kept.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import re
from typing import Any, Literal

from pydantic import BaseModel, Field

Audience = Literal[
    "undergraduate_beginner", "exam_preparation", "advanced_undergraduate",
    "postgraduate", "ml_practitioner", "research",
]
Strategy = Literal["intuition_first", "example_first", "formal_first"]
DurationTier = Literal["short", "explainer", "tutorial", "deep_dive"]

AUDIENCES: tuple[Audience, ...] = (
    "undergraduate_beginner", "exam_preparation", "advanced_undergraduate",
    "postgraduate", "ml_practitioner", "research",
)
STRATEGIES: tuple[Strategy, ...] = ("intuition_first", "example_first", "formal_first")

# Duration tiers in seconds (inclusive lower bound, exclusive upper bound except the last).
TIERS: tuple[tuple[DurationTier, float, float], ...] = (
    ("short", 30.0, 90.0),
    ("explainer", 90.0, 300.0),
    ("tutorial", 300.0, 600.0),
    ("deep_dive", 600.0, 1200.0),
)


def duration_tier(duration_s: float) -> DurationTier:
    d = float(duration_s)
    for name, lo, hi in TIERS:
        if lo <= d < hi:
            return name
    if d == TIERS[-1][2]:
        return "deep_dive"
    raise ValueError("duration must be between 30 and 1200 seconds")


@dataclass(frozen=True)
class TeachingPlan:
    audience: Audience
    tier: DurationTier
    strategy: Strategy
    include_derivation: bool
    include_formal_note: bool
    include_application: bool
    include_misconception: bool
    extra_examples: int          # additional worked examples from other parameter sets
    practice_items: int
    max_visuals: int
    recap_prerequisites: bool
    source: str = "deterministic"   # or "llm:<model>"
    rewrites: tuple[tuple[str, str], ...] = ()  # (field, text) accepted LLM rephrasings
    rationale: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.__dict__.items()}


_AUDIENCE_DEFAULT_STRATEGY: dict[str, Strategy] = {
    "undergraduate_beginner": "intuition_first",
    "exam_preparation": "formal_first",
    "advanced_undergraduate": "intuition_first",
    "postgraduate": "formal_first",
    "ml_practitioner": "example_first",
    "research": "formal_first",
}


def deterministic_plan(*, audience: Audience, duration_s: float, difficulty: str,
                       has_prerequisites: bool, style: Strategy | None = None) -> TeachingPlan:
    """Rule-based pedagogy. Always available offline and fully reproducible."""
    if audience not in AUDIENCES:
        raise ValueError(f"unknown audience {audience!r}; choose from {list(AUDIENCES)}")
    if style is not None and style not in STRATEGIES:
        raise ValueError(f"unknown teaching style {style!r}; choose from {list(STRATEGIES)}")
    tier = duration_tier(duration_s)
    strategy = style or _AUDIENCE_DEFAULT_STRATEGY[audience]
    # Beginners meet harder material through a picture first, whatever their default.
    if style is None and audience == "undergraduate_beginner" and difficulty == "advanced":
        strategy = "example_first"
    rigorous = audience in ("postgraduate", "research", "advanced_undergraduate")
    short = tier == "short"
    plan = TeachingPlan(
        audience=audience, tier=tier, strategy=strategy,
        include_derivation=not short,
        include_formal_note=rigorous and not short,
        include_application=audience in ("ml_practitioner", "research", "advanced_undergraduate", "postgraduate")
        or tier in ("tutorial", "deep_dive"),
        include_misconception=True,
        extra_examples={"short": 0, "explainer": 0, "tutorial": 1, "deep_dive": 2}[tier],
        practice_items={"short": 0, "explainer": 1, "tutorial": 2, "deep_dive": 3}[tier]
        + (1 if audience == "exam_preparation" and not short else 0),
        max_visuals={"short": 1, "explainer": 3, "tutorial": 4, "deep_dive": 5}[tier],
        recap_prerequisites=has_prerequisites and tier in ("tutorial", "deep_dive")
        and audience in ("undergraduate_beginner", "exam_preparation"),
        rationale=(f"{strategy} for {audience.replace('_', ' ')}; {tier} tier"
                   + ("; prerequisites recapped" if has_prerequisites and tier in ("tutorial", "deep_dive")
                      and audience in ("undergraduate_beginner", "exam_preparation") else "")),
    )
    return plan


# ----------------------------------------------------------------------------- optional LLM polish

_DIGIT_RE = re.compile(r"\d")
_FORBIDDEN_RE = re.compile(r"[<>{}\\$=^_*]|bookmark|http", re.IGNORECASE)
REWRITABLE = ("hook", "intuition", "takeaway", "application")


class _Rewrite(BaseModel):
    field: Literal["hook", "intuition", "takeaway", "application"]
    text: str = Field(description="Rephrased sentence(s) with no digits, symbols or formulas.")


class _LLMDirective(BaseModel):
    strategy: Strategy = Field(description="One of the allowed opening strategies.")
    rationale: str = Field(description="One sentence: why this order helps this audience.")
    rewrites: list[_Rewrite] = Field(default_factory=list)


def acceptable_rewrite(original: str, text: str) -> bool:
    """Accept only number-free, markup-free sentences of comparable length."""
    t = re.sub(r"\s+", " ", str(text or "")).strip()
    if not t or _DIGIT_RE.search(t) or _FORBIDDEN_RE.search(t):
        return False
    n_orig, n_new = len(original.split()), len(t.split())
    return 4 <= n_new <= max(12, int(1.6 * n_orig) + 4)


def llm_refine(plan: TeachingPlan, *, provider: Any, capability: Any, teaching: Any) -> TeachingPlan:
    """Ask a free-tier provider to pick a strategy and rephrase non-numeric sentences.

    Any provider error, invalid output, or rejected rewrite falls back to the
    deterministic plan unchanged (recorded in ``rationale``)."""
    allowed = list(STRATEGIES)
    originals = {f: getattr(teaching, f, "") for f in REWRITABLE if getattr(teaching, f, "")}
    prompt = (
        "You are planning a university mathematics lesson. Choose the opening strategy that "
        f"best serves a {plan.audience.replace('_', ' ')} audience for '{capability.title}' "
        f"({capability.summary}). Allowed strategies: {allowed}. Then optionally rephrase these "
        "sentences for that audience. Never add numbers, digits, formulas, symbols or new factual "
        "claims; keep every mathematical statement equivalent.\n"
        + "\n".join(f"{k}: {v}" for k, v in originals.items())
    )
    try:
        directive, resp = provider.generate_structured(prompt, _LLMDirective, system="Return JSON only.",
                                                       temperature=0.4)
        if not isinstance(directive, _LLMDirective):
            directive = _LLMDirective.model_validate(directive)
    except Exception as exc:  # noqa: BLE001 - any provider failure means deterministic fallback
        return replace(plan, rationale=f"{plan.rationale}; LLM unavailable ({type(exc).__name__}), deterministic fallback")
    if directive.strategy not in allowed:
        return replace(plan, rationale=f"{plan.rationale}; LLM strategy rejected")
    accepted = tuple((r.field, re.sub(r"\s+", " ", r.text).strip()) for r in directive.rewrites
                     if r.field in originals and acceptable_rewrite(originals[r.field], r.text))
    model = str(getattr(resp, "model", "") or "provider")
    return replace(plan, strategy=directive.strategy, rewrites=accepted, source=f"llm:{model}",
                   rationale=f"{directive.rationale.strip()[:200]} (LLM-selected; {len(accepted)} rewrites accepted)")

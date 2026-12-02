"""Explicit registry of advanced capabilities with resolution and honest unsupported errors."""

from __future__ import annotations

from functools import lru_cache
import importlib
import re

from studio.advanced.capability import DOMAINS, Capability

# Each module exports ``CAPABILITIES: tuple[Capability, ...]``. The list is explicit so a
# capability can never be picked up by accident from an unrelated module.
MODULES: dict[str, tuple[str, ...]] = {
    "engineering_math": (
        "studio.engineering_math.linear_algebra",
        "studio.engineering_math.calculus",
        "studio.engineering_math.vector_calculus",
        "studio.engineering_math.differential_equations",
        "studio.engineering_math.transforms",
        "studio.engineering_math.complex_analysis",
        "studio.engineering_math.numerical_methods",
        "studio.engineering_math.probability",
    ),
    "ai_ml": (
        "studio.ai_ml.classical",
        "studio.ai_ml.unsupervised",
        "studio.ai_ml.deep_learning",
        "studio.ai_ml.vision",
        "studio.ai_ml.nlp",
        "studio.ai_ml.transformers",
        "studio.ai_ml.generative",
        "studio.ai_ml.applied",
    ),
}

_ID_RE = re.compile(r"^(em|ml)\.[a-z_]+\.[a-z0-9_]+$")


class CapabilityNotFound(LookupError):
    """Requested capability is not implemented; message lists the closest supported ones."""


@lru_cache(maxsize=1)
def _load() -> dict[str, Capability]:
    found: dict[str, Capability] = {}
    for domain, modules in MODULES.items():
        for name in modules:
            try:
                mod = importlib.import_module(name)
            except ModuleNotFoundError as exc:
                if exc.name == name:
                    continue  # category not implemented yet; reported by curriculum coverage
                raise
            for cap in getattr(mod, "CAPABILITIES", ()):
                if not isinstance(cap, Capability):
                    raise TypeError(f"{name}: CAPABILITIES must contain Capability objects")
                if cap.domain != domain or cap.domain not in DOMAINS:
                    raise ValueError(f"{cap.id}: declared domain {cap.domain} but registered under {domain}")
                if not _ID_RE.match(cap.id) or not cap.id.startswith("em." if domain == "engineering_math" else "ml."):
                    raise ValueError(f"{cap.id}: capability ids look like em.<category>.<name> or ml.<category>.<name>")
                if cap.id in found:
                    raise ValueError(f"duplicate capability id {cap.id}")
                found[cap.id] = cap
    for cap in found.values():
        missing = [p for p in cap.prerequisites if p not in found]
        if missing:
            raise ValueError(f"{cap.id}: unknown prerequisite(s) {missing}")
    return found


def all_capabilities(domain: str | None = None) -> list[Capability]:
    caps = sorted(_load().values(), key=lambda c: c.id)
    if domain is not None:
        if domain not in DOMAINS:
            raise CapabilityNotFound(f"unknown domain {domain!r}; choose from {list(DOMAINS)}")
        caps = [c for c in caps if c.domain == domain]
    return caps


def categories(domain: str) -> list[str]:
    return sorted({c.category for c in all_capabilities(domain)})


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 1}


def search(query: str, *, domain: str | None = None, limit: int = 5) -> list[Capability]:
    q = _tokens(query)
    if not q:
        return []
    scored = []
    for cap in all_capabilities(domain):
        hay = _tokens(" ".join((cap.id, cap.title, cap.summary, *cap.topics, *cap.tags)))
        score = len(q & hay) / len(q)
        if score > 0:
            scored.append((score, cap.id, cap))
    scored.sort(key=lambda s: (-s[0], s[1]))
    return [c for _, _, c in scored[:limit]]


def resolve(ref: str, *, domain: str | None = None) -> Capability:
    """Exact id, or an unambiguous topic match. Otherwise raise with suggestions."""
    caps = _load()
    if ref in caps and (domain is None or caps[ref].domain == domain):
        return caps[ref]
    matches = search(ref, domain=domain, limit=5)
    exact_topic = [c for c in matches if any(t.lower() == ref.strip().lower() for t in (c.title, *c.topics))]
    if len(exact_topic) == 1:
        return exact_topic[0]
    hint = ", ".join(c.id for c in matches) or "none"
    raise CapabilityNotFound(
        f"No implemented capability matches {ref!r}"
        + (f" in {domain}" if domain else "")
        + f". Closest implemented capabilities: {hint}. See V6_0_CURRICULUM_COVERAGE.md for topics not yet implemented."
    )


def clear_cache() -> None:
    _load.cache_clear()

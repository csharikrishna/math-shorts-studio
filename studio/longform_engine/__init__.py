"""Modular long-form educational documentary planning, rendering, and short derivation."""

from studio.longform_engine.common import KOKORO_EFFECTIVE_WPS, _allocate_chapter_budgets, _probe_duration, chapter_cache_key
from studio.longform_engine.planning import create_longform_plan
from studio.longform_engine.rendering import build_longform_video
from studio.longform_engine.shorts import derive_recomposed_short

__all__ = [
    "KOKORO_EFFECTIVE_WPS",
    "_allocate_chapter_budgets",
    "_probe_duration",
    "build_longform_video",
    "chapter_cache_key",
    "create_longform_plan",
    "derive_recomposed_short",
]

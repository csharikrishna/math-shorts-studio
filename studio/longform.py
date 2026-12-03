"""Autonomous long-form chapter-based educational video production facade.

Implementation is modularized across ``studio/longform_engine/`` (`common.py`,
`planning.py`, `rendering.py`, `shorts.py`) with full symbol compatibility
preserved here.
"""

from __future__ import annotations

from studio.longform_engine.common import (
    KOKORO_EFFECTIVE_WPS,
    _ChapterBridge,
    _ColorDef,
    _LongFormOutline,
    _VarDef,
    _allocate_chapter_budgets,
    _atomic_write_json,
    _fmt_yt_ts,
    _probe_duration,
    _shift_srt_ts,
    _source_code_digest,
    chapter_cache_key,
)
from studio.longform_engine.planning import create_longform_plan
from studio.longform_engine.rendering import build_longform_video
from studio.longform_engine.shorts import derive_recomposed_short

__all__ = [
    "KOKORO_EFFECTIVE_WPS",
    "_ChapterBridge",
    "_ColorDef",
    "_LongFormOutline",
    "_VarDef",
    "_allocate_chapter_budgets",
    "_atomic_write_json",
    "_fmt_yt_ts",
    "_probe_duration",
    "_shift_srt_ts",
    "_source_code_digest",
    "build_longform_video",
    "chapter_cache_key",
    "create_longform_plan",
    "derive_recomposed_short",
]

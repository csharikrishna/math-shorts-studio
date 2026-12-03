"""Shared schema models, duration budgets, cache keys, and media helpers for long-form workflows."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

from pydantic import BaseModel, Field

from studio.ai.knowledge import AudienceLevel, ChapterSpec, KnowledgeTree
from studio.ai.scene_schema import VideoPlanV3
from studio.audio.tts import find_ffmpeg
from studio.paths import project_root
from studio.storage.cache import JobStore, compute_dependency_fingerprints
from studio.timeline import _fmt_srt_ts

# Measured Kokoro (-4% speed) + inter-beat pauses yields ~2.08 spoken words/sec end-to-end
KOKORO_EFFECTIVE_WPS = 2.08


def _probe_duration(mp4: Path) -> float:
    ff = find_ffmpeg()
    p = subprocess.run([ff, "-hide_banner", "-i", str(mp4)], capture_output=True, text=True, timeout=30)
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", p.stderr)
    if not m:
        return 0.0
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))


def _shift_srt_ts(ts: str, offset_s: float) -> str:
    h, m, rest = ts.split(":")
    s, ms = rest.split(",")
    total = int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0 + offset_s
    return _fmt_srt_ts(total)


def _fmt_yt_ts(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    m, s = divmod(total, 60)
    h, m = divmod(m, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _allocate_chapter_budgets(chapters: list[ChapterSpec], total_duration_s: float) -> list[float]:
    """Allocate concept-aware target durations across chapters (never flat uniform division)."""
    if not chapters:
        return []
    weights: list[float] = []
    n = len(chapters)
    for idx, ch in enumerate(chapters):
        title_low = (ch.title + " " + ch.summary).lower()
        w = 1.0
        if idx == 0 or any(k in title_low for k in ("hook", "intuition", "intro", "question")):
            w = 0.85
        elif any(k in title_low for k in ("proof", "derivation", "formal", "mechanism", "theorem", "eigen", "stability", "core")):
            w = 1.18
        elif any(k in title_low for k in ("edge", "regime", "limit", "misconception", "contrast", "case")):
            w = 1.10
        elif idx == n - 1 or any(k in title_low for k in ("summary", "synthesis", "application", "takeaway")):
            w = 0.90
        if ch.target_duration_s and ch.target_duration_s > 10.0:
            w = 0.5 * w + 0.5 * (float(ch.target_duration_s) / max(1.0, total_duration_s / n))
        weights.append(max(0.65, w))
    w_sum = sum(weights) or float(n)
    return [round(float(total_duration_s) * (w / w_sum), 2) for w in weights]


def _source_code_digest() -> str:
    fps = compute_dependency_fingerprints(project_root())
    return JobStore.content_hash(fps)


def chapter_cache_key(
    plan: VideoPlanV3,
    *,
    format_name: str,
    tts_engine: str,
    voice: str,
    rate: str,
    ui: str,
    look: str,
    look_name: str = "midnight_studio",
    caption_style: str = "editorial",
    pitch: str = "-2Hz",
    backend: str = "manimgx",
) -> str:
    """Compute dependency-aware cache key across math, script, captions, TTS, layout, backend, and audio mastering."""
    fps = compute_dependency_fingerprints(project_root())
    backend_fp = fps["hyperframes_backend"] if backend == "hyperframes" else (
        f"{fps['manimgx_backend']}+{fps['hyperframes_backend']}" if backend == "hybrid" else fps["manimgx_backend"]
    )
    return JobStore.content_hash(
        {
            "plan": plan.model_dump(),
            "format_name": format_name,
            "tts_engine": tts_engine,
            "voice": voice,
            "rate": rate,
            "pitch": pitch,
            "ui": ui,
            "look": look,
            "look_name": look_name,
            "caption_style": caption_style,
            "backend": backend,
            "deps": {
                "math": f"{fps['math_compute']}:{fps['math_validate']}",
                "captions": fps["captions"],
                "tts_voice": fps["tts_voice"],
                "fonts": fps["fonts"],
                "design_tokens": fps["design_tokens"],
                "components": fps["components"],
                "layout_solver": fps["layout_solver"],
                "audio_master": fps["audio_master"],
                "backend_impl": backend_fp,
            },
        }
    )


def _atomic_write_json(path: Path, payload: object) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


class _VarDef(BaseModel):
    symbol: str
    meaning: str


class _ColorDef(BaseModel):
    role: str
    color: str


class _ChapterBridge(BaseModel):
    chapter_id: str
    prev_chapter_summary: str = ""
    established_definitions: list[str] = Field(default_factory=list)
    introduced_variables: list[str] = Field(default_factory=list)
    unresolved_questions: list[str] = Field(default_factory=list)
    next_transition: str = ""


class _LongFormOutline(BaseModel):
    topic: str
    audience: AudienceLevel = "general"
    central_question: str = ""
    narrative_arc: str = ""
    selected_strategy: str = "concrete_then_abstract"
    knowledge_tree: KnowledgeTree
    chapters: list[ChapterSpec] = Field(default_factory=list)
    chapter_bridges: list[_ChapterBridge] = Field(default_factory=list)
    defined_variables: list[_VarDef] = Field(default_factory=list)
    introduced_terms: list[str] = Field(default_factory=list)
    color_map: list[_ColorDef] = Field(default_factory=list)

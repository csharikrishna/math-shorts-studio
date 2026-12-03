"""Typed shot specs, catalog loader, and validated writer hook overrides."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from difflib import get_close_matches
from functools import lru_cache
import json
from pathlib import Path
import re
from typing import Any, Literal

from studio.advanced.verification import untraceable_numbers
from studio.paths import project_root

ShotAngle = Literal["reveal", "myth", "predict", "regime", "versus", "crossover", "objective"]
VALID_SHOT_ANGLES: tuple[str, ...] = ("reveal", "myth", "predict", "regime", "versus", "crossover", "objective")

MAX_HOOK_WORDS = 45
MAX_HOOK_CHARS = 240
MAX_PAYOFF_WORDS = 14
MAX_PAYOFF_CHARS = 160
_MARKUP_RE = re.compile(r"[<>$]|\[m:[^\]]*\]")


class ShotError(ValueError):
    """Raised when a shot specification or hook override is invalid."""


class ShotNotFoundError(ShotError):
    """Raised when a requested shot_id does not exist in docs/content/shot_catalog.json."""


@dataclass(frozen=True)
class ShotSpec:
    """One planned vertical Short mapped directly from docs/content/shot_catalog.json."""

    shot_id: str
    capability_id: str
    angle: ShotAngle
    example: int | None = None
    practice_index: int | None = None
    from_capability: str | None = None
    hook: str = ""
    beginning: str = ""
    middle: str = ""
    payoff: str = ""
    opening_recap: str = ""
    closing_line: str = ""
    authoring: str = "derived"
    title: str = ""
    domain: str = ""
    category: str = ""
    difficulty: str = ""
    duration_s: float = 60.0
    hook_overridden: bool = False
    payoff_overridden: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ShotSpec:
        if not isinstance(raw, Mapping):
            raise ShotError("shot specification must be a mapping")
        shot_id = str(raw.get("shot_id", "")).strip()
        cap_id = str(raw.get("capability_id", "")).strip()
        angle = str(raw.get("angle", "")).strip()
        if not shot_id or not cap_id or angle not in VALID_SHOT_ANGLES:
            raise ShotError(f"invalid shot record {shot_id!r} (angle={angle!r}, capability_id={cap_id!r})")
        ex = raw.get("example")
        p_idx = raw.get("practice_index")
        return cls(
            shot_id=shot_id,
            capability_id=cap_id,
            angle=angle,  # type: ignore[arg-type]
            example=int(ex) if ex is not None else None,
            practice_index=int(p_idx) if p_idx is not None else None,
            from_capability=str(raw["from_capability"]).strip() if raw.get("from_capability") else None,
            hook=str(raw.get("hook", "")),
            beginning=str(raw.get("beginning", "")),
            middle=str(raw.get("middle", "")),
            payoff=str(raw.get("payoff", "")),
            opening_recap=str(raw.get("opening_recap", "")),
            closing_line=str(raw.get("closing_line", "")),
            authoring=str(raw.get("authoring", "derived")),
            title=str(raw.get("title", "")),
            domain=str(raw.get("domain", "")),
            category=str(raw.get("category", "")),
            difficulty=str(raw.get("difficulty", "")),
            duration_s=float(raw.get("duration_s", 60.0)),
            hook_overridden=bool(raw.get("hook_overridden", False)),
            payoff_overridden=bool(raw.get("payoff_overridden", False)),
        )


def default_catalog_path() -> Path:
    return project_root() / "docs" / "content" / "shot_catalog.json"


def default_hooks_path() -> Path:
    return project_root() / "docs" / "content" / "hooks.json"


def default_roadmap_path() -> Path:
    return project_root() / "docs" / "content" / "roadmap.json"


def _check_clean_text(shot_id: str, field_name: str, value: Any, *, max_words: int, max_chars: int) -> str:
    if not isinstance(value, str):
        raise ShotError(f"{shot_id}: override {field_name!r} must be a string")
    text = " ".join(value.split()).strip()
    if not text:
        raise ShotError(f"{shot_id}: override {field_name!r} must not be empty")
    if _MARKUP_RE.search(text):
        raise ShotError(f"{shot_id}: override {field_name!r} must not contain markup")
    if len(text) > max_chars:
        raise ShotError(f"{shot_id}: override {field_name!r} exceeds {max_chars} chars ({len(text)})")
    words = text.split()
    if len(words) > max_words:
        raise ShotError(f"{shot_id}: override {field_name!r} exceeds {max_words} words ({len(words)})")
    return text


def validate_hook_override(
    shot_id: str,
    override: Mapping[str, Any],
    *,
    sources: list[Any] | None = None,
    allowed_text: str = "",
) -> dict[str, str]:
    """Validate one shot's writer override for schema, markup, length, and number traceability."""
    if not isinstance(override, Mapping):
        raise ShotError(f"{shot_id}: hook override entry must be a JSON object")
    allowed_keys = {"hook", "payoff_line"}
    unknown = sorted(set(override.keys()) - allowed_keys)
    if unknown:
        raise ShotError(f"{shot_id}: unknown override key(s) {unknown}; allowed: {sorted(allowed_keys)}")
    cleaned: dict[str, str] = {}
    if "hook" in override and override["hook"] is not None:
        cleaned["hook"] = _check_clean_text(
            shot_id, "hook", override["hook"], max_words=MAX_HOOK_WORDS, max_chars=MAX_HOOK_CHARS
        )
    if "payoff_line" in override and override["payoff_line"] is not None:
        cleaned["payoff_line"] = _check_clean_text(
            shot_id, "payoff_line", override["payoff_line"], max_words=MAX_PAYOFF_WORDS, max_chars=MAX_PAYOFF_CHARS
        )
    if not cleaned:
        raise ShotError(f"{shot_id}: override must provide 'hook' and/or 'payoff_line'")
    if sources is not None:
        bad = untraceable_numbers(list(cleaned.values()), sources, allowed_text=allowed_text)
        if bad:
            raise ShotError(f"{shot_id}: override contains untraceable numbers: {sorted(set(bad))[:8]}")
    return cleaned


@lru_cache(maxsize=8)
def _cached_hooks(path_str: str, mtime_ns: int, size: int) -> dict[str, dict[str, str]]:
    raw = json.loads(Path(path_str).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ShotError(f"{path_str}: hooks override file must be a JSON object mapping shot_id -> override")
    return {str(sid): validate_hook_override(str(sid), entry) for sid, entry in raw.items()}


def load_hooks(hooks_path: Path | None = None) -> dict[str, dict[str, str]]:
    """Load and structurally validate optional writer overrides from docs/content/hooks.json."""
    path = Path(hooks_path) if hooks_path is not None else default_hooks_path()
    if not path.exists():
        return {}
    st = path.stat()
    return dict(_cached_hooks(str(path.resolve()), st.st_mtime_ns, st.st_size))


@lru_cache(maxsize=8)
def _cached_catalog_index(path_str: str, mtime_ns: int, size: int) -> tuple[tuple[ShotSpec, ...], dict[str, ShotSpec]]:
    path = Path(path_str)
    raw = json.loads(path.read_text(encoding="utf-8"))
    entries = raw.get("shots", []) if isinstance(raw, dict) else raw
    if not isinstance(entries, list):
        raise ShotError(f"Invalid shot catalog structure in {path}")
    specs = tuple(ShotSpec.from_dict(item) for item in entries)
    return specs, {s.shot_id: s for s in specs}


def load_catalog_shots(catalog_path: Path | None = None) -> list[ShotSpec]:
    path = Path(catalog_path) if catalog_path is not None else default_catalog_path()
    if not path.exists():
        raise ShotError(f"Shot catalog not found at {path}")
    st = path.stat()
    specs, _ = _cached_catalog_index(str(path.resolve()), st.st_mtime_ns, st.st_size)
    return list(specs)


def load_roadmap(roadmap_path: Path | None = None) -> dict[str, Any]:
    path = Path(roadmap_path) if roadmap_path is not None else default_roadmap_path()
    if not path.exists():
        raise ShotError(f"Roadmap not found at {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ShotError(f"Invalid roadmap structure in {path}")
    return raw


def load_shot(
    shot_id: str,
    *,
    catalog_path: Path | None = None,
    hooks_path: Path | None = None,
) -> ShotSpec:
    """Load one ShotSpec from docs/content/shot_catalog.json and apply optional hooks.json override."""
    path = Path(catalog_path) if catalog_path is not None else default_catalog_path()
    if not path.exists():
        raise ShotError(f"Shot catalog not found at {path}")
    st = path.stat()
    _, by_id = _cached_catalog_index(str(path.resolve()), st.st_mtime_ns, st.st_size)
    spec = by_id.get(shot_id)
    if spec is None:
        suggestions = get_close_matches(shot_id, sorted(by_id.keys()), n=4, cutoff=0.35)
        hint = f". Closest shots: {', '.join(suggestions)}" if suggestions else ""
        raise ShotNotFoundError(f"Unknown shot_id {shot_id!r}{hint}")
    hooks = load_hooks(hooks_path)
    if shot_id in hooks:
        ov = hooks[shot_id]
        updates: dict[str, Any] = {}
        if "hook" in ov:
            updates["hook"] = ov["hook"]
            updates["hook_overridden"] = True
        if "payoff_line" in ov:
            updates["payoff"] = ov["payoff_line"]
            updates["payoff_overridden"] = True
        if updates:
            spec = ShotSpec.from_dict({**spec.to_dict(), **updates})
    return spec


def build_shot(shot: str | ShotSpec, *, format_name: str = "shorts_hd", theme: str = "dark"):
    """Compile a planned shot into a verified VideoPlanV3."""
    from studio.advanced.shot_planner import build_shot as _build_shot

    return _build_shot(shot, format_name=format_name, theme=theme)


__all__ = [
    "ShotAngle",
    "ShotError",
    "ShotNotFoundError",
    "ShotSpec",
    "build_shot",
    "default_catalog_path",
    "default_hooks_path",
    "default_roadmap_path",
    "load_catalog_shots",
    "load_hooks",
    "load_roadmap",
    "load_shot",
    "validate_hook_override",
]

"""Safe-zone layout math, auto-wrapping text, captions, and reusable UI components."""

from studio.layout.components.badges import StatBadge, adaptive_tex, precise_tex
from studio.layout.components.caption_card import CaptionCard
from studio.layout.components.safe_layout import (
    HeaderBanner,
    SafeLayout,
    UI_STYLES,
    ambient_grid,
    fit_mobject,
    glow,
    scene_time,
    ui_style,
    wrap_text,
)

__all__ = [
    "CaptionCard",
    "HeaderBanner",
    "SafeLayout",
    "StatBadge",
    "UI_STYLES",
    "adaptive_tex",
    "ambient_grid",
    "fit_mobject",
    "glow",
    "precise_tex",
    "scene_time",
    "ui_style",
    "wrap_text",
]

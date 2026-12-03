"""Safe-zone geometry, text fitting/wrapping, headers, glow, and UI chrome helpers."""

from __future__ import annotations

from dataclasses import dataclass
import os
import manimgx as m
import numpy as np

from studio.config import FormatProfile, Theme, HEADER_FONT
from studio.design.fonts import manimgx_font_paths

UI_STYLES = ("minimal", "card", "neon")


def _text_font_kwargs() -> dict:
    fp = manimgx_font_paths()
    return {"font_paths": fp} if fp else {}


@dataclass(frozen=True)
class SafeLayout:
    """Computes non-overlapping header, center stage, and caption regions for any aspect ratio."""

    frame_w: float
    frame_h: float
    safe_w: float
    header_center: np.ndarray
    header_max_h: float
    stage_center: np.ndarray
    stage_w: float
    stage_h: float
    caption_center: np.ndarray
    caption_h: float
    min_text_h: float

    @classmethod
    def from_config(
        cls,
        profile: FormatProfile,
        *,
        has_header_banner: bool = True,
        has_equation_band: bool = False,
        caption_style: str | None = None,
    ) -> SafeLayout:
        from studio.captions.model import CAPTION_PRESETS, normalize_caption_style

        fw = float(m.config.frame_width)
        fh = float(m.config.frame_height)

        side_pad = fw * profile.side_safe_ratio
        top_pad = fh * profile.top_safe_ratio
        norm_cap = normalize_caption_style(
            caption_style or os.environ.get("STUDIO_CAPTION_STYLE") or os.environ.get("STUDIO_UI"),
            default="editorial",
        )
        preset = CAPTION_PRESETS[norm_cap]
        cap_ratio = preset.reserve_band_ratio_portrait if profile.is_vertical else preset.reserve_band_ratio_landscape
        bot_pad = fh * (profile.bottom_safe_ratio * 0.25 if norm_cap == "off" else 0.02)

        safe_w = fw - 2.0 * side_pad
        usable_top = fh * 0.5 - top_pad
        usable_bot = -fh * 0.5 + bot_pad

        caption_h = fh * cap_ratio
        if has_header_banner:
            usable_h = fh - top_pad - bot_pad
            header_h = usable_h * (0.22 if profile.is_vertical else 0.19)
            gap = usable_h * 0.020
        elif has_equation_band:
            header_h = fh * (0.105 if profile.is_vertical else 0.105)
            gap = fh * (0.022 if profile.is_vertical else 0.018)
        else:
            header_h = 0.0
            gap = fh * (0.020 if profile.is_vertical else 0.016)

        stage_top = usable_top - header_h - (gap if header_h > 0 else 0.0)
        stage_bot = usable_bot + caption_h + gap
        stage_h = max(fh * 0.42, stage_top - stage_bot)
        header_y = usable_top - header_h * 0.5
        caption_y = usable_bot + caption_h * 0.5
        stage_y = 0.5 * (stage_top + stage_bot)
        min_text_h = fh * (26.0 / 1080.0)

        return cls(
            frame_w=fw,
            frame_h=fh,
            safe_w=safe_w,
            header_center=np.array([0.0, header_y, 0.0]),
            header_max_h=max(0.45, header_h),
            stage_center=np.array([0.0, stage_y, 0.0]),
            stage_w=safe_w,
            stage_h=stage_h,
            caption_center=np.array([0.0, caption_y, 0.0]),
            caption_h=caption_h,
            min_text_h=min_text_h,
        )


def fit_mobject(
    mob: m.Mobject,
    max_width: float | None = None,
    max_height: float | None = None,
    min_height: float | None = None,
) -> m.Mobject:
    """Proportionally fit a Mobject within maximum bounds while respecting optional min height."""
    if max_width is not None and mob.width > max_width and mob.width > 1e-6:
        mob.scale(max_width / mob.width)
    if max_height is not None and mob.height > max_height and mob.height > 1e-6:
        mob.scale(max_height / mob.height)
    if min_height is not None and mob.height < min_height and mob.height > 1e-6:
        scale_up = min_height / mob.height
        if max_width is None or mob.width * scale_up <= max_width:
            mob.scale(scale_up)
    return mob


def wrap_text(
    text: str,
    font_size: int,
    max_width: float,
    color: str = m.WHITE,
    weight: str = "BOLD",
    min_height: float | None = None,
    font: str | None = None,
) -> m.Text:
    """Wrap prose across lines so it fits cleanly inside max_width without horizontal clipping."""
    _font = font or HEADER_FONT
    words = text.split()
    if not words:
        return m.Text("", font_size=font_size, font=_font, color=color, weight=weight)

    lines: list[str] = []
    current: list[str] = []
    for word in words:
        candidate = " ".join([*current, word])
        probe = m.Text(candidate, font_size=font_size, font=_font, weight=weight)
        if probe.width <= max_width or not current:
            current.append(word)
        else:
            lines.append(" ".join(current))
            current = [word]
    if current:
        lines.append(" ".join(current))

    if len(lines) == 2 and len(words) >= 3:
        best_split = None
        best_diff = float("inf")
        for idx in range(1, len(words)):
            l1 = " ".join(words[:idx])
            l2 = " ".join(words[idx:])
            w1 = m.Text(l1, font_size=font_size, font=_font, weight=weight).width
            w2 = m.Text(l2, font_size=font_size, font=_font, weight=weight).width
            if w1 <= max_width and w2 <= max_width and abs(w1 - w2) < best_diff:
                best_diff = abs(w1 - w2)
                best_split = [l1, l2]
        if best_split is not None:
            lines = best_split

    rendered = m.Text("\n".join(lines), font_size=font_size, font=_font, color=color, weight=weight)
    return fit_mobject(rendered, max_width=max_width, min_height=min_height)


class HeaderBanner:
    """Structured top banner with category tag, main title, and top-anchored swappable formula slot."""

    def __init__(
        self,
        layout: SafeLayout,
        theme: Theme,
        tag_text: str,
        title_text: str,
        initial_formula: str,
    ) -> None:
        self.layout = layout
        self.theme = theme

        tag = m.Text(tag_text.upper(), font_size=28, font=HEADER_FONT, weight="BOLD", color=theme.accent_primary)
        fit_mobject(tag, max_width=layout.safe_w * 0.90, min_height=layout.min_text_h)

        title = wrap_text(
            title_text,
            font_size=38,
            max_width=layout.safe_w * 0.95,
            color=theme.text_primary,
            weight="BOLD",
            min_height=layout.min_text_h * 1.25,
            font=HEADER_FONT,
        )

        self.top_stack = m.VGroup(tag, title).arrange(m.DOWN, buff=0.14)
        self.formula_buff = 0.20 if layout.frame_w > layout.frame_h else 0.26

        header_top_y = layout.header_center[1] + layout.header_max_h * 0.5
        header_bot_y = layout.header_center[1] - layout.header_max_h * 0.5
        self.top_stack.move_to(np.array([0.0, header_top_y - self.top_stack.height * 0.5 - 0.04, 0.0]))
        self.max_formula_h = max(0.35, (self.top_stack.get_bottom()[1] - self.formula_buff) - header_bot_y)

        self.formula = self.build_formula(initial_formula, color=theme.accent_secondary)
        self.group = m.VGroup(self.top_stack, self.formula)

    def build_formula(self, tex: str, color: str | None = None, font_size: int = 44) -> m.MathTex:
        """Create a properly scaled replacement formula anchored cleanly below top_stack."""
        mob = m.MathTex(tex, font_size=font_size, color=color or self.theme.accent_secondary)
        fit_mobject(mob, max_width=self.layout.safe_w * 0.92, max_height=self.max_formula_h)
        mob.next_to(self.top_stack, m.DOWN, buff=self.formula_buff)
        return mob


def scene_time() -> float:
    """Current scene time in seconds (ManimGX's exact rational clock)."""
    from manimgx.animation import clock

    return float(clock.now)


def glow(curve: m.VMobject, color: str | None = None, layers: int = 3, spread: float = 2.6) -> m.VGroup:
    """Soft halo pass: wide, faint stroke copies that track `curve` every frame."""
    base_w = max(1.0, float(curve.get_stroke_width()))
    halo = m.VGroup()
    for k in range(layers, 0, -1):
        layer = m.VMobject()
        layer.match_points(curve)
        layer.set_fill(opacity=0.0)
        layer.set_stroke(
            color=color or curve.get_stroke_color(),
            width=base_w * (1.0 + spread * k / layers),
            opacity=0.30 / (k + 1.0),
        )

        def _track(mob: m.VMobject, src: m.VMobject = curve, fixed: str | None = color) -> None:
            mob.match_points(src)
            if fixed is None:
                mob.set_stroke(color=src.get_stroke_color())

        layer.add_updater(_track)
        halo.add(layer)
    return halo


def ambient_grid(layout: SafeLayout, theme: Theme, drift_speed: float = 0.06) -> m.NumberPlane:
    """Full-bleed faint NumberPlane that drifts diagonally with a seamless wrap."""
    step = max(layout.frame_w, layout.frame_h) / 9.0
    half_w = layout.frame_w * 0.5 + 2.0 * step
    half_h = layout.frame_h * 0.5 + 2.0 * step
    is_light = getattr(theme, "is_light", False)
    plane = m.NumberPlane(
        x_range=[-half_w / step, half_w / step, 1.0],
        y_range=[-half_h / step, half_h / step, 1.0],
        x_length=2.0 * half_w,
        y_length=2.0 * half_h,
        background_line_style={
            "stroke_color": theme.grid_line if is_light else theme.surface_border,
            "stroke_width": 1.1 if is_light else 1.4,
            "stroke_opacity": 0.55 if is_light else 0.34,
        },
        faded_line_ratio=2,
        axis_config={"stroke_opacity": 0.0, "stroke_width": 0.0},
    )
    anchor = plane.get_center().copy()

    def _drift(mob: m.Mobject) -> None:
        offset = (scene_time() * drift_speed * step) % step
        mob.move_to(anchor + np.array([offset, offset, 0.0]))

    plane.add_updater(_drift)
    return plane


def ui_style(style: str | None = None) -> str:
    """Return the active UI style: 'minimal', 'card', or 'neon'."""
    chosen = style or os.environ.get("STUDIO_UI", "minimal")
    if chosen not in UI_STYLES:
        raise ValueError(f"Unknown UI style {chosen!r}. Options: {UI_STYLES}")
    return chosen

"""Live numeric readouts (`StatBadge`) and adaptive scientific formatting helpers."""

from __future__ import annotations

import manimgx as m
import numpy as np

from studio.config import CAPTION_FONT, Theme
from studio.layout.components.safe_layout import SafeLayout, fit_mobject, ui_style


def adaptive_tex(value: float, decimals: int = 3, sci_below: float = 1e-3) -> str:
    """Readable live number: fixed decimals normally, scientific notation for tiny magnitudes."""
    if not np.isfinite(value):
        return r"\infty"
    mag = abs(value)
    if 0.0 < mag < sci_below:
        exp = int(np.floor(np.log10(mag)))
        mant = round(value / 10.0**exp, 1)
        if abs(mant) >= 10.0:
            mant, exp = mant / 10.0, exp + 1
        if abs(abs(mant) - 1.0) < 1e-9:
            return ("-" if mant < 0 else "") + rf"10^{{{exp}}}"
        return rf"{mant:.1f}\times10^{{{exp}}}"
    return f"{value:.{decimals}f}"


def precise_tex(value: float, max_decimals: int = 8) -> str:
    """Up to `max_decimals` decimals with trailing zeros trimmed (shows 0.99999999 honestly)."""
    if not np.isfinite(value):
        return r"\infty"
    text = f"{value:.{max_decimals}f}".rstrip("0")
    return text + "0" if text.endswith(".") else text


class StatBadge:
    """Live status line: a swappable label and a live numeric readout."""

    GAP = 0.10
    DIV_GAP = 0.20
    CACHE_LIMIT = 512

    def __init__(
        self,
        layout: SafeLayout,
        theme: Theme,
        center: np.ndarray,
        width: float,
        height: float,
        label: str,
        prefix_tex: str,
        value_fn,
        color: str,
        decimals: int = 3,
        formatter=None,
        widest_samples: tuple[str, ...] = (r"8.8\times10^{-8}", "-8.888"),
        labels: tuple[str, ...] = (),
        prefixes: tuple[str, ...] = (),
        style: str | None = None,
    ) -> None:
        self.layout = layout
        self.theme = theme
        self.minimal = ui_style(style) in ("minimal", "neon")
        self.value_fn = value_fn
        self.formatter = formatter
        self.pad = height * 0.32
        self.text_h = max(layout.min_text_h * 1.02, height * 0.40)
        self._cache: dict[str, m.MathTex] = {}
        self.stacked = False

        if formatter is None:
            widest = m.DecimalNumber(-8.0, num_decimal_places=decimals, font_size=36)
            widest.scale(self.text_h / max(widest.height, 1e-6))
            self.num_w = widest.width * 1.06
        else:
            self._digit_scale = self.text_h / max(m.MathTex("0").height, 1e-6)
            self.num_w = max(self._number_mob(t).width for t in widest_samples) * 1.04

        sep = self.DIV_GAP * 2 if self.minimal else 3 * self.GAP
        label_ws = [self._label_mob(t, color).width for t in (*labels, label)]
        prefix_ws = [self._prefix_mob(t, color).width for t in (*prefixes, prefix_tex)]
        self.label_slot, self.prefix_slot = max(label_ws), max(prefix_ws)
        need = 2 * self.pad + self.label_slot + sep + self.prefix_slot + self.GAP + self.num_w
        if need > width:
            self.stacked = True
            height = height * 1.75

        self.bg = m.RoundedRectangle(
            corner_radius=min(height, 0.84) * 0.24,
            width=width,
            height=height,
            fill_color=theme.surface,
            fill_opacity=0.0 if self.minimal else 0.96,
            stroke_color=color,
            stroke_width=0.0 if self.minimal else 2.2,
        ).move_to(center)
        total = self.label_slot + sep + self.prefix_slot + self.GAP + self.num_w
        self._divider_dx = -total * 0.5 + self.label_slot + self.DIV_GAP
        self.divider = m.Dot(
            radius=self.text_h * 0.09,
            color=theme.text_muted,
            fill_opacity=0.9 if (self.minimal and not self.stacked) else 0.0,
        )
        self.divider.add_updater(
            lambda d: d.move_to(np.array([self.bg.get_center()[0] + self._divider_dx, self.bg.get_center()[1], 0.0]))
        )

        if formatter is None:
            self.number = m.DecimalNumber(0.0, num_decimal_places=decimals, include_sign=False, font_size=36, color=theme.accent_highlight)
            self.number.scale(self.text_h / max(self.number.height, 1e-6))
        else:
            self.number = self._number_mob(formatter(0.0)).copy()
        self.prefix = self._make_prefix(prefix_tex, color)
        self.label = self._make_label(label, color)
        self.number.add_updater(self._track)
        self._track(self.number)
        self.divider.update()
        self.group = m.VGroup(self.bg, self.divider, self.label, self.prefix, self.number)

    def _number_mob(self, tex: str) -> m.MathTex:
        mob = self._cache.get(tex)
        if mob is None:
            if len(self._cache) >= self.CACHE_LIMIT:
                self._cache.clear()
            mob = m.MathTex(tex, color=self.theme.accent_highlight)
            mob.scale(self._digit_scale)
            self._outline(mob)
            self._cache[tex] = mob
        return mob

    def _row_y(self, top: bool) -> float:
        cy = self.bg.get_center()[1]
        if not self.stacked:
            return cy
        return cy + (1 if top else -1) * self.bg.height * 0.22

    def _outline(self, mob: m.Mobject) -> m.Mobject:
        if self.minimal:
            mob.set_stroke(color=self.theme.background, width=5.0, opacity=0.9, background=True)
        return mob

    def _readout_left(self, prefix_w: float) -> float:
        if self.minimal and not self.stacked:
            return self.bg.get_center()[0] + self._divider_dx + self.DIV_GAP
        if self.minimal:
            current = self.number.width if hasattr(self, "number") else self.num_w
            return self.bg.get_center()[0] - (prefix_w + self.GAP + current) * 0.5
        if self.stacked:
            return self.bg.get_center()[0] - (prefix_w + self.GAP + self.num_w) * 0.5
        return self.bg.get_right()[0] - self.pad - self.num_w - self.GAP - prefix_w

    def _prefix_mob(self, tex: str, color: str) -> m.MathTex:
        pre = m.MathTex(tex, font_size=36, color=color)
        pre.scale(self.text_h * 1.05 / max(pre.height, 1e-6))
        return self._outline(pre)

    def _label_mob(self, text: str, color: str) -> m.Text:
        lbl = m.Text(text, font_size=36, font=CAPTION_FONT, weight="BOLD", color=color)
        lbl.scale(self.text_h / max(lbl.height, 1e-6))
        return self._outline(lbl)

    def _make_prefix(self, tex: str, color: str) -> m.MathTex:
        pre = self._prefix_mob(tex, color)
        room = self.bg.width - 2 * self.pad - self.num_w - self.GAP
        fit_mobject(pre, max_width=max(0.3, room if self.stacked else room * 0.6))
        if pre.height < self.layout.min_text_h:
            pre.scale(self.layout.min_text_h / pre.height)
        left = self._readout_left(pre.width)
        pre.move_to(np.array([left + pre.width * 0.5, self._row_y(top=False), 0.0]))
        return pre

    def _make_label(self, text: str, color: str) -> m.Text:
        lbl = self._label_mob(text, color)
        if self.stacked:
            fit_mobject(lbl, max_width=self.bg.width - 2 * self.pad)
            lbl.move_to(np.array([self.bg.get_center()[0], self._row_y(top=True), 0.0]))
            return lbl
        if self.minimal:
            right = self.bg.get_center()[0] + self._divider_dx - self.DIV_GAP
            fit_mobject(lbl, max_width=right - (self.bg.get_left()[0] + self.pad))
            lbl.move_to(np.array([right - lbl.width * 0.5, self._row_y(top=True), 0.0]))
            return lbl
        max_w = self.prefix.get_left()[0] - self.GAP * 2.0 - (self.bg.get_left()[0] + self.pad)
        fit_mobject(lbl, max_width=max_w)
        lbl.move_to(np.array([self.bg.get_left()[0] + self.pad + lbl.width * 0.5, self._row_y(top=True), 0.0]))
        return lbl

    def _track(self, num: m.Mobject) -> None:
        value = float(self.value_fn())
        if self.formatter is None:
            num.set_value(value)  # type: ignore[attr-defined]
        else:
            num.become(self._number_mob(self.formatter(value)))
        if self.minimal and self.stacked:
            target_left = self.bg.get_center()[0] - (self.prefix.width + self.GAP + num.width) * 0.5
            current_left = self.prefix.get_left()[0]
            self.prefix.shift(m.RIGHT * (target_left - current_left) * 0.35)
        num.move_to(np.array([self.prefix.get_right()[0] + self.GAP + num.width * 0.5, self._row_y(top=False), 0.0]))

    def swap(self, label: str, color: str, prefix_tex: str | None = None) -> list[m.Animation]:
        anims: list[m.Animation] = [] if self.minimal else [self.bg.animate.set_stroke(color=color, width=2.2)]
        if prefix_tex is not None:
            new_prefix = self._make_prefix(prefix_tex, color)
            anims.append(m.Transform(self.prefix, new_prefix))
            old_prefix, self.prefix = self.prefix, new_prefix
            new_label = self._make_label(label, color)
            self.prefix = old_prefix
        else:
            new_label = self._make_label(label, color)
        anims.append(m.Transform(self.label, new_label))
        return anims

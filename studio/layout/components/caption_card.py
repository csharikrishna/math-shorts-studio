"""Word-synchronized mobile-legible ManimGX caption card renderer."""

from __future__ import annotations

import os
import manimgx as m
import numpy as np

from studio.config import CAPTION_FONT, HEADER_FONT, Theme
from studio.layout.components.safe_layout import SafeLayout, UI_STYLES, _text_font_kwargs, fit_mobject, scene_time, ui_style


class CaptionCard:
    """Shorts-style word-synced captions: one punchy line at a time, karaoke-highlighted."""

    MAX_WORDS = 9
    OUTLINE_WIDTH = 4.2
    LINE_H_SCALE = 1.48
    PHRASE_END = (".", ",", "!", "?", ";", ":", "—")
    SOFT_BREAK_WORDS = {"and", "or", "but", "so", "because", "while", "where", "when", "then", "which", "that", "plus", "equals"}

    def __init__(
        self,
        layout: SafeLayout,
        theme: Theme,
        initial_text: str,
        style: str | None = None,
        caption_style: str | None = None,
    ) -> None:
        from studio.captions.model import CAPTION_PRESETS, normalize_caption_style

        self.layout = layout
        self.theme = theme
        is_port = layout.frame_h > layout.frame_w
        raw_style = caption_style or os.environ.get("STUDIO_CAPTION_STYLE") or style or os.environ.get("STUDIO_UI")
        default_cap = "editorial" if not is_port else "minimal"
        self.caption_style = normalize_caption_style(raw_style, default=default_cap)
        self.preset = CAPTION_PRESETS[self.caption_style]
        self.legacy_style = ui_style(style if style in UI_STYLES else None)
        self.style = (
            "card"
            if (self.caption_style == "kinetic" and style == "card") or self.caption_style in ("accessible", "dialogue")
            else ("neon" if (self.caption_style == "kinetic" and style == "neon") else "minimal")
        )
        self.minimal = not self.preset.use_box and self.caption_style in ("editorial", "minimal", "off")
        self.card_w = layout.safe_w
        self.card_h = max(0.45, layout.caption_h)
        self._speaker = "narrator"

        two_line_factor = 0.31 if self.preset.max_lines >= 2 else 0.44
        self.line_h = min(layout.min_text_h * self.LINE_H_SCALE, self.card_h * two_line_factor)

        if self.minimal or self.style == "neon":
            self.inner_w = self.card_w * 0.94
            self.inner_h = self.card_h
        else:
            self.inner_w = self.card_w - 0.56
            self.inner_h = self.card_h - 0.24

        self._ref_h = m.Text("Hg", font_size=48, font=CAPTION_FONT, weight="BOLD", **_text_font_kwargs()).height
        self.accent = theme.accent_primary if self.caption_style == "editorial" else theme.accent_highlight

        bg_opacity = 0.0
        border_w = 0.0
        if self.caption_style == "accessible":
            bg_opacity, border_w = 0.96, 1.6
        elif self.caption_style == "dialogue":
            bg_opacity, border_w = 0.90, 1.4
        elif self.style == "card" and self.caption_style == "kinetic":
            bg_opacity, border_w = 0.90, 2.0

        self.bg = m.RoundedRectangle(
            corner_radius=0.16,
            width=self.card_w,
            height=self.card_h,
            fill_color=theme.surface if bg_opacity > 0 else theme.background,
            fill_opacity=bg_opacity,
            stroke_color=theme.surface_border,
            stroke_width=border_w,
        ).move_to(layout.caption_center)

        if self.style == "neon" and self.caption_style == "kinetic":
            bar_h = self.card_h * 1.06
            dock = m.Rectangle(width=layout.frame_w, height=bar_h, fill_color=theme.surface, fill_opacity=0.92, stroke_width=0.0).move_to(layout.caption_center)
            top_y = layout.caption_center[1] + bar_h * 0.5
            glow_line = m.Line(np.array([-layout.frame_w * 0.5, top_y, 0.0]), np.array([layout.frame_w * 0.5, top_y, 0.0]), color=theme.accent_primary, stroke_width=2.5, stroke_opacity=0.80)
            self._neon_bar = m.VGroup(dock, glow_line)
        else:
            self._neon_bar = m.VGroup()

        self.pill: m.Mobject = m.VGroup()
        self.line: m.Mobject = m.VGroup()
        self._speaker_badge: m.Mobject = m.VGroup()
        self.group = m.VGroup(self._neon_bar, self.bg, self._speaker_badge, self.pill, self.line)

        self._chunks: list[tuple[float, list[tuple[str, float, float]], list[str]]] = []
        self._built: dict[int, tuple[m.Mobject, list[m.VGroup]]] = {}
        self._row_meta: dict[int, tuple[list[int], list[list[int]]]] = {}
        self._shown: tuple[int, int] = (-1, -1)
        self._pill_born = 0.0
        self._pill_scale = 1.0
        self._pill_center = np.zeros(3)
        self._bounce_part = None
        self._bounce_center = np.zeros(3)
        self._bounce_scale = 1.0
        self._pop_amp = 0.06
        self._bounce_amp = 0.0
        self._spring = False
        if self.caption_style != "off":
            self.set_words([(w, 0.0, 0.0, False) for w in initial_text.split()], 0.0)
            self._tick(0.0)
        else:
            self.group.submobjects = []
        self.group.add_updater(lambda _mob: self._tick(scene_time()))

    def _text(self, s: str) -> m.Text:
        is_light = getattr(self.theme, "is_light", False)
        txt = m.Text(
            s,
            font_size=48,
            font=CAPTION_FONT,
            weight="SEMIBOLD" if self.caption_style in ("editorial", "minimal") else "BOLD",
            color=self.theme.text_muted if self.caption_style == "kinetic" else self.theme.text_primary,
            disable_ligatures=True,
            **_text_font_kwargs(),
        )
        txt.scale(self.line_h / max(self._ref_h, 1e-6))
        if not self.preset.use_box:
            stroke_w = self.OUTLINE_WIDTH * (0.65 if is_light else 1.05)
            txt.set_stroke(color=self.theme.background, width=stroke_w, opacity=0.88, background=True)
        return txt

    @staticmethod
    def _split_words_by_lines(words: list[str], lines_hint: list[str] | None) -> list[list[str]]:
        if not words:
            return []
        if not lines_hint or len(lines_hint) <= 1:
            return [list(words)]
        counts = [max(0, len(str(ln).split())) for ln in lines_hint]
        if sum(counts) <= 0:
            return [list(words)]
        rows: list[list[str]] = []
        cursor = 0
        for i, cnt in enumerate(counts):
            if cursor >= len(words):
                break
            take = (len(words) - cursor) if i == len(counts) - 1 else min(cnt, len(words) - cursor)
            if take > 0:
                rows.append(list(words[cursor : cursor + take]))
                cursor += take
        if cursor < len(words):
            if rows:
                rows[-1].extend(words[cursor:])
            else:
                rows.append(list(words[cursor:]))
        return rows or [list(words)]

    def _make_line(self, words: list[str], lines_hint: list[str] | None = None) -> tuple[m.Mobject, list[m.VGroup]]:
        rows = self._split_words_by_lines(words, lines_hint)
        row_mobs: list[m.Text] = []
        parts: list[m.VGroup] = []
        word_to_row: list[int] = []
        row_word_ids: list[list[int]] = []

        for r_idx, r_words in enumerate(rows):
            row_txt = self._text(" ".join(r_words))
            glyphs = list(row_txt.submobjects)
            cursor = 0
            r_ids: list[int] = []
            for w in r_words:
                n = len(w.replace(" ", "").replace("\n", ""))
                parts.append(m.VGroup(*glyphs[cursor : cursor + n]))
                r_ids.append(len(parts) - 1)
                word_to_row.append(r_idx)
                cursor += n
            row_word_ids.append(r_ids)
            row_mobs.append(row_txt)

        if len(row_mobs) <= 1:
            line: m.Mobject = row_mobs[0] if row_mobs else self._text(" ".join(words))
        else:
            line_gap = max(0.16, self.line_h * 0.54)
            grp = m.VGroup(*row_mobs)
            grp.arrange(m.DOWN, buff=line_gap)
            line = grp

        fit_mobject(line, max_width=self.inner_w, max_height=self.card_h * (0.86 if self.preset.show_speaker_badge else 0.94))
        y_off = -self.card_h * 0.10 if (self.preset.show_speaker_badge and len(self._speaker_badge.submobjects) > 0) else 0.0
        line.move_to(self.bg.get_center() + np.array([0.0, y_off, 0.0]))
        self._row_meta[id(line)] = (word_to_row, row_word_ids)
        return line, parts

    def set_words(self, words: list[tuple], beat_start: float) -> None:
        """Pack timed words into balanced phrase chunks via CaptionIR segmentation."""
        from studio.captions.layout import chunk_caption_cues
        from studio.audio.tts import SyncedBeat

        self._chunks = []
        self._built = {}
        if self.caption_style == "off" or not words:
            self.group.submobjects = []
            return
        start_s = float(words[0][1]) if len(words[0]) > 1 else beat_start
        end_s = max(start_s + 0.3, float(words[-1][2]) if len(words[-1]) > 2 else start_s + 2.0)
        b = SyncedBeat(
            id="_w",
            narration=" ".join(str(w[0]) for w in words),
            caption="",
            audio_path="",
            start_time=start_s,
            end_time=end_s,
            speech_duration=max(0.2, end_s - start_s),
            total_duration=max(0.2, end_s - start_s),
            words=[list(w) for w in words],
            marks={},
            speaker=self._speaker,
        )
        is_port = self.layout.frame_h > self.layout.frame_w
        max_chars = self.preset.portrait_max_chars if is_port else self.preset.landscape_max_chars
        cues = chunk_caption_cues([b], max_chars_per_line=max_chars, max_lines=self.preset.max_lines)
        for c in cues:
            self._chunks.append((float(c.start_s), [(w.text, w.start_s, w.end_s, w.emphasis) for w in c.words], list(c.lines)))
        if self._chunks:
            self._chunks[0] = (beat_start, self._chunks[0][1], self._chunks[0][2])
        self._shown = (-1, -1)

    def set_segments(self, segments: list, beat_start: float) -> None:
        """Bind precomputed semantic CaptionSegment / CaptionCue list cleanly."""
        self._chunks = []
        self._built = {}
        if self.caption_style == "off":
            self.group.submobjects = []
            return
        for seg in segments:
            lns = list(getattr(seg, "lines", []) or [])
            if getattr(seg, "words", None):
                wds = []
                for w in seg.words:
                    if isinstance(w, (tuple, list)):
                        wds.append((str(w[0]), float(w[1]), float(w[2]), bool(w[3]) if len(w) > 3 else False))
                    else:
                        wds.append((str(w.text), float(w.start_s), float(w.end_s), bool(w.emphasis)))
                self._chunks.append((float(seg.start_s), wds, lns))
            else:
                toks = seg.text.replace("\n", " ").split()
                if not toks:
                    continue
                span = max(0.1, float(seg.end_s) - float(seg.start_s))
                step = span / len(toks)
                wds = [(t, float(seg.start_s) + i * step, float(seg.start_s) + (i + 1) * step, False) for i, t in enumerate(toks)]
                self._chunks.append((float(seg.start_s), wds, lns or [" ".join(toks)]))
        if self._chunks:
            self._chunks[0] = (beat_start, self._chunks[0][1], self._chunks[0][2])
        self._shown = (-1, -1)

    def set_beat(
        self,
        words: list,
        narration: str,
        start: float,
        speech_end: float,
        speaker: str = "narrator",
        precompiled_cues: list | None = None,
    ) -> None:
        """Bind a beat using precompiled CaptionIR cues (single source of truth across outputs)."""
        from studio.audio.tts import SyncedBeat
        from studio.captions.layout import chunk_caption_cues

        self._speaker = speaker or "narrator"
        if self.caption_style == "off":
            self._chunks = []
            self.group.submobjects = []
            return

        if self.preset.show_speaker_badge and speaker:
            sp_lbl = speaker.replace("_", " ").title()
            sp_col = self.theme.accent_secondary if speaker.lower() not in ("narrator", "host", "explainer") else self.theme.accent_primary
            badge_t = m.Text(sp_lbl.upper(), font_size=20, font=HEADER_FONT, weight="BOLD", color=sp_col, **_text_font_kwargs())
            badge_t.scale(min(1.0, (self.card_h * 0.22) / max(badge_t.height, 1e-6)))
            badge_bg = m.RoundedRectangle(
                corner_radius=0.08, width=badge_t.width + 0.22, height=badge_t.height + 0.10,
                fill_color=self.theme.surface, fill_opacity=0.92, stroke_color=sp_col, stroke_width=1.2,
            )
            self._speaker_badge = m.VGroup(badge_bg, badge_t).move_to(
                self.bg.get_top() + np.array([0.0, badge_t.height * 0.45 + 0.04, 0.0])
            )
        else:
            self._speaker_badge = m.VGroup()

        timed = [tuple(w) for w in words] if words else []
        if not timed:
            toks = narration.split()
            total = sum(len(t) + 1 for t in toks) or 1
            span = max(0.1, speech_end - start)
            cur = start
            for tok in toks:
                d = span * (len(tok) + 1) / total
                timed.append((tok, cur, cur + d, False))
                cur += d
        if precompiled_cues:
            self.set_segments(list(precompiled_cues), start)
        else:
            beat = SyncedBeat(
                id="_live", narration=narration, caption=narration, audio_path="",
                start_time=start, end_time=speech_end,
                speech_duration=max(0.1, speech_end - start), total_duration=max(0.1, speech_end - start),
                words=[list(w) for w in timed], marks={}, speaker=self._speaker,
            )
            is_port = self.layout.frame_h > self.layout.frame_w
            max_chars = self.preset.portrait_max_chars if is_port else self.preset.landscape_max_chars
            cues = chunk_caption_cues([beat], max_chars_per_line=max_chars, max_lines=self.preset.max_lines)
            if cues:
                self.set_segments(cues, start)
            else:
                self.set_words(timed, start)
        self._tick(scene_time())

    def _tick(self, t: float) -> None:
        if self.caption_style == "off" or not self._chunks:
            return
        ci = 0
        for idx, (c_start, _, _lns) in enumerate(self._chunks):
            if t + 1e-6 >= c_start:
                ci = idx
        words = self._chunks[ci][1]
        lines_hint = self._chunks[ci][2] if len(self._chunks[ci]) > 2 else None
        wi = 0
        for j, w in enumerate(words):
            if t + 1e-6 >= w[1]:
                wi = j
        if (ci, wi) != self._shown:
            self._show(ci, wi, words, lines_hint, t)
        self._animate(t)

    def _show(self, ci: int, wi: int, words: list[tuple], lines_hint: list[str] | None, t: float) -> None:
        if ci not in self._built:
            self._built[ci] = self._make_line([w[0] for w in words], lines_hint=lines_hint)
        line, parts = self._built[ci]
        self._reset_bounce()
        emph = words[wi][3] if len(words[wi]) > 3 else False
        mode = self.preset.word_highlight_mode
        sp_col = (
            self.theme.accent_secondary
            if self._speaker.lower() not in ("narrator", "host", "explainer", "")
            else self.theme.accent_primary
        )
        for j, part in enumerate(parts):
            if mode == "none":
                part.set_fill(color=self.theme.text_primary)
            elif mode == "subtle_ink":
                if j == wi:
                    part.set_fill(color=sp_col if (self.preset.show_speaker_badge or emph) else self.theme.text_primary)
                elif j < wi:
                    part.set_fill(color=self.theme.text_primary)
                else:
                    part.set_fill(color=self.theme.text_muted)
            else:
                if self.style == "neon":
                    part.set_stroke(color=self.theme.background, width=self.OUTLINE_WIDTH, opacity=0.90, background=True)
                if j == wi:
                    if not getattr(self.preset, "use_pill_highlight", False) or self.minimal or self.style == "neon" or not emph:
                        part.set_fill(color=self.theme.accent_primary if emph else (sp_col if self.preset.show_speaker_badge else self.accent))
                    else:
                        part.set_color(self.theme.background)
                elif j < wi:
                    part.set_fill(color=self.theme.accent_primary if (len(words[j]) > 3 and words[j][3]) else self.theme.text_primary)
                else:
                    part.set_fill(color=self.theme.text_muted)

        if mode in ("none", "subtle_ink"):
            self.group.submobjects = [self._neon_bar, self.bg, self._speaker_badge, line]
            self.pill, self.line = m.VGroup(), line
            self._bounce_part = None
            self._pop_amp = 0.0
            self._bounce_amp = 0.0
            self._shown = (ci, wi)
            return

        if (not getattr(self.preset, "use_pill_highlight", False)) or (not emph) or self.minimal or self.style == "neon" or not parts or wi >= len(parts) or len(parts[wi].submobjects) == 0:
            self._show_minimal(ci, wi, line, parts, emph, t)
            return

        word_to_row, row_word_ids = self._row_meta.get(id(line), ([0] * len(parts), [list(range(len(parts)))]))
        r_idx = word_to_row[wi] if wi < len(word_to_row) else 0
        is_multi_row = isinstance(line, m.VGroup) and len(row_word_ids) > 1 and len(line.submobjects) == len(row_word_ids)
        if is_multi_row and r_idx < len(line.submobjects):
            row_mob = line.submobjects[r_idx]
            row_ys = [float(rm.get_center()[1]) for rm in line.submobjects]
            row_pitch = min(abs(a - b) for a, b in zip(row_ys, row_ys[1:]))
            max_pill_h = max(float(parts[wi].height) + 0.04, row_pitch * 0.78)
        else:
            row_mob = line
            max_pill_h = max(float(row_mob.height) * 1.28, self.line_h * 1.22)

        r_ids = row_word_ids[r_idx] if r_idx < len(row_word_ids) else [wi]
        pos_in_row = r_ids.index(wi) if wi in r_ids else 0
        w_left = float(parts[wi].get_left()[0])
        w_right = float(parts[wi].get_right()[0])
        avail_l = (w_left - float(parts[r_ids[pos_in_row - 1]].get_right()[0])) if (pos_in_row > 0 and len(parts[r_ids[pos_in_row - 1]].submobjects) > 0) else self.line_h * 0.25
        avail_r = (float(parts[r_ids[pos_in_row + 1]].get_left()[0]) - w_right) if (pos_in_row + 1 < len(r_ids) and len(parts[r_ids[pos_in_row + 1]].submobjects) > 0) else self.line_h * 0.25
        min_gap = max(0.0, min(avail_l, avail_r))
        pad_x = max(0.024, min(self.line_h * 0.085, min_gap * 0.36))
        pill_w = max(0.08, float(parts[wi].width) + 2.0 * pad_x)

        w_cy = float(parts[wi].get_center()[1])
        base_h = max(float(parts[wi].height) + 0.14, float(row_mob.height) * 1.18, self.line_h * 1.08)
        pill_h = min(max_pill_h, max(base_h, float(parts[wi].height) + 0.08))
        pill_cy = 0.7 * w_cy + 0.3 * float(row_mob.get_center()[1])

        pill_col = self.theme.accent_primary if emph else self.accent
        pad_y = max(0.04, 0.5 * (pill_h - float(parts[wi].height)))
        pill = m.BackgroundRectangle(
            parts[wi],
            buff=(pad_x, pad_y),
            corner_radius=min(self.line_h * 0.16, pill_h * 0.32),
            color=pill_col,
            fill_opacity=0.92,
            stroke_width=0.0,
        ).move_to(np.array([float(parts[wi].get_center()[0]), pill_cy, 0.0]))
        self.group.submobjects = [self.bg, self._speaker_badge, pill, line]
        self.pill, self.line = pill, line
        self._has_pill = True
        self._pill_center = pill.get_center().copy()
        self._pill_born = t
        self._pill_scale = 1.0
        self._bounce_part = parts[wi] if emph else None
        self._bounce_center = parts[wi].get_center().copy()
        self._bounce_scale = 1.0
        max_expand_half = max(0.0, min_gap * 0.22)
        pop_cap = (2.0 * max_expand_half) / max(pill_w, 1e-6)
        self._pop_amp = min(0.10 if emph else 0.055, pop_cap)
        self._bounce_amp = min(0.08, max(0.0, (pill_w / max(float(parts[wi].width), 1e-6) - 1.0) * 0.65))
        self._shown = (ci, wi)

    def _show_minimal(self, ci: int, wi: int, line: m.Mobject, parts: list[m.VGroup], emph: bool, t: float) -> None:
        self.group.submobjects = [self._neon_bar, self.bg, self._speaker_badge, line]
        self.pill, self.line = m.VGroup(), line
        self._has_pill = False
        self._pill_born = t
        self._pill_scale = 1.0
        self._bounce_part = parts[wi] if (parts and wi < len(parts)) else None
        self._bounce_center = self._bounce_part.get_center().copy() if self._bounce_part is not None else np.zeros(3)
        self._bounce_scale = 1.0
        space = self.line_h * 0.28
        w_part = float(self._bounce_part.width) if self._bounce_part is not None else 1.0
        cap = 0.75 * space / max(w_part, 1e-6)
        self._pop_amp = 0.0
        self._bounce_amp = min(0.14 if emph else 0.07, cap)
        self._spring = emph
        if self.style == "neon" and self._bounce_part is not None:
            glow_color = self.theme.accent_primary if emph else self.accent
            self._bounce_part.set_stroke(color=glow_color, width=self.OUTLINE_WIDTH * 1.35, opacity=0.42, background=True)
        self._shown = (ci, wi)

    def _reset_bounce(self) -> None:
        part = getattr(self, "_bounce_part", None)
        if part is not None and abs(self._bounce_scale - 1.0) > 1e-6:
            part.scale(1.0 / self._bounce_scale)
            part.move_to(self._bounce_center)
        self._bounce_part = None
        self._bounce_scale = 1.0

    def _animate(self, t: float) -> None:
        age = max(0.0, t - self._pill_born)
        emph = self._bounce_part is not None
        if getattr(self, "_has_pill", self.style == "card") and self._pop_amp > 0.0:
            target = 1.0 + self._pop_amp * float(np.exp(-age * 18.0))
            if abs(target - self._pill_scale) > 1e-4:
                self.pill.scale(target / self._pill_scale)
                self.pill.move_to(self._pill_center)
                self._pill_scale = target
        if emph and self._bounce_part is not None:
            if (self.minimal or self.style == "neon") and not getattr(self, "_spring", False):
                spring = 1.0 + self._bounce_amp * float(np.exp(-age * 14.0))
            else:
                spring = 1.0 + self._bounce_amp * float(np.exp(-age * 9.0) * np.cos(age * 24.0))
            if abs(spring - self._bounce_scale) > 1e-4:
                self._bounce_part.scale(spring / self._bounce_scale)
                self._bounce_part.move_to(self._bounce_center)
                self._bounce_scale = spring

    def transition(self, text: str, color: str | None = None, border_color: str | None = None) -> list[m.Animation]:
        """Per-beat chrome accent (the words themselves are clock-driven)."""
        if color is not None:
            self.accent = color
        anims: list[m.Animation] = []
        if border_color is not None:
            if self.style == "card":
                anims.append(self.bg.animate.set_stroke(color=border_color, width=3.0))
            elif self.style == "neon" and len(self._neon_bar.submobjects) >= 2:
                anims.append(self._neon_bar[1].animate.set_stroke(color=border_color, width=3.0))
        return anims

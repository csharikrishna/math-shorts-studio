"""Scene builders, Frame-0 motion helpers, and pacing budgets for vertical Shorts."""

from __future__ import annotations

from dataclasses import replace
import math
import re
from typing import Any

from studio.advanced.capability import Capability, Teaching
from studio.advanced.planner import (
    _evidence_claim,
    _label,
    _panel_scene,
)
from studio.advanced.visuals import (
    MAX_BEATS,
    Beat,
    Callout,
    PlotView,
    View,
    view_elements,
)
from studio.ai.scene_schema import AnimationEvent, SceneObject, SceneV3
from studio.audio.pronounce import normalize_for_speech

WORDS_PER_SEC = 2.55
MIN_DURATION_S = 30.0
MAX_DURATION_S = 70.0
TARGET_MIN_S = 43.0
TARGET_MAX_S = 59.0
MAX_BEAT_WORDS = 29  # < 12 s at ~2.5 words/sec
TARGET_MIN_WORDS = 112  # ~45 s
TARGET_MAX_WORDS = 148  # ~60 s
_WRITER_PLACEHOLDER_RE = re.compile(r"^\s*Writer:|say why in one sentence\.?\s*$", re.IGNORECASE)
_BOOKMARK_STRIP_RE = re.compile(r"<bookmark\b[^>]*>")
_DECIMAL_RE = re.compile(r"^[-−]?(\d+)\.(\d+)$")
_INT_RE = re.compile(r"^[-−]?(\d+)$")
_FRAC_RE = re.compile(r"^[-−]?(\d+)/(\d+)$")
_SCI_RE = re.compile(r"^[-−]?(\d+(?:\.\d+)?)[eE]([-+]?\d+)$")


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _conversational_math(text: str) -> str:
    """Turn terse symbolic notation into natural spoken English while preserving numbers."""
    t = _clean_text(text)
    # P(A | B) -> "probability of A given B"
    t = re.sub(r"\bP\(\s*([^|()]+?)\s*\|\s*([^()]+?)\s*\)", r"the probability of \1 given \2", t)
    t = re.sub(r"\bP\(\s*not\s+([^()]+?)\s*\)", r"the probability of not \1", t)
    t = re.sub(r"\bP\(\s*\+\s*\)", "the probability of a positive result", t)
    t = re.sub(r"\bP\(\s*([A-Za-z_]+)\s*\)", r"the probability of \1", t)
    t = t.replace("| +)", " given a positive test)").replace(" | +", " given a positive test")
    t = t.replace("given +", "given a positive test").replace("of + ", "of a positive test ")
    t = re.sub(r"\s*\(sensitivity\)", "", t, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", t).strip()


def _speech_safe(text: str) -> str:
    """Make spoken narration safe for beat compilers (no literal '<' or '>')."""
    t = _conversational_math(text)
    t = t.replace("<=", " less than or equal to ").replace(">=", " greater than or equal to ")
    t = t.replace("<", " less than ").replace(">", " greater than ")
    return re.sub(r"\s+", " ", t).strip()


def _spoken_words(text: str) -> int:
    clean = _BOOKMARK_STRIP_RE.sub(" ", str(text))
    return len([w for w in clean.split() if w.strip()])


def _int_spoken_tokens(digits: str) -> float:
    n = int(digits)
    if n <= 20:
        return 1.0
    if n < 100:
        return 1.5 if n % 10 == 0 else 2.0
    if n < 1000:
        return 2.5
    return 3.5


def _token_spoken_weight(raw_tok: str) -> float:
    """Estimate spoken word count for a single whitespace token after math normalization."""
    tok = raw_tok.strip(".,!?;:\"'()[]{}")
    if not tok:
        return 0.0
    if tok in {"=", "+", "*", "/", "×", "÷", "^", "->"}:
        return 1.0
    neg = 1.0 if tok[0] in ("-", "−") else 0.0
    if m := _DECIMAL_RE.match(tok):
        return neg + _int_spoken_tokens(m.group(1)) + 1.0 + float(len(m.group(2)))
    if m := _SCI_RE.match(tok):
        mant = m.group(1)
        mant_w = _token_spoken_weight(mant)
        return neg + mant_w + 3.0
    if m := _FRAC_RE.match(tok):
        return neg + _int_spoken_tokens(m.group(1)) + 1.0 + _int_spoken_tokens(m.group(2))
    if m := _INT_RE.match(tok):
        return neg + _int_spoken_tokens(m.group(1))
    # Function notation e.g. y(2), f(x,y)
    if "(" in raw_tok or ")" in raw_tok:
        sub = [p for p in re.split(r"[(),]", raw_tok) if p.strip()]
        if len(sub) >= 2:
            return sum(_token_spoken_weight(p) for p in sub) + 0.5
    if "-" in tok[1:] or "_" in tok:
        parts = [p for p in re.split(r"[-_]", tok) if p]
        return sum(_token_spoken_weight(p) for p in parts)
    return 1.3 if len(tok) >= 13 else 1.0


def spoken_token_count(text: str) -> float:
    """Count effective spoken words using pronunciation normalization and decimal expansion."""
    clean = _BOOKMARK_STRIP_RE.sub(" ", str(text or "")).strip()
    if not clean:
        return 0.0
    spoken = normalize_for_speech(clean)
    return sum(_token_spoken_weight(tok) for tok in spoken.split())


def estimate_text_duration_s(text: str) -> float:
    """Estimate Kokoro TTS speech duration (seconds) including decimal expansion and pauses."""
    clean = _BOOKMARK_STRIP_RE.sub(" ", str(text or "")).strip()
    if not clean:
        return 0.0
    tokens = spoken_token_count(clean)
    # Count sentence-ending punctuation (excluding decimal points like 0.25) and clause pauses
    no_decimals = re.sub(r"\d\.\d", "0_0", clean)
    sent_pauses = len(re.findall(r"[.!?]+", no_decimals))
    clause_pauses = len(re.findall(r"[,;:—–]", no_decimals))
    pause_s = sent_pauses * 0.22 + clause_pauses * 0.09
    return tokens / WORDS_PER_SEC + pause_s


def estimate_shot_duration_s(scenes: list[SceneV3]) -> float:
    """Estimate total shot duration in seconds across all scenes."""
    speech_s = sum(estimate_text_duration_s(sc.narration) for sc in scenes)
    pauses = sum(max(0.0, float(getattr(sc, "think_pause_s", 0.30))) for sc in scenes)
    return round(speech_s + pauses, 2)


def _ensure_sentence(text: str) -> str:
    t = _clean_text(text)
    if not t:
        return ""
    return t if t[-1] in ".!?" else t + "."


def _concise_payoff(text: str, *, fallback: str = "", max_words: int = 14) -> str:
    """Shorten text cleanly on a clause/sentence boundary to stay strictly under 15 words."""
    cand = _clean_text(text)
    cand = re.sub(r"^(?:Writer:\s*)", "", cand, flags=re.I)
    if not cand or _WRITER_PLACEHOLDER_RE.search(cand):
        cand = _clean_text(fallback)
    for prefix in ("In summary, ", "Notice that ", "Therefore, ", "Thus, "):
        if cand.startswith(prefix) and len(cand.split()) > max_words:
            cand = cand[len(prefix) :]
            cand = cand[0].upper() + cand[1:] if cand else cand
    if len(cand.split()) <= max_words:
        return _ensure_sentence(cand)

    no_parens = _clean_text(re.sub(r"\s*\([^)]*\)", "", cand))
    if no_parens and len(no_parens.split()) <= max_words:
        return _ensure_sentence(no_parens)

    base = no_parens or cand
    for sep in (". ", "; ", ": ", " — ", " – ", ", which ", ", where ", ", because ", ", so ", ", "):
        head = base.split(sep, 1)[0].strip(" ,;:-")
        if 4 <= len(head.split()) <= max_words:
            return _ensure_sentence(head)

    fb = _clean_text(fallback)
    if fb and fb != cand and not _WRITER_PLACEHOLDER_RE.search(fb):
        fb_clean = _concise_payoff(fb, fallback="", max_words=max_words)
        if fb_clean and len(fb_clean.split()) <= max_words:
            return fb_clean

    words = base.split()
    return _ensure_sentence(" ".join(words[:max_words]).rstrip(",;:-"))


def _split_long_beat(say: str, limit: int = MAX_BEAT_WORDS) -> list[str]:
    clean = _clean_text(say)
    words = clean.split()
    if len(words) <= limit:
        return [clean]
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+|;\s+", clean) if p.strip()]
    out: list[str] = []
    cur: list[str] = []
    for p in parts:
        pw = p.split()
        if cur and len(" ".join(cur).split()) + len(pw) > limit:
            out.append(" ".join(cur))
            cur = [p]
        elif len(pw) > limit:
            if cur:
                out.append(" ".join(cur))
                cur = []
            chunks = re.split(r",\s+", p)
            buf = ""
            for ch in chunks:
                if buf and len((buf + ", " + ch).split()) <= limit:
                    buf = buf + ", " + ch
                elif not buf and len(ch.split()) <= limit:
                    buf = ch
                else:
                    if buf:
                        out.append(_ensure_sentence(buf))
                    sub = ch.split()
                    for k in range(0, len(sub), limit):
                        out.append(_ensure_sentence(" ".join(sub[k : k + limit]).rstrip(",")))
                    buf = ""
            if buf:
                cur = [_ensure_sentence(buf)]
        else:
            cur.append(p)
    if cur:
        out.append(" ".join(cur))
    return [x for x in out if x]


def _clamp_callout_point(view: PlotView, xy: tuple[float, float]) -> tuple[tuple[float, float], tuple[float, float]]:
    x0, x1 = float(view.x_range[0]), float(view.x_range[1])
    y0, y1 = float(view.y_range[0]), float(view.y_range[1])
    dx, dy = max(1e-6, x1 - x0), max(1e-6, y1 - y0)
    tx = min(x1 - 0.06 * dx, max(x0 + 0.06 * dx, float(xy[0])))
    ty = min(y1 - 0.06 * dy, max(y0 + 0.06 * dy, float(xy[1])))
    mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    ax = tx + (-0.22 * dx if tx > mx else 0.22 * dx)
    ay = ty + (-0.18 * dy if ty > my else 0.18 * dy)
    ax = min(x1 - 0.16 * dx, max(x0 + 0.16 * dx, ax))
    ay = min(y1 - 0.12 * dy, max(y0 + 0.12 * dy, ay))
    return (round(tx, 5), round(ty, 5)), (round(ax, 5), round(ay, 5))


def _feature_point(view: PlotView) -> tuple[float, float] | None:
    if view.markers:
        return view.markers[-1].xy
    if view.movers:
        return view.movers[-1].frames[-1][1]
    if view.vectors:
        return view.vectors[-1].frames[-1][1]
    if view.segments:
        return view.segments[-1].end
    for c in view.curves:
        if c.points:
            return c.points[len(c.points) // 2]
    return None


def _short_callout_text(raw: str, max_len: int = 40) -> str:
    txt = _clean_text(raw)
    if len(txt) <= max_len:
        return txt
    for sep in (" (", "; ", ", "):
        head = txt.split(sep, 1)[0].strip()
        if 3 <= len(head) <= max_len:
            return head
    cut = txt[: max_len - 1].rsplit(" ", 1)[0].rstrip(",;:-")
    return cut if len(cut) >= 3 else txt[:max_len]


def _maybe_callout(view: View, label_raw: str, cid: str = "shot_callout") -> View:
    if not isinstance(view, PlotView) or view.callouts:
        return view
    pt = _feature_point(view)
    label = _short_callout_text(label_raw, 40)
    if pt is None or not label:
        return view
    target, text_at = _clamp_callout_point(view, pt)
    return replace(view, callouts=(Callout(cid, target=target, text_at=text_at, text=label),))


def _answer_variants(answer: str) -> list[str]:
    """Collect equivalent surface forms of a predict answer (exact, RHS, decimal/percent, fraction)."""
    ans = _clean_text(answer).replace("−", "-")
    if not ans:
        return []
    variants: list[str] = [ans]
    if "=" in ans:
        rhs = _clean_text(ans.split("=")[-1])
        if rhs:
            variants.append(rhs)
    num_val: float | None = None
    if m := _FRAC_RE.match(ans):
        den = int(m.group(2))
        if den != 0:
            sign = -1.0 if ans.startswith("-") else 1.0
            num_val = sign * int(m.group(1)) / den
    else:
        try:
            num_val = float(ans.rstrip("%"))
            if ans.endswith("%"):
                num_val /= 100.0
        except ValueError:
            num_val = None
    # Only expand numeric equivalents for non-trivial values (avoid false positives on step counts 0..12)
    if num_val is not None and (abs(num_val) > 12.0 or abs(num_val - round(num_val)) > 1e-6):
        for fmt in (f"{num_val:.4f}", f"{num_val:.3f}", f"{num_val:.2f}", f"{num_val:.1f}"):
            variants.append(fmt)
            trimmed = fmt.rstrip("0").rstrip(".")
            if trimmed and trimmed != "-0":
                variants.append(trimmed)
        if 0.0 < abs(num_val) < 1.0:
            pct = num_val * 100.0
            for fmt in (f"{pct:.2f}", f"{pct:.1f}", f"{pct:.0f}"):
                trimmed = fmt.rstrip("0").rstrip(".")
                if trimmed:
                    variants.append(f"{trimmed}%")
    return list(dict.fromkeys(v for v in variants if v))


def _answer_pattern(answer: str) -> re.Pattern[str] | None:
    variants = _answer_variants(answer)
    if not variants:
        return None
    joined = "|".join(re.escape(v) for v in variants)
    return re.compile(rf"(?<![A-Za-z0-9_])(?<!\d\.)(?:{joined})(?!\.\d|[A-Za-z0-9_])", re.IGNORECASE)


def _contains_answer(text: str, pat: re.Pattern[str] | None) -> bool:
    if not pat or not text:
        return False
    norm = str(text).replace("−", "-")
    return bool(pat.search(norm))


def _parse_answer_point(answer: str, view: PlotView) -> tuple[float, float] | None:
    nums = re.findall(r"[-−]?\d+(?:\.\d+)?", str(answer).replace("−", "-"))
    if len(nums) == 2 and ("(" in answer or "," in answer):
        x, y = float(nums[0]), float(nums[1])
        if view.x_range[0] <= x <= view.x_range[1] and view.y_range[0] <= y <= view.y_range[1]:
            return (x, y)
    if len(nums) == 1:
        val = float(nums[0])
        for m in view.markers:
            if math.isclose(m.xy[0], val, rel_tol=1e-2, abs_tol=1e-2) or math.isclose(m.xy[1], val, rel_tol=1e-2, abs_tol=1e-2):
                return m.xy
        for mv in view.movers:
            px, py = mv.frames[-1][1]
            if math.isclose(math.hypot(px, py), val, rel_tol=1e-2, abs_tol=1e-2) or math.isclose(py, val, rel_tol=1e-2, abs_tol=1e-2) or math.isclose(px, val, rel_tol=1e-2, abs_tol=1e-2):
                return (px, py)
        for vec in view.vectors:
            px, py = vec.frames[-1][1]
            sx, sy = vec.start
            if (
                math.isclose(math.hypot(px - sx, py - sy), val, rel_tol=1e-2, abs_tol=1e-2)
                or math.isclose(math.hypot(px, py), val, rel_tol=1e-2, abs_tol=1e-2)
                or math.isclose(py, val, rel_tol=1e-2, abs_tol=1e-2)
                or math.isclose(px, val, rel_tol=1e-2, abs_tol=1e-2)
            ):
                return (px, py)
        for seg in view.segments:
            sx, sy = seg.start
            ex, ey = seg.end
            if (
                math.isclose(math.hypot(ex - sx, ey - sy), val, rel_tol=1e-2, abs_tol=1e-2)
                or math.isclose(ex, val, rel_tol=1e-2, abs_tol=1e-2)
                or math.isclose(ey, val, rel_tol=1e-2, abs_tol=1e-2)
            ):
                return (ex, ey)
        for c in view.curves:
            for qx, qy in c.points:
                if math.isclose(qy, val, rel_tol=1e-2, abs_tol=1e-2):
                    return (qx, qy)
    return None


def _ensure_frame0_and_motion(scene: SceneV3) -> SceneV3:
    """Guarantee a scene shows a non-card visual at t=0 and moves smoothly without static stretches."""
    non_chrome = [o for o in scene.objects if o.kind not in ("axes", "concept_card", "equation", "annotation")]
    if not non_chrome:
        return scene

    events = list(scene.events)
    marks = re.findall(r"<bookmark mark='([^']+)'/>", scene.narration)
    b0 = marks[0] if marks else None
    non_chrome_ids = {o.id for o in non_chrome}

    t0_entries = [ev for ev in events if ev.op in ("create", "draw", "reveal", "trace") and ev.anchor_mark in (None, b0) and ev.target_id in non_chrome_ids]
    if not t0_entries:
        target_obj = non_chrome[0]
        pulled = False
        for idx, ev in enumerate(events):
            if ev.target_id == target_obj.id and ev.op in ("create", "draw", "reveal", "trace"):
                events[idx] = ev.model_copy(update={"anchor_mark": None})
                pulled = True
                break
        if not pulled:
            op = "draw" if target_obj.kind in ("function_plot", "parametric_curve", "data_series", "bar_chart", "heatmap", "graph_network") else "create"
            events.insert(0, AnimationEvent(op=op, target_id=target_obj.id))
        t0_entries = [ev for ev in events if ev.op in ("create", "draw", "reveal", "trace") and ev.anchor_mark in (None, b0) and ev.target_id in non_chrome_ids]

    t0_ids = [ev.target_id for ev in t0_entries]
    if t0_ids:
        t0_set = set(t0_ids)
        seen_entry: set[str] = set()
        deduped: list[AnimationEvent] = []
        for ev in events:
            if ev.op in ("create", "draw", "reveal", "trace") and ev.target_id in t0_set:
                if ev.target_id in seen_entry:
                    continue
                seen_entry.add(ev.target_id)
                if ev.anchor_mark is not None:
                    ev = ev.model_copy(update={"anchor_mark": None})
            deduped.append(ev)
        events = deduped
        t0_entries = [ev for ev in events if ev.op in ("create", "draw", "reveal", "trace") and ev.anchor_mark in (None, b0) and ev.target_id in non_chrome_ids]
        t0_ids = [ev.target_id for ev in t0_entries]
    obj_by_id = {o.id: o for o in scene.objects}
    state_ops = {"transform", "morph", "move", "rotate", "scale", "trace", "animate_param", "set_param", "iterate_states", "interpolate_values"}
    has_state_motion = any(ev.op in state_ops for ev in events)
    has_t0_motion = any(ev.op in state_ops and ev.anchor_mark in (None, b0) for ev in events)

    if not has_t0_motion and t0_ids:
        trace_kinds = ("function_plot", "parametric_curve", "data_series", "bar_chart")
        trace_id = next((tid for tid in t0_ids if obj_by_id[tid].kind in trace_kinds), None)
        updated = False
        if trace_id is not None:
            for idx, ev in enumerate(events):
                if ev.target_id == trace_id and ev.op in ("draw", "trace") and ev.anchor_mark in (None, b0):
                    events[idx] = ev.model_copy(update={"op": "trace", "anchor_mark": None, "duration_s": 2.6})
                    updated = True
                    break
        if not updated and not has_state_motion:
            scale_id = t0_ids[0]
            for idx, ev in enumerate(events):
                if ev.target_id == scale_id and ev.op in ("create", "draw", "reveal", "trace"):
                    events[idx] = ev.model_copy(update={"anchor_mark": None})
                    break
            events.append(AnimationEvent(op="scale", target_id=scale_id, scale_factor=1.025, duration_s=2.4, anchor_mark=b0))

    order = {m: i for i, m in enumerate(marks)}
    events.sort(key=lambda ev: (-1 if ev.anchor_mark is None else order.get(ev.anchor_mark, len(marks))))
    return scene.model_copy(update={"events": events})


def _prepare_beats_for_shot(
    view: View,
    *,
    hook_say: str,
    prefix_say: str = "",
    extra_beats: tuple[Beat, ...] = (),
    drop_steps: bool = False,
) -> View:
    """Assemble beats starting at t=0 with Beat 0 elements visible immediately and every beat <= 12 s."""
    orig = list(view.beats)
    if drop_steps:
        orig = [replace(b, step=None) for b in orig]

    hook_chunks = _split_long_beat(_speech_safe(hook_say))
    prefix_clean = _speech_safe(prefix_say)
    hook_lead = f"{prefix_clean} {hook_chunks[0]}".strip() if prefix_clean else hook_chunks[0]
    if len(hook_lead.split()) > MAX_BEAT_WORDS:
        built: list[Beat] = [Beat(say=prefix_clean)] if prefix_clean else []
        for ch in hook_chunks:
            built.append(Beat(say=ch))
    else:
        built = [Beat(say=hook_lead)] + [Beat(say=ch) for ch in hook_chunks[1:]]

    if orig:
        first_orig = orig[0]
        built[0] = replace(
            built[0],
            show=first_orig.show,
            step=first_orig.step,
            animate=first_orig.animate,
            hide=first_orig.hide,
            extra_animations=first_orig.extra_animations,
        )
        rest_orig = list(orig[1:])
    else:
        rest_orig = []

    for b in [*rest_orig, *extra_beats]:
        chunks = _split_long_beat(_speech_safe(b.say))
        for idx, ch in enumerate(chunks):
            built.append(replace(b, say=ch) if idx == 0 else Beat(say=ch))

    while len(built) > MAX_BEATS:
        idx_merge = next(
            (i for i in range(1, len(built)) if not built[i].show and not built[i].hide and not built[i].animate),
            None,
        )
        if idx_merge is None:
            built.pop()
        else:
            prev = built[idx_merge - 1]
            cand = f"{prev.say} {built[idx_merge].say}".strip()
            if len(cand.split()) <= MAX_BEAT_WORDS and not prev.animate:
                built[idx_merge - 1] = replace(prev, say=cand, step=prev.step or built[idx_merge].step)
            built.pop(idx_merge)

    return replace(view, beats=tuple(built[:MAX_BEATS]))


def _scene_duration_s(
    beats: list[Beat],
    panel_rows: list[tuple[str, str]],
    extra_text: str = "",
    *,
    pause_s: float = 0.60,
) -> float:
    parts = [b.say for b in beats] + [_clean_text(say) for _, say in panel_rows]
    if extra_text:
        parts.append(extra_text)
    return sum(estimate_text_duration_s(p) for p in parts if p) + pause_s


def _pad_beats_to_budget(
    beats: list[Beat],
    extras: list[tuple[str, str | None]],
    *,
    existing_panel_rows: list[tuple[str, str]],
    target_min: float = TARGET_MIN_S,
    max_budget: float = TARGET_MAX_S,
    pause_s: float = 0.60,
    extra_text: str = "",
) -> tuple[list[Beat], list[tuple[str, str]]]:
    """Weave verified teaching lines into beats or panel using pronunciation-aware duration."""
    b_out = list(beats)
    p_out = list(existing_panel_rows)
    seen_txt = {_clean_text(b.say).lower() for b in b_out} | {_clean_text(say).lower() for _, say in p_out}

    for say_raw, step_lbl in extras:
        cur_s = _scene_duration_s(b_out, p_out, extra_text=extra_text, pause_s=pause_s)
        if cur_s >= target_min:
            break
        say = _speech_safe(say_raw)
        if not say or say.lower() in seen_txt:
            continue
        seen_txt.add(say.lower())
        add_s = estimate_text_duration_s(say)
        if cur_s + add_s > max_budget:
            continue
        if len(b_out) < MAX_BEATS - 1:
            for ch in _split_long_beat(say):
                if len(b_out) < MAX_BEATS:
                    b_out.append(Beat(say=ch, step=_label(step_lbl, "") if (step_lbl and any(b.step for b in b_out)) else None))
        elif len(p_out) < 5 and step_lbl:
            p_out.insert(max(0, len(p_out) - 1), (_label(step_lbl, step_lbl[:40]), say))
    return b_out, p_out


def _versus_scene(
    cap_a: Capability,
    teach_a: Teaching,
    cap_b: Capability,
    teach_b: Teaching,
    *,
    hook_say: str,
    middle_beats: list[Beat],
    is_vertical: bool,
) -> SceneV3:
    """Compile two capabilities onto the same stage (side-by-side 16:9 / stacked 9:16)."""
    va_raw = replace(teach_a.visuals[0], beats=(), panel_title="")
    vb_raw = replace(teach_b.visuals[0], beats=(), panel_title="")
    objs_a, fc_a = view_elements(va_raw, "va")
    objs_b, fc_b = view_elements(vb_raw, "vb")

    def _slot_objs(objs: list[SceneObject], slot: str, role_hint: str) -> list[SceneObject]:
        out = []
        for o in objs:
            upd: dict[str, Any] = {}
            if not o.axes_id:
                upd["panel_slot"] = slot
            if not o.label and o.kind in ("axes", "heatmap", "table", "matrix", "bar_chart", "graph_network"):
                upd["label"] = role_hint
            out.append(o.model_copy(update=upd) if upd else o)
        return out

    short_a = cap_a.title.split(" and ")[0].split(" vs ")[0][:36]
    short_b = cap_b.title[:36]
    objs_a = _slot_objs(objs_a, "top" if is_vertical else "left", short_a)
    objs_b = _slot_objs(objs_b, "bottom" if is_vertical else "right", short_b)
    all_objs = [*objs_a, *objs_b]
    events: list[AnimationEvent] = []

    def _entry_op(obj: SceneObject) -> str:
        if obj.kind in ("function_plot", "parametric_curve", "data_series", "bar_chart", "heatmap", "graph_network"):
            return "draw"
        if obj.kind in ("matrix", "table", "concept_card"):
            return "reveal"
        return "create"

    for o in all_objs:
        if o.kind == "axes":
            events.append(AnimationEvent(op="create", target_id=o.id))
    for o in all_objs:
        if o.kind != "axes":
            events.append(AnimationEvent(op=_entry_op(o), target_id=o.id))

    anims_a = [("va_" + lid, fc_a[lid]) for lid in fc_a]
    anims_b = [("vb_" + lid, fc_b[lid]) for lid in fc_b]
    raw_beats: list[Beat] = [Beat(say=h) for h in _split_long_beat(_speech_safe(hook_say))]
    for b in middle_beats:
        for ch in _split_long_beat(_speech_safe(b.say)):
            raw_beats.append(Beat(say=ch))
    beats = raw_beats[:MAX_BEATS]

    parts = [f"<bookmark mark='vs_b{i}'/> {_clean_text(b.say)}" for i, b in enumerate(beats)]

    obj_map = {o.id: o for o in all_objs}
    for idx, (gid, n_frames) in enumerate(anims_a + anims_b):
        if n_frames < 2:
            continue
        b_idx = min(len(beats) - 1, idx)
        mark = f"vs_b{b_idx}"
        end_mark = f"vs_b{b_idx + 1}" if b_idx + 1 < len(beats) else None
        tgt = obj_map[gid]
        events.append(
            AnimationEvent(
                op="animate_param",
                target_id=gid,
                anchor_mark=mark,
                param_range=[0.0, 1.0],
                end_anchor_mark=end_mark,
                expected_end_param=tgt.sweep_keyframes[-1].param if end_mark else None,
            )
        )

    va_claim_ids = [o.id for o in objs_a if o.kind not in ("axes", "concept_card")]
    vb_claim_ids = [o.id for o in objs_b if o.kind not in ("axes", "concept_card")]
    claims = [
        _evidence_claim(0, va_claim_ids, capability_id=cap_a.id),
        _evidence_claim(1, vb_claim_ids, capability_id=cap_b.id),
    ]
    sc_base = SceneV3(
        scene_id="versus_stage",
        purpose=f"{short_a} vs {short_b}",
        narration=" ".join(parts),
        composition="stacked_comparison" if is_vertical else "side_by_side_comparison",
        objects=all_objs,
        events=events,
        claims=claims,
        sfx_cue="whoosh_soft",
    )
    return _ensure_frame0_and_motion(sc_base)


def _adapt_vertical_scenes(scenes: list[SceneV3], is_vertical: bool) -> list[SceneV3]:
    if not is_vertical:
        return scenes
    adapted: list[SceneV3] = []
    for sc in scenes:
        if sc.composition in ("side_by_side_comparison", "plot_with_panel"):
            objs = [
                o.model_copy(update={"panel_slot": "bottom"}) if o.kind == "concept_card" and o.panel_slot == "right" else o
                for o in sc.objects
            ]
            adapted.append(sc.model_copy(update={"composition": "stacked_comparison", "objects": objs}))
        else:
            adapted.append(sc)
    return adapted


def _scene_word_total(beats: list[Beat], panel_rows: list[tuple[str, str]], extra_words: int = 0) -> int:
    return sum(len(b.say.split()) for b in beats) + sum(len(_clean_text(say).split()) for _, say in panel_rows) + extra_words


def _fmt_diff_val(val: Any) -> str:
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return f"{val:.4g}"
    return str(val)


def _default_diff_summary(ev0: dict[str, Any], ev1: dict[str, Any]) -> tuple[str, str, str]:
    """Extract a readable categorical or numeric threshold state flip (key, old_val, new_val)."""
    for k, v1 in ev1.items():
        v0 = ev0.get(k)
        if type(v0) is type(v1) and isinstance(v1, (str, bool)) and v0 != v1:
            return str(k), str(v0), str(v1)
    # Fallback: prefer numeric sign/zero crossings or meaningful numeric shifts
    best: tuple[float, str, str, str] | None = None
    for k, v1 in ev1.items():
        v0 = ev0.get(k)
        if isinstance(v0, (int, float)) and not isinstance(v0, bool) and isinstance(v1, (int, float)) and not isinstance(v1, bool):
            if v0 != v1 and math.isfinite(float(v0)) and math.isfinite(float(v1)):
                crossed = (float(v0) <= 0 < float(v1)) or (float(v1) <= 0 < float(v0)) or (float(v0) != 0 and float(v1) == 0)
                score = (1e6 if crossed else 0.0) + abs(float(v1) - float(v0)) / max(1.0, abs(float(v0)))
                if best is None or score > best[0]:
                    best = (score, str(k), _fmt_diff_val(v0), _fmt_diff_val(v1))
    if best is not None:
        return best[1], best[2], best[3]
    return "regime", "default", "updated"


def _safe_panel_scene(view: View, scene_id: str, title: str, rows: list[tuple[str, str]], *, example: int = 0) -> SceneV3:
    safe_rows = [(line, _speech_safe(say)) for line, say in rows]
    sc = _panel_scene(view, scene_id, title, safe_rows, example=example)
    return _ensure_frame0_and_motion(sc)

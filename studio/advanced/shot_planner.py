"""Angle-aware 45-60 s vertical Short compiler with full verification."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from studio.advanced.capability import Capability, Practice, Teaching
from studio.advanced.planner import (
    LessonBuildError,
    MAX_CARD_LINE,
    _evidence_claim,
    _final_plot_view,
    _label,
    _narrated_texts,
    _view_scene,
)
from studio.advanced.registry import resolve
from studio.advanced.shot_scenes import (
    MAX_DURATION_S,
    MIN_DURATION_S,
    TARGET_MAX_WORDS,
    TARGET_MIN_WORDS,
    _WRITER_PLACEHOLDER_RE,
    _adapt_vertical_scenes,
    _answer_pattern,
    _clean_text,
    _concise_payoff,
    _contains_answer,
    _default_diff_summary,
    _ensure_frame0_and_motion,
    _maybe_callout,
    _pad_beats_to_budget,
    _parse_answer_point,
    _prepare_beats_for_shot,
    _safe_panel_scene,
    _scene_word_total,
    _short_callout_text,
    _speech_safe,
    _clamp_callout_point,
    _versus_scene,
    estimate_shot_duration_s,
)
from studio.advanced.shots import ShotError, ShotSpec, load_shot, validate_hook_override
from studio.advanced.verification import VerificationError, untraceable_numbers, verify_run
from studio.advanced.visuals import (
    MAX_BEATS,
    Beat,
    Callout,
    PlotView,
    bars_claims,
    plot_marker_claims,
    view_object_ids,
)
from studio.ai.scene_schema import SceneV3, VideoPlanV3
from studio.config import FORMATS, THEMES

SHOT_STRATEGY_NAME = "advanced_capability_shot"








def build_shot(
    shot: str | ShotSpec,
    *,
    format_name: str = "shorts_hd",
    theme: str = "dark",
    override_runs: list[dict[str, Any]] | None = None,
) -> VideoPlanV3:
    """Compile one ShotSpec or shot_id into a verified 45-60 s VideoPlanV3 Short."""
    spec = load_shot(shot) if isinstance(shot, str) else shot
    if spec.angle == "objective" or spec.capability_id.startswith("k12."):
        raise LessonBuildError(f"{spec.shot_id}: K-12 / objective angle is parked and not supported in shot mode")
    if format_name not in FORMATS:
        raise LessonBuildError(f"unknown format {format_name!r}; choose from {sorted(FORMATS)}")
    if theme not in THEMES:
        raise LessonBuildError(f"unknown theme {theme!r}; choose from {sorted(THEMES)}")

    cap = resolve(spec.capability_id)
    is_vert = FORMATS[format_name].is_vertical

    runs: list[dict[str, Any]] = []
    cap_a: Capability | None = None
    teach_a: Teaching | None = None
    teach_ex: Teaching | None = None

    if spec.angle == "regime":
        if spec.example is None or not (0 <= spec.example < len(cap.examples)):
            raise LessonBuildError(f"{spec.shot_id}: regime shot requires a valid example index")
        r0 = verify_run(cap, override_runs[0]["inputs"] if override_runs else None)
        r1 = verify_run(cap, override_runs[1]["inputs"] if (override_runs and len(override_runs) > 1) else cap.examples[spec.example])
        runs = [r0, r1]
        teach_main = cap.teach(r0["inputs"], r0["evidence"])
        teach_ex = cap.teach(r1["inputs"], r1["evidence"])
    elif spec.angle in ("versus", "crossover"):
        if not spec.from_capability:
            raise LessonBuildError(f"{spec.shot_id}: {spec.angle} shot requires from_capability")
        cap_a = resolve(spec.from_capability)
        ex_b = cap.examples[spec.example] if (spec.example is not None and 0 <= spec.example < len(cap.examples)) else None
        r0 = verify_run(cap_a, override_runs[0]["inputs"] if override_runs else None)
        r1 = verify_run(cap, override_runs[1]["inputs"] if (override_runs and len(override_runs) > 1) else ex_b)
        runs = [r0, r1]
        teach_a = cap_a.teach(r0["inputs"], r0["evidence"])
        teach_main = cap.teach(r1["inputs"], r1["evidence"])
    else:
        ex_main = cap.examples[spec.example] if (spec.example is not None and 0 <= spec.example < len(cap.examples)) else None
        r0 = verify_run(cap, override_runs[0]["inputs"] if override_runs else ex_main)
        runs = [r0]
        teach_main = cap.teach(r0["inputs"], r0["evidence"])

    for r in runs:
        if not r["passed"]:
            raise VerificationError(f"{spec.shot_id}: oracle disagreement for {r['capability_id']}: {r['checks']}")

    # Validate explicit writer overrides against verified evidence & allowed formula literals
    allowed_parts = [
        cap.title,
        cap.summary,
        *cap.objectives,
        *cap.assumptions,
        *(s.line for s in teach_main.steps),
        *teach_main.result_lines,
        teach_main.formal_note,
    ]
    if teach_ex is not None:
        allowed_parts.extend([*(s.line for s in teach_ex.steps), *teach_ex.result_lines, teach_ex.formal_note])
    if cap_a is not None and teach_a is not None:
        allowed_parts.extend([
            cap_a.title,
            cap_a.summary,
            *cap_a.objectives,
            *cap_a.assumptions,
            *(s.line for s in teach_a.steps),
            *teach_a.result_lines,
            teach_a.formal_note,
        ])
    allowed_text = " ".join(allowed_parts)
    ev_sources = [r["inputs"] for r in runs] + [r["evidence"] for r in runs]

    if spec.hook_overridden or spec.payoff_overridden:
        ov_check: dict[str, str] = {}
        if spec.hook_overridden:
            ov_check["hook"] = spec.hook
        if spec.payoff_overridden:
            ov_check["payoff_line"] = spec.payoff
        try:
            validate_hook_override(spec.shot_id, ov_check, sources=ev_sources, allowed_text=allowed_text)
        except ShotError as exc:
            raise LessonBuildError(str(exc)) from exc

    # Build angle-specific scenes (1-3 scenes, normally 2)
    scenes: list[SceneV3] = []

    if spec.angle == "reveal":
        v0 = teach_main.visuals[0]
        recap = _clean_text(spec.opening_recap)
        hook = _clean_text(spec.hook or teach_main.hook)
        closing_src = spec.payoff if spec.payoff_overridden else (spec.closing_line or teach_main.application or teach_main.takeaway)
        payoff_final = _concise_payoff(closing_src, fallback=teach_main.takeaway)
        headline = _clean_text(teach_main.result_lines[0]) if teach_main.result_lines else ""
        panel_rows: list[tuple[str, str]] = []
        if headline and len(headline) <= MAX_CARD_LINE:
            panel_rows.append((headline, f"Result: {headline.rstrip('.')}."))
        panel_rows.append((_label(teach_main.takeaway, "Key idea"), _clean_text(teach_main.takeaway)))
        panel_rows.append((_label(payoff_final, "Where it applies"), payoff_final))

        use_recap = recap if (recap and len(recap.split()) <= 7 and _scene_word_total(list(v0.beats), panel_rows, len(hook.split()) + len(recap.split())) <= TARGET_MAX_WORDS) else ""
        v_s1 = _prepare_beats_for_shot(v0, hook_say=hook, prefix_say=use_recap)
        extras = [
            (teach_main.intuition, None),
            *((st.say, st.line) for st in teach_main.steps),
            *((rl.rstrip(".") + ".", rl) for rl in teach_main.result_lines[1:2]),
        ]
        new_beats, panel_rows = _pad_beats_to_budget(
            list(v_s1.beats),
            extras,
            existing_panel_rows=panel_rows,
            target_min=TARGET_MIN_WORDS,
            max_words=TARGET_MAX_WORDS,
            scene1_word_count_fn=lambda b, p: _scene_word_total(b, p),
        )
        v_s1 = replace(v_s1, beats=tuple(new_beats))
        sc1 = _ensure_frame0_and_motion(_view_scene(v_s1, "reveal_visual", 0))
        sc1 = sc1.model_copy(update={"claims": [_evidence_claim(0, view_object_ids(sc1), capability_id=cap.id), *plot_marker_claims(v_s1, sc1), *bars_claims(v_s1, sc1)]})
        sc2 = _safe_panel_scene(v0, "reveal_payoff", "Takeaway", panel_rows, example=0)
        sc2 = sc2.model_copy(update={"claims": [_evidence_claim(0, view_object_ids(sc2), capability_id=cap.id), *plot_marker_claims(_final_plot_view(v0) if isinstance(v0, PlotView) else v0, sc2), *bars_claims(v0, sc2)]})
        scenes = [sc1, sc2]

    elif spec.angle == "myth":
        wrong, right = teach_main.misconception
        raw_hook = _clean_text(spec.hook) or f"Most people think {wrong}."
        if not raw_hook.lower().startswith("most people think") and not spec.hook_overridden:
            raw_hook = f"Most people think {wrong}."
        feat_lbl = teach_main.result_lines[0] if teach_main.result_lines else right
        v0 = _maybe_callout(teach_main.visuals[0], feat_lbl, cid="myth_feature")
        payoff_text = spec.payoff if spec.payoff_overridden else f"Actually, {right}"
        if not spec.payoff_overridden and not payoff_text.lower().startswith("actually"):
            payoff_text = f"Actually, {payoff_text}"
        payoff_final = _concise_payoff(payoff_text, fallback=f"Actually, {right}")
        myth_say = f"The myth says {wrong}."
        panel_rows = [
            (f"Myth: {_label(wrong, wrong[:80])}", myth_say),
        ]
        if teach_main.result_lines:
            hl = _clean_text(teach_main.result_lines[0])
            panel_rows.append((_label(hl, hl[:80]), f"Instead, the math computes {hl.rstrip('.')}."))
        panel_rows.append((f"Actually: {_label(payoff_final.removeprefix('Actually, ').removeprefix('Actually '), payoff_final)}", payoff_final))

        v_s1 = _prepare_beats_for_shot(v0, hook_say=raw_hook)
        extras = [
            (teach_main.intuition, None),
            *((st.say, st.line) for st in teach_main.steps),
            (teach_main.takeaway, None),
        ]
        new_beats, panel_rows = _pad_beats_to_budget(
            list(v_s1.beats),
            extras,
            existing_panel_rows=panel_rows,
            target_min=TARGET_MIN_WORDS,
            max_words=TARGET_MAX_WORDS,
            scene1_word_count_fn=lambda b, p: _scene_word_total(b, p),
        )
        # Ensure Actually remains the final panel line spoken
        panel_rows.sort(key=lambda row: 1 if row[0].startswith("Actually:") else 0)
        v_s1 = replace(v_s1, beats=tuple(new_beats))
        sc1 = _ensure_frame0_and_motion(_view_scene(v_s1, "myth_visual", 0))
        sc1 = sc1.model_copy(update={"claims": [_evidence_claim(0, view_object_ids(sc1), capability_id=cap.id), *plot_marker_claims(v_s1, sc1), *bars_claims(v_s1, sc1)]})
        sc2 = _safe_panel_scene(v0, "myth_bust", "Myth vs. Reality", panel_rows, example=0)
        sc2 = sc2.model_copy(update={"claims": [_evidence_claim(0, view_object_ids(sc2), capability_id=cap.id), *plot_marker_claims(_final_plot_view(v0) if isinstance(v0, PlotView) else v0, sc2), *bars_claims(v0, sc2)]})
        scenes = [sc1, sc2]

    elif spec.angle == "predict":
        if not teach_main.practice:
            raise LessonBuildError(f"{spec.shot_id}: capability {cap.id} has no practice item")
        p_idx = spec.practice_index or 0
        if not (0 <= p_idx < len(teach_main.practice)):
            raise LessonBuildError(f"{spec.shot_id}: practice_index {p_idx} out of range")
        pr: Practice = teach_main.practice[p_idx]
        ans_pat = _answer_pattern(pr.answer)
        hook = _speech_safe(spec.hook or pr.question)

        # Scene 1: setup visual WITHOUT revealing the answer; end with 3-second countdown pause
        v_full = teach_main.visuals[0]
        removed_cos = {co.id for co in getattr(v_full, "callouts", ())}
        if isinstance(v_full, PlotView):
            ans_pt = _parse_answer_point(pr.answer, v_full)
            if ans_pt is not None and not v_full.callouts:
                tx, ta = _clamp_callout_point(v_full, ans_pt)
                v_full = replace(v_full, callouts=(Callout("pred_ans", target=tx, text_at=ta, text=_short_callout_text(f"Answer: {pr.answer}", 40)),))

        safe_beats: list[Beat] = []
        for idx_b, b in enumerate(v_full.beats):
            clean_show = tuple(x for x in b.show if x not in removed_cos)
            clean_hide = tuple(x for x in b.hide if x not in removed_cos)
            if _contains_answer(b.say, ans_pat) or _contains_answer(b.step or "", ans_pat):
                if idx_b == 0:
                    safe_beats.append(Beat(say=hook, show=clean_show, hide=clean_hide, animate=b.animate, extra_animations=b.extra_animations))
                elif clean_show or clean_hide or b.animate or b.extra_animations:
                    safe_beats.append(Beat(say="Watch the visual setup closely.", show=clean_show, hide=clean_hide, animate=b.animate, extra_animations=b.extra_animations))
                continue
            safe_beats.append(replace(b, say=_speech_safe(b.say), show=clean_show, hide=clean_hide))
        if not safe_beats:
            safe_beats = [Beat(say=hook)]

        v_prompt_base = replace(v_full, callouts=()) if isinstance(v_full, PlotView) else v_full
        v_prompt = _prepare_beats_for_shot(replace(v_prompt_base, beats=tuple(safe_beats)), hook_say=hook, drop_steps=True)

        # Scene 2: reveal panel + explanation (payoff < 15 words last)
        expl_text = spec.payoff if spec.payoff_overridden else (pr.explanation or teach_main.takeaway)
        payoff_final = _concise_payoff(_speech_safe(expl_text), fallback=teach_main.takeaway)
        ans_row = (f"Answer: {_label(pr.answer, pr.answer[:80])}", _speech_safe(f"The computed answer is {pr.answer}."))
        panel_rows = [ans_row, (_label(payoff_final, "Why"), payoff_final)]

        # Pad predict to target word budget (~104-140 words + 3.3s pause -> 45-60s) using spoiler-free setup in Scene 1
        extras_s1 = [
            (_speech_safe(s), None)
            for s in (
                teach_main.intuition,
                *(st.say for st in teach_main.steps),
                teach_main.formal_note,
                teach_main.application,
                cap.summary,
                *cap.objectives,
            )
            if s and not _contains_answer(s, ans_pat)
        ]
        # Account for 3.0 s pause equivalent (~8 words) when padding Scene 1
        padded_beats, panel_rows = _pad_beats_to_budget(
            list(v_prompt.beats),
            extras_s1,
            existing_panel_rows=panel_rows,
            target_min=TARGET_MIN_WORDS - 8,
            max_words=TARGET_MAX_WORDS - 8,
            scene1_word_count_fn=lambda b, p: _scene_word_total(b, p),
        )
        # Always conclude Scene 1 cleanly before the 3 s think pause
        if len(padded_beats) < MAX_BEATS:
            padded_beats.append(Beat(say="Pause and lock in your prediction before the answer appears."))
        v_prompt = replace(v_prompt, beats=tuple(padded_beats[:MAX_BEATS]))

        # If still below minimum spoken duration with Scene 1 spoiler-free lines, include Question context in Scene 2 before Answer
        if _scene_word_total(list(v_prompt.beats), panel_rows) < 70 and not _contains_answer(pr.question, ans_pat):
            panel_rows.insert(0, (_label(f"Q: {pr.question}", "Question"), _speech_safe(f"Checking: {pr.question}")))

        sc1 = _ensure_frame0_and_motion(_view_scene(v_prompt, "predict_prompt", 0)).model_copy(
            update={"think_pause_s": 3.0, "countdown_timer": True}
        )
        sc1 = sc1.model_copy(update={"claims": [_evidence_claim(0, view_object_ids(sc1), capability_id=cap.id), *plot_marker_claims(v_prompt, sc1), *bars_claims(v_prompt, sc1)]})
        sc2 = _safe_panel_scene(v_full, "predict_reveal", "Prediction check", panel_rows, example=0)
        sc2 = sc2.model_copy(update={"claims": [_evidence_claim(0, view_object_ids(sc2), capability_id=cap.id), *plot_marker_claims(_final_plot_view(v_full) if isinstance(v_full, PlotView) else v_full, sc2), *bars_claims(v_full, sc2)]})
        scenes = [sc1, sc2]

    elif spec.angle == "regime":
        assert teach_ex is not None
        r0, r1 = runs[0], runs[1]
        k_diff, v_old, v_new = _default_diff_summary(r0["evidence"], r1["evidence"])
        default_res = _clean_text(teach_main.result_lines[0]) if teach_main.result_lines else f"{k_diff}: {v_old}"
        new_res = _clean_text(teach_ex.result_lines[0]) if teach_ex.result_lines else f"{k_diff}: {v_new}"

        if spec.hook_overridden or not _clean_text(spec.hook).startswith("Same "):
            hook = _clean_text(spec.hook)
        else:
            hook = f"With default inputs, {k_diff} is {v_old}. Change the parameters, and it flips to {v_new}."

        v0 = teach_main.visuals[0]
        v1 = teach_ex.visuals[0]
        v0_prep = _prepare_beats_for_shot(replace(v0, beats=v0.beats[:2]), hook_say=hook)
        payoff_src = spec.payoff if (spec.payoff_overridden or not _WRITER_PLACEHOLDER_RE.search(spec.payoff)) else teach_ex.takeaway
        payoff_final = _concise_payoff(payoff_src, fallback=f"The regime flips from {v_old} to {v_new}.")

        flip_line = f"{v_old} -> {v_new}"
        panel_rows = [
            (_label(f"Default: {default_res}", flip_line), f"Default inputs produce {default_res}."),
            (_label(f"New regime: {new_res}", flip_line), f"With the new inputs, it changes from {v_old} to {v_new}."),
        ]
        if teach_ex.visuals[-1].beats:
            verdict_beat = _clean_text(teach_ex.visuals[-1].beats[-1].say)
            if verdict_beat:
                panel_rows.append((_label(verdict_beat, flip_line), verdict_beat))
        panel_rows.append((_label(payoff_final, flip_line), payoff_final))

        # Keep Scene 1 + Scene 2 balanced in 45-60 s
        extras_reg = [
            (teach_ex.intuition, None),
            *((st.say, None) for st in teach_ex.steps),
        ]
        new_beats, panel_rows = _pad_beats_to_budget(
            list(v0_prep.beats),
            [(s, None) for s, _ in extras_reg],
            existing_panel_rows=panel_rows,
            target_min=TARGET_MIN_WORDS,
            max_words=TARGET_MAX_WORDS,
            scene1_word_count_fn=lambda b, p: _scene_word_total(b, p),
        )
        v0_prep = replace(v0_prep, beats=tuple(new_beats))
        sc1 = _ensure_frame0_and_motion(_view_scene(v0_prep, "regime_default", 0))
        sc1 = sc1.model_copy(update={"claims": [_evidence_claim(0, view_object_ids(sc1), capability_id=cap.id), *plot_marker_claims(v0_prep, sc1), *bars_claims(v0_prep, sc1)]})
        sc2 = _safe_panel_scene(v1, "regime_shifted", f"Regime: {flip_line}", panel_rows, example=1)
        sc2 = sc2.model_copy(update={"claims": [_evidence_claim(1, view_object_ids(sc2), capability_id=cap.id), _evidence_claim(0, [], capability_id=cap.id), *plot_marker_claims(_final_plot_view(v1) if isinstance(v1, PlotView) else v1, sc2), *bars_claims(v1, sc2)]})
        scenes = [sc1, sc2]

    elif spec.angle == "versus":
        assert cap_a is not None and teach_a is not None
        short_a = cap_a.title[:40]
        short_b = cap.title[:40]
        res_a = _clean_text(teach_a.result_lines[0]) if teach_a.result_lines else _concise_payoff(teach_a.takeaway)
        res_b = _clean_text(teach_main.result_lines[0]) if teach_main.result_lines else _concise_payoff(teach_main.takeaway)

        hook = _clean_text(spec.hook) if spec.hook_overridden else f"{short_a} versus {short_b}: same goal, which computed trade-off wins?"
        vs_beats: list[Beat] = [
            Beat(say=f"On the first side, {short_a}: {teach_a.intuition} Computed: {res_a.rstrip('.')}."),
            Beat(say=f"On the second side, {short_b}: {teach_main.intuition} Computed: {res_b.rstrip('.')}."),
        ]
        payoff_src = spec.payoff if (spec.payoff_overridden or not _WRITER_PLACEHOLDER_RE.search(spec.payoff)) else ""
        if not payoff_src:
            a_num = res_a.split("=")[-1].strip().rstrip(".") if "=" in res_a else res_a.rstrip(".")
            cand_both = f"{res_a.split()[0]} gives {a_num}; {res_b}." if res_a and res_b else f"{res_a}; {res_b}."
            payoff_src = _concise_payoff(cand_both, fallback=f"{res_a.rstrip('.')}; {res_b.rstrip('.')}.")
        else:
            payoff_src = _concise_payoff(payoff_src, fallback=teach_main.takeaway)

        panel_rows = [
            (_label(f"{short_a}: {res_a}", res_a), f"{short_a} yields {res_a.rstrip('.')}."),
            (_label(f"{short_b}: {res_b}", res_b), f"{short_b} yields {res_b.rstrip('.')}."),
            (_label(payoff_src, "Trade-off"), payoff_src),
        ]
        extras_vs = [
            *((b.say, None) for b in teach_a.visuals[0].beats[:2]),
            *((b.say, None) for b in teach_main.visuals[0].beats[:2]),
            (teach_main.takeaway, None),
        ]
        cur_vs, panel_rows = _pad_beats_to_budget(
            vs_beats,
            extras_vs,
            existing_panel_rows=panel_rows,
            target_min=TARGET_MIN_WORDS - len(hook.split()),
            max_words=TARGET_MAX_WORDS - len(hook.split()),
            scene1_word_count_fn=lambda b, p: _scene_word_total(b, p, len(hook.split())),
        )
        sc1 = _versus_scene(cap_a, teach_a, cap, teach_main, hook_say=hook, middle_beats=cur_vs, is_vertical=is_vert)
        sc2 = _safe_panel_scene(teach_main.visuals[0], "versus_payoff", "Head-to-head trade-off", panel_rows, example=1)
        sc2 = sc2.model_copy(update={"claims": [_evidence_claim(1, view_object_ids(sc2), capability_id=cap.id), _evidence_claim(0, [], capability_id=cap_a.id)]})
        scenes = [sc1, sc2]

    elif spec.angle == "crossover":
        assert cap_a is not None and teach_a is not None
        short_a = cap_a.title.split(" and ")[0].lower()
        short_b = cap.title.split(" and ")[0].lower()
        res_a = _clean_text(teach_a.result_lines[0]) if teach_a.result_lines else ""
        res_b = _clean_text(teach_main.result_lines[0]) if teach_main.result_lines else ""

        hook = _clean_text(spec.hook) if spec.hook_overridden else f"Inside {short_b}, look at where {short_a} does the real work."
        va = teach_a.visuals[0]
        vb = teach_main.visuals[0]
        va_prep = _prepare_beats_for_shot(replace(va, beats=va.beats[:3]), hook_say=hook)

        payoff_src = spec.payoff if (spec.payoff_overridden or not _WRITER_PLACEHOLDER_RE.search(spec.payoff)) else f"Inside {short_b}, the core calculation relies directly on {short_a}."
        payoff_final = _concise_payoff(payoff_src, fallback=teach_main.takeaway)

        panel_rows = []
        if res_a:
            panel_rows.append((_label(f"Math engine: {res_a}", res_a), f"In the math foundation, {res_a.rstrip('.')}." ))
        if res_b:
            panel_rows.append((_label(f"AI model: {res_b}", res_b), f"Inside {short_b}, we compute {res_b.rstrip('.')}." ))
        # Keep key visual animation beats of B while capping total duration cleanly
        for kb in vb.beats[:3]:
            if kb.step and len(kb.step) <= MAX_CARD_LINE:
                panel_rows.append((kb.step, _clean_text(kb.say)))
        if not panel_rows:
            panel_rows.append((_label(teach_main.takeaway, "Inside the model"), _clean_text(teach_main.takeaway)))
        panel_rows.append((_label(payoff_final, "Where it lives"), payoff_final))

        # Trim excess middle rows if heavy crossover pair pushes past 65 s
        while _scene_word_total(list(va_prep.beats), panel_rows) > TARGET_MAX_WORDS and len(panel_rows) > 2:
            panel_rows.pop(1 if len(panel_rows) > 2 else 0)
        while _scene_word_total(list(va_prep.beats), panel_rows) > TARGET_MAX_WORDS and len(va_prep.beats) > 1:
            va_prep = replace(va_prep, beats=va_prep.beats[:-1])

        extras_co = [(teach_a.intuition, None), (teach_main.intuition, None), *((st.say, None) for st in teach_main.steps)]
        new_beats_co, panel_rows = _pad_beats_to_budget(
            list(va_prep.beats),
            extras_co,
            existing_panel_rows=panel_rows,
            target_min=TARGET_MIN_WORDS,
            max_words=TARGET_MAX_WORDS,
            scene1_word_count_fn=lambda b, p: _scene_word_total(b, p),
        )
        va_prep = replace(va_prep, beats=tuple(new_beats_co))

        sc1 = _ensure_frame0_and_motion(_view_scene(va_prep, "math_foundation", 0))
        sc1 = sc1.model_copy(update={"claims": [_evidence_claim(0, view_object_ids(sc1), capability_id=cap_a.id), *plot_marker_claims(va_prep, sc1), *bars_claims(va_prep, sc1)]})
        sc2 = _safe_panel_scene(vb, "model_inside", f"{cap_a.title.split(' and ')[0]} in {cap.title.split(' and ')[0]}", panel_rows, example=1)
        sc2_claims = [_evidence_claim(1, view_object_ids(sc2), capability_id=cap.id), *plot_marker_claims(_final_plot_view(vb) if isinstance(vb, PlotView) else vb, sc2), *bars_claims(vb, sc2)]
        if res_a:
            sc2_claims.append(_evidence_claim(0, [], capability_id=cap_a.id))
        sc2 = sc2.model_copy(update={"claims": sc2_claims})
        scenes = [sc1, sc2]

    else:
        raise LessonBuildError(f"{spec.shot_id}: unsupported angle {spec.angle!r}")

    scenes = _adapt_vertical_scenes(scenes, is_vert)
    # Also ensure Scene 2 has gentle motion if it lacked animate_param (keeps QA strictly clean)
    if len(scenes) >= 2 and not any(e.op in ("animate_param", "trace", "scale", "move", "rotate") for e in scenes[-1].events):
        scenes[-1] = _ensure_frame0_and_motion(scenes[-1])

    est_dur = estimate_shot_duration_s(scenes)
    if not (MIN_DURATION_S <= est_dur <= MAX_DURATION_S):
        raise LessonBuildError(
            f"{spec.shot_id}: estimated duration {est_dur:.1f}s is outside allowed {MIN_DURATION_S:.0f}-{MAX_DURATION_S:.0f} s"
        )

    prov_caps = list(dict.fromkeys(r["capability_id"] for r in runs))
    provenance = {
        "kind": "advanced_capability",
        "mode": "shot",
        "shot": spec.to_dict(),
        "capability_id": cap.id,
        "capabilities": prov_caps,
        "domain": cap.domain,
        "category": cap.category,
        "difficulty": cap.difficulty,
        "result_kind": cap.result_kind,
        "objectives": list(cap.objectives),
        "assumptions": list(cap.assumptions),
        "limitations": list(cap.limitations),
        "oracle_method": cap.oracle_method,
        "runs": [
            {
                "capability_id": r["capability_id"],
                "inputs": r["inputs"],
                "evidence": r["evidence"],
                "evidence_sha256": r["evidence_sha256"],
                "checks": r["checks"],
            }
            for r in runs
        ],
        "verification": "oracle+determinism+scene-claims+number-traceability; not media acceptance",
    }

    plan = VideoPlanV3(
        topic=spec.title or cap.title,
        title=spec.title or cap.title,
        audience="general",
        strategy=SHOT_STRATEGY_NAME,
        format=format_name,
        theme=theme,
        target_duration_s=est_dur,
        instructional_provenance=[provenance],
        scenes=scenes,
    )

    from studio.ai.validate_scene import verify_scene_plan_detailed

    report = verify_scene_plan_detailed(plan, require_claims=True)
    if report["issues"] or report["failed"] or report["unsupported"]:
        raise LessonBuildError(
            f"{spec.shot_id}: scene validation failed: {report['issues'] or report['failed'] or report['unsupported']}"
        )

    bad = untraceable_numbers(_narrated_texts(scenes), ev_sources, allowed_text=allowed_text)
    if bad:
        raise LessonBuildError(f"{spec.shot_id}: narrated numbers not traceable to computed evidence: {sorted(set(bad))[:8]}")

    return plan


__all__ = [
    "SHOT_STRATEGY_NAME",
    "build_shot",
    "estimate_shot_duration_s",
]

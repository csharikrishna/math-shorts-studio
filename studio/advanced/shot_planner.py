"""Angle-aware 45-60 s vertical Short compiler with full verification."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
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
    TARGET_MAX_S,
    TARGET_MIN_S,
    _WRITER_PLACEHOLDER_RE,
    _adapt_vertical_scenes,
    _answer_pattern,
    _clamp_callout_point,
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
    _scene_duration_s,
    _short_callout_text,
    _speech_safe,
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
    View,
    bars_claims,
    plot_marker_claims,
    view_object_ids,
)
from studio.ai.scene_schema import SceneV3, StructuredClaim, VideoPlanV3
from studio.config import FORMATS, THEMES

SHOT_STRATEGY_NAME = "advanced_capability_shot"


@dataclass(frozen=True)
class _ShotContext:
    spec: ShotSpec
    cap: Capability
    runs: list[dict[str, Any]]
    teach_main: Teaching
    is_vert: bool
    cap_a: Capability | None = None
    teach_a: Teaching | None = None
    teach_ex: Teaching | None = None


def _attach_view_claims(
    scene: SceneV3,
    view: View,
    *,
    example: int,
    capability_id: str,
    final_plot: bool = False,
    extra_claims: tuple[StructuredClaim, ...] = (),
) -> SceneV3:
    """Bind capability_evidence, marker, and bar claims to a compiled scene."""
    claim_view = _final_plot_view(view) if (final_plot and isinstance(view, PlotView)) else view
    claims = [
        _evidence_claim(example, view_object_ids(scene), capability_id=capability_id),
        *plot_marker_claims(claim_view, scene),
        *bars_claims(view, scene),
        *extra_claims,
    ]
    return scene.model_copy(update={"claims": claims})


def _resolve_shot_runs(
    spec: ShotSpec,
    cap: Capability,
    override_runs: list[dict[str, Any]] | None,
) -> tuple[list[dict[str, Any]], Teaching, Capability | None, Teaching | None, Teaching | None]:
    """Compute and oracle-verify all capability runs required by the shot angle."""
    cap_a: Capability | None = None
    teach_a: Teaching | None = None
    teach_ex: Teaching | None = None

    if spec.angle == "regime":
        if spec.example is None or not (0 <= spec.example < len(cap.examples)):
            raise LessonBuildError(f"{spec.shot_id}: regime shot requires a valid example index")
        r0 = verify_run(cap, override_runs[0]["inputs"] if override_runs else None)
        ex_inputs = override_runs[1]["inputs"] if (override_runs and len(override_runs) > 1) else cap.examples[spec.example]
        r1 = verify_run(cap, ex_inputs)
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
    return runs, teach_main, cap_a, teach_a, teach_ex


def _collect_allowed_text(ctx: _ShotContext) -> str:
    parts: list[str] = [
        ctx.cap.title,
        ctx.cap.summary,
        *ctx.cap.objectives,
        *ctx.cap.assumptions,
        *(s.line for s in ctx.teach_main.steps),
        *ctx.teach_main.result_lines,
        ctx.teach_main.formal_note,
    ]
    if ctx.teach_ex is not None:
        parts.extend([*(s.line for s in ctx.teach_ex.steps), *ctx.teach_ex.result_lines, ctx.teach_ex.formal_note])
    if ctx.cap_a is not None and ctx.teach_a is not None:
        parts.extend([
            ctx.cap_a.title,
            ctx.cap_a.summary,
            *ctx.cap_a.objectives,
            *ctx.cap_a.assumptions,
            *(s.line for s in ctx.teach_a.steps),
            *ctx.teach_a.result_lines,
            ctx.teach_a.formal_note,
        ])
    return " ".join(parts)


def _validate_overrides(spec: ShotSpec, ev_sources: list[Any], allowed_text: str) -> None:
    if not (spec.hook_overridden or spec.payoff_overridden):
        return
    ov_check: dict[str, str] = {}
    if spec.hook_overridden:
        ov_check["hook"] = spec.hook
    if spec.payoff_overridden:
        ov_check["payoff_line"] = spec.payoff
    try:
        validate_hook_override(spec.shot_id, ov_check, sources=ev_sources, allowed_text=allowed_text)
    except ShotError as exc:
        raise LessonBuildError(str(exc)) from exc


def _trim_beats_and_panel(
    beats: list[Beat],
    panel_rows: list[tuple[str, str]],
    *,
    max_s: float = TARGET_MAX_S,
    extra_text: str = "",
    min_beats: int = 1,
    min_panel: int = 2,
) -> tuple[list[Beat], list[tuple[str, str]]]:
    """Trim excess middle rows or trailing beats when dense decimals push duration over budget."""
    b_out = list(beats)
    p_out = list(panel_rows)
    while _scene_duration_s(b_out, p_out, extra_text=extra_text) > max_s and len(p_out) > min_panel:
        p_out.pop(1 if len(p_out) > 2 else 0)
    while _scene_duration_s(b_out, p_out, extra_text=extra_text) > max_s and len(b_out) > min_beats:
        b_out.pop()
    return b_out, p_out


def build_reveal_shot(ctx: _ShotContext) -> list[SceneV3]:
    """Build a 2-scene reveal Short: hook -> why/where we need it -> visual intuition -> formula & takeaway."""
    spec, cap, teach_main = ctx.spec, ctx.cap, ctx.teach_main
    v0 = teach_main.visuals[0]
    recap = _clean_text(spec.opening_recap)
    hook = _clean_text(spec.hook or teach_main.hook)
    closing_src = spec.payoff if spec.payoff_overridden else (spec.closing_line or teach_main.application or teach_main.takeaway)
    payoff_final = _concise_payoff(closing_src, fallback=teach_main.takeaway)
    formula = _clean_text(teach_main.formal_note)
    headline = _clean_text(teach_main.result_lines[0]) if teach_main.result_lines else ""

    panel_rows: list[tuple[str, str]] = []
    if formula and len(formula) <= MAX_CARD_LINE:
        panel_rows.append((formula, f"Here is the formula in action: {formula.rstrip('.')}."))
    elif headline and len(headline) <= MAX_CARD_LINE:
        panel_rows.append((headline, f"The visual shows: {headline.rstrip('.')}."))
    panel_rows.append((_label(teach_main.takeaway, "Key idea"), _clean_text(teach_main.takeaway)))
    panel_rows.append((_label(payoff_final, "Where it applies"), payoff_final))

    use_recap = (
        recap
        if (
            recap
            and len(recap.split()) <= 7
            and _scene_duration_s(list(v0.beats), panel_rows, extra_text=f"{recap} {hook}") <= TARGET_MAX_S
        )
        else ""
    )
    v_s1 = _prepare_beats_for_shot(v0, hook_say=hook, prefix_say=use_recap)
    why_line = f"Where do we use {cap.title.lower()}? {teach_main.application}" if teach_main.application else ""
    extras = [
        (why_line, None),
        (teach_main.intuition, None),
        *((st.say, st.line) for st in teach_main.steps),
    ]
    new_beats, panel_rows = _pad_beats_to_budget(list(v_s1.beats), extras, existing_panel_rows=panel_rows)
    new_beats, panel_rows = _trim_beats_and_panel(new_beats, panel_rows)
    v_s1 = replace(v_s1, beats=tuple(new_beats))

    sc1 = _ensure_frame0_and_motion(_view_scene(v_s1, "reveal_visual", 0))
    sc1 = _attach_view_claims(sc1, v_s1, example=0, capability_id=cap.id)
    sc2 = _safe_panel_scene(v0, "reveal_payoff", "Concept & Formula", panel_rows, example=0)
    sc2 = _attach_view_claims(sc2, v0, example=0, capability_id=cap.id, final_plot=True)
    return [sc1, sc2]


def build_myth_shot(ctx: _ShotContext) -> list[SceneV3]:
    """Build a 2-scene myth Short: belief hook -> why it matters & visual intuition -> formula & Actually."""
    spec, cap, teach_main = ctx.spec, ctx.cap, ctx.teach_main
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

    panel_rows: list[tuple[str, str]] = [(f"Myth: {_label(wrong, wrong[:80])}", f"The common myth says {wrong}.")]
    formula = _clean_text(teach_main.formal_note)
    if formula and len(formula) <= MAX_CARD_LINE:
        panel_rows.append((_label(formula, formula[:80]), f"How the formula actually works: {formula.rstrip('.')}."))
    elif teach_main.result_lines:
        hl = _clean_text(teach_main.result_lines[0])
        panel_rows.append((_label(hl, hl[:80]), f"Looking at the visual, {hl.rstrip('.')}."))
    panel_rows.append((f"Actually: {_label(payoff_final.removeprefix('Actually, ').removeprefix('Actually '), payoff_final)}", payoff_final))

    v_s1 = _prepare_beats_for_shot(v0, hook_say=raw_hook)
    why_line = f"Why does {cap.title.lower()} matter? {teach_main.application}" if teach_main.application else ""
    extras = [
        (why_line, None),
        (teach_main.intuition, None),
        (teach_main.takeaway, None),
        *((st.say, st.line) for st in teach_main.steps),
    ]
    new_beats, panel_rows = _pad_beats_to_budget(list(v_s1.beats), extras, existing_panel_rows=panel_rows)
    panel_rows.sort(key=lambda row: 1 if row[0].startswith("Actually:") else 0)
    new_beats, panel_rows = _trim_beats_and_panel(new_beats, panel_rows)
    v_s1 = replace(v_s1, beats=tuple(new_beats))

    sc1 = _ensure_frame0_and_motion(_view_scene(v_s1, "myth_visual", 0))
    sc1 = _attach_view_claims(sc1, v_s1, example=0, capability_id=cap.id)
    sc2 = _safe_panel_scene(v0, "myth_bust", "Myth vs. Reality", panel_rows, example=0)
    sc2 = _attach_view_claims(sc2, v0, example=0, capability_id=cap.id, final_plot=True)
    return [sc1, sc2]


def build_predict_shot(ctx: _ShotContext) -> list[SceneV3]:
    """Build a 2-scene predict Short: spoiler-free prompt + 3s countdown -> revealed answer."""
    spec, cap, teach_main = ctx.spec, ctx.cap, ctx.teach_main
    if not teach_main.practice:
        raise LessonBuildError(f"{spec.shot_id}: capability {cap.id} has no practice item")
    p_idx = spec.practice_index or 0
    if not (0 <= p_idx < len(teach_main.practice)):
        raise LessonBuildError(f"{spec.shot_id}: practice_index {p_idx} out of range")
    pr: Practice = teach_main.practice[p_idx]
    ans_pat = _answer_pattern(pr.answer)
    hook = _speech_safe(spec.hook or pr.question)

    v_full = teach_main.visuals[0]
    removed_cos = {co.id for co in getattr(v_full, "callouts", ())}
    if isinstance(v_full, PlotView):
        ans_pt = _parse_answer_point(pr.answer, v_full)
        if ans_pt is not None and not v_full.callouts:
            tx, ta = _clamp_callout_point(v_full, ans_pt)
            v_full = replace(
                v_full,
                callouts=(Callout("pred_ans", target=tx, text_at=ta, text=_short_callout_text(f"Answer: {pr.answer}", 40)),),
            )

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

    expl_text = spec.payoff if spec.payoff_overridden else (pr.explanation or teach_main.takeaway)
    payoff_final = _concise_payoff(_speech_safe(expl_text), fallback=teach_main.takeaway)
    ans_row = (f"Answer: {_label(pr.answer, pr.answer[:80])}", _speech_safe(f"The computed answer is {pr.answer}."))
    panel_rows = [ans_row, (_label(payoff_final, "Why"), payoff_final)]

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
    padded_beats, panel_rows = _pad_beats_to_budget(
        list(v_prompt.beats),
        extras_s1,
        existing_panel_rows=panel_rows,
        target_min=TARGET_MIN_S,
        max_budget=TARGET_MAX_S,
        pause_s=3.3,
    )
    if len(padded_beats) < MAX_BEATS:
        padded_beats.append(Beat(say="Pause and lock in your prediction before the answer appears."))
    padded_beats, panel_rows = _trim_beats_and_panel(padded_beats[:MAX_BEATS], panel_rows, max_s=TARGET_MAX_S - 3.0)
    v_prompt = replace(v_prompt, beats=tuple(padded_beats[:MAX_BEATS]))

    if _scene_duration_s(list(v_prompt.beats), panel_rows, pause_s=3.3) < 33.0 and not _contains_answer(pr.question, ans_pat):
        panel_rows.insert(0, (_label(f"Q: {pr.question}", "Question"), _speech_safe(f"Checking: {pr.question}")))

    sc1 = _ensure_frame0_and_motion(_view_scene(v_prompt, "predict_prompt", 0)).model_copy(
        update={"think_pause_s": 3.0, "countdown_timer": True}
    )
    sc1 = _attach_view_claims(sc1, v_prompt, example=0, capability_id=cap.id)
    sc2 = _safe_panel_scene(v_full, "predict_reveal", "Prediction check", panel_rows, example=0)
    sc2 = _attach_view_claims(sc2, v_full, example=0, capability_id=cap.id, final_plot=True)
    return [sc1, sc2]


def build_regime_shot(ctx: _ShotContext) -> list[SceneV3]:
    """Build a 2-scene regime Short: default regime -> shifted regime with both runs verified."""
    spec, cap, teach_main, teach_ex = ctx.spec, ctx.cap, ctx.teach_main, ctx.teach_ex
    assert teach_ex is not None
    r0, r1 = ctx.runs[0], ctx.runs[1]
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
    panel_rows: list[tuple[str, str]] = [
        (_label(f"Default: {default_res}", flip_line), f"Default inputs produce {default_res}."),
        (_label(f"New regime: {new_res}", flip_line), f"With the new inputs, it changes from {v_old} to {v_new}."),
    ]
    if teach_ex.visuals[-1].beats:
        verdict_beat = _clean_text(teach_ex.visuals[-1].beats[-1].say)
        if verdict_beat:
            panel_rows.append((_label(verdict_beat, flip_line), verdict_beat))
    panel_rows.append((_label(payoff_final, flip_line), payoff_final))

    extras_reg = [(teach_ex.intuition, None), *((st.say, None) for st in teach_ex.steps)]
    new_beats, panel_rows = _pad_beats_to_budget(list(v0_prep.beats), extras_reg, existing_panel_rows=panel_rows)
    new_beats, panel_rows = _trim_beats_and_panel(new_beats, panel_rows)
    v0_prep = replace(v0_prep, beats=tuple(new_beats))

    sc1 = _ensure_frame0_and_motion(_view_scene(v0_prep, "regime_default", 0))
    sc1 = _attach_view_claims(sc1, v0_prep, example=0, capability_id=cap.id)
    sc2 = _safe_panel_scene(v1, "regime_shifted", f"Regime: {flip_line}", panel_rows, example=1)
    sc2 = _attach_view_claims(
        sc2,
        v1,
        example=1,
        capability_id=cap.id,
        final_plot=True,
        extra_claims=(_evidence_claim(0, [], capability_id=cap.id),),
    )
    return [sc1, sc2]


def build_versus_shot(ctx: _ShotContext) -> list[SceneV3]:
    """Build a 2-scene versus Short: dual-capability stage + numeric trade-off panel."""
    spec, cap, teach_main, cap_a, teach_a = ctx.spec, ctx.cap, ctx.teach_main, ctx.cap_a, ctx.teach_a
    assert cap_a is not None and teach_a is not None
    short_a = cap_a.title[:40]
    short_b = cap.title[:40]
    res_a = _clean_text(teach_a.result_lines[0]) if teach_a.result_lines else _concise_payoff(teach_a.takeaway)
    res_b = _clean_text(teach_main.result_lines[0]) if teach_main.result_lines else _concise_payoff(teach_main.takeaway)

    hook = _clean_text(spec.hook) if spec.hook_overridden else f"{short_a} versus {short_b}: same goal, which computed trade-off wins?"
    vs_beats: list[Beat] = [
        Beat(say=f"First, {short_a}: {teach_a.intuition} Result: {res_a.rstrip('.')}."),
        Beat(say=f"Second, {short_b}: {teach_main.intuition} Result: {res_b.rstrip('.')}."),
    ]
    payoff_src = spec.payoff if (spec.payoff_overridden or not _WRITER_PLACEHOLDER_RE.search(spec.payoff)) else ""
    if not payoff_src:
        a_num = res_a.split("=")[-1].strip().rstrip(".") if "=" in res_a else res_a.rstrip(".")
        cand_both = f"{res_a.split()[0]} gives {a_num}; {res_b}." if res_a and res_b else f"{res_a}; {res_b}."
        payoff_src = _concise_payoff(cand_both, fallback=f"{res_a.rstrip('.')}; {res_b.rstrip('.')}.")
    else:
        payoff_src = _concise_payoff(payoff_src, fallback=teach_main.takeaway)

    panel_rows: list[tuple[str, str]] = [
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
        extra_text=hook,
    )
    cur_vs, panel_rows = _trim_beats_and_panel(cur_vs, panel_rows, extra_text=hook, min_beats=2, min_panel=3)
    # If still above TARGET_MAX_S due to verbose intuition strings, condense middle beats cleanly
    if _scene_duration_s(cur_vs, panel_rows, extra_text=hook) > TARGET_MAX_S:
        cur_vs = [
            Beat(say=f"First, {short_a}: {res_a.rstrip('.')}."),
            Beat(say=f"Second, {short_b}: {res_b.rstrip('.')}."),
        ]

    sc1 = _versus_scene(cap_a, teach_a, cap, teach_main, hook_say=hook, middle_beats=cur_vs, is_vertical=ctx.is_vert)
    sc2 = _safe_panel_scene(teach_main.visuals[0], "versus_payoff", "Head-to-head trade-off", panel_rows, example=1)
    sc2 = sc2.model_copy(update={"claims": [_evidence_claim(1, view_object_ids(sc2), capability_id=cap.id), _evidence_claim(0, [], capability_id=cap_a.id)]})
    return [sc1, sc2]


def build_crossover_shot(ctx: _ShotContext) -> list[SceneV3]:
    """Build a 2-scene crossover Short: math foundation visual -> AI model embedding."""
    spec, cap, teach_main, cap_a, teach_a = ctx.spec, ctx.cap, ctx.teach_main, ctx.cap_a, ctx.teach_a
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

    panel_rows: list[tuple[str, str]] = []
    if res_a:
        panel_rows.append((_label(f"Math engine: {res_a}", res_a), f"In the math foundation, {res_a.rstrip('.')}." ))
    if res_b:
        panel_rows.append((_label(f"AI model: {res_b}", res_b), f"Inside {short_b}, we compute {res_b.rstrip('.')}." ))
    for kb in vb.beats[:3]:
        if kb.step and len(kb.step) <= MAX_CARD_LINE:
            panel_rows.append((kb.step, _clean_text(kb.say)))
    if not panel_rows:
        panel_rows.append((_label(teach_main.takeaway, "Inside the model"), _clean_text(teach_main.takeaway)))
    panel_rows.append((_label(payoff_final, "Where it lives"), payoff_final))

    trimmed_beats, panel_rows = _trim_beats_and_panel(list(va_prep.beats), panel_rows)
    extras_co = [(teach_a.intuition, None), (teach_main.intuition, None), *((st.say, None) for st in teach_main.steps)]
    new_beats_co, panel_rows = _pad_beats_to_budget(trimmed_beats, extras_co, existing_panel_rows=panel_rows)
    new_beats_co, panel_rows = _trim_beats_and_panel(new_beats_co, panel_rows)
    va_prep = replace(va_prep, beats=tuple(new_beats_co))

    sc1 = _ensure_frame0_and_motion(_view_scene(va_prep, "math_foundation", 0))
    sc1 = _attach_view_claims(sc1, va_prep, example=0, capability_id=cap_a.id)
    sc2 = _safe_panel_scene(vb, "model_inside", f"{cap_a.title.split(' and ')[0]} in {cap.title.split(' and ')[0]}", panel_rows, example=1)
    extra = (_evidence_claim(0, [], capability_id=cap_a.id),) if res_a else ()
    sc2 = _attach_view_claims(sc2, vb, example=1, capability_id=cap.id, final_plot=True, extra_claims=extra)
    return [sc1, sc2]


_ANGLE_BUILDERS: dict[str, Callable[[_ShotContext], list[SceneV3]]] = {
    "reveal": build_reveal_shot,
    "myth": build_myth_shot,
    "predict": build_predict_shot,
    "regime": build_regime_shot,
    "versus": build_versus_shot,
    "crossover": build_crossover_shot,
}


def _build_shot_provenance(ctx: _ShotContext) -> dict[str, Any]:
    prov_caps = list(dict.fromkeys(r["capability_id"] for r in ctx.runs))
    return {
        "kind": "advanced_capability",
        "mode": "shot",
        "shot": ctx.spec.to_dict(),
        "capability_id": ctx.cap.id,
        "capabilities": prov_caps,
        "domain": ctx.cap.domain,
        "category": ctx.cap.category,
        "difficulty": ctx.cap.difficulty,
        "result_kind": ctx.cap.result_kind,
        "objectives": list(ctx.cap.objectives),
        "assumptions": list(ctx.cap.assumptions),
        "limitations": list(ctx.cap.limitations),
        "oracle_method": ctx.cap.oracle_method,
        "runs": [
            {
                "capability_id": r["capability_id"],
                "inputs": r["inputs"],
                "evidence": r["evidence"],
                "evidence_sha256": r["evidence_sha256"],
                "checks": r["checks"],
            }
            for r in ctx.runs
        ],
        "verification": "oracle+determinism+scene-claims+number-traceability; not media acceptance",
    }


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
    builder = _ANGLE_BUILDERS.get(spec.angle)
    if builder is None:
        raise LessonBuildError(f"{spec.shot_id}: unsupported angle {spec.angle!r}")

    cap = resolve(spec.capability_id)
    runs, teach_main, cap_a, teach_a, teach_ex = _resolve_shot_runs(spec, cap, override_runs)
    ctx = _ShotContext(
        spec=spec,
        cap=cap,
        runs=runs,
        teach_main=teach_main,
        is_vert=FORMATS[format_name].is_vertical,
        cap_a=cap_a,
        teach_a=teach_a,
        teach_ex=teach_ex,
    )
    ev_sources = [r["inputs"] for r in runs] + [r["evidence"] for r in runs]
    _validate_overrides(spec, ev_sources, _collect_allowed_text(ctx))

    scenes = builder(ctx)
    scenes = _adapt_vertical_scenes(scenes, ctx.is_vert)
    if len(scenes) >= 2 and not any(e.op in ("animate_param", "trace", "scale", "move", "rotate") for e in scenes[-1].events):
        scenes[-1] = _ensure_frame0_and_motion(scenes[-1])

    est_dur = estimate_shot_duration_s(scenes)
    if not (MIN_DURATION_S <= est_dur <= MAX_DURATION_S):
        raise LessonBuildError(
            f"{spec.shot_id}: estimated duration {est_dur:.1f}s is outside allowed {MIN_DURATION_S:.0f}-{MAX_DURATION_S:.0f} s"
        )

    plan = VideoPlanV3(
        topic=spec.title or cap.title,
        title=spec.title or cap.title,
        audience="general",
        strategy=SHOT_STRATEGY_NAME,
        format=format_name,
        theme=theme,
        target_duration_s=est_dur,
        instructional_provenance=[_build_shot_provenance(ctx)],
        scenes=scenes,
    )

    from studio.ai.validate_scene import verify_scene_plan_detailed

    report = verify_scene_plan_detailed(plan, require_claims=True)
    if report["issues"] or report["failed"] or report["unsupported"]:
        raise LessonBuildError(
            f"{spec.shot_id}: scene validation failed: {report['issues'] or report['failed'] or report['unsupported']}"
        )

    bad = untraceable_numbers(_narrated_texts(scenes), ev_sources, allowed_text=_collect_allowed_text(ctx))
    if bad:
        raise LessonBuildError(f"{spec.shot_id}: narrated numbers not traceable to computed evidence: {sorted(set(bad))[:8]}")

    return plan


__all__ = [
    "SHOT_STRATEGY_NAME",
    "build_crossover_shot",
    "build_myth_shot",
    "build_predict_shot",
    "build_regime_shot",
    "build_reveal_shot",
    "build_shot",
    "build_versus_shot",
    "estimate_shot_duration_s",
]

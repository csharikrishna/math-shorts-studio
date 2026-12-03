"""Compile a verified advanced capability into a VideoPlanV3 lesson (and re-verify saved plans).

Pipeline: validate inputs -> compute evidence -> independent oracle -> teaching plan
(deterministic, optionally LLM-polished wording) -> beat-synchronized scenes -> scene
validation with recomputing ``capability_evidence`` claims -> narrated-number traceability.
A plan is only returned when every stage passes.
"""

from __future__ import annotations

from dataclasses import replace
import json
import math
from typing import Any

from studio.advanced.capability import Capability, Practice, Teaching
from studio.advanced.director import (
    AUDIENCES, Audience, Strategy, TeachingPlan, deterministic_plan, llm_refine,
)
from studio.advanced.registry import resolve
from studio.advanced.verification import (
    VerificationError, canonical_json, untraceable_numbers, verify_run,
)
from studio.advanced.visuals import (
    BarsView, Beat, HeatmapView, NetworkView, PlotView, View, VisualSpecError, bars_claims, compile_view, plot_marker_claims, view_object_ids,
)
from studio.ai.scene_schema import AnimationEvent, SceneObject, SceneV3, StructuredClaim, VideoPlanV3
from studio.config import FORMATS, THEMES

STRATEGY_NAME = "advanced_capability_lesson"
MAX_CARD_LINE = 180


class LessonBuildError(ValueError):
    """The lesson could not be built without violating a verification contract."""


def _evidence_claim(example: int, object_ids: list[str], *, capability_id: str | None = None) -> StructuredClaim:
    payload: dict[str, Any] = {"example": example}
    if capability_id is not None:
        payload["capability_id"] = capability_id
    return StructuredClaim(kind="capability_evidence", object_ids=object_ids,
                           statement=json.dumps(payload), verification_level="deterministically_verified")


def _card_scene(scene_id: str, title: str, rows: list[tuple[str, str]], *, mode: str = "steps",
                composition: str = "progressive_derivation", lead: tuple[str, ...] = ()) -> SceneV3:
    """A side card whose lines appear exactly when their sentence is spoken."""
    if not rows:
        raise LessonBuildError(f"{scene_id}: empty card")
    parts = [s for s in lead]
    lines, marks = [], []
    for i, (line, say) in enumerate(rows):
        line = " ".join(str(line).split())
        if len(line) > MAX_CARD_LINE:
            raise LessonBuildError(f"{scene_id}: card line too long ({len(line)} chars): {line[:40]}...")
        mark = f"{scene_id}_s{i}"
        parts.append(f"<bookmark mark='{mark}'/> {' '.join(str(say).split())}")
        lines.append(line)
        marks.append(mark)
    card = SceneObject(id=f"{scene_id}_card", kind="concept_card", persist=False, label=title,
                       steps_list=lines, step_anchor_marks=marks, card_mode=mode, color_role="primary")
    return SceneV3(scene_id=scene_id, purpose=title, narration=" ".join(parts), composition=composition,
                   objects=[card], events=[AnimationEvent(op="reveal", target_id=card.id, anchor_mark=marks[0])],
                   claims=[_evidence_claim(0, [])], sfx_cue="tick_soft")


def _view_scene(view: View, scene_id: str, example: int, lead: tuple[str, ...] = ()) -> SceneV3:
    try:
        sc = compile_view(view, scene_id=scene_id, lead=lead)
    except VisualSpecError as exc:
        raise LessonBuildError(str(exc)) from exc
    claims = [_evidence_claim(example, view_object_ids(sc)), *plot_marker_claims(view, sc), *bars_claims(view, sc)]
    return sc.model_copy(update={"claims": claims})


def _apply_rewrites(teaching: Teaching, plan: TeachingPlan) -> Teaching:
    updates = {f: t for f, t in plan.rewrites if hasattr(teaching, f)}
    return replace(teaching, **updates) if updates else teaching


def _other_examples(cap: Capability, inputs: dict[str, Any], count: int) -> list[dict[str, Any]]:
    seen = {canonical_json(inputs)}
    out = []
    for ex in cap.examples:
        try:
            v = cap.validate_inputs(ex)
        except ValueError:
            continue
        key = canonical_json(v)
        if key not in seen:
            seen.add(key)
            out.append(v)
        if len(out) >= count:
            break
    return out


def _animations_of(view: View) -> list[tuple[str, int, int]]:
    """The view's computed animations, replayed (one per spoken line) during recap scenes."""
    if isinstance(view, PlotView):
        return [(el.id, 0, len(el.frames) - 1) for el in (*view.movers, *view.vectors)]
    if isinstance(view, (HeatmapView, BarsView, NetworkView)) and len(view.frames) >= 2:
        return [(view.id, 0, len(view.frames) - 1)]
    return []


def _final_plot_view(view: PlotView) -> PlotView:
    """Return a copy keeping only elements still visible after executing ``view.beats`` in order."""
    if not view.beats:
        return view
    collections = (view.curves, view.markers, view.segments, view.regions, view.movers, view.vectors, view.fields)
    all_ids = [item.id for coll in collections for item in coll]
    ever_shown = {name for b in view.beats for name in b.show}
    visible = {eid for eid in all_ids if eid not in ever_shown}
    for b in view.beats:
        visible.update(b.show)
        visible.difference_update(b.hide)
    if len(visible) == len(all_ids):
        return view
    return replace(
        view,
        curves=tuple(x for x in view.curves if x.id in visible),
        markers=tuple(x for x in view.markers if x.id in visible),
        segments=tuple(x for x in view.segments if x.id in visible),
        regions=tuple(x for x in view.regions if x.id in visible),
        movers=tuple(x for x in view.movers if x.id in visible),
        vectors=tuple(x for x in view.vectors if x.id in visible),
        fields=tuple(x for x in view.fields if x.id in visible),
    )


def _panel_scene(view: View, scene_id: str, title: str, rows: list[tuple[str, str]], *, example: int = 0,
                 lead: tuple[str, ...] = ()) -> SceneV3:
    """Recap beside the computed picture: the visual stays on screen (showing its final state
    and replaying remaining animations) while each line appears in the side panel."""
    if not rows:
        raise LessonBuildError(f"{scene_id}: empty panel")
    recap_view = _final_plot_view(view) if isinstance(view, PlotView) else view
    anims = _animations_of(recap_view)
    beats = []
    extra_last = tuple(anims[len(rows) :]) if len(anims) > len(rows) else ()
    for i, (line, say) in enumerate(rows):
        line = " ".join(str(line).split())
        if len(line) > MAX_CARD_LINE:
            raise LessonBuildError(f"{scene_id}: panel line too long ({len(line)} chars): {line[:40]}...")
        beats.append(Beat(
            say=say, step=line,
            animate=anims[i] if i < len(anims) else None,
            extra_animations=extra_last if i == len(rows) - 1 else (),
        ))
    return _view_scene(replace(recap_view, beats=tuple(beats), panel_title=title), scene_id, example, lead=lead)


def _label(text: str, fallback: str) -> str:
    """Show the full sentence when it fits; otherwise truncate cleanly on a word boundary."""
    t = " ".join(text.split())
    if len(t) <= MAX_CARD_LINE:
        return t
    cut = t[: MAX_CARD_LINE - 3].rsplit(" ", 1)[0].rstrip(",;:")
    return f"{cut}..." if cut else fallback


def _practice_rows(items: tuple[Practice, ...], limit: int) -> list[list[tuple[str, str]]]:
    rows = []
    for p in items[:limit]:
        rows.append([(f"Q: {p.question}", f"Try this. {p.question}"),
                     (f"Answer: {p.answer}", f"The answer is {p.answer}. {p.explanation}".strip())])
    return rows


def assemble_scenes(cap: Capability, teaching: Teaching, plan: TeachingPlan,
                    extra: list[tuple[int, Teaching]], prerequisite_titles: list[str]) -> list[SceneV3]:
    visuals = list(teaching.visuals[: plan.max_visuals])
    if not visuals:
        raise LessonBuildError(f"{cap.id}: teaching has no visual")
    deriv_rows = [(s.line, s.say) for s in teaching.steps]
    if plan.tier == "short":
        # A Short is the visual payoff plus one takeaway; depth belongs in longer formats.
        return [_view_scene(visuals[0], "main_visual", 0, lead=(teaching.hook,)),
                _panel_scene(visuals[0], "summary", "Takeaway",
                             [(line, line.rstrip(".") + ".") for line in teaching.result_lines[:1]]
                             + [(_label(teaching.takeaway, "Takeaway"), teaching.takeaway)])]
    scenes: list[SceneV3] = []

    if plan.recap_prerequisites and prerequisite_titles:
        scenes.append(_card_scene("prerequisites", "What we build on",
                                  [(t, f"Recall {t}.") for t in prerequisite_titles[:4]],
                                  composition="chapter_intro"))

    if plan.strategy == "formal_first" and plan.include_derivation and deriv_rows:
        scenes.append(_panel_scene(visuals[0], "derivation", cap.title, deriv_rows, lead=(teaching.hook,)))
        scenes.append(_view_scene(visuals[0], "main_visual", 0, lead=(teaching.intuition,)))
    elif plan.strategy == "example_first":
        scenes.append(_view_scene(visuals[0], "main_visual", 0, lead=(teaching.hook,)))
    else:  # intuition_first (or derivation omitted)
        scenes.append(_view_scene(visuals[0], "main_visual", 0, lead=(teaching.hook, teaching.intuition)))

    for i, v in enumerate(visuals[1:], start=1):
        scenes.append(_view_scene(v, f"visual_{i}", 0))

    if plan.strategy == "example_first" and plan.include_derivation and deriv_rows:
        scenes.append(_panel_scene(visuals[0], "derivation", "Why it works", deriv_rows, lead=(teaching.intuition,)))
    elif plan.strategy == "intuition_first" and plan.include_derivation and deriv_rows:
        main_at = next(i for i, sc in enumerate(scenes) if sc.scene_id == "main_visual")
        scenes.insert(main_at + 1, _panel_scene(visuals[0], "derivation", "The method, step by step", deriv_rows))

    for idx, ex_teach in extra:
        scenes.append(_view_scene(ex_teach.visuals[0], f"example_{idx}", idx,
                                  lead=("Same method, new inputs: everything below is recomputed.",)))

    if plan.include_formal_note and (teaching.formal_note or cap.assumptions):
        rows = [(a, f"Assumption: {a}.") for a in cap.assumptions[:3]]
        if teaching.formal_note:
            rows.append(("Precisely", teaching.formal_note))
        scenes.append(_panel_scene(visuals[0], "scope", "Assumptions and scope", rows))

    if plan.include_misconception:
        wrong, right = teaching.misconception
        scenes.append(_panel_scene(visuals[-1], "misconception", "Common misconception",
                                   [(f"Myth: {wrong}", f"A common belief: {wrong}."),
                                    (f"Actually: {right}", f"In fact, {right}.")]))

    summary_rows = [(line, line.rstrip(".") + ".") for line in teaching.result_lines[:3]]
    summary_rows.append((_label(teaching.takeaway, "Takeaway"), teaching.takeaway))
    if plan.include_application and teaching.application:
        summary_rows.append((_label(teaching.application, "Where it is used"), teaching.application))
    scenes.append(_panel_scene(visuals[0], "summary", "What we computed", summary_rows))

    for i, rows in enumerate(_practice_rows(teaching.practice, plan.practice_items)):
        scenes.append(_card_scene(f"practice_{i}", "Check yourself", rows, mode="practice",
                                  composition="centered_focus"))
    return scenes


def _narrated_texts(scenes: list[SceneV3]) -> list[str]:
    texts = []
    for sc in scenes:
        texts.append(sc.narration)
        for o in sc.objects:
            texts.extend(o.steps_list)
            texts.extend(c for r in o.matrix_rows for c in r)
            texts.extend(c for r in o.table_rows for c in r)
            if o.kind == "annotation" and o.text:
                texts.append(o.text)  # on-graph callouts must also be traceable to evidence
    return texts


def build_lesson(capability_id: str, inputs: dict[str, Any] | None = None, *,
                 format_name: str = "widescreen_hd", theme: str = "dark",
                 audience: Audience = "undergraduate_beginner", duration_s: float = 150.0,
                 style: Strategy | None = None, provider: Any = None,
                 teaching_plan: TeachingPlan | None = None) -> VideoPlanV3:
    cap = resolve(capability_id)
    if format_name not in FORMATS:
        raise LessonBuildError(f"unknown format {format_name!r}; choose from {sorted(FORMATS)}")
    if theme not in THEMES:
        raise LessonBuildError(f"unknown theme {theme!r}; choose from {sorted(THEMES)}")
    if audience not in AUDIENCES:
        raise LessonBuildError(f"unknown audience {audience!r}; choose from {list(AUDIENCES)}")
    if isinstance(duration_s, bool) or not isinstance(duration_s, (int, float)) or not math.isfinite(duration_s):
        raise LessonBuildError("duration must be a number of seconds")

    main = verify_run(cap, inputs)
    if not main["passed"]:
        raise VerificationError(f"{cap.id}: oracle disagreement, refusing to build: {main['checks']}")
    if teaching_plan is None:
        tplan = deterministic_plan(audience=audience, duration_s=float(duration_s), difficulty=cap.difficulty,
                                   has_prerequisites=bool(cap.prerequisites), style=style)
        if provider is not None:
            tplan = llm_refine(tplan, provider=provider, capability=cap, teaching=cap.teach(main["inputs"], main["evidence"]))
    else:
        tplan = teaching_plan
    teaching = _apply_rewrites(cap.teach(main["inputs"], main["evidence"]), tplan)

    runs = [main]
    extra: list[tuple[int, Teaching]] = []
    for ex_inputs in _other_examples(cap, main["inputs"], tplan.extra_examples):
        rep = verify_run(cap, ex_inputs)
        if not rep["passed"]:
            raise VerificationError(f"{cap.id}: example oracle disagreement: {rep['checks']}")
        runs.append(rep)
        extra.append((len(runs) - 1, cap.teach(rep["inputs"], rep["evidence"])))

    prereq_titles = [resolve(p).title for p in cap.prerequisites]
    scenes = assemble_scenes(cap, teaching, tplan, extra, prereq_titles)
    if FORMATS[format_name].is_vertical:
        adapted = []
        for sc in scenes:
            if sc.composition in ("side_by_side_comparison", "plot_with_panel"):
                objs = [o.model_copy(update={"panel_slot": "bottom"}) if o.kind == "concept_card" and o.panel_slot == "right" else o
                        for o in sc.objects]
                adapted.append(sc.model_copy(update={"composition": "stacked_comparison", "objects": objs}))
            else:
                adapted.append(sc)
        scenes = adapted
    provenance = {
        "kind": "advanced_capability",
        "capability_id": cap.id, "domain": cap.domain, "category": cap.category,
        "difficulty": cap.difficulty, "result_kind": cap.result_kind,
        "objectives": list(cap.objectives), "assumptions": list(cap.assumptions),
        "limitations": list(cap.limitations), "oracle_method": cap.oracle_method,
        "teaching_plan": tplan.as_dict(),
        "runs": [{"inputs": r["inputs"], "evidence": r["evidence"], "evidence_sha256": r["evidence_sha256"],
                  "checks": r["checks"]} for r in runs],
        "verification": "oracle+determinism+scene-claims+number-traceability; not media acceptance",
    }
    json.dumps(provenance, allow_nan=False)
    plan = VideoPlanV3(topic=cap.title, title=cap.title, audience=audience, strategy=STRATEGY_NAME,
                       format=format_name, theme=theme, target_duration_s=float(duration_s),
                       instructional_provenance=[provenance], scenes=scenes)

    from studio.ai.validate_scene import verify_scene_plan_detailed

    report = verify_scene_plan_detailed(plan, require_claims=True)
    if report["issues"] or report["failed"] or report["unsupported"]:
        raise LessonBuildError(f"{cap.id}: scene validation failed: {report['issues'] or report['failed'] or report['unsupported']}")

    allowed = " ".join([cap.title, cap.summary, *cap.objectives, *cap.assumptions, *(s.line for s in teaching.steps)])
    bad = untraceable_numbers(_narrated_texts(scenes), [r["inputs"] for r in runs] + [r["evidence"] for r in runs],
                              allowed_text=allowed)
    if bad:
        raise LessonBuildError(f"{cap.id}: narrated numbers not traceable to computed evidence: {sorted(set(bad))[:8]}")
    return plan


def build_shot(shot: Any, *, format_name: str = "shorts_hd", theme: str = "dark") -> VideoPlanV3:
    """Compile a planned shot or ShotSpec into a verified VideoPlanV3 Short."""
    from studio.advanced.shot_planner import build_shot as _build_shot

    return _build_shot(shot, format_name=format_name, theme=theme)


def verify_plan(plan: VideoPlanV3) -> dict[str, Any]:
    """Rebuild a saved lesson or shot from its provenance and require byte-identical content."""
    from studio.advanced.shot_planner import SHOT_STRATEGY_NAME, build_shot as _build_shot
    from studio.advanced.shots import ShotSpec
    from studio.ai.validate_scene import verify_scene_plan_detailed

    if plan.strategy not in (STRATEGY_NAME, SHOT_STRATEGY_NAME):
        raise LessonBuildError("not an advanced capability lesson or shot")
    prov = [p for p in plan.instructional_provenance if isinstance(p, dict) and p.get("kind") == "advanced_capability"]
    if len(prov) != 1:
        raise LessonBuildError("missing advanced capability provenance")
    entry = prov[0]
    try:
        if entry.get("mode") == "shot" or plan.strategy == SHOT_STRATEGY_NAME:
            spec = ShotSpec.from_dict(entry["shot"])
            runs_meta = entry.get("runs") or []
            rebuilt = _build_shot(spec, format_name=plan.format, theme=plan.theme, override_runs=runs_meta or None)
        else:
            tp = TeachingPlan(**{k: (tuple(tuple(x) if isinstance(x, list) else x for x in v) if isinstance(v, list) else v)
                                 for k, v in entry["teaching_plan"].items()})
            rebuilt = build_lesson(entry["capability_id"], entry["runs"][0]["inputs"], format_name=plan.format,
                                   theme=plan.theme, audience=plan.audience, duration_s=plan.target_duration_s,
                                   teaching_plan=tp)
    except (KeyError, TypeError, ValueError) as exc:
        if isinstance(exc, LessonBuildError):
            raise
        raise LessonBuildError(f"invalid provenance: {exc}") from exc
    if canonical_json(rebuilt.model_dump(mode="json")) != canonical_json(plan.model_dump(mode="json")):
        raise LessonBuildError("plan differs from its deterministic recomputation (edited or stale)")
    rep = verify_scene_plan_detailed(plan, require_claims=True)
    if rep["issues"] or rep["failed"] or rep["unsupported"]:
        raise LessonBuildError(f"scene claim verification failed: {rep['issues'] or rep['failed'] or rep['unsupported']}")
    out: dict[str, Any] = {"capability_id": entry["capability_id"], "runs": len(entry["runs"]), "status": "reproduced"}
    if entry.get("shot"):
        out["shot_id"] = entry["shot"].get("shot_id")
    return out

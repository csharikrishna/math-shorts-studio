"""Native 9:16 portrait Short derivation from a verified long-form chapter window."""

from __future__ import annotations

import json
import time

from studio.ai.knowledge import LongFormPlan
from studio.ai.scene_schema import VideoPlanV3
from studio.audio.tts import AudioTimeline
from studio.creative.script_ir import ScriptIR
from studio.design.spec import default_design_spec, export_design_md, resolve_look
from studio.longform_engine.common import _probe_duration
from studio.paths import build_dir as _default_build_dir, output_dir as _default_output_dir
from studio.pipeline import run_plan
from studio.qa.engine import audit_educational_quality, verify_audio_loudness, verify_media_streams
from studio.registry.compositions import adapt_composition_for_aspect
from studio.storyboard import export_review_md, export_storyboard_md, storyboard_from_scene_plan


def derive_recomposed_short(
    slug: str,
    longform_plan: LongFormPlan,
    chapter_plans: list[VideoPlanV3],
    *,
    chapter_index: int | None = None,
    format_name: str = "shorts_hd",
    tts_engine: str = "kokoro",
    allow_edge_fallback: bool = True,
    voice: str = "en-US-AndrewNeural",
    rate: str = "-4%",
    pitch: str = "-2Hz",
    ui: str = "minimal",
    look: str = "cinematic",
    look_name: str = "midnight_studio",
    backend: str = "manimgx",
    caption_style: str | None = None,
    script_ir: ScriptIR | None = None,
) -> dict[str, object]:
    """Derive a native recomposed 9:16 portrait Short from the core chapter (no 16:9 crop)."""
    resolved_look = resolve_look(look_name).name
    resolved_cap = caption_style or "editorial"
    if not chapter_plans:
        raise ValueError("Need at least one chapter plan to derive a recomposed Short.")
    _anim_ops = {"transform", "morph", "move", "rotate", "scale", "trace", "animate_param", "iterate_states", "interpolate_values"}
    from studio.renderers.scene_state import SceneRuntimeState, evaluate_plan_states, materialize_carry_objects

    best_score = -10**9
    best_win = (0, 0, min(4, len(chapter_plans[0].scenes)))
    chap_indices = [chapter_index] if chapter_index is not None else list(range(len(chapter_plans)))
    for c_idx in chap_indices:
        cp = chapter_plans[c_idx]
        is_ext = c_idx < len(longform_plan.chapters) and str(longform_plan.chapters[c_idx].chapter_id).startswith("ext_")
        for s_start in range(len(cp.scenes)):
            w_acc = 0
            for s_end in range(s_start + 1, min(len(cp.scenes), s_start + 6) + 1):
                w_acc += len(cp.scenes[s_end - 1].narration.split())
                if w_acc > 120:
                    break
                win_scenes = cp.scenes[s_start:s_end]
                has_anim = any(e.op in _anim_ops for sc in win_scenes for e in sc.events)
                uniq_kinds = len({o.kind for sc in win_scenes for o in sc.objects})
                claims_cnt = sum(len(sc.claims) for sc in win_scenes)
                con_cnt = sum(len(sc.constructions) for sc in win_scenes)
                sc_score = (
                    (120 if has_anim else 0)
                    + (45 if 75 <= w_acc <= 115 else (15 if 60 <= w_acc <= 120 else -30))
                    + claims_cnt * 6
                    + con_cnt * 4
                    + uniq_kinds * 5
                    - (25 if is_ext else 0)
                )
                if sc_score > best_score:
                    best_score = sc_score
                    best_win = (c_idx, s_start, s_end)

    chapter_index, w_start, w_end = best_win
    src = chapter_plans[chapter_index].model_copy(deep=True)
    prior_state = evaluate_plan_states(src)[w_start - 1] if w_start > 0 else SceneRuntimeState()
    kept_scenes = []
    declared_ids: set[str] = set()
    word_budget = 0
    for idx_w, sc in enumerate(src.scenes[w_start:w_end]):
        sc_copy = sc.model_copy(deep=True)
        sc_copy.composition = adapt_composition_for_aspect(sc_copy.composition, "9:16")  # type: ignore[assignment]
        for o in sc_copy.objects:
            if o.panel_slot == "left":
                o.panel_slot = "top"
            elif o.panel_slot == "right":
                o.panel_slot = "bottom"
            declared_ids.add(o.id)
        if idx_w == 0 and w_start > 0:
            needed = declared_ids | {o.axes_id for o in sc_copy.objects if o.axes_id} | {
                e.target_id for e in sc_copy.events if e.target_id
            } | {e.source_id for e in sc_copy.events if e.source_id}
            carried = [o for o in materialize_carry_objects(prior_state, needed, include_visible_persistent=False) if o.id not in declared_ids]
            for co in carried:
                declared_ids.add(co.id)
            sc_copy.objects = carried + list(sc_copy.objects)
        sc_copy.events = [e for e in sc_copy.events if e.target_id in declared_ids and (not e.source_id or e.source_id in declared_ids)]
        kept_scenes.append(sc_copy)
        word_budget += len(sc_copy.narration.split())

    short_target_s = round(max(28.0, min(58.0, word_budget / 2.20 + len(kept_scenes) * 0.25)), 1)
    short_plan = VideoPlanV3(
        schema_version="3.0",
        topic=f"{longform_plan.topic} — Key Insight",
        title=kept_scenes[0].purpose if kept_scenes else longform_plan.topic,
        audience=src.audience,
        strategy=src.strategy,
        target_duration_s=short_target_s,
        math_models=list(src.math_models),
        scenes=kept_scenes,
    )
    root_build = _default_build_dir()
    short_dir = root_build / f"short_from_{slug}"
    short_dir.mkdir(parents=True, exist_ok=True)
    design = default_design_spec(format_name=format_name, look_name=resolved_look)
    (short_dir / "DESIGN.md").write_text(export_design_md(design), encoding="utf-8")
    short_json = short_dir / f"v3_{slug}_short.json"
    short_json.write_text(json.dumps(short_plan.model_dump(), indent=2, ensure_ascii=False), encoding="utf-8")

    sb = storyboard_from_scene_plan(short_plan, format_name=format_name, look_name=resolved_look)
    export_storyboard_md(sb, short_dir / "STORYBOARD.md")

    out_dir = _default_output_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    target_mp4 = out_dir / f"SHORT_{slug}_{format_name}.mp4"
    t_short_0 = time.perf_counter()
    if backend in ("hyperframes", "hybrid"):
        from studio.renderers import get_backend

        res = get_backend(backend).render(
            short_plan,
            slug=f"{slug}_derived_short",
            format_name=format_name,
            look_name=resolved_look,
            out_path=target_mp4,
            caption_style=resolved_cap,
            tts_engine=tts_engine,
            allow_edge_fallback=allow_edge_fallback,
            voice=voice,
            rate=rate,
            pitch=pitch,
        )
        mp4 = res.video_path
    else:
        rendered = run_plan(
            short_json,
            backend="manimgx",
            format_name=format_name,
            theme_name=resolved_look,
            tts_engine=tts_engine,
            allow_edge_fallback=allow_edge_fallback,
            voice=voice,
            rate=rate,
            pitch=pitch,
            ui=ui,
            caption_style=resolved_cap,
            look=look,
            strict_layout=False,
            output_stem=f"SHORT_{slug}",
        )
        if rendered.resolve() != target_mp4.resolve():
            target_mp4.write_bytes(rendered.read_bytes())
        mp4 = target_mp4

    render_short_s = time.perf_counter() - t_short_0
    t_sqa0 = time.perf_counter()
    loud = verify_audio_loudness(mp4)
    streams = verify_media_streams(mp4)
    v3_short_bdir = root_build / f"SHORT_{slug}_{format_name}"
    if not v3_short_bdir.exists():
        v3_short_bdir = root_build / f"V3_{short_json.stem}_{format_name}"
    short_cap_ir = next(
        (p for p in (v3_short_bdir / "caption_ir.json", short_dir / "caption_ir.json") if p.exists()),
        short_dir / "caption_ir.json",
    )
    short_srt = next(
        (p for p in (v3_short_bdir / f"SHORT_{slug}.srt", v3_short_bdir / f"V3_{short_json.stem}.srt", mp4.with_suffix(".srt")) if p.exists()),
        mp4.with_suffix(".srt"),
    )
    short_tl_p = v3_short_bdir / "timeline.json"
    short_tl = AudioTimeline.load(short_tl_p) if short_tl_p.exists() else None
    short_meta_p = v3_short_bdir / "scene_frame_metadata.json"
    rev = audit_educational_quality(
        topic=short_plan.topic,
        title=short_plan.title,
        plan=short_plan,
        format_name=format_name,
        backend=backend,
        video_path=mp4,
        contact_sheet_out=short_dir / f"QA_CONTACT_SHEET_{resolved_look}.png",
        look_name=resolved_look,
        target_duration_s=short_target_s,
        timeline=short_tl,
        caption_ir_path=short_cap_ir if short_cap_ir.exists() else None,
        srt_path=short_srt if short_srt.exists() else None,
        renderer_meta_path=short_meta_p if short_meta_p.exists() else None,
    )
    short_rev_p = short_dir / "REVIEW.md"
    export_review_md(rev, short_rev_p)  # type: ignore[arg-type]
    qa_short_s = time.perf_counter() - t_sqa0
    total_short_s = time.perf_counter() - t_short_0

    from studio.provenance import build_and_write_manifest, get_process_rss_mb

    if script_ir is None:
        cand_s = root_build / f"longform_{slug}" / "script_ir_approved.json"
        if cand_s.exists():
            try:
                script_ir = ScriptIR.model_validate_json(cand_s.read_text(encoding="utf-8"))
            except Exception:
                script_ir = None

    short_telemetry = {
        "total_wall_s": round(total_short_s, 3),
        "render_and_tts_s": round(render_short_s, 3),
        "qa_time_s": round(qa_short_s, 3),
        "peak_rss_mb": get_process_rss_mb(),
        "file_size_bytes": int(mp4.stat().st_size),
    }
    manifest, manifest_p = build_and_write_manifest(
        slug=f"{slug}_short",
        topic=short_plan.topic,
        title=short_plan.title,
        mp4_path=mp4,
        plan=short_plan,
        backend=backend,
        format_name=format_name,
        look_name=resolved_look,
        caption_style=resolved_cap,
        build_dir=short_dir,
        script_ir=script_ir,
        audio_timeline=short_tl,
        timeline_path=short_tl_p if short_tl_p.exists() else None,
        caption_ir_path=short_cap_ir if short_cap_ir.exists() else None,
        review_report=rev,
        review_path=short_rev_p,
        renderer_config={"ui": ui, "look": look, "tts_engine": tts_engine, "voice": voice, "rate": rate},
        telemetry_summary=short_telemetry,
    )
    return {
        "output_mp4": str(mp4),
        "manifest_path": str(manifest_p),
        "production_id": manifest.production_id,
        "mp4_sha256": manifest.final_mp4_sha256,
        "source_chapter": longform_plan.chapters[chapter_index].chapter_id,
        "duration_s": _probe_duration(mp4),
        "storyboard_md": str(short_dir / "STORYBOARD.md"),
        "review_md": str(short_rev_p),
        "production_state": str(getattr(rev, "production_state", "review_required")),
        "qa_review_approved": bool(getattr(rev, "approved", False)),
        "qa_review_score": float(getattr(rev, "overall_score", 0.0)),
        "qa_loudness": {"passed": loud.passed, "detail": loud.detail},
        "qa_streams": {"passed": streams.passed, "detail": streams.detail},
        "telemetry": short_telemetry,
    }

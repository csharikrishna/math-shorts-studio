"""Multi-stage dependency-cached chapter rendering and documentary MP4 assembly."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Callable

from studio.ai.knowledge import ChapterSpec, LongFormPlan
from studio.ai.scene_schema import VideoPlanV3
from studio.ai.validate_scene import validate_scene_plan
from studio.audio.tts import AudioTimeline, SyncedBeat, find_ffmpeg
from studio.creative.dialogue import resolve_speaker_voices
from studio.creative.script_ir import ScriptIR
from studio.design.spec import default_design_spec, export_design_md, resolve_look
from studio.longform_engine.common import _atomic_write_json, _fmt_yt_ts, _probe_duration, chapter_cache_key
from studio.paths import build_dir as _default_build_dir, jobs_db_path, output_dir as _default_output_dir, project_root
from studio.pipeline import run_plan
from studio.qa.engine import audit_educational_quality, verify_audio_loudness, verify_longform_bundle, verify_media_streams
from studio.storage.cache import ArtifactCache, JobStore, compute_dependency_fingerprints, validate_sidecar_bundle
from studio.storyboard import export_review_md, export_storyboard_md, storyboard_from_scene_plan


def build_longform_video(
    slug: str,
    longform_plan: LongFormPlan,
    chapter_plans: list[VideoPlanV3],
    *,
    format_name: str = "widescreen_hd",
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
    min_duration_s: float = 0.0,
    on_progress: Callable[[str], None] | None = None,
) -> dict[str, object]:
    """Render chapters independently with multi-stage dependency cache and assemble a verified documentary."""
    if len(longform_plan.chapters) != len(chapter_plans):
        raise ValueError("chapters count must match chapter_plans count.")

    t_build_0 = time.perf_counter()
    tts_time_s = 0.0
    render_time_s = 0.0
    assembly_time_s = 0.0
    qa_time_s = 0.0

    resolved_look = resolve_look(look_name).name
    resolved_cap = caption_style or "editorial"

    root_build = _default_build_dir()
    lf_dir = root_build / f"longform_{slug}"
    lf_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = lf_dir / "checkpoint.json"
    checkpoint: dict[str, dict[str, str]] = json.loads(ckpt_path.read_text(encoding="utf-8")) if ckpt_path.exists() else {}

    (lf_dir / "longform_plan.json").write_text(longform_plan.model_dump_json(indent=2), encoding="utf-8")
    design = default_design_spec(format_name=format_name, look_name=resolved_look)
    (lf_dir / "DESIGN.md").write_text(export_design_md(design), encoding="utf-8")

    jobs = JobStore(jobs_db_path())
    acache = ArtifactCache(store=jobs)
    know_key = ArtifactCache.compute_stage_key("knowledge", longform_plan.knowledge_tree.model_dump())
    design_key = ArtifactCache.compute_stage_key("design", design.model_dump())

    chapter_mp4s: list[Path] = []
    chapter_srts: list[Path] = []
    chapter_transcripts: list[Path] = []
    chapter_builds: list[Path] = []

    try:
        from studio.audio.tts import BeatSpec, build_voice_timeline
        from studio.timeline import MasterTimeline

        sp_voices = resolve_speaker_voices("documentary", voice_override=voice if voice != "en-US-AndrewNeural" else None)

        pending_jobs: list[tuple[int, ChapterSpec, VideoPlanV3, Path, str, str, dict[str, str], Path]] = []
        slots_mp4: list[Path | None] = [None] * len(longform_plan.chapters)
        slots_srt: list[Path | None] = [None] * len(longform_plan.chapters)
        slots_txt: list[Path | None] = [None] * len(longform_plan.chapters)
        slots_bdir: list[Path | None] = [None] * len(longform_plan.chapters)
        hf_timelines: dict[int, object] = {}

        for idx, (ch, plan) in enumerate(zip(longform_plan.chapters, chapter_plans)):
            issues = validate_scene_plan(plan)
            if issues:
                raise ValueError(f"Chapter {ch.chapter_id} invalid:\n- " + "\n- ".join(issues))

            ch_plan_path = lf_dir / f"{slug}_{ch.chapter_id}.json"
            ch_plan_path.write_text(plan.model_dump_json(indent=2), encoding="utf-8")

            fps_map = compute_dependency_fingerprints(project_root())
            math_key = ArtifactCache.compute_stage_key(
                "math_model",
                {"plan": plan.model_dump(), "math_fp": f"{fps_map['math_compute']}:{fps_map['math_validate']}"},
                upstream_keys={"knowledge": know_key},
            )
            ckey = chapter_cache_key(
                plan,
                format_name=format_name,
                tts_engine=tts_engine,
                voice=voice,
                rate=rate,
                pitch=pitch,
                ui=ui,
                look=look,
                look_name=resolved_look,
                caption_style=resolved_cap,
                backend=backend,
            )
            upstream = {"knowledge": know_key, "math_model": math_key, "design": design_key}
            stage_hit, stage_key, stage_path, _reason = acache.lookup(
                "chapter_assembly",
                f"{slug}_{ch.chapter_id}_{format_name}_{resolved_look}_{resolved_cap}_{backend}",
                {"ckey": ckey, "backend": backend},
                upstream_keys=upstream,
            )

            ch_stem = f"V3_{ch_plan_path.stem}"
            ch_build = (
                root_build / f"backend_hyperframes_{slug}_{ch.chapter_id}_{format_name}"
                if backend == "hyperframes"
                else root_build / f"{ch_stem}_{format_name}"
            )
            srt_p = ch_build / f"{ch_stem}.srt"
            txt_p = ch_build / f"{ch_stem}_transcript.txt"
            cap_ir_p = ch_build / "caption_ir.json"
            slots_srt[idx] = srt_p
            slots_txt[idx] = txt_p
            slots_bdir[idx] = ch_build

            # Enforce strict SHA-256 + sidecar bundle + stream verification
            sidecars_ok, _sc_msg = validate_sidecar_bundle([srt_p, txt_p, cap_ir_p]) if stage_hit else (False, "miss")
            cached = stage_path if (stage_hit and sidecars_ok) else None
            if cached and verify_media_streams(cached).passed:
                mp4 = cached
                if on_progress:
                    on_progress(f"content-cache hit [{ckey[:8]}]: {ch.chapter_id} -> {mp4.name}")
                if backend in ("hyperframes", "hybrid") and (not srt_p.exists() or not txt_p.exists()):
                    tl = build_voice_timeline(
                        [BeatSpec(id=s.scene_id, narration=s.narration, caption=s.purpose, speaker=s.speaker) for s in plan.scenes],
                        build_dir=ch_build,
                        voice=voice,
                        rate=rate,
                        pitch=pitch,
                        engine=tts_engine,
                        allow_edge_fallback=allow_edge_fallback,
                        speaker_voices=sp_voices,
                    )
                    MasterTimeline(audio=tl).export_subtitles(ch_build, ch_stem, caption_style=resolved_cap, format_name=format_name, look_name=resolved_look)
                slots_mp4[idx] = mp4
                checkpoint[ch.chapter_id] = {"cache_key": ckey, "mp4": str(mp4), "backend": backend}
                _atomic_write_json(ckpt_path, checkpoint)
            else:
                if backend in ("hyperframes", "hybrid"):
                    _t0 = time.perf_counter()
                    tl = build_voice_timeline(
                        [BeatSpec(id=s.scene_id, narration=s.narration, caption=s.purpose, speaker=s.speaker) for s in plan.scenes],
                        build_dir=ch_build,
                        voice=voice,
                        rate=rate,
                        pitch=pitch,
                        engine=tts_engine,
                        allow_edge_fallback=allow_edge_fallback,
                        speaker_voices=sp_voices,
                    )
                    MasterTimeline(audio=tl).export_subtitles(ch_build, ch_stem, caption_style=resolved_cap, format_name=format_name, look_name=resolved_look)
                    tts_time_s += time.perf_counter() - _t0
                    hf_timelines[idx] = tl
                pending_jobs.append((idx, ch, plan, ch_plan_path, ckey, stage_key, upstream, ch_build))

        out_dir = _default_output_dir()
        out_dir.mkdir(parents=True, exist_ok=True)
        if pending_jobs:
            _tr0 = time.perf_counter()
            if backend in ("hyperframes", "hybrid"):
                from studio.renderers import get_backend

                def _render_hf(job: tuple[int, ChapterSpec, VideoPlanV3, Path, str, str, dict[str, str], Path]) -> tuple[int, ChapterSpec, str, str, dict[str, str], Path]:
                    j_idx, j_ch, j_plan, _jp, j_ckey, j_skey, j_up, j_bdir = job
                    if on_progress:
                        on_progress(f"rendering chapter [{j_ckey[:8]} via {backend}]: {j_ch.chapter_id} ({j_ch.title})")
                    prefix = "HYB" if backend == "hybrid" else "HF"
                    hf_res = get_backend(backend).render(
                        j_plan,
                        slug=f"{slug}_{j_ch.chapter_id}",
                        format_name=format_name,
                        look_name=resolved_look,
                        audio_timeline=hf_timelines.get(j_idx),  # type: ignore[arg-type]
                        build_dir=j_bdir,
                        out_path=out_dir / f"{prefix}_{slug}_{j_ch.chapter_id}_{format_name}.mp4",
                        caption_style=resolved_cap,
                        tts_engine=tts_engine,
                        allow_edge_fallback=allow_edge_fallback,
                        voice=voice,
                        rate=rate,
                        pitch=pitch,
                    )
                    return j_idx, j_ch, j_ckey, j_skey, j_up, hf_res.video_path

                hf_workers = (
                    max(1, min(len(pending_jobs), int(os.environ.get("STUDIO_HYB_WORKERS", "2"))))
                    if backend == "hybrid"
                    else max(1, min(len(pending_jobs), int(os.environ.get("STUDIO_HF_WORKERS", str(min(3, max(1, (os.cpu_count() or 4) // 2)))))))
                )
                with ThreadPoolExecutor(max_workers=hf_workers) as pool:
                    for j_idx, j_ch, j_ckey, j_skey, j_up, mp4 in pool.map(_render_hf, pending_jobs):
                        jobs.put_cached(j_ckey, mp4)
                        acache.store_artifact(
                            "chapter_assembly",
                            f"{slug}_{j_ch.chapter_id}_{format_name}_{resolved_look}_{resolved_cap}_{backend}",
                            j_skey,
                            mp4,
                            upstream_keys=j_up,
                        )
                        slots_mp4[j_idx] = mp4
                        checkpoint[j_ch.chapter_id] = {"cache_key": j_ckey, "mp4": str(mp4), "backend": backend}
                        _atomic_write_json(ckpt_path, checkpoint)
            else:
                for j_idx, j_ch, _j_plan, j_plan_path, j_ckey, j_skey, j_up, _j_bdir in pending_jobs:
                    if on_progress:
                        on_progress(f"rendering chapter [{j_ckey[:8]} via {backend}]: {j_ch.chapter_id} ({j_ch.title})")
                    mp4 = run_plan(
                        j_plan_path,
                        backend="manimgx",
                        output_stem=f"V3_{j_plan_path.stem}",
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
                    )
                    jobs.put_cached(j_ckey, mp4)
                    acache.store_artifact(
                        "chapter_assembly",
                        f"{slug}_{j_ch.chapter_id}_{format_name}_{resolved_look}_{resolved_cap}_{backend}",
                        j_skey,
                        mp4,
                        upstream_keys=j_up,
                    )
                    slots_mp4[j_idx] = mp4
                    checkpoint[j_ch.chapter_id] = {"cache_key": j_ckey, "mp4": str(mp4), "backend": backend}
                    _atomic_write_json(ckpt_path, checkpoint)
            render_time_s += time.perf_counter() - _tr0

        chapter_mp4s = [p for p in slots_mp4 if p is not None]
        chapter_srts = [p for p in slots_srt if p is not None]
        chapter_transcripts = [p for p in slots_txt if p is not None]
        chapter_builds = [p for p in slots_bdir if p is not None]
    finally:
        cache_stats = acache.stats()
        jobs.close()

    chapters_meta: list[dict[str, object]] = []
    yt_lines: list[str] = []
    merged_transcript: list[str] = []
    cursor_s = 0.0
    all_shots = []
    merged_scenes = []
    merged_tl_beats = []
    merged_frame_meta: dict[str, list] = {}
    cap_ir_items: list[tuple[str, float, Path]] = []

    for ch, cp_plan, mp4, srt_p, txt_p, c_bdir in zip(
        longform_plan.chapters, chapter_plans, chapter_mp4s, chapter_srts, chapter_transcripts, chapter_builds
    ):
        dur = _probe_duration(mp4)
        chapters_meta.append(
            {"chapter_id": ch.chapter_id, "title": ch.title, "start_s": round(cursor_s, 3), "end_s": round(cursor_s + dur, 3), "duration_s": round(dur, 3)}
        )
        yt_lines.append(f"{_fmt_yt_ts(cursor_s)} {ch.title}")
        tl_path = c_bdir / "timeline.json"
        ch_tl = AudioTimeline.load(tl_path) if tl_path.exists() else None
        if ch_tl is not None:
            for b in ch_tl.beats:
                q_bid = f"{ch.chapter_id}__{b.id}" if not str(b.id).startswith(f"{ch.chapter_id}__") else b.id
                merged_tl_beats.append(
                    SyncedBeat(
                        id=q_bid,
                        narration=b.narration,
                        caption=b.caption,
                        audio_path=b.audio_path,
                        start_time=round(float(b.start_time) + cursor_s, 3),
                        end_time=round(float(b.end_time) + cursor_s, 3),
                        speech_duration=b.speech_duration,
                        total_duration=b.total_duration,
                        words=[[w[0], round(float(w[1]) + cursor_s, 3), round(float(w[2]) + cursor_s, 3), *w[3:]] for w in b.words],
                        word_provenance=list(getattr(b, "word_provenance", []) or []),
                        marks={k: round(float(v) + cursor_s, 3) for k, v in b.marks.items()},
                        speaker=b.speaker,
                    )
                )
        for sc in cp_plan.scenes:
            sc_q = sc.model_copy(deep=True)
            sc_q.scene_id = f"{ch.chapter_id}__{sc.scene_id}" if not sc.scene_id.startswith(f"{ch.chapter_id}__") else sc.scene_id
            merged_scenes.append(sc_q)

        ch_meta_p = c_bdir / "scene_frame_metadata.json"
        if ch_meta_p.exists():
            try:
                raw_cm = json.loads(ch_meta_p.read_text(encoding="utf-8"))
                for sc_k, objs_v in raw_cm.items():
                    q_k = f"{ch.chapter_id}__{sc_k}" if not str(sc_k).startswith(f"{ch.chapter_id}__") else str(sc_k)
                    merged_frame_meta[q_k] = objs_v
            except Exception:
                pass

        ch_cap_p = c_bdir / "caption_ir.json"
        if not ch_cap_p.exists() and ch_tl is not None:
            from studio.timeline import MasterTimeline as _MT

            ch_stem_c = f"{slug}_{ch.chapter_id}"
            _MT(audio=ch_tl).export_subtitles(c_bdir, ch_stem_c, caption_style=resolved_cap, format_name=format_name, look_name=resolved_look)
        if not ch_cap_p.exists():
            raise RuntimeError(f"Missing required chapter CaptionIR before global merge: {ch_cap_p}")
        cap_ir_items.append((ch.chapter_id, cursor_s, ch_cap_p))

        ch_sb = storyboard_from_scene_plan(cp_plan, format_name=format_name, look_name=resolved_look, audio_timeline=ch_tl)
        for sh in ch_sb.shots:
            sh.shot_id = f"{ch.chapter_id}_{sh.shot_id}"
            sh.start_s = round(sh.start_s + cursor_s, 3)
            sh.end_s = round(sh.end_s + cursor_s, 3)
            all_shots.append(sh)

        if not srt_p.exists() or not txt_p.exists():
            raise RuntimeError(f"Missing required chapter subtitle/transcript for {ch.chapter_id}: {srt_p}, {txt_p}")

        merged_transcript.append(f"## {ch.title}\n\n{txt_p.read_text(encoding='utf-8').strip()}")
        cursor_s += dur

    concat_list = lf_dir / "concat_list.txt"
    concat_list.write_text("\n".join(f"file '{p.as_posix()}'" for p in chapter_mp4s), encoding="utf-8")

    final_mp4 = out_dir / f"LF_{slug}_{format_name}.mp4"
    tmp_mp4 = out_dir / f"LF_{slug}_{format_name}.tmp.mp4"
    ffmpeg_bin = find_ffmpeg()
    subprocess.run(
        [ffmpeg_bin, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list), "-c", "copy", str(tmp_mp4)],
        check=True,
        capture_output=True,
        timeout=600,
    )
    os.replace(tmp_mp4, final_mp4)

    chapters_json = lf_dir / f"{slug}_chapters.json"
    chapters_txt = lf_dir / f"{slug}_chapters.txt"
    srt_out = lf_dir / f"{slug}.srt"
    vtt_out = lf_dir / f"{slug}.vtt"
    txt_out = lf_dir / f"{slug}_transcript.txt"

    _atomic_write_json(chapters_json, chapters_meta)
    chapters_txt.write_text("\n".join(yt_lines), encoding="utf-8")
    txt_out.write_text("\n\n".join(merged_transcript), encoding="utf-8")

    from studio.captions import export_caption_ir_files, merge_chapter_caption_irs
    from studio.config import FORMATS as _FORMATS

    prof_lf = _FORMATS.get(format_name, _FORMATS["widescreen_hd"])
    global_cap_ir = merge_chapter_caption_irs(
        cap_ir_items,
        style=resolved_cap,
        width_px=prof_lf.pixel_width,
        height_px=prof_lf.pixel_height,
    )
    global_cap_exports = export_caption_ir_files(global_cap_ir, lf_dir, slug, look_name=resolved_look)
    global_cap_ir_p = Path(global_cap_exports["caption_ir"])

    global_tl = AudioTimeline(
        beats=merged_tl_beats,
        voice=voice,
        rate=rate,
        master_voice_wav="",
        total_duration=round(cursor_s, 3),
    )
    global_tl_p = lf_dir / "timeline.json"
    global_tl.save(global_tl_p)

    global_meta_p = lf_dir / "scene_frame_metadata.json"
    _atomic_write_json(global_meta_p, merged_frame_meta)

    from studio.ai.scene_schema import VideoPlanV3 as _VP3
    from studio.storyboard.model import Storyboard

    merged_plan = _VP3(
        topic=longform_plan.topic,
        title=longform_plan.topic,
        scenes=merged_scenes,
    )
    full_sb = Storyboard(
        topic=longform_plan.topic,
        title=longform_plan.topic,
        format_name=format_name,
        aspect_label="9:16" if "shorts" in format_name else "16:9",
        look_name=look_name,
        total_duration_s=round(cursor_s, 3),
        shots=all_shots,
    )
    export_storyboard_md(full_sb, lf_dir / "STORYBOARD.md")

    bundle_chk = verify_longform_bundle(
        final_mp4, chapters_json, srt_out, vtt_out, txt_out, min_duration_s=min_duration_s
    )
    if not bundle_chk.passed:
        raise RuntimeError(f"Long-form final bundle QA failed: {bundle_chk.detail}")

    approved_script_p = lf_dir / "script_ir_approved.json"
    doc_script = None
    if approved_script_p.exists():
        try:
            doc_script = ScriptIR.model_validate_json(approved_script_p.read_text(encoding="utf-8"))
        except Exception:
            doc_script = None
    _tqa0 = time.perf_counter()
    loud = verify_audio_loudness(final_mp4)
    streams = verify_media_streams(final_mp4)
    base_target = sum(float(c.target_duration_s or 0.0) for c in longform_plan.chapters if not str(c.chapter_id).startswith("ext_"))
    target_sum = (base_target if base_target > 0 else sum(float(c.target_duration_s or 0.0) for c in longform_plan.chapters)) or None
    rev_report = audit_educational_quality(
        topic=longform_plan.topic,
        title=longform_plan.topic,
        plan=merged_plan,
        format_name=format_name,
        backend=backend,
        video_path=final_mp4,
        contact_sheet_out=lf_dir / f"QA_CONTACT_SHEET_{resolved_look}.png",
        script=doc_script,
        look_name=resolved_look,
        chapter_plans=list(chapter_plans),
        target_duration_s=target_sum,
        timeline=global_tl,
        caption_ir=global_cap_ir,
        caption_ir_path=global_cap_ir_p,
        srt_path=srt_out,
        renderer_meta_path=global_meta_p,
    )
    review_md_p = lf_dir / "REVIEW.md"
    export_review_md(rev_report, review_md_p)  # type: ignore[arg-type]
    qa_time_s = time.perf_counter() - _tqa0
    total_wall_s = time.perf_counter() - t_build_0
    assembly_time_s = max(0.0, total_wall_s - tts_time_s - render_time_s - qa_time_s)

    from studio.provenance import build_and_write_manifest, get_process_rss_mb

    gen_log_p = lf_dir / "logs" / "generation_log.json"
    prov_log = json.loads(gen_log_p.read_text(encoding="utf-8")) if gen_log_p.exists() else []
    prov_list = prov_log if isinstance(prov_log, list) else []
    telemetry = {
        "cold_or_warm": "warm" if not pending_jobs else "mixed_or_cold",
        "pending_chapters": len(pending_jobs),
        "total_chapters": len(longform_plan.chapters),
        "total_wall_s": round(total_wall_s, 3),
        "tts_time_s": round(tts_time_s, 3),
        "render_time_s": round(render_time_s, 3),
        "assembly_time_s": round(assembly_time_s, 3),
        "qa_time_s": round(qa_time_s, 3),
        "peak_rss_mb": get_process_rss_mb(),
        "cache_stats": cache_stats,
        "provider_requests": len(prov_list),
        "tokens": {
            "prompt": sum(int(r.get("prompt_tokens", 0) or 0) for r in prov_list if isinstance(r, dict)),
            "completion": sum(int(r.get("completion_tokens", 0) or 0) for r in prov_list if isinstance(r, dict)),
            "total": sum(int(r.get("total_tokens") or (int(r.get("prompt_tokens", 0) or 0) + int(r.get("completion_tokens", 0) or 0))) for r in prov_list if isinstance(r, dict)),
        },
        "file_size_bytes": int(final_mp4.stat().st_size),
    }
    manifest, manifest_p = build_and_write_manifest(
        slug=slug,
        topic=longform_plan.topic,
        title=longform_plan.topic,
        mp4_path=final_mp4,
        plan=merged_plan,
        backend=backend,
        format_name=format_name,
        look_name=resolved_look,
        caption_style=resolved_cap,
        build_dir=lf_dir,
        script_ir=doc_script,
        audio_timeline=global_tl,
        timeline_path=global_tl_p,
        caption_ir_path=global_cap_ir_p,
        review_report=rev_report,
        review_path=review_md_p,
        renderer_config={"ui": ui, "look": look, "tts_engine": tts_engine, "voice": voice, "rate": rate},
        provider_provenance=prov_list,
        telemetry_summary=telemetry,
    )

    return {
        "output_mp4": str(final_mp4),
        "manifest_path": str(manifest_p),
        "production_id": manifest.production_id,
        "mp4_sha256": manifest.final_mp4_sha256,
        "total_duration_s": round(cursor_s, 3),
        "chapters": chapters_meta,
        "chapters_txt": str(chapters_txt),
        "caption_ir": str(global_cap_ir_p),
        "srt": str(srt_out),
        "vtt": str(vtt_out),
        "transcript": str(txt_out),
        "storyboard_md": str(lf_dir / "STORYBOARD.md"),
        "review_md": str(review_md_p),
        "design_md": str(lf_dir / "DESIGN.md"),
        "contact_sheet": str(getattr(rev_report, "contact_sheet_path", "")),
        "production_state": str(getattr(rev_report, "production_state", "review_required")),
        "qa_review_approved": bool(getattr(rev_report, "approved", False)),
        "qa_review_score": float(getattr(rev_report, "overall_score", 0.0)),
        "cache_stats": cache_stats,
        "qa_loudness": {"passed": loud.passed, "detail": loud.detail},
        "qa_streams": {"passed": streams.passed, "detail": streams.detail},
        "qa_bundle": {"passed": bundle_chk.passed, "detail": bundle_chk.detail},
        "telemetry": telemetry,
    }

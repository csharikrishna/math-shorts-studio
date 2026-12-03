"""HyperFramesBackend assembly orchestrator combining audio, HTML compiler, capture, and mastering."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
import json
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from studio.education.workspace_store import atomic_json
from studio.paths import PROJECT_ROOT, build_dir as _default_build_dir, output_dir as _default_output_dir
from studio.audio.bgm import generate_ambient_bgm
from studio.audio.master import _pick_encoder, _libx264_flags, frame_budget, prepare_synchronized_audio
from studio.audio.tts import AudioTimeline, BeatSpec, build_voice_timeline, find_ffmpeg
from studio.captions import normalize_caption_style
from studio.config import FORMATS
from studio.design.spec import default_design_spec, resolve_look
from studio.renderers.base import BackendRenderResult, RenderBackend
from studio.renderers.hyperframes.browser import _current_process_rss_mb, _start_loopback_server, close_warm_browser
from studio.renderers.hyperframes.capture import EncoderFailure, capture_frames_to_ffmpeg
from studio.renderers.hyperframes.compiler import compile_plan_to_html
from studio.renderers.hyperframes.typography import stage_fonts_to_site, stage_katex_to_site

if TYPE_CHECKING:
    from studio.ai.scene_schema import VideoPlanV3


def _permanent_encoder_error(stderr: str) -> bool:
    """Do not retry known disk/permission/configuration failures."""
    text = stderr.lower()
    return any(token in text for token in (
        "no space left on device", "disk full", "not enough space", "permission denied",
        "invalid argument", "unrecognized option", "no such file or directory",
    ))


def _encode_with_retry(*, port, prof, audio_timeline, ff_cmd, out_mp4, bdir,
                       semantic_schedule, semantic_evidence_path, cancel_event,
                       enc_name, codec_flags, video_only, progress, check_cancelled):
    """Try once, then restart from frame zero in a clean staging directory.

    Only encoder failures are retried; cancellation, invalid scene state and
    unrelated I/O errors propagate. Record both attempts before publication.
    """
    attempts: list[dict] = []
    with tempfile.TemporaryDirectory(prefix=".hf_encode_", dir=out_mp4.parent, ignore_cleanup_errors=True) as staging:
        stage = Path(staging)
        partial = stage / "render.mp4"
        ff_cmd = [*ff_cmd[:-1], str(partial)]
        for attempt in (1, 2):
            check_cancelled()
            partial.unlink(missing_ok=True)
            semantic_evidence_path.unlink(missing_ok=True)
            profile = stage / f"profile_{attempt}"
            profile.mkdir()
            try:
                captured_frames, total_frames, layout_issues = capture_frames_to_ffmpeg(
                    port=port, prof=prof, audio_timeline=audio_timeline,
                    ff_cmd=ff_cmd, tmp_profile=profile,
                    cancel_event=cancel_event, semantic_schedule=semantic_schedule,
                    semantic_evidence_path=semantic_evidence_path,
                    force_cold=attempt > 1, progress=progress,
                )
            except EncoderFailure as exc:
                attempts.append({"attempt": attempt, "encoder": enc_name,
                                 "success": False, "returncode": exc.returncode,
                                 "frame": exc.frame, "stderr_tail": exc.stderr})
                atomic_json(bdir / "encoder_attempts.json", attempts)
                check_cancelled()
                if attempt == 2 or _permanent_encoder_error(exc.stderr):
                    raise
                close_warm_browser()
                if enc_name == "h264_nvenc":
                    # Replace the exact encoder option block, not input/audio options.
                    start = ff_cmd.index("-c:v")
                    ff_cmd[start:start + len(codec_flags)] = (
                        ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "12", "-pix_fmt", "yuv420p"]
                        if video_only else _libx264_flags()
                    )
                    enc_name = "libx264"
                    end_flags = ff_cmd.index("-fps_mode", start)
                    codec_flags = ff_cmd[start:end_flags]
                if progress is not None:
                    progress("retry", 0, 0)
                continue
            attempts.append({"attempt": attempt, "encoder": enc_name, "success": True})
            atomic_json(bdir / "encoder_attempts.json", attempts)
            check_cancelled()
            if not partial.is_file() or partial.stat().st_size == 0:
                raise RuntimeError("Encoder returned no video.")
            os.replace(partial, out_mp4)
            return captured_frames, total_frames, layout_issues, enc_name, codec_flags, attempts
    raise RuntimeError("Encoder attempts exhausted.")


class HyperFramesBackend(RenderBackend):
    """Local offline HTML5+SVG+Chromium CDP composition & deterministic capture backend."""

    name = "hyperframes"

    def render(
        self,
        plan: "VideoPlanV3",
        *,
        slug: str,
        format_name: str = "widescreen_hd",
        look_name: str = "midnight_studio",
        audio_timeline: AudioTimeline | None = None,
        out_path: Path | None = None,
        build_dir: Path | None = None,
        subtitle_ass: Path | None = None,
        caption_style: str | None = None,
        tts_engine: str = "kokoro",
        allow_edge_fallback: bool = True,
        voice: str = "en-US-AndrewNeural",
        rate: str = "-4%",
        pitch: str = "-2Hz",
        video_only: bool = False,
        cancel_event: object | None = None,
        progress: Callable[[str, int, int], None] | None = None,
    ) -> BackendRenderResult:
        def check_cancelled() -> None:
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("Production cancelled.")

        check_cancelled()
        t0 = time.perf_counter()
        if format_name not in FORMATS:
            raise ValueError(f"Unknown video format: {format_name}")
        prof = FORMATS[format_name]
        resolved_look = resolve_look(look_name).name
        resolved_cap = normalize_caption_style(caption_style, default="editorial")
        bdir = build_dir or (_default_build_dir() / f"backend_hyperframes_{slug}_{format_name}")
        bdir.mkdir(parents=True, exist_ok=True)
        out_mp4 = out_path or (_default_output_dir() / f"HF_{slug}_{format_name}.mp4")
        out_mp4.parent.mkdir(parents=True, exist_ok=True)

        site_dir = bdir / "site"
        site_dir.mkdir(parents=True, exist_ok=True)
        def prepare_assets():
            stage_fonts_to_site(site_dir)
            stage_katex_to_site(site_dir)
        # Asset copies and design setup do not depend on aligned speech.
        # Compile the final timed scene graph only after actual audio is available.
        if progress is not None:
            progress("audio", 0, 0)
        prep_start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="hf-assets") as executor:
            assets = executor.submit(prepare_assets)
            design = default_design_spec(format_name=format_name, look_name=resolved_look)
            if audio_timeline is None:
                from studio.creative.dialogue import resolve_speaker_voices

                sp_voices = resolve_speaker_voices(voice_override=voice if voice != "en-US-AndrewNeural" else None)
                beats = [
                    BeatSpec(
                        id=s.scene_id,
                        narration=s.narration,
                        caption=s.purpose,
                        pause_after=max(0.30, float(getattr(s, "think_pause_s", 0.30))),
                        speaker=s.speaker,
                    )
                    for s in plan.scenes
                ]
                audio_timeline = build_voice_timeline(
                    beats,
                    build_dir=bdir,
                    voice=voice,
                    rate=rate,
                    pitch=pitch,
                    engine=tts_engine,
                    allow_edge_fallback=allow_edge_fallback,
                    speaker_voices=sp_voices,
                )

            assets.result()
        audio_assets_s = time.perf_counter() - prep_start

        check_cancelled()
        from studio.captions import CaptionIR
        from studio.timeline import MasterTimeline

        cap_ir_file = bdir / "caption_ir.json"
        # Subtitles are cheap compared with TTS and capture. Regenerate from the
        # current timeline rather than trusting a stale file in a reused build.
        MasterTimeline(audio=audio_timeline).export_subtitles(
            bdir, slug, caption_style=resolved_cap, format_name=format_name, look_name=resolved_look
        )
        shared_cap_ir = CaptionIR.model_validate_json(cap_ir_file.read_text(encoding="utf-8")) if cap_ir_file.exists() else None

        if progress is not None:
            progress("compile", 0, 0)
        compile_start = time.perf_counter()
        html_doc, _total_dur = compile_plan_to_html(
            plan,
            design,
            audio_timeline=audio_timeline,
            caption_style=resolved_cap,
            caption_ir=shared_cap_ir,
            meta_out_path=bdir / "scene_frame_metadata.json",
            semantic_out_path=bdir / "semantic_schedule.json",
        )
        semantic_schedule = json.loads((bdir / "semantic_schedule.json").read_text(encoding="utf-8"))["checkpoints"]
        semantic_evidence_path = bdir / "semantic_evidence.json"
        (site_dir / "index.html").write_text(html_doc, encoding="utf-8")
        compile_s = time.perf_counter() - compile_start

        fps = prof.fps
        frames, samples = frame_budget(audio_timeline.total_duration, fps)
        ffmpeg_bin = find_ffmpeg()
        enc_name, codec_flags = _pick_encoder()
        if enc_name == "h264_nvenc" and not video_only:
            # Draft speed vs production clarity; keep explicit user overrides.
            preset = os.environ.get("STUDIO_NVENC_PRESET", "p1" if fps<=30 else "p2")
            cq = int(os.environ.get("STUDIO_HF_NVENC_CQ", "26" if fps<=30 else "22"))
            if preset not in {f"p{i}" for i in range(1,8)} or not 0<=cq<=51:
                raise ValueError("NVENC preset must be p1..p7 and CQ must be 0..51")
            codec_flags = ["-c:v","h264_nvenc","-preset",preset,"-rc","vbr","-cq",str(cq),
                           "-spatial-aq","1","-b:v","0","-pix_fmt","yuv420p","-profile:v","high"]
        if video_only:
            # Hybrid segment path: skip redundant SFX/BGM/loudnorm/AAC encode (concat + master_video handles audio)
            seg_v_flags = (
                ["-c:v", "h264_nvenc", "-preset", "p1", "-rc", "vbr", "-cq", "18", "-b:v", "0", "-pix_fmt", "yuv420p"]
                if enc_name == "h264_nvenc"
                else ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "12", "-pix_fmt", "yuv420p"]
            )
            codec_flags = seg_v_flags
            ff_cmd = [
                ffmpeg_bin,
                "-y",
                "-f", "image2pipe",
                "-vcodec", "mjpeg",
                "-framerate", str(fps),
                "-i", "-",
                "-an",
                *codec_flags,
                "-fps_mode", "cfr",
                str(out_mp4),
            ]
        else:
            from studio.audio.demo_signals import apply_plan_audio_demos
            voice_wav_use = apply_plan_audio_demos(plan, audio_timeline, bdir)
            # The music fades within the actual lesson, not in a discarded tail.
            bgm_wav = generate_ambient_bgm(bdir / "bgm.wav", duration=samples / 48000,
                                           tail_padding_s=0.0)
            if progress is not None:
                progress("mix", 0, 0)
            master_audio = prepare_synchronized_audio(
                ffmpeg_bin, voice_wav_use, bgm_wav, bdir / "master_audio.wav",
                samples=samples, speech_focus=plan.strategy == "k12_capability_lesson",
            )
            # Read every submitted image; -shortest/-t can close the pipe early.
            # Audio is already mixed, limited and aligned to the same frame clock.
            ff_cmd = [
                ffmpeg_bin, "-y", "-f", "image2pipe", "-vcodec", "mjpeg",
                "-framerate", str(fps), "-i", "-", "-i", str(master_audio),
                "-map", "0:v:0", "-map", "1:a:0", *codec_flags,
                "-fps_mode", "cfr", "-c:a", "aac", "-ar", "48000",
                "-b:a", "192k", "-movflags", "+faststart", str(out_mp4),
            ]

        check_cancelled()
        server, port = _start_loopback_server(site_dir)
        try:
            captured_frames, total_frames, layout_issues, enc_name, codec_flags, attempts = _encode_with_retry(
                port=port, prof=prof, audio_timeline=audio_timeline, ff_cmd=ff_cmd,
                out_mp4=out_mp4, bdir=bdir, semantic_schedule=semantic_schedule,
                semantic_evidence_path=semantic_evidence_path, cancel_event=cancel_event,
                enc_name=enc_name, codec_flags=codec_flags, video_only=video_only,
                progress=progress, check_cancelled=check_cancelled,
            )
        finally:
            server.shutdown()
            server.server_close()

        check_cancelled()
        dt = time.perf_counter() - t0
        from studio.longform import _probe_duration
        from studio.provenance import build_and_write_manifest

        dur = _probe_duration(out_mp4)
        rep_obj = None
        rev_md_p = bdir / "REVIEW.md"
        if not video_only:
            if progress is not None:
                progress("qa", 0, 0)
            from studio.qa.engine import audit_educational_quality

            sheet_p = bdir / f"{slug}_sheet.png"
            rep_obj = audit_educational_quality(
                topic=plan.topic,
                title=plan.title,
                plan=plan,
                format_name=format_name,
                backend=self.name,
                video_path=out_mp4,
                contact_sheet_out=sheet_p,
                look_name=resolved_look,
                timeline=audio_timeline,
                caption_ir=shared_cap_ir,
                caption_ir_path=cap_ir_file if cap_ir_file.exists() else None,
                srt_path=bdir / f"{slug}.srt" if (bdir / f"{slug}.srt").exists() else None,
                renderer_meta_path=bdir / "scene_frame_metadata.json",
                target_duration_s=plan.target_duration_s if plan.strategy == "k12_capability_lesson" else None,
                strict_pacing=plan.strategy == "k12_capability_lesson",
                strict_motion=plan.strategy == "k12_capability_lesson",
                renderer_layout_issues=layout_issues,
                semantic_schedule=semantic_schedule,
                semantic_evidence=json.loads(semantic_evidence_path.read_text(encoding="utf-8")),
            )
            rev_lines = [
                f"# QA Review — {plan.title or plan.topic}",
                f"- Overall Score: {rep_obj.overall_score}/100 ({rep_obj.production_state})",
                f"- Approved: {rep_obj.approved}",
                "",
                "## Notes",
            ] + [f"- [{n.severity}] {n.category}: {n.finding}" for n in rep_obj.notes]
            rev_lines += ["", "## Category results"] + [f"- {k}: {v}" for k, v in rep_obj.category_statuses.items()]
            rev_lines += ["", "## Metrics"] + [f"- {m}" for m in rep_obj.metrics]
            rev_md_p.write_text("\n".join(rev_lines), encoding="utf-8")
            evidence_p = bdir / "REVIEW.json"
            atomic_json(evidence_p, rep_obj.model_dump(mode="json"))
            from studio.provenance import sha256_file, sha256_json

            config = {"tts_engine": tts_engine, "voice": voice, "rate": rate, "qa_evidence_sha256": sha256_file(evidence_p)}
            config["semantic_schedule_sha256"] = sha256_file(bdir / "semantic_schedule.json")
            config["semantic_evidence_sha256"] = sha256_file(semantic_evidence_path)
            draft_p = bdir / "reviewed_lesson.json"
            if draft_p.exists():
                draft = json.loads(draft_p.read_text(encoding="utf-8"))
                if draft.get("plan_sha256") != sha256_json(plan.model_dump(mode="json")):
                    raise ValueError("Rendered plan differs from the reviewed lesson draft.")
                config["reviewed_lesson_sha256"] = sha256_file(draft_p)
                if draft.get("publication"):
                    atomic_json(bdir / "PUBLICATION.json", draft["publication"])
                    config["publication_sha256"] = sha256_file(bdir / "PUBLICATION.json")
            check_cancelled()
            build_and_write_manifest(
                slug=slug,
                topic=plan.topic,
                title=plan.title,
                mp4_path=out_mp4,
                plan=plan,
                backend=self.name,
                format_name=format_name,
                look_name=resolved_look,
                caption_style=resolved_cap,
                build_dir=bdir,
                audio_timeline=audio_timeline,
                timeline_path=(bdir / "timeline.json") if (bdir / "timeline.json").exists() else None,
                caption_ir_path=cap_ir_file if cap_ir_file.exists() else None,
                review_report=rep_obj,
                review_path=rev_md_p if rev_md_p.exists() else None,
                renderer_config=config,
                provider_provenance=list(plan.instructional_provenance),
                telemetry_summary={
                    "render_time_s": round(dt, 3),
                    "captured_frames": captured_frames,
                    "audio_and_asset_prep_s": round(audio_assets_s,3),
                    "compile_s": round(compile_s,3),
                    "encoder": enc_name,
                    "encoder_attempt_count": len(attempts),
                    "encoder_flags": codec_flags,
                    "fps": fps,
                    "total_frames": total_frames,
                    "planned_frames": frames,
                    "master_audio_samples": samples if not video_only else None,
                },
            )
        return BackendRenderResult(
            backend=self.name,
            video_path=out_mp4,
            duration_s=dur,
            render_time_s=round(dt, 3),
            peak_rss_mb=_current_process_rss_mb(),
            file_size_bytes=out_mp4.stat().st_size if out_mp4.exists() else 0,
            width=prof.pixel_width,
            height=prof.pixel_height,
            fps=fps,
            audio_sample_rate=48000,
            layout_issues=layout_issues,
            notes=f"Rendered via modular HyperFrames CDP single-pass {enc_name} ({captured_frames}/{total_frames} unique frames captured).",
        )

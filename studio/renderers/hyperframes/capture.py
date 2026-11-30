"""Deterministic static-skipping Chromium frame capture loop for HyperFrames."""

from __future__ import annotations

import base64
import json
import errno
import sys
import os
import subprocess
import time
import tempfile
import threading
from contextlib import ExitStack
from typing import Any, Callable
from pathlib import Path

from studio.audio.tts import AudioTimeline
from studio.audio.master import frame_budget
from studio.config import FormatProfile
from studio.education.workspace_store import atomic_json
from studio.renderers.hyperframes.semantic_timeline import schedule_frames
from studio.renderers.hyperframes.browser import close_process, close_warm_browser, _CDPClient, browser_lease


def _validated_step_length(value: Any, max_run: int, frame: int) -> int:
    """Reject corrupt browser responses instead of silently duplicating frames."""
    if (not isinstance(value, dict) or type(value.get("changed")) is not bool
            or type(value.get("runLen")) is not int
            or not 1 <= value["runLen"] <= max_run
            or not isinstance(value.get("issues", []), list)):
        raise RuntimeError(f"Invalid browser step result at frame {frame}.")
    return value["runLen"]


class EncoderFailure(RuntimeError):
    """Encoder exited or closed its input before the expected frame sequence finished."""

    def __init__(self, returncode: int | None, stderr: str, *, frame: int):
        self.returncode = returncode
        self.stderr = stderr
        self.frame = frame
        super().__init__(f"FFmpeg failed at frame {frame} (exit {returncode}): {stderr}")


def _encoder_failure(proc: subprocess.Popen, log: Any, frame: int) -> EncoderFailure:
    # A closed pipe often precedes the final exit status by a few milliseconds.
    try:
        proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        pass
    log.seek(0, 2)
    log.seek(max(0, log.tell() - 16384))
    return EncoderFailure(proc.poll(), log.read().decode("utf-8", errors="replace"), frame=frame)


class _PipeWatchdog:
    """Bound blocking writes on Windows and POSIX without spawning per-frame threads."""

    def __init__(self, proc: subprocess.Popen, cancel_event: Any, timeout: float = 60.0):
        self.proc = proc
        self.cancel_event = cancel_event
        self.timeout = timeout
        self.deadline: float | None = None
        self.timed_out = False
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._watch, name="hf-encoder-watchdog", daemon=True)
        self.thread.start()

    def _watch(self) -> None:
        while not self.stopped.wait(.1):
            deadline = self.deadline
            if deadline is None:
                continue
            cancelled = self.cancel_event is not None and self.cancel_event.is_set()
            if cancelled or time.monotonic() >= deadline:
                self.timed_out = not cancelled
                try:
                    if self.proc.poll() is None:
                        self.proc.kill()
                except OSError:
                    pass
                return

    def write(self, data: bytes) -> None:
        self.deadline = time.monotonic() + self.timeout
        try:
            if self.proc.stdin is None:
                raise BrokenPipeError("Encoder pipe unavailable")
            self.proc.stdin.write(data)
        finally:
            self.deadline = None

    def finish_input(self) -> None:
        self.deadline = time.monotonic() + self.timeout
        try:
            if self.proc.stdin is not None:
                self.proc.stdin.close()
        finally:
            self.deadline = None

    def close(self) -> None:
        self.stopped.set()
        self.thread.join(timeout=2)


def capture_frames_to_ffmpeg(
    *,
    port: int,
    prof: FormatProfile,
    audio_timeline: AudioTimeline,
    ff_cmd: list[str],
    tmp_profile: Path,
    cancel_event: Any | None = None,
    semantic_schedule: list[dict[str, Any]] | None = None,
    semantic_evidence_path: Path | None = None,
    force_cold: bool = False,
    progress: Callable[[str, int, int], None] | None = None,
) -> tuple[int, int, list[str]]:
    """Run deterministic __HF_STEP capture over CDP, piping JPEG frames directly into FFmpeg."""
    fps = prof.fps
    total_frames, _ = frame_budget(audio_timeline.total_duration, fps)
    layout_issues: list[str] = []
    semantic_frames = schedule_frames(semantic_schedule or [], fps, total_frames)
    observations: list[dict[str, Any]] = []
    lease = ExitStack()
    cdp: _CDPClient | None = None
    ff_proc: subprocess.Popen[bytes] | None = None
    captured_frames = 0
    ff_log = None
    watchdog: _PipeWatchdog | None = None

    try:
        url = f"http://127.0.0.1:{port}/index.html"

        def _open_ready_cdp(profile_dir: Path, *, use_warm: bool) -> _CDPClient:
            page_ws = lease.enter_context(browser_lease(
                url, prof.pixel_width, prof.pixel_height, profile_dir,
                force_cold=not use_warm,
            ))
            client = _CDPClient(page_ws)
            try:
                client.call("Fetch.enable", {"patterns": [{"urlPattern": "*"}]})
                client.call(
                    "Emulation.setDeviceMetricsOverride",
                    {
                        "width": prof.pixel_width,
                        "height": prof.pixel_height,
                        "deviceScaleFactor": 1,
                        "mobile": False,
                    },
                )
                client.call("Page.enable")
                client.call("Page.navigate", {"url": url})
                deadline = time.perf_counter() + 30.0
                while time.perf_counter() < deadline:
                    if cancel_event is not None and cancel_event.is_set():
                        raise RuntimeError("Render cancelled during browser startup.")
                    chk = client.call(
                        "Runtime.evaluate",
                        {
                            "expression": "document.readyState === 'complete' && typeof window.__HF_STEP_BATCH === 'function' && (!document.fonts || document.fonts.status === 'loaded')",
                            "returnByValue": True,
                        },
                    )
                    if bool(chk.get("result", {}).get("value")):
                        return client
                    time.sleep(0.02)
                raise RuntimeError("HyperFrames runtime did not become ready.")
            except BaseException:
                client.close()
                raise

        use_warm = not force_cold and os.environ.get("STUDIO_CHROME_WARM", "0") == "1"
        try:
            cdp = _open_ready_cdp(tmp_profile, use_warm=use_warm)
        except (RuntimeError, TimeoutError, OSError) as exc:
            if not use_warm or (cancel_event is not None and cancel_event.is_set()):
                raise
            print("      ! Warm Chromium tab timed out; retrying with isolated cold browser")
            lease.__exit__(*sys.exc_info())
            lease = ExitStack()
            close_warm_browser()
            cold_dir = tmp_profile / "cold_retry"
            cold_dir.mkdir(parents=True, exist_ok=True)
            cdp = _open_ready_cdp(cold_dir, use_warm=False)

        # A pipe for stderr can fill while frames are still being written. Use a disk-backed log.
        ff_log = tempfile.TemporaryFile()
        ff_proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=ff_log)
        watchdog = _PipeWatchdog(ff_proc, cancel_event)
        audit_sorted = sorted(set(int(round(0.5 * (sb.start_time + sb.end_time) * fps)) for sb in audio_timeline.beats) | set(semantic_frames))
        audit_ptr = 0
        seen_issues: set[str] = set()
        last_jpeg: bytes | None = None

        f_idx = 0
        last_update = 0.0
        if progress is not None:
            progress("capture", 0, total_frames)
        while f_idx < total_frames:
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("Render cancelled cooperatively by user.")
            while audit_ptr < len(audit_sorted) and audit_sorted[audit_ptr] < f_idx:
                audit_ptr += 1
            next_audit = audit_sorted[audit_ptr] if audit_ptr < len(audit_sorted) else -1
            future_ptr = audit_ptr + (1 if next_audit == f_idx else 0)
            next_stop = audit_sorted[future_ptr] if future_ptr < len(audit_sorted) else total_frames
            max_run = min(240, total_frames - f_idx, max(1, next_stop - f_idx))
            step = cdp.call(
                "Runtime.evaluate",
                {
                    "expression": f"window.__HF_STEP_BATCH({f_idx}, {max_run}, {fps}, {next_audit})",
                    "returnByValue": True,
                },
            )
            val = step.get("result", {}).get("value")
            run_len = _validated_step_length(val, max_run, f_idx)
            for v in val.get("issues") or []:
                if v not in seen_issues:
                    seen_issues.add(v)
                    layout_issues.append(str(v))
            if f_idx in semantic_frames:
                # Read the same DOM used for this exact output frame. Force a
                # screenshot even if the static-skip signature has not changed.
                checks = semantic_frames[f_idx]
                ids = list(dict.fromkeys(cp["object_id"] for cp in checks))
                snap = cdp.call("Runtime.evaluate", {"expression": "window.__HF_SEMANTIC_SNAPSHOT(" + json.dumps(ids) + ")", "returnByValue": True})
                observed = snap.get("result", {}).get("value")
                if not isinstance(observed, dict):
                    raise RuntimeError("Invalid semantic DOM snapshot")
                for cp in checks:
                    observations.append({**cp, "frame": f_idx, "time_s": f_idx / fps, "observed": observed.get(cp["object_id"])})
            if bool(val.get("changed", True)) or last_jpeg is None or f_idx in semantic_frames:
                shot = cdp.call("Page.captureScreenshot", {"format": "jpeg", "quality": 92})
                last_jpeg = base64.b64decode(shot["data"])
                captured_frames += 1
            if ff_proc.stdin is None or last_jpeg is None:
                raise RuntimeError("Frame pipe or screenshot is unavailable.")
            # Bounded chunks avoid a potentially huge 240-frame allocation,
            # without turning static-frame skipping into one write per frame.
            chunk_size = max(1, min(16, (4 * 1024 * 1024) // max(1, len(last_jpeg))))
            for offset in range(0, run_len, chunk_size):
                if cancel_event is not None and cancel_event.is_set():
                    raise RuntimeError("Render cancelled cooperatively by user.")
                try:
                    watchdog.write(last_jpeg * min(chunk_size, run_len - offset))
                except OSError as exc:
                    if isinstance(exc, BrokenPipeError) or exc.errno == errno.EPIPE or ff_proc.poll() is not None:
                        failure = _encoder_failure(ff_proc, ff_log, f_idx + offset)
                        if watchdog.timed_out:
                            failure = EncoderFailure(failure.returncode, "Encoder pipe write timed out. " + failure.stderr, frame=failure.frame)
                        raise failure from exc
                    raise
            f_idx += run_len
            now = time.monotonic()
            if progress is not None and (now - last_update >= 1 or f_idx == total_frames):
                progress("capture", f_idx, total_frames)
                last_update = now

        if progress is not None:
            progress("finalize", total_frames, total_frames)
        if ff_proc.stdin:
            try:
                watchdog.finish_input()
            except BrokenPipeError as exc:
                raise _encoder_failure(ff_proc, ff_log, f_idx) from exc
        deadline = time.monotonic() + 180.0
        while ff_proc.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("Render cancelled during encoding finalization.")
            if time.monotonic() >= deadline:
                raise TimeoutError("FFmpeg did not finish within 180 seconds.")
            time.sleep(0.1)
        if ff_proc.returncode != 0:
            raise _encoder_failure(ff_proc, ff_log, f_idx)
    finally:
        if cdp is not None:
            try:
                cdp.close()
            except Exception:
                pass
        try:
            if watchdog is not None:
                watchdog.close()
            if ff_proc is not None:
                close_process(ff_proc, timeout=3.0)
        finally:
            try:
                # Pass the active exception to the lease so a faulty warm browser is retired.
                lease.__exit__(*sys.exc_info())
            finally:
                if ff_log is not None:
                    ff_log.close()

    if semantic_evidence_path is not None:
        atomic_json(semantic_evidence_path, {"schema": 1, "fps": fps, "observations": observations})
    return captured_frames, total_frames, layout_issues

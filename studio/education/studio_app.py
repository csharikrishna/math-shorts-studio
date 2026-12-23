"""Loopback-only shared Studio workspace (K-12 reviewed lessons and V6 Engineering Math / AI-ML).

Intentionally retained under ``studio.education`` to avoid churn across ``studio.pipeline``,
``workspace_ui/``, and test monkeypatching targets.
"""
from __future__ import annotations

import json
import logging
import re
import shutil
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from studio.advanced.registry import CapabilityNotFound
from studio.education.capabilities import MATH_CAPABILITIES
from studio.education.worked_inputs import input_contract
from studio.education.objective_variants import VARIANTS
from studio.education.planner import UnsupportedTopicError
from studio.education.profiles import CBSE_MATH_INDEX, LessonRequest
from studio.education.reviewed_lesson import build_reviewed_draft, read_render_draft
from studio.education.workspace_store import DraftStore, atomic_json
from studio.providers import get_provider
from studio.paths import output_dir as _default_output_dir, studio_jobs_json_path
from studio.provenance import sha256_file
from studio.renderers import get_backend

_LOG = logging.getLogger(__name__)
_JOBS: dict[str, dict[str, Any]] = {}
_CANCEL_EVENTS: dict[str, threading.Event] = {}
_JOBS_LOCK = threading.Lock()
_JOB_STORE_ERROR: str | None = None
_RENDER_SEMAPHORE = threading.BoundedSemaphore(1)
_PREVIEW_SEMAPHORE = threading.BoundedSemaphore(1)
OUTPUT_DIR = _default_output_dir()
JOBS_STORE_PATH = studio_jobs_json_path()
MAX_ACTIVE_JOBS = 3
MAX_REQUEST_BYTES = 64 * 1024
_ACTIVE = {"queued", "rendering", "planning"}
_RETRYABLE = {"failed", "cancelled", "interrupted_recoverable"}


class _UnavailableProvider:
    name = "gemini"
    free_only = True

    def generate_structured(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("Free provider could not be initialized; using offline direction.")


def _draft_store() -> DraftStore:
    return DraftStore(JOBS_STORE_PATH.parent / "lesson_drafts")


def _persist_jobs_locked() -> None:
    if _JOB_STORE_ERROR is not None:
        raise OSError(_JOB_STORE_ERROR)
    atomic_json(JOBS_STORE_PATH, _JOBS)


def _load_persisted_jobs() -> None:
    global _JOB_STORE_ERROR
    if not JOBS_STORE_PATH.exists():
        return
    try:
        raw = json.loads(JOBS_STORE_PATH.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("Expected a job dictionary")
        restored = {}
        for jid, data in raw.items():
            if not isinstance(data, dict) or data.get("job_id") != jid:
                raise ValueError(f"Invalid persisted job entry: {jid}")
            if data.get("status") in _ACTIVE:
                data["status"] = "interrupted_recoverable"
                data["progress"] = "Production interrupted. Retry from the saved draft."
            restored[jid] = data
        with _JOBS_LOCK:
            for jid, data in restored.items():
                _JOBS.setdefault(jid, data)
        _JOB_STORE_ERROR = None
    except (OSError, ValueError) as exc:
        # Preserve the original index; never overwrite it with an empty queue.
        _JOB_STORE_ERROR = "Job index could not be restored. Back up and repair studio_jobs.json, then restart."
        _LOG.error("%s Cause: %s", _JOB_STORE_ERROR, exc)


_load_persisted_jobs()


def _update_job_locked(job_id: str, **changes: Any) -> None:
    """Update and persist under the same lock; no published state on write failure."""
    old = dict(_JOBS[job_id])
    _JOBS[job_id].pop("persistence_error", None)
    _JOBS[job_id].update(changes)
    try:
        _persist_jobs_locked()
    except (OSError, ValueError, TypeError) as exc:
        _JOBS[job_id] = {**old, "persistence_error": str(exc)}
        raise


def _update_job(job_id: str, **changes: Any) -> None:
    with _JOBS_LOCK:
        _update_job_locked(job_id, **changes)


def _finish_job(job_id: str, cancel_ev: threading.Event, **result: Any) -> None:
    """Cancellation and publication compete under one lock, never both win."""
    with _JOBS_LOCK:
        if cancel_ev.is_set() or _JOBS[job_id].get("cancel_requested"):
            _update_job_locked(job_id, status="cancelled", progress="Cancelled; output not released.")
        else:
            _update_job_locked(job_id, status="completed", **result)


def list_output_library() -> list[dict[str, Any]]:
    """List completed artifacts; incomplete or unreadable manifests are not certified."""
    items: list[dict[str, Any]] = []
    if not OUTPUT_DIR.exists():
        return items
    with _JOBS_LOCK:
        jobs_by_path = {str(Path(j["video_path"]).resolve()): jid for jid, j in _JOBS.items()
                        if j.get("status") == "completed" and j.get("video_path")}
    candidates = []
    for mp4 in OUTPUT_DIR.rglob("*.mp4"):
        try:
            candidates.append((mp4.stat().st_mtime, mp4))
        except OSError:
            continue
    for _, mp4 in sorted(candidates, key=lambda x: x[0], reverse=True)[:60]:
        try:
            man = json.loads(mp4.with_suffix(".manifest.json").read_text(encoding="utf-8"))
            if not isinstance(man, dict):
                continue
            size = mp4.stat().st_size
            if size <= 0 or size != man.get("file_size_bytes"):
                continue
        except (OSError, ValueError):
            continue
        jid = jobs_by_path.get(str(mp4.resolve()))
        # A cancelled or failed job may have produced an MP4 and manifest before
        # its final evidence checks. Never advertise it as a released lesson.
        if mp4.parent.name.startswith("prod_") and not jid:
            continue
        items.append({
            "name": mp4.name, "path": str(mp4), "size_mb": round(size / 1048576, 2),
            "topic": man.get("topic") or mp4.stem,
            "production_state": man.get("production_state", "rendered"),
            "qa_score": man.get("qa_overall_score", 0),
            "certified": bool(man.get("production_certified", False)),
            "format": man.get("format_name", "widescreen_hd"),
            "theme": man.get("look_name", "light"),
            "media_url": f"/api/media/{jid}" if jid else None,
            "review_url": f"/api/artifacts/{jid}/review" if jid else None,
            "publication_url": f"/api/artifacts/{jid}/publication" if jid and (mp4.parent / "PUBLICATION.json").is_file() else None,
            "caption_urls": {ext: f"/api/artifacts/{jid}/{ext}" for ext in ("srt", "vtt")
                             if jid and mp4.with_name(mp4.stem.rsplit("_", 2)[0] + "." + ext).is_file()},
        })
    return items


def _read_any_draft(payload: dict[str, Any]) -> tuple[Any, Any]:
    """K-12 reviewed drafts and advanced (engineering / AI-ML) drafts share one job queue."""
    from studio.advanced.workspace import is_advanced, read_advanced_draft

    return read_advanced_draft(payload) if is_advanced(payload) else read_render_draft(payload)


def _run_render_job(job_id: str, draft_id: str, cancel_ev: threading.Event) -> None:
    acquired = False
    try:
        while not cancel_ev.is_set():
            if _RENDER_SEMAPHORE.acquire(timeout=0.1):
                acquired = True
                break
        if not acquired:
            _update_job(job_id, status="cancelled", progress="Cancelled before rendering.")
            return
        if acquired:
            if cancel_ev.is_set():
                _update_job(job_id, status="cancelled", progress="Cancelled before rendering.")
                return
            payload = _draft_store().get(draft_id)
            req, plan = _read_any_draft(payload)
            with _JOBS_LOCK:
                if cancel_ev.is_set() or _JOBS[job_id].get("cancel_requested"):
                    _update_job_locked(job_id, status="cancelled", progress="Cancelled before rendering.")
                    return
                _update_job_locked(job_id, status="rendering", progress="Rendering the reviewed lesson; no replanning.")
            slug = re.sub(r"[^a-z0-9]+", "_", plan.topic.lower()).strip("_")[:32] or "lesson"
            stem = f"k12_c{req.grade}_{slug}" if req.grade is not None else f"adv_{slug}"
            prod_dir = OUTPUT_DIR / f"prod_{job_id}"
            prod_dir.mkdir(parents=True, exist_ok=False)
            bdir = JOBS_STORE_PATH.parent / f"prod_{job_id}_{stem}"
            bdir.mkdir(parents=True, exist_ok=False)
            out_mp4 = prod_dir / f"{stem}_{req.format_name}.mp4"
            # The entire snapshot, including every objective's verified examples, travels with the result.
            atomic_json(bdir / "reviewed_lesson.json", payload)
            atomic_json(bdir / "plan.json", payload["plan"])
            atomic_json(bdir / "instructional_plan.json", {"modules": payload["modules"]})
            capture_started = 0.0

            def report_progress(stage: str, current: int, total: int) -> None:
                nonlocal capture_started
                now = time.monotonic()
                labels = {
                    "audio": "Preparing narration and assets",
                    "compile": "Compiling timed lesson",
                    "mix": "Mixing and mastering synchronized audio",
                    "capture": "Capturing and encoding frames",
                    "finalize": "Finalizing video and audio",
                    "retry": "Encoder interrupted; retrying once",
                    "qa": "Checking video quality and evidence",
                }
                eta = None
                if stage == "capture":
                    if current == 0:
                        capture_started = now
                    elif capture_started and current < total and now - capture_started >= 3:
                        eta = round((now - capture_started) * (total - current) / current)
                with _JOBS_LOCK:
                    job = _JOBS[job_id]
                    if job.get("status") == "rendering" and not cancel_ev.is_set():
                        # Live telemetry is ephemeral; do not fsync on every frame.
                        job.update(progress=labels[stage], stage=stage,
                                   frames_done=current, frames_total=total, capture_eta_s=eta)

            result = get_backend("hyperframes").render(
                plan, slug=stem, format_name=req.format_name, look_name=req.theme,
                out_path=out_mp4, build_dir=bdir, tts_engine="kokoro",
                allow_edge_fallback=False, cancel_event=cancel_ev, progress=report_progress,
            )
            if cancel_ev.is_set():
                _update_job(job_id, status="cancelled", progress="Cancelled; output not released.")
                return
            man_p = out_mp4.with_suffix(".manifest.json")
            man = json.loads(man_p.read_text(encoding="utf-8"))
            if man.get("git_commit_sha") != payload["source_commit"] or man.get("working_tree_fingerprint") != payload["source_tree"]:
                raise ValueError("Application revision changed during production; generate a new preview.")
            if man.get("video_plan_sha256") != payload["plan_sha256"]:
                raise ValueError("Rendered plan hash differs from reviewed draft.")
            if man.get("final_mp4_sha256") != sha256_file(out_mp4):
                raise ValueError("Rendered output does not match its manifest.")
            if man.get("renderer_config", {}).get("reviewed_lesson_sha256") != draft_id:
                raise ValueError("Production manifest does not bind the reviewed lesson.")
            checks = {"REVIEW.json": man.get("renderer_config", {}).get("qa_evidence_sha256"),
                      "caption_ir.json": man.get("caption_ir_sha256"), "REVIEW.md": man.get("qa_report_sha256"),
                      "semantic_schedule.json": man.get("renderer_config", {}).get("semantic_schedule_sha256"),
                      "semantic_evidence.json": man.get("renderer_config", {}).get("semantic_evidence_sha256")}
            if payload.get("publication"):
                checks["PUBLICATION.json"] = man.get("renderer_config", {}).get("publication_sha256")
            for name, expected in checks.items():
                src = bdir / name
                if not expected or not src.is_file() or sha256_file(src) != expected:
                    raise ValueError(f"Production evidence failed integrity verification: {name}")
            # Export immutable lesson material and QA alongside the video, without exposing arbitrary paths.
            for name in ("reviewed_lesson.json", "plan.json", "instructional_plan.json",
                         "caption_ir.json", "REVIEW.md", "REVIEW.json", "semantic_schedule.json", "semantic_evidence.json",
                         *(("PUBLICATION.json",) if payload.get("publication") else ())):
                src = bdir / name
                if not src.is_file():
                    raise ValueError(f"Required production artifact missing: {name}")
                shutil.copyfile(src, prod_dir / name)
            for src in (*bdir.glob("*.srt"), *bdir.glob("*.vtt")):
                if src.is_file():
                    shutil.copyfile(src, prod_dir / src.name)
            if cancel_ev.is_set():
                _update_job(job_id, status="cancelled", progress="Cancelled; output not released.")
                return
            _finish_job(job_id, cancel_ev, stage="completed", capture_eta_s=None,
                        progress=f"Rendered: {man.get('production_state', 'rendered')}.",
                        video_path=str(result.video_path), manifest_path=str(man_p),
                        production_state=man.get("production_state", "rendered"),
                        qa_overall_score=man.get("qa_overall_score", 0), duration_s=result.duration_s)
    except Exception as exc:
        try:
            _update_job(job_id, status="cancelled" if cancel_ev.is_set() else "failed",
                        progress="Production stopped.", error=str(exc))
        except (OSError, ValueError, TypeError):
            # A dead worker must not remain active in memory and prevent retry.
            # Do not advertise any artifact that could not be durably published.
            with _JOBS_LOCK:
                job = _JOBS[job_id]
                job.update(status="interrupted_recoverable",
                           progress="Could not save final job state. Retry the saved draft.")
                job.pop("video_path", None)
                job.pop("manifest_path", None)
            _LOG.exception("Could not persist terminal state for job %s", job_id)
    finally:
        if acquired:
            _RENDER_SEMAPHORE.release()
        with _JOBS_LOCK:
            _CANCEL_EVENTS.pop(job_id, None)


def _enqueue(draft_id: str, *, retry_of: str | None = None) -> dict[str, Any]:
    payload = _draft_store().get(draft_id)
    req, _ = _read_any_draft(payload)
    jid = uuid.uuid4().hex
    cancel_ev = threading.Event()
    with _JOBS_LOCK:
        # Concurrent submissions of the same frozen draft share the active job.
        # Completed jobs may be deliberately rendered again.
        for existing_id, existing in _JOBS.items():
            if (existing_id in _CANCEL_EVENTS and existing.get("draft_id") == draft_id
                    and existing.get("status") in _ACTIVE and not existing.get("cancel_requested")):
                return {"job_id": existing_id, "status": existing["status"], "draft_id": draft_id, "deduplicated": True}
        if len(_CANCEL_EVENTS) >= MAX_ACTIVE_JOBS:
            raise RuntimeError("Production queue is full. Wait for or cancel an existing job.")
        entry = {"job_id": jid, "draft_id": draft_id, "status": "queued", "progress": "Queued",
                 "topic": req.topic, "grade": req.grade, "seed": payload["seed"],
                 "plan_sha256": payload["plan_sha256"], "cancel_requested": False, "retry_of": retry_of}
        _JOBS[jid] = entry
        _CANCEL_EVENTS[jid] = cancel_ev
        try:
            _persist_jobs_locked()
        except Exception:
            _JOBS.pop(jid, None)
            _CANCEL_EVENTS.pop(jid, None)
            raise
    thread = threading.Thread(target=_run_render_job, args=(jid, draft_id, cancel_ev), daemon=True)
    try:
        thread.start()
    except RuntimeError:
        try:
            _update_job(jid, status="failed", error="Could not start production worker.")
        finally:
            with _JOBS_LOCK:
                _CANCEL_EVENTS.pop(jid, None)
        raise
    return {"job_id": jid, "status": "queued", "draft_id": draft_id}


def _media_path(job_id: str) -> Path:
    with _JOBS_LOCK:
        job = dict(_JOBS.get(job_id, {}))
    if job.get("status") != "completed" or not job.get("video_path"):
        raise FileNotFoundError("Completed video not found.")
    path = Path(job["video_path"]).resolve()
    if not path.is_relative_to(OUTPUT_DIR.resolve()) or path.suffix.lower() != ".mp4" or not path.is_file():
        raise FileNotFoundError("Completed video not found.")
    return path


_UI_DIR = Path(__file__).resolve().parent / "workspace_ui"
STUDIO_HTML = (_UI_DIR / "index.html").read_text(encoding="utf-8")
_UI_ASSETS = {
    "/assets/studio.css": ("studio.css", "text/css; charset=utf-8"),
    "/assets/studio.js": ("studio.js", "application/javascript; charset=utf-8"),
}


def _artifact_path(job_id: str, kind: str) -> Path:
    video = _media_path(job_id)
    if kind == "review":
        candidate = video.parent / "REVIEW.json"
    elif kind == "publication":
        candidate = video.parent / "PUBLICATION.json"
    elif kind in ("srt", "vtt"):
        candidate = video.with_name(video.stem.rsplit("_", 2)[0] + "." + kind)
    else:
        raise FileNotFoundError("Unknown artifact.")
    if (not candidate.resolve().is_relative_to(video.parent.resolve())
            or not candidate.is_file() or candidate.stat().st_size > 8 * 1024 * 1024):
        raise FileNotFoundError("Completed artifact not found.")
    if kind in ("review", "publication"):
        manifest = json.loads(video.with_suffix(".manifest.json").read_text(encoding="utf-8"))
        hash_key = "qa_evidence_sha256" if kind == "review" else "publication_sha256"
        if sha256_file(candidate) != manifest.get("renderer_config", {}).get(hash_key):
            raise ValueError("Artifact does not match manifest.")
    return candidate


def _parse_lesson_request(body: dict[str, Any]) -> tuple[LessonRequest, int]:
    if not isinstance(body, dict):
        raise ValueError("Expected a JSON object.")
    seed = body.get("seed", 42)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("Seed must be an integer.")
    data = {k: v for k, v in body.items() if k not in ("seed", "topics", "worked_inputs", "objective_variants")}
    unknown=set(data)-set(LessonRequest.model_fields)
    if unknown:
        raise ValueError("Unknown lesson request fields: "+", ".join(sorted(unknown)))
    if "grade" in data and type(data["grade"]) is not int:
        raise ValueError("Grade must be an integer.")
    if "duration_minutes" in data and type(data["duration_minutes"]) not in (int,float):
        raise ValueError("Duration must be a number.")
    return LessonRequest.model_validate(data), seed


def create_studio_server(*, port: int = 8770, use_llm: bool = False) -> tuple[ThreadingHTTPServer, str]:
    """Start a local-only workspace. API clients must preview before rendering."""

    class _StudioHandler(BaseHTTPRequestHandler):
        def _send_json(self, obj: Any, status: int = 200) -> None:
            raw = json.dumps(obj, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            try:
                self.end_headers()
                self.wfile.write(raw)
            except (ConnectionError, OSError):
                return

        def _is_local(self) -> bool:
            expected = f"127.0.0.1:{self.server.server_address[1]}"
            host = self.headers.get("Host", "")
            return host == expected and self.headers.get("Origin", f"http://{expected}") == f"http://{expected}"

        def _body(self) -> dict[str, Any]:
            if self.headers.get_content_type() != "application/json":
                raise ValueError("Use application/json.")
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_REQUEST_BYTES:
                self.close_connection = True
                raise ValueError("Invalid or oversized request.")
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(body, dict):
                raise ValueError("Expected a JSON object.")
            return body

        def _send_video(self, job_id: str) -> None:
            try:
                p = _media_path(job_id)
                size = p.stat().st_size
                start, end = 0, size - 1
                range_h = self.headers.get("Range")
                if range_h:
                    m = re.fullmatch(r"bytes=(\d*)-(\d*)", range_h)
                    if not m or not (m[1] or m[2]):
                        raise ValueError("Unsupported range")
                    if m[1]:
                        start = int(m[1]); end = min(end, int(m[2])) if m[2] else end
                    else:
                        start = max(0, size - int(m[2]))
                    if start > end or start >= size:
                        raise ValueError("Range outside file")
            except FileNotFoundError:
                self.send_error(404); return
            except ValueError:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers(); return
            self.send_response(206 if range_h else 200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end-start+1))
            self.send_header("X-Content-Type-Options", "nosniff")
            if range_h:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            try:
                with p.open("rb") as stream:
                    stream.seek(start)
                    remain = end-start+1
                    while remain:
                        data = stream.read(min(remain, 65536))
                        if not data:
                            break
                        self.wfile.write(data)
                        remain -= len(data)
            except (ConnectionError, OSError):
                return

        def _send_artifact(self, job_id: str, kind: str) -> None:
            try:
                artifact = _artifact_path(job_id, kind)
                raw = artifact.read_bytes()
            except (OSError, ValueError, TypeError, AttributeError):
                self._send_json({"error": "Completed artifact not available"}, 404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8" if kind in ("review", "publication") else "text/plain; charset=utf-8")
            if kind in ("srt", "vtt"):
                self.send_header("Content-Disposition", f'attachment; filename="captions.{kind}"')
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if not self._is_local():
                self.close_connection = True
                self._send_json({"error": "Forbidden"}, 403); return
            path = urlparse(self.path).path
            if path == "/api/library":
                self._send_json({"items": list_output_library()}); return
            if path == "/api/capabilities":
                self._send_json({"capabilities": [{**c.model_dump(), "worked_input_contract": input_contract(c.capability_id), "objective_variants": list(VARIANTS.get(c.capability_id, ()))} for c in MATH_CAPABILITIES.values()]}); return
            if path in ("/api/advanced/capabilities", "/api/advanced/coverage"):
                from studio.advanced.workspace import catalog

                if path.endswith("coverage"):
                    from studio.advanced.curriculum import CURRICULUM
                    self._send_json({"curriculum": {d: {c: list(t) for c, t in cats.items()} for d, cats in CURRICULUM.items()}}); return
                dom = (parse_qs(urlparse(self.path).query).get("domain") or [None])[0]
                self._send_json({"capabilities": catalog(dom)}); return
            if path == "/api/curriculum":
                self._send_json({"entries": [v.model_dump() for v in CBSE_MATH_INDEX.values()]}); return
            if path == "/api/jobs":
                with _JOBS_LOCK:
                    jobs = [dict(j) for j in _JOBS.values()]
                self._send_json({"jobs": jobs, "storage_error": _JOB_STORE_ERROR}); return
            if path.startswith("/api/jobs/"):
                with _JOBS_LOCK:
                    job = dict(_JOBS.get(path.rsplit("/",1)[-1], {}))
                self._send_json(job or {"error":"Job not found"}, status=200 if job else 404); return
            if path.startswith("/api/media/"):
                self._send_video(path.rsplit("/",1)[-1]); return
            match = re.fullmatch(r"/api/artifacts/([0-9a-f]{32})/(review|publication|srt|vtt)", path)
            if match:
                self._send_artifact(*match.groups()); return
            if path in _UI_ASSETS:
                name, content_type = _UI_ASSETS[path]
                raw = (_UI_DIR / name).read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(raw)
                return
            if path in ("/", "/index.html"):
                raw = STUDIO_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; media-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
                self.end_headers()
                self.wfile.write(raw); return
            self.send_error(404)

        def do_POST(self) -> None:
            if not self._is_local():
                try:
                    cl = int(self.headers.get("Content-Length", "0"))
                    if 0 < cl <= MAX_REQUEST_BYTES:
                        self.rfile.read(cl)
                except (ValueError, OSError):
                    pass
                self.close_connection = True
                self._send_json({"error": "Forbidden"}, 403); return
            path = urlparse(self.path).path
            try:
                body = self._body()
                if path.startswith("/api/jobs/") and path.endswith("/cancel"):
                    if body:
                        raise ValueError("Cancel does not accept request fields.")
                    jid = path.split("/")[-2]
                    with _JOBS_LOCK:
                        ev = _CANCEL_EVENTS.get(jid)
                        if ev is None or _JOBS[jid].get("status") not in _ACTIVE:
                            self._send_json({"error":"No active job"}, 409); return
                        was_queued = _JOBS[jid].get("status") == "queued"
                        changes = {"cancel_requested": True,
                                   "progress": "Cancelled while queued." if was_queued else "Cancellation requested..."}
                        if was_queued:
                            changes["status"] = "cancelled"
                        _update_job_locked(jid, **changes)
                        ev.set()
                    self._send_json({"job_id":jid,"cancel_requested":True}); return
                if path.startswith("/api/jobs/") and path.endswith("/retry"):
                    if body:
                        raise ValueError("Retry does not accept request fields.")
                    jid = path.split("/")[-2]
                    with _JOBS_LOCK:
                        job = dict(_JOBS.get(jid, {}))
                    if job.get("status") not in _RETRYABLE or not job.get("draft_id"):
                        self._send_json({"error":"No retryable saved draft"},409); return
                    self._send_json(_enqueue(job["draft_id"], retry_of=jid), 202); return
                if path == "/api/jobs":
                    if set(body) != {"draft_id"}:
                        raise ValueError("Preview and review a lesson first; submit only its draft_id.")
                    self._send_json(_enqueue(body["draft_id"]), 202); return
                if path == "/api/advanced/generate":
                    if not _PREVIEW_SEMAPHORE.acquire(blocking=False):
                        self._send_json({"error":"Another preview is being generated."},429); return
                    try:
                        from studio.advanced.workspace import build_advanced_draft

                        prov = None
                        if use_llm:
                            try:
                                prov = get_provider("gemini")
                            except Exception:
                                prov = None
                        payload = build_advanced_draft(body, provider=prov)
                        draft_id = _draft_store().put(payload)
                    finally:
                        _PREVIEW_SEMAPHORE.release()
                    self._send_json({"supported": True, "draft_id": draft_id, **{k: payload[k] for k in (
                        "capability", "request", "verification", "scenes")}}); return
                if path in ("/api/generate", "/api/export-exercises"):
                    if not _PREVIEW_SEMAPHORE.acquire(blocking=False):
                        self._send_json({"error":"Another preview is being generated."},429); return
                    try:
                        req, seed = _parse_lesson_request(body)
                        prov = None
                        if use_llm:
                            try:
                                prov = get_provider("gemini")
                            except Exception:
                                prov = _UnavailableProvider()
                        payload = build_reviewed_draft(req, seed=seed, topics=body.get("topics"), provider=prov,
                                                         worked_inputs=body.get("worked_inputs"),
                                                         objective_variants=body.get("objective_variants"))
                        draft_id = _draft_store().put(payload)
                    finally:
                        _PREVIEW_SEMAPHORE.release()
                    if path == "/api/export-exercises":
                        ip=payload["instructional_plan"]
                        self._send_json({"worked_example":ip["worked_example"],"practice_question":ip["practice_question"],
                                         "modules":payload["modules"],"draft_id":draft_id})
                    else:
                        self._send_json({"supported":True,"draft_id":draft_id,**payload})
                    return
                self.send_error(404)
            except CapabilityNotFound as exc:
                self._send_json({"supported": False, "error": str(exc)}, 422)
            except UnsupportedTopicError as exc:
                self._send_json({"supported":False,"error":str(exc),"available_capabilities":exc.resolution.available_capability_ids},422)
            except FileNotFoundError:
                self._send_json({"error":"Saved draft not found. Generate a new preview."},404)
            except RuntimeError as exc:
                self._send_json({"error":str(exc)},409)
            except (ValueError, TypeError, KeyError) as exc:
                self._send_json({"error":str(exc)},400)
            except OSError as exc:
                self._send_json({"error":f"Local storage error: {exc}"},503)

        def log_message(self, format: str, *args: Any) -> None:
            return None

    srv = ThreadingHTTPServer(("127.0.0.1", int(port)), _StudioHandler)
    actual_port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, name=f"k12-studio-{actual_port}", daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{actual_port}/"

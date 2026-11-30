"""Loopback-only reviewed K-12 lesson workspace and bounded production jobs."""
from __future__ import annotations

import json
import re
import threading
import uuid
import shutil
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from studio.education.capabilities import MATH_CAPABILITIES
from studio.education.worked_inputs import input_contract
from studio.education.objective_variants import VARIANTS
from studio.education.planner import UnsupportedTopicError
from studio.education.profiles import CBSE_MATH_INDEX, LessonRequest
from studio.education.reviewed_lesson import build_reviewed_draft, read_render_draft
from studio.education.workspace_store import DraftStore, atomic_json
from studio.providers import get_provider
from studio.provenance import sha256_file
from studio.renderers import get_backend

_JOBS: dict[str, dict[str, Any]] = {}
_CANCEL_EVENTS: dict[str, threading.Event] = {}
_JOBS_LOCK = threading.Lock()
_RENDER_SEMAPHORE = threading.BoundedSemaphore(1)
_PREVIEW_SEMAPHORE = threading.BoundedSemaphore(1)
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OUTPUT_DIR = PROJECT_ROOT / "output"
JOBS_STORE_PATH = PROJECT_ROOT / "build" / "studio_jobs.json"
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
    atomic_json(JOBS_STORE_PATH, _JOBS)


def _load_persisted_jobs() -> None:
    if not JOBS_STORE_PATH.exists():
        return
    try:
        raw = json.loads(JOBS_STORE_PATH.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("Expected a job dictionary")
        with _JOBS_LOCK:
            for jid, data in raw.items():
                if not isinstance(data, dict):
                    continue
                if data.get("status") in _ACTIVE:
                    data["status"] = "interrupted_recoverable"
                    data["progress"] = "Production interrupted. Retry from the saved draft."
                _JOBS.setdefault(jid, data)
    except (OSError, ValueError) as exc:
        # Never silently discard a corrupt durable job index.
        import warnings
        warnings.warn(f"Could not restore studio jobs: {exc}", RuntimeWarning)


_load_persisted_jobs()


def _update_job_locked(job_id: str, **changes: Any) -> None:
    """Update and persist under the same lock; no published state on write failure."""
    old = dict(_JOBS[job_id])
    _JOBS[job_id].update(changes)
    try:
        _persist_jobs_locked()
    except OSError as exc:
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
        })
    return items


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
            req, plan = read_render_draft(payload)
            with _JOBS_LOCK:
                if cancel_ev.is_set() or _JOBS[job_id].get("cancel_requested"):
                    _update_job_locked(job_id, status="cancelled", progress="Cancelled before rendering.")
                    return
                _update_job_locked(job_id, status="rendering", progress="Rendering the reviewed lesson; no replanning.")
            slug = re.sub(r"[^a-z0-9]+", "_", plan.topic.lower()).strip("_")[:32] or "lesson"
            stem = f"k12_c{req.grade}_{slug}"
            prod_dir = OUTPUT_DIR / f"prod_{job_id}"
            prod_dir.mkdir(parents=True, exist_ok=False)
            bdir = JOBS_STORE_PATH.parent / f"prod_{job_id}_{stem}"
            bdir.mkdir(parents=True, exist_ok=False)
            out_mp4 = prod_dir / f"{stem}_{req.format_name}.mp4"
            # The entire snapshot, including every objective's verified examples, travels with the result.
            atomic_json(bdir / "reviewed_lesson.json", payload)
            atomic_json(bdir / "plan.json", payload["plan"])
            atomic_json(bdir / "instructional_plan.json", {"modules": payload["modules"]})
            result = get_backend("hyperframes").render(
                plan, slug=stem, format_name=req.format_name, look_name=req.theme,
                out_path=out_mp4, build_dir=bdir, tts_engine="kokoro",
                allow_edge_fallback=False, cancel_event=cancel_ev,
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
            for name, expected in checks.items():
                src = bdir / name
                if not expected or not src.is_file() or sha256_file(src) != expected:
                    raise ValueError(f"Production evidence failed integrity verification: {name}")
            # Export immutable lesson material and QA alongside the video, without exposing arbitrary paths.
            for name in ("reviewed_lesson.json", "plan.json", "instructional_plan.json",
                         "caption_ir.json", "REVIEW.md", "REVIEW.json", "semantic_schedule.json", "semantic_evidence.json"):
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
            _finish_job(job_id, cancel_ev, progress=f"Rendered: {man.get('production_state', 'rendered')}.",
                        video_path=str(result.video_path), manifest_path=str(man_p),
                        production_state=man.get("production_state", "rendered"),
                        qa_overall_score=man.get("qa_overall_score", 0), duration_s=result.duration_s)
    except Exception as exc:
        try:
            _update_job(job_id, status="cancelled" if cancel_ev.is_set() else "failed",
                        progress="Production stopped.", error=str(exc))
        except OSError:
            pass  # _update_job already records the persistence error for local inspection.
    finally:
        if acquired:
            _RENDER_SEMAPHORE.release()
        with _JOBS_LOCK:
            _CANCEL_EVENTS.pop(job_id, None)


def _enqueue(draft_id: str, *, retry_of: str | None = None) -> dict[str, Any]:
    payload = _draft_store().get(draft_id)
    req, _ = read_render_draft(payload)
    jid = uuid.uuid4().hex
    cancel_ev = threading.Event()
    with _JOBS_LOCK:
        # Concurrent submissions of the same frozen draft share the active job.
        # Completed jobs may be deliberately rendered again.
        for existing_id, existing in _JOBS.items():
            if existing.get("draft_id") == draft_id and existing.get("status") in _ACTIVE and not existing.get("cancel_requested"):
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


STUDIO_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Math Shorts Studio — K-12 Educational Studio</title>
<style>
  :root { --bg:#f8fafc; --panel:#ffffff; --ink:#0f172a; --muted:#475569; --accent:#2563eb; --border:#cbd5e1; }
  * { box-sizing:border-box; margin:0; padding:0; }
  body { font-family: system-ui, -apple-system, sans-serif; background:var(--bg); color:var(--ink); display:grid; grid-template-columns:360px 1fr 380px; height:100vh; overflow:hidden; }
  aside, main, section { overflow-y:auto; padding:18px; border-right:1px solid var(--border); }
  h1 { font-size:18px; margin-bottom:12px; }
  h2 { font-size:15px; margin:14px 0 8px; color:var(--accent); }
  label { display:block; font-size:12px; font-weight:600; color:var(--muted); margin:10px 0 4px; }
  input[type="checkbox"] { width:auto; margin-right:6px; }
  input, select, textarea { width:100%; padding:8px 10px; border:1px solid var(--border); border-radius:8px; font-size:13px; background:#fff; }
  button { margin-top:10px; padding:10px 14px; border:none; border-radius:8px; background:var(--accent); color:#fff; font-weight:600; cursor:pointer; width:100%; }
  button.secondary { background:#0f172a; }
  button.danger { background:#b91c1c; }
  .card { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:12px; margin-bottom:12px; }
  .badge { display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; background:#dbeafe; color:#1e40af; margin-right:6px; }
  button:disabled { opacity:.5; cursor:not-allowed; }
  video { width:100%; margin-top:8px; }
  @media(max-width:1000px) { body { display:block; height:auto; overflow:auto; } }
  pre { background:#f1f5f9; padding:10px; border-radius:8px; font-size:12px; white-space:pre-wrap; margin-top:6px; }
  .lib-item { padding:10px; border:1px solid var(--border); border-radius:8px; margin-bottom:8px; background:#fff; }
</style>
</head>
<body>
<aside>
  <h1>K-12 Lesson Creator</h1>
  <label>Class / Grade (1–12)</label>
  <select id="grade"></select>
  <label>Curriculum / Board</label>
  <select id="board">
    <option value="CBSE/NCERT">CBSE / NCERT (Seed Reference)</option>
    <option value="curriculum_neutral">Curriculum-Neutral</option>
  </select>
  <label>Supported Topic</label>
  <textarea id="topic" rows="3" maxlength="600">Adding fractions with different denominators</textarea><p style="font-size:12px;margin-top:5px">One supported objective per line, up to three. Allocate at least 90 seconds each.</p>
  <label><input id="exact_mode" type="checkbox" /> Use an exact teacher-authored worked example</label>
  <div id="exact_panel" hidden>
    <label for="exact_cap">Mathematical capability (selected grade)</label>
    <select id="exact_cap"></select>
    <div id="exact_fields"></div>
    <div id="variant_fields"></div>
    <p id="exact_restriction" style="font-size:12px"></p>
    <p style="font-size:12px">Edit the example values below. Independent practice is generated separately. Exact mode currently supports one objective in the browser.</p>
  </div>
  <label>Teaching Style &amp; Difficulty</label>
  <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;">
    <select id="teaching_style">
      <option value="concrete_to_abstract">Visual &amp; Intuitive</option>
      <option value="problem_and_solution">Worked Example</option>
      <option value="visual_proof">Visual Proof</option>
    </select>
    <select id="difficulty">
      <option value="foundational">Foundational</option>
      <option value="standard" selected>Standard</option>
      <option value="challenge">Challenge</option>
    </select>
  </div>
  <label for="practice_support">Practice support</label>
  <select id="practice_support">
    <option value="auto">Adaptive (grade and difficulty)</option>
    <option value="standard">Standard: choices then hint</option>
    <option value="hint_first">Scaffold: hint before choices</option>
    <option value="retrieval">Independent retrieval (Class 6+)</option>
  </select>
  <label>Duration, Theme &amp; Seed</label>
  <div style="display:grid;grid-template-columns:1fr 1fr 70px;gap:6px;">
    <select id="duration"><option value="1.5">Quick (90s)</option><option value="3.0">3 minutes</option><option value="4.5">4.5 minutes</option><option value="6.0">6 minutes</option><option value="8.0">8 minutes</option></select>
    <select id="theme"><option value="light">Light</option><option value="midnight_studio">Dark</option></select>
    <input id="seed" type="number" value="42" title="Problem variation seed" />
  </div>
  <label>Aspect Ratio</label>
  <select id="format_name"><option value="widescreen_hd">16:9 Landscape · 1080p / 60 FPS</option><option value="shorts_hd">9:16 Portrait · 1080p / 60 FPS</option><option value="widescreen_fast">16:9 Fast draft · 720p / 30 FPS</option><option value="shorts_fast">9:16 Fast draft · 720p / 30 FPS</option></select>
  <button onclick="previewPlan()">Preview Instructional Plan</button>
  <button id="render-btn" class="secondary" disabled onclick="startRenderJob()">Render Reviewed Draft</button>
  <button id="cancel-btn" class="danger" style="display:none;" onclick="cancelActiveJob()">Cancel Active Job</button>
  <div id="status-box" class="card" style="margin-top:12px;display:none;"></div>
  <h2>Supported Capabilities</h2>
  <div id="caps-box" style="font-size:12px;color:#475569;"></div>
</aside>
<main>
  <h1>Instructional Plan, Visual Preview &amp; Exercises</h1>
  <div id="workspace" class="card">Choose a supported topic and click <strong>Preview Instructional Plan</strong>.</div>
</main>
<section>
  <h1>Output Library</h1>
  <div id="library">Loading...</div><h2>Production jobs</h2><div id="job-list"></div>
</section>
<script>
const $ = id => document.getElementById(id);
const make = (tag, text, parent, cls) => {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (cls) node.className = cls;
  if (parent) parent.appendChild(node);
  return node;
};
for (let g = 1; g <= 12; g++) {
  const o = make("option", "Class " + g, $("grade"));
  o.value = String(g); if (g === 5) o.selected = true;
}
let activeJobId = null, draft = null, previewVersion = 0, submitting = false;
let capabilityCatalog = [];
function syncExactCapabilities() {
  const grade = Number($("grade").value), old = $("exact_cap").value;
  const select = $("exact_cap");
  select.replaceChildren();
  for (const c of capabilityCatalog) {
    if (!c.supported_grade_bands.some(b => {
      const [lo,hi] = b.split("-").map(Number); return grade>=lo && grade<=hi;
    })) continue;
    const opt = make("option", c.title, select);
    opt.value = c.capability_id;
  }
  if (Array.from(select.options).some(o=>o.value===old)) select.value=old;
  renderExactFields();
}
function renderExactFields() {
  const wrap=$("exact_fields"); wrap.replaceChildren();
  const c=capabilityCatalog.find(c=>c.capability_id===$("exact_cap").value);
  const variants=$("variant_fields"); variants.replaceChildren();
  if(c?.objective_variants?.length) {
    const lab=make("label","Assessment goal",variants);lab.htmlFor="exact_variant";
    const select=make("select",null,variants);select.id="exact_variant";
    for(const v of c.objective_variants){const o=make("option",v,select);o.value=v;}
    select.addEventListener("input",invalidate);
  }
  const contract=c?.worked_input_contract;
  $("exact_restriction").textContent=contract?.restriction || "";
  if (!contract) return;
  for (const f of contract.fields) {
    const lab=make("label", f.name.replaceAll("_"," "), wrap);
    const node=make(f.type==="choice"?"select":"input",null,wrap);
    node.id="exact_"+f.name; lab.htmlFor=node.id;
    const sample=contract.example[f.name];
    if(f.type==="choice") {
      for(const option of f.options) { const o=make("option",option,node);o.value=option; }
      node.value=sample;
    } else if(f.type==="int_list") {
      node.type="text";node.value=sample.join(", ");node.placeholder="5–7 comma-separated integers";
    } else {
      node.type="number";node.min=f.min;node.max=f.max;node.step=f.type==="number"?"0.5":"1";node.value=sample;
    }
    node.addEventListener("input",invalidate);
  }
}
function exactPayload() {
  const c=capabilityCatalog.find(c=>c.capability_id===$("exact_cap").value);
  if(!c) throw new Error("Choose an available capability.");
  const out={};
  for(const f of c.worked_input_contract.fields) {
    const raw=$("exact_"+f.name).value.trim();
    if(!raw) throw new Error("Enter "+f.name+".");
    if(f.type==="choice") out[f.name]=raw;
    else if(f.type==="int_list") {
      const parts=raw.split(",").map(s=>s.trim());
      if(parts.some(s=>!/^[-+]?\\d+$/.test(s))) throw new Error("Enter comma-separated integers.");
      out[f.name]=parts.map(Number);
    } else {
      const v=Number(raw);
      if(!Number.isFinite(v)||(f.type==="int"&&!Number.isInteger(v))) throw new Error("Invalid "+f.name+".");
      out[f.name]=v;
    }
  }
  return {topics:[c.capability_id],worked_inputs:[out],objective_variants:[$("exact_variant")?.value || null]};
}
function status(msg) { $("status-box").style.display = "block"; $("status-box").textContent = msg; }
function invalidate() { previewVersion++; draft = null; $("render-btn").disabled = true; }
for (const id of ["grade","board","topic","teaching_style","difficulty","duration","theme","format_name","seed","practice_support","exact_mode","exact_cap"])
  $(id).addEventListener("input", invalidate);
$("grade").addEventListener("change",syncExactCapabilities);
$("exact_cap").addEventListener("change",renderExactFields);
$("exact_mode").addEventListener("change",()=>{
  $("exact_panel").hidden=!$("exact_mode").checked;
  $("topic").disabled=$("exact_mode").checked;
});
function payloadFromUI() {
  const topics = $("topic").value.split(/\\n/).map(s=>s.trim()).filter(Boolean);
  const exact=$("exact_mode").checked?exactPayload():{topics};
  return {grade:Number($("grade").value), board:$("board").value, subject:"Mathematics",
    topic:exact.topics.join("; "), ...exact, practice_support:$("practice_support").value, teaching_style:$("teaching_style").value, difficulty:$("difficulty").value,
    duration_minutes:Number($("duration").value), theme:$("theme").value, format_name:$("format_name").value,
    seed:Number($("seed").value || 42)};
}
async function request(url, body) {
  const res = await fetch(url, body === undefined ? {} : {
    method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "Request failed");
  return data;
}
async function loadCapabilities() {
  try {
    const data = await request("/api/capabilities");
    capabilityCatalog=data.capabilities;
    syncExactCapabilities();
    $("caps-box").replaceChildren();
    for (const c of data.capabilities) {
      const p=make("div", c.title + " (" + c.supported_grade_bands.join(", ") + ")", $("caps-box"));
      p.style.marginBottom="6px";
    }
  } catch(e) { status(e.message); }
}
function showDraft(data) {
  const w=$("workspace"); w.replaceChildren();
  make("h2", "Reviewed lesson draft", w);
  make("p", "ID: "+data.draft_id.slice(0,16)+" · "+data.modules.length+" objective(s) · "+data.plan.scenes.length+" scenes", w);
  for (const module of data.modules) {
    const ip=module.instructional_plan, card=make("div",null,w,"card");
    make("h2",module.topic,card);
    make("p", "Class "+ip.grade+" · "+ip.provider_used+" · "+module.spec.curriculum_ref.verification_status,card);
    if(ip.director_decision) make("p", "Teaching direction: "+Object.entries(ip.director_decision).map(([k,v])=>k+": "+v).join(" · ")+(ip.fallback_used?" (deterministic fallback)":""),card);
    make("pre","Objectives:\\n"+ip.learning_objectives.join("\\n")+"\\nPrerequisites:\\n"+ip.prerequisites.join("\\n"),card);
    if(ip.worked_example.objective_variant) make("p","Assessment goal: "+ip.worked_example.objective_variant,card);
    make("h2","Worked example",card);
    make("pre",ip.worked_example.problem+"\\n"+ip.worked_example.steps.join("\\n")+"\\nAnswer: "+ip.worked_example.final_answer,card);
    make("h2","Independent practice",card);
    make("pre",ip.practice_question.question+"\\n"+ip.practice_question.choices.map((c,i)=>String.fromCharCode(65+i)+": "+c).join("\\n")+"\\nAnswer: "+ip.practice_question.correct_answer,card);
  }
  if(data.semantic_scope) { const cov=data.semantic_scope;
    make("p","Planned semantic endpoints: "+cov.declared_endpoints+" · Uncontracted visual scenes: "+cov.uncontracted_visual_scenes+" · Capture evidence pending.",w);
  }
  make("h2","Frozen storyboard and narration",w);
  for(const s of data.plan.scenes) {
    const card=make("div",null,w,"card");
    make("strong",s.purpose,card);
    make("pre",s.narration.replace(/<bookmark\\b[^>]*>/g,""),card);
    make("p",s.objects.map(o=>o.kind).join(" · "),card);
  }
  make("p","Rendering this draft will not regenerate examples or narration. Change settings and preview again to create a new draft.",w);
}
async function previewPlan() {
  invalidate(); const version=previewVersion;
  status("Generating instructional draft...");
  try {
    const data=await request("/api/generate",payloadFromUI());
    if(version!==previewVersion) return;
    draft=data; showDraft(data); $("render-btn").disabled=false;
    status("Draft ready for teacher review. Automated preflight is not a teaching-quality guarantee.");
  } catch(e) { if(version===previewVersion) status(e.message); }
}
async function startRenderJob() {
  if(!draft || submitting) return;
  submitting=true; $("render-btn").disabled=true;
  try {
    const data=await request("/api/jobs",{draft_id:draft.draft_id});
    activeJobId=data.job_id; $("cancel-btn").style.display="block"; status("Production queued.");
    await refreshJobs();
  } catch(e) { status(e.message); }
  finally { submitting=false; $("render-btn").disabled=!draft; }
}
async function refreshLibrary() {
  const data=await request("/api/library"), el=$("library"); el.replaceChildren();
  if(!data.items.length) make("p","No completed outputs yet.",el);
  for(const it of data.items) {
    const card=make("div",null,el,"lib-item");
    make("strong",it.topic,card);
    make("p",it.production_state+" · "+it.qa_score+"/100 · "+it.size_mb+" MB",card);
    if(it.media_url) {
      const button=make("button","Play video",card,"secondary");
      button.onclick=()=>{const v=make("video",null,card);v.controls=true;v.preload="metadata";v.src=it.media_url;button.remove();};
    }
  }
}
async function refreshJobs() {
  try {
    const data=await request("/api/jobs"), list=$("job-list"); list.replaceChildren();
    for(const j of data.jobs.slice().reverse()) {
      const card=make("div",null,list,"lib-item");
      make("strong",j.topic+" · "+j.status,card);
      make("p",j.error || j.persistence_error || j.progress || "",card);
      if(j.job_id===activeJobId) status(j.error || j.progress || j.status);
      if(["queued","planning","rendering"].includes(j.status)) {
        const b=make("button","Cancel",card,"danger");
        b.onclick=async()=>{try{await request("/api/jobs/"+j.job_id+"/cancel",{});await refreshJobs();}catch(e){status(e.message);}};
      } else if(["failed","cancelled","interrupted_recoverable"].includes(j.status)&&j.draft_id) {
        const b=make("button","Retry saved lesson",card,"secondary");
        b.onclick=async()=>{try{const r=await request("/api/jobs/"+j.job_id+"/retry",{});activeJobId=r.job_id;await refreshJobs();}catch(e){status(e.message);}};
      }
    }
    const active=data.jobs.find(j=>j.job_id===activeJobId);
    $("cancel-btn").style.display=active&&["queued","planning","rendering"].includes(active.status)?"block":"none";
    if(active&&active.status==="completed"&&activeJobId) {activeJobId=null;await refreshLibrary();}
  } catch(e) { status(e.message); }
}
async function cancelActiveJob() {
  if(activeJobId) {try{await request("/api/jobs/"+activeJobId+"/cancel",{});await refreshJobs();}catch(e){status(e.message);}}
}
loadCapabilities(); refreshLibrary().catch(e=>status(e.message)); refreshJobs(); setInterval(refreshJobs,2000);
</script>
</body>
</html>
"""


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
            self.end_headers()
            self.wfile.write(raw)

        def _is_local(self) -> bool:
            expected = f"127.0.0.1:{self.server.server_address[1]}"
            host = self.headers.get("Host", "")
            return host == expected and self.headers.get("Origin", f"http://{expected}") == f"http://{expected}"

        def _body(self) -> dict[str, Any]:
            if self.headers.get_content_type() != "application/json":
                raise ValueError("Use application/json.")
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_REQUEST_BYTES:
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
            except ConnectionError:
                return

        def do_GET(self) -> None:
            if not self._is_local():
                self.close_connection = True
                self._send_json({"error": "Forbidden"}, 403); return
            path = urlparse(self.path).path
            if path == "/api/library":
                self._send_json({"items": list_output_library()}); return
            if path == "/api/capabilities":
                self._send_json({"capabilities": [{**c.model_dump(), "worked_input_contract": input_contract(c.capability_id), "objective_variants": list(VARIANTS.get(c.capability_id, ()))} for c in MATH_CAPABILITIES.values()]}); return
            if path == "/api/curriculum":
                self._send_json({"entries": [v.model_dump() for v in CBSE_MATH_INDEX.values()]}); return
            if path == "/api/jobs":
                with _JOBS_LOCK:
                    jobs = [dict(j) for j in _JOBS.values()]
                self._send_json({"jobs": jobs}); return
            if path.startswith("/api/jobs/"):
                with _JOBS_LOCK:
                    job = dict(_JOBS.get(path.rsplit("/",1)[-1], {}))
                self._send_json(job or {"error":"Job not found"}, status=200 if job else 404); return
            if path.startswith("/api/media/"):
                self._send_video(path.rsplit("/",1)[-1]); return
            if path in ("/", "/index.html"):
                raw = STUDIO_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; media-src 'self'; object-src 'none'; frame-ancestors 'none'")
                self.end_headers()
                self.wfile.write(raw); return
            self.send_error(404)

        def do_POST(self) -> None:
            if not self._is_local():
                try:
                    n_rem = int(self.headers.get("Content-Length", "0") or 0)
                    if 0 < n_rem <= MAX_REQUEST_BYTES:
                        self.rfile.read(n_rem)
                except Exception:
                    pass
                self.close_connection = True
                self._send_json({"error": "Forbidden"}, 403); return
            path = urlparse(self.path).path
            try:
                if path.startswith("/api/jobs/") and path.endswith("/cancel"):
                    jid = path.split("/")[-2]
                    with _JOBS_LOCK:
                        ev = _CANCEL_EVENTS.get(jid)
                        if ev is None or _JOBS[jid].get("status") not in _ACTIVE:
                            self._send_json({"error":"No active job"}, 409); return
                        was_queued = _JOBS[jid].get("status") == "queued"
                        ev.set()
                        changes = {"cancel_requested": True,
                                   "progress": "Cancelled while queued." if was_queued else "Cancellation requested..."}
                        if was_queued:
                            changes["status"] = "cancelled"
                        _update_job_locked(jid, **changes)
                    self._send_json({"job_id":jid,"cancel_requested":True}); return
                if path.startswith("/api/jobs/") and path.endswith("/retry"):
                    jid = path.split("/")[-2]
                    with _JOBS_LOCK:
                        job = dict(_JOBS.get(jid, {}))
                    if job.get("status") not in _RETRYABLE or not job.get("draft_id"):
                        self._send_json({"error":"No retryable saved draft"},409); return
                    self._send_json(_enqueue(job["draft_id"], retry_of=jid), 202); return
                body = self._body()
                if path == "/api/jobs":
                    if set(body) != {"draft_id"}:
                        raise ValueError("Preview and review a lesson first; submit only its draft_id.")
                    self._send_json(_enqueue(body["draft_id"]), 202); return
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

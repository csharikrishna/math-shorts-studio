"""Local K-12 AI Educational Studio web interface with background jobs & immutable outputs (127.0.0.1)."""

from __future__ import annotations

import json
import re
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from studio.education.capabilities import MATH_CAPABILITIES
from studio.education.planner import UnsupportedTopicError, generate_k12_lesson_plan
from studio.education.profiles import CBSE_MATH_INDEX, LessonRequest
from studio.providers import get_provider
from studio.renderers import get_backend

_JOBS: dict[str, dict[str, Any]] = {}
_JOBS_LOCK = threading.Lock()
OUTPUT_DIR = Path(__file__).resolve().parent.parent.parent / "output"


def list_output_library() -> list[dict[str, Any]]:
    """Scan output/ (including immutable prod_<id>/ subdirs) for rendered/approved videos + manifests."""
    items: list[dict[str, Any]] = []
    if OUTPUT_DIR.exists():
        for mp4 in sorted(OUTPUT_DIR.rglob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)[:50]:
            man_p = mp4.with_suffix(".manifest.json")
            man = json.loads(man_p.read_text(encoding="utf-8")) if man_p.exists() else {}
            items.append(
                {
                    "name": mp4.name,
                    "path": str(mp4),
                    "size_mb": round(mp4.stat().st_size / (1024 * 1024), 2),
                    "topic": man.get("topic") or mp4.stem,
                    "production_state": man.get("production_state", "rendered"),
                    "qa_score": man.get("qa_overall_score", 0.0),
                    "certified": bool(man.get("production_certified", False)),
                    "format": man.get("format_name", "widescreen_hd"),
                    "theme": man.get("look_name", "light"),
                    "has_srt": mp4.with_suffix(".srt").exists(),
                }
            )
    return items


def _run_render_job(job_id: str, req: LessonRequest, use_llm: bool) -> None:
    try:
        with _JOBS_LOCK:
            if _JOBS[job_id].get("cancel_requested"):
                _JOBS[job_id]["status"] = "cancelled"
                return
            _JOBS[job_id]["status"] = "planning"
            _JOBS[job_id]["progress"] = "Building verified instructional plan..."

        prov = get_provider("gemini") if use_llm else None
        spec, plan, inst = generate_k12_lesson_plan(req, provider=prov)

        with _JOBS_LOCK:
            if _JOBS[job_id].get("cancel_requested"):
                _JOBS[job_id]["status"] = "cancelled"
                return
            _JOBS[job_id]["status"] = "rendering"
            _JOBS[job_id]["progress"] = "Rendering audio, visuals, and QA verification..."
            _JOBS[job_id]["instructional_plan"] = inst.model_dump()

        slug = re.sub(r"[^a-z0-9]+", "_", req.topic.lower()).strip("_")[:32] or "lesson"
        stem = f"k12_c{req.grade}_{slug}"
        prod_dir = OUTPUT_DIR / f"prod_{job_id}"
        prod_dir.mkdir(parents=True, exist_ok=True)
        out_mp4 = prod_dir / f"{stem}_{req.format_name}.mp4"
        bdir = Path("build") / f"prod_{job_id}_{stem}"

        r = get_backend("hyperframes").render(
            plan,
            slug=stem,
            format_name=req.format_name,
            look_name=req.theme,
            out_path=out_mp4,
            build_dir=bdir,
            tts_engine="kokoro",
        )
        man_p = out_mp4.with_suffix(".manifest.json")
        man = json.loads(man_p.read_text(encoding="utf-8")) if man_p.exists() else {}
        with _JOBS_LOCK:
            _JOBS[job_id].update(
                {
                    "status": "completed",
                    "progress": "Completed with QA & manifest certification.",
                    "video_path": str(r.video_path),
                    "manifest_path": str(man_p),
                    "production_state": man.get("production_state", "rendered"),
                    "qa_overall_score": man.get("qa_overall_score", 0.0),
                    "duration_s": r.duration_s,
                }
            )
    except UnsupportedTopicError as exc:
        with _JOBS_LOCK:
            _JOBS[job_id].update({"status": "rejected_unsupported", "error": str(exc), "available_capabilities": exc.resolution.available_capability_ids})
    except Exception as exc:
        with _JOBS_LOCK:
            _JOBS[job_id].update({"status": "failed", "error": str(exc)})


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
  input, select, textarea { width:100%; padding:8px 10px; border:1px solid var(--border); border-radius:8px; font-size:13px; background:#fff; }
  button { margin-top:10px; padding:10px 14px; border:none; border-radius:8px; background:var(--accent); color:#fff; font-weight:600; cursor:pointer; width:100%; }
  button.secondary { background:#0f172a; }
  button.danger { background:#b91c1c; }
  .card { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:12px; margin-bottom:12px; }
  .badge { display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; background:#dbeafe; color:#1e40af; margin-right:6px; }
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
  <input id="topic" value="Adding fractions with different denominators" />
  <label>Teaching Style</label>
  <select id="teaching_style">
    <option value="concrete_to_abstract">Visual &amp; Intuitive</option>
    <option value="problem_and_solution">Worked Example &amp; Practice</option>
    <option value="visual_proof">Visual Proof</option>
  </select>
  <label>Duration Mode</label>
  <select id="duration">
    <option value="1.0">Quick Explanation (45–90s)</option>
    <option value="4.0">Standard Lesson (3–5 min)</option>
  </select>
  <label>Theme &amp; Aspect</label>
  <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;">
    <select id="theme"><option value="light">Educational Light</option><option value="midnight_studio">Educational Dark</option></select>
    <select id="format_name"><option value="widescreen_hd">16:9 Landscape</option><option value="shorts_hd">9:16 Portrait</option></select>
  </div>
  <label>Teacher Notes (optional)</label>
  <textarea id="custom_notes" rows="2"></textarea>
  <button onclick="previewPlan()">Preview Instructional Plan</button>
  <button class="secondary" onclick="startRenderJob()">Start Background MP4 Render</button>
  <button id="cancel-btn" class="danger" style="display:none;" onclick="cancelActiveJob()">Cancel Active Job</button>
  <div id="status-box" class="card" style="margin-top:12px;display:none;"></div>
  <h2>Supported Capabilities</h2>
  <div id="caps-box" style="font-size:12px;color:#475569;"></div>
</aside>
<main>
  <h1>Instructional Plan &amp; Script Review</h1>
  <div id="workspace" class="card">Choose a supported topic and click <strong>Preview Instructional Plan</strong>. Unsupported topics return a clear explanation instead of wrong math.</div>
</main>
<section>
  <h1>Output Library</h1>
  <div id="library">Loading...</div>
</section>
<script>
const gSel = document.getElementById("grade");
for (let g = 1; g <= 12; g++) {
  const o = document.createElement("option");
  o.value = String(g); o.textContent = "Class " + g;
  if (g === 5) o.selected = true;
  gSel.appendChild(o);
}
let activeJobId = null;
function payloadFromUI() {
  return {
    grade: Number(document.getElementById("grade").value),
    board: document.getElementById("board").value,
    subject: "Mathematics",
    topic: document.getElementById("topic").value,
    teaching_style: document.getElementById("teaching_style").value,
    duration_minutes: Number(document.getElementById("duration").value),
    theme: document.getElementById("theme").value,
    format_name: document.getElementById("format_name").value,
    custom_notes: document.getElementById("custom_notes").value
  };
}
async function loadCapabilities() {
  const res = await fetch("/api/capabilities");
  const data = await res.json();
  document.getElementById("caps-box").innerHTML = data.capabilities.map(c => `<div style="margin-bottom:4px;"><strong>${c.title}</strong> (${c.supported_grade_bands.join(", ")})</div>`).join("");
}
async function refreshLibrary() {
  const res = await fetch("/api/library");
  const data = await res.json();
  const el = document.getElementById("library");
  el.innerHTML = data.items.length ? "" : "<div class='card'>No rendered MP4s yet.</div>";
  data.items.forEach(it => {
    const d = document.createElement("div");
    d.className = "lib-item";
    d.innerHTML = `<strong>${it.topic}</strong><div style="font-size:12px;color:#475569;margin-top:4px;"><span class="badge">${it.production_state} (${it.qa_score}/100)</span> ${it.format} · ${it.size_mb} MB</div>`;
    el.appendChild(d);
  });
}
async function previewPlan() {
  const st = document.getElementById("status-box");
  st.style.display = "block"; st.textContent = "Generating verified instructional plan...";
  const res = await fetch("/api/generate", { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payloadFromUI()) });
  const data = await res.json();
  if (!res.ok || data.supported === false || data.error) {
    st.textContent = data.error || "Unsupported topic";
    return;
  }
  st.textContent = `Capability: ${data.instructional_plan.capability_id}`;
  const ip = data.instructional_plan;
  document.getElementById("workspace").innerHTML = `
    <div class="card">
      <span class="badge">${ip.capability_id}</span>
      <span class="badge">Class ${ip.grade}</span>
      <span class="badge">${data.spec.curriculum_ref.verification_status}</span>
      <h2>Learning Objectives &amp; Prerequisites</h2>
      <pre>Objectives: ${(ip.learning_objectives || []).join("; ")}\\nPrerequisites: ${(ip.prerequisites || []).join(", ")}</pre>
      <h2>Verified Worked Example</h2>
      <pre>${ip.worked_example.problem}\\nSteps:\\n- ${(ip.worked_example.steps || []).join("\\n- ")}\\nAnswer: ${ip.worked_example.final_answer}</pre>
      <h2>Independent Practice (Distinct Instance)</h2>
      <pre>${ip.practice_question.question}\\nChoices: ${(ip.practice_question.choices || []).map((c,i)=>String.fromCharCode(65+i)+": "+c).join(" | ")}\\nCorrect Option ${String.fromCharCode(65+ip.practice_question.correct_index)}: ${ip.practice_question.correct_answer}</pre>
      <h2>Storyboard Narration (${data.plan.scenes.length} scenes)</h2>
      <pre>${data.plan.scenes.map(s => `[${s.scene_id}] ${s.purpose}\\n${s.narration}`).join("\\n\\n")}</pre>
    </div>`;
}
async function startRenderJob() {
  const st = document.getElementById("status-box");
  st.style.display = "block"; st.textContent = "Submitting render job...";
  const res = await fetch("/api/jobs", { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payloadFromUI()) });
  const data = await res.json();
  if (!res.ok) { st.textContent = data.error || "Rejected"; return; }
  activeJobId = data.job_id;
  document.getElementById("cancel-btn").style.display = "block";
  pollJob();
}
async function pollJob() {
  if (!activeJobId) return;
  const res = await fetch("/api/jobs/" + activeJobId);
  const j = await res.json();
  document.getElementById("status-box").textContent = `[${j.status}] ${j.progress || j.error || ""}`;
  if (j.status === "completed" || j.status === "failed" || j.status === "cancelled" || j.status === "rejected_unsupported") {
    document.getElementById("cancel-btn").style.display = "none";
    refreshLibrary();
    return;
  }
  setTimeout(pollJob, 1500);
}
async function cancelActiveJob() {
  if (!activeJobId) return;
  await fetch("/api/jobs/" + activeJobId + "/cancel", { method:"POST" });
}
loadCapabilities();
refreshLibrary();
</script>
</body>
</html>
"""


def _parse_lesson_request(body: dict[str, Any]) -> LessonRequest:
    return LessonRequest(
        grade=int(body.get("grade", 5)),
        board=str(body.get("board", "CBSE/NCERT")),
        subject=str(body.get("subject", "Mathematics")),
        topic=str(body.get("topic", "Adding fractions with different denominators")),
        teaching_style=str(body.get("teaching_style", "concrete_to_abstract")),  # type: ignore[arg-type]
        duration_minutes=float(body.get("duration_minutes", 1.5)),
        theme=str(body.get("theme", "light")),
        format_name=str(body.get("format_name", "widescreen_hd")),
        custom_notes=str(body.get("custom_notes", "")),
    )


def create_studio_server(*, port: int = 8770, use_llm: bool = False) -> tuple[ThreadingHTTPServer, str]:
    """Start the local K-12 Educational Studio HTTP server strictly on 127.0.0.1."""

    class _StudioHandler(BaseHTTPRequestHandler):
        def _send_json(self, obj: Any, status: int = 200) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/api/library":
                self._send_json({"items": list_output_library()})
                return
            if path == "/api/capabilities":
                self._send_json({"capabilities": [c.model_dump() for c in MATH_CAPABILITIES.values()]})
                return
            if path == "/api/curriculum":
                self._send_json({"entries": [v.model_dump() for v in CBSE_MATH_INDEX.values()]})
                return
            if path.startswith("/api/jobs/"):
                jid = path.split("/api/jobs/", 1)[1].strip("/")
                with _JOBS_LOCK:
                    job = _JOBS.get(jid)
                if job is None:
                    self._send_json({"error": "Job not found"}, status=404)
                else:
                    self._send_json(job)
                return
            if path in ("/", "/index.html"):
                raw = STUDIO_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self.send_error(404)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            if path.startswith("/api/jobs/") and path.endswith("/cancel"):
                jid = path[len("/api/jobs/") : -len("/cancel")].strip("/")
                with _JOBS_LOCK:
                    if jid in _JOBS:
                        _JOBS[jid]["cancel_requested"] = True
                        self._send_json({"job_id": jid, "cancel_requested": True})
                    else:
                        self._send_json({"error": "Job not found"}, status=404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                req = _parse_lesson_request(body)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)
                return

            if path == "/api/jobs":
                jid = uuid.uuid4().hex[:10]
                with _JOBS_LOCK:
                    _JOBS[jid] = {"job_id": jid, "status": "queued", "progress": "Queued", "topic": req.topic, "grade": req.grade, "cancel_requested": False}
                th = threading.Thread(target=_run_render_job, args=(jid, req, use_llm), daemon=True)
                th.start()
                self._send_json({"job_id": jid, "status": "queued"}, status=202)
                return

            if path == "/api/generate":
                try:
                    prov = get_provider("gemini") if use_llm else None
                    spec, plan, inst = generate_k12_lesson_plan(req, provider=prov)
                    self._send_json(
                        {
                            "supported": True,
                            "spec": spec.model_dump(),
                            "instructional_plan": inst.model_dump(),
                            "plan": plan.model_dump(),
                        }
                    )
                except UnsupportedTopicError as exc:
                    self._send_json(
                        {
                            "supported": False,
                            "error": str(exc),
                            "available_capabilities": exc.resolution.available_capability_ids,
                        },
                        status=422,
                    )
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=400)
                return

            self.send_error(404)

        def log_message(self, format: str, *args: Any) -> None:
            return None

    srv = ThreadingHTTPServer(("127.0.0.1", int(port)), _StudioHandler)
    actual_port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, name=f"k12-studio-{actual_port}", daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{actual_port}/"

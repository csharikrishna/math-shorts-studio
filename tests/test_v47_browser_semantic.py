"""Opt-in real Chromium regression for V4.7 semantic capture checkpoints.

Uses estimated preview speech timing, not synthesized audio or encoded MP4.
"""
from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from pathlib import Path

from studio.config import FORMATS
from studio.design.spec import default_design_spec
from studio.education.planner import generate_k12_lesson_plan
from studio.education.profiles import LessonRequest
from studio.renderers.hyperframes.browser import (
    _CDPClient, _launch_chrome_cdp, _start_loopback_server,
)
from studio.renderers.hyperframes.compiler import compile_plan_to_html
from studio.renderers.hyperframes.semantic_timeline import schedule_frames, verify_evidence
from studio.renderers.hyperframes.typography import stage_fonts_to_site, stage_katex_to_site


@unittest.skipUnless(os.environ.get("STUDIO_RUN_BROWSER_TESTS") == "1",
                     "Set STUDIO_RUN_BROWSER_TESTS=1 to exercise Chromium")
class TestBrowserSemantic(unittest.TestCase):
    def test_capture_state_at_spoken_deadlines(self):
        for grade, topic in [(8, "Integers on a number line"), (8, "Linear equations"),
                             (5, "Adding fractions with different denominators")]:
            with self.subTest(topic=topic), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                site = root / "site"
                site.mkdir()
                req = LessonRequest(grade=grade, topic=topic)
                _, plan, _ = generate_k12_lesson_plan(req, worked_seed=71, practice_seed=81)
                html, duration = compile_plan_to_html(
                    plan, default_design_spec(format_name=req.format_name, look_name=req.theme),
                    semantic_out_path=root / "schedule.json")
                checkpoints = json.loads((root / "schedule.json").read_text(encoding="utf-8"))["checkpoints"]
                self.assertTrue(checkpoints)
                stage_fonts_to_site(site)
                stage_katex_to_site(site)
                (site / "index.html").write_text(html, encoding="utf-8")
                server, port = _start_loopback_server(site)
                proc = cdp = None
                try:
                    prof = FORMATS[req.format_name]
                    profile = root / "chrome"
                    profile.mkdir()
                    url = f"http://127.0.0.1:{port}/index.html"
                    proc, ws = _launch_chrome_cdp(url, prof.pixel_width, prof.pixel_height, profile)
                    cdp = _CDPClient(ws)
                    cdp.call("Fetch.enable", {"patterns": [{"urlPattern": "*"}]})
                    cdp.call("Emulation.setDeviceMetricsOverride", {
                        "width": prof.pixel_width, "height": prof.pixel_height,
                        "deviceScaleFactor": 1, "mobile": False})
                    cdp.call("Page.enable")
                    cdp.call("Page.navigate", {"url": url})
                    def evaluate(expression):
                        return cdp.call("Runtime.evaluate", {
                            "expression": expression, "returnByValue": True
                        }).get("result", {}).get("value")
                    deadline = time.monotonic() + 15
                    while not evaluate("document.readyState === 'complete' && typeof window.__HF_STEP_BATCH === 'function' && document.fonts.status === 'loaded'"):
                        if time.monotonic() >= deadline:
                            self.fail("Chromium runtime not ready")
                        time.sleep(0.05)
                    frames = schedule_frames(checkpoints, prof.fps, int(duration * prof.fps) + 3)
                    records = []
                    for frame, checks in sorted(frames.items()):
                        step = evaluate(f"window.__HF_STEP_BATCH({frame}, 1, {prof.fps}, {frame})")
                        self.assertEqual(step["runLen"], 1)
                        ids = list(dict.fromkeys(cp["object_id"] for cp in checks))
                        observed = evaluate("window.__HF_SEMANTIC_SNAPSHOT(" + json.dumps(ids) + ")")
                        records.extend({**cp, "frame": frame, "time_s": frame / prof.fps,
                                        "observed": observed.get(cp["object_id"])} for cp in checks)
                    self.assertEqual(verify_evidence(checkpoints, {
                        "fps": prof.fps, "observations": records}), [])

                    # Also verify static-skipping batch loop never skips a semantic frame
                    # even when an earlier beat midpoint sits on a static region.
                    total_frames = int(duration * prof.fps) + 3
                    sample_cp_frame = next(iter(sorted(frames)))
                    early_midpoint = max(0, sample_cp_frame - 12)
                    audit_sorted = sorted(set(frames) | {early_midpoint})
                    audit_ptr = 0
                    evaluate("window.__HF_SEEK(0)")
                    f_idx = 0
                    visited_semantic = []
                    while f_idx < total_frames:
                        while audit_ptr < len(audit_sorted) and audit_sorted[audit_ptr] < f_idx:
                            audit_ptr += 1
                        next_audit = audit_sorted[audit_ptr] if audit_ptr < len(audit_sorted) else -1
                        future_ptr = audit_ptr + (1 if next_audit == f_idx else 0)
                        next_stop = audit_sorted[future_ptr] if future_ptr < len(audit_sorted) else total_frames
                        max_run = min(240, total_frames - f_idx, max(1, next_stop - f_idx))
                        step = evaluate(f"window.__HF_STEP_BATCH({f_idx}, {max_run}, {prof.fps}, {next_audit})")
                        if f_idx in frames:
                            visited_semantic.append(f_idx)
                        f_idx += max(1, min(max_run, int(step.get("runLen", 1) or 1)))
                    self.assertEqual(visited_semantic, sorted(frames))
                finally:
                    if cdp is not None:
                        cdp.close()
                    if proc is not None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=5)
                        except Exception:
                            proc.kill()
                            proc.wait()
                    server.shutdown()
                    server.server_close()


if __name__ == "__main__":
    unittest.main()

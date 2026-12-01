"""Failure-injection, generalization boundary, and responsive workspace UI QA tests."""
from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

from studio.audio import master
from studio.education import studio_app as app
from studio.education.capabilities import MATH_CAPABILITIES
from studio.education.objective_variants import VARIANTS
from studio.education.profiles import LessonRequest
from studio.education.reviewed_lesson import build_reviewed_draft
from studio.education.worked_inputs import EXAMPLES
from studio.education.workspace_store import DraftStore
from studio.renderers.hyperframes.browser import _CDPClient, _launch_chrome_cdp, close_process


class TestFailureInjection(unittest.TestCase):
    def test_provider_rate_limit_falls_back_cleanly(self):
        class _RateLimitedProvider:
            name = "gemini"
            free_only = True

            def generate_structured(self, *args, **kwargs):
                raise RuntimeError("429 Too Many Requests")

        req = LessonRequest(grade=5, topic="fraction_addition", format_name="widescreen_hd", theme="light", duration_minutes=1.5)
        payload = build_reviewed_draft(req, seed=42, provider=_RateLimitedProvider(), worked_inputs=[EXAMPLES["fraction_addition"]])
        self.assertTrue(payload["instructional_plan"]["fallback_used"])
        self.assertTrue(payload["instructional_plan"]["worked_example"]["verified"])

    def test_nvenc_probe_failure_falls_back_to_libx264(self):
        master._probe_encoder.cache_clear()
        with patch("studio.audio.master.subprocess.run") as mock_run:
            mock_run.return_value.returncode = 1
            enc = master._probe_encoder("nvenc")
            self.assertEqual(enc, "libx264")
        master._probe_encoder.cache_clear()

    def test_corrupt_draft_and_http_security_boundaries(self):
        with tempfile.TemporaryDirectory() as td:
            draft_dir = Path(td) / "drafts"
            draft_dir.mkdir(parents=True, exist_ok=True)
            store = DraftStore(draft_dir)
            bad_id = "a" * 64
            (draft_dir / f"{bad_id}.json").write_text("{corrupt", encoding="utf-8")
            with self.assertRaises(ValueError):
                store.get(bad_id)

        srv, url = app.create_studio_server(port=0, use_llm=False)
        try:
            # Oversized body (> 64 KiB)
            req = urllib.request.Request(
                url + "api/generate",
                data=b'{"topic": "' + b"x" * (65 * 1024) + b'"}',
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                urllib.request.urlopen(req, timeout=5)
                self.fail("Expected oversized request to be rejected")
            except urllib.error.HTTPError as exc:
                self.assertEqual(exc.code, 400)
            except ConnectionError:
                pass

            # Cross-origin blocked (403)
            req_csrf = urllib.request.Request(
                url + "api/jobs",
                headers={"Origin": "https://evil.example.com"},
            )
            with self.assertRaises(urllib.error.HTTPError) as exc2:
                urllib.request.urlopen(req_csrf, timeout=5)
            self.assertEqual(exc2.exception.code, 403)

            # Path traversal on /api/media/ returns 404
            with self.assertRaises(urllib.error.HTTPError) as exc3:
                urllib.request.urlopen(url + "api/media/..%2F..%2Fstudio_jobs.json", timeout=5)
            self.assertEqual(exc3.exception.code, 404)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_queue_saturation_returns_409(self):
        srv, url = app.create_studio_server(port=0, use_llm=False)
        try:
            gen_req = urllib.request.Request(
                url + "api/generate",
                data=json.dumps({"grade": 2, "topic": "addition_concrete"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(gen_req, timeout=10) as r:
                draft_id = json.loads(r.read().decode("utf-8"))["draft_id"]

            fake_active = {f"j{i}": threading.Event() for i in range(app.MAX_ACTIVE_JOBS)}
            with patch.object(app, "_CANCEL_EVENTS", fake_active):
                job_req = urllib.request.Request(
                    url + "api/jobs",
                    data=json.dumps({"draft_id": draft_id}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as exc:
                    urllib.request.urlopen(job_req, timeout=5)
                self.assertEqual(exc.exception.code, 409)
        finally:
            srv.shutdown()
            srv.server_close()


class TestGeneralizationMatrix(unittest.TestCase):
    def test_all_capabilities_and_variants_exact_inputs_and_rejection(self):
        for cid, cap in MATH_CAPABILITIES.items():
            grade = int(cap.supported_grade_bands[0].split("-")[0])
            for variant in VARIANTS.get(cid, (None,)):
                with self.subTest(cid=cid, variant=variant):
                    req = LessonRequest(grade=grade, topic=cid, duration_minutes=1.5)
                    payload = build_reviewed_draft(
                        req,
                        seed=73,
                        topics=[cid],
                        worked_inputs=[EXAMPLES[cid]],
                        objective_variants=[variant] if variant else None,
                    )
                    ip = payload["instructional_plan"]
                    self.assertTrue(ip["worked_example"]["verified"])
                    self.assertTrue(ip["practice_question"]["choices"])
            # Reject unexpected field in worked_inputs
            bad_input = {**EXAMPLES[cid], "__unexpected_field__": 999}
            with self.assertRaises((ValueError, TypeError)):
                build_reviewed_draft(
                    LessonRequest(grade=grade, topic=cid, duration_minutes=1.5),
                    seed=42,
                    topics=[cid],
                    worked_inputs=[bad_input],
                )


class TestWorkspaceResponsiveBrowser(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("STUDIO_RUN_BROWSER_TESTS") == "1", "Set STUDIO_RUN_BROWSER_TESTS=1 to run workspace browser QA")
    def test_workspace_viewports_interaction_and_csp(self):
        import base64
        import time

        srv, url = app.create_studio_server(port=0, use_llm=False)
        try:
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root_td:
                out_dir = Path(root_td)
                for label, w, h in (("desktop", 1440, 900), ("tablet", 960, 800), ("mobile", 390, 844)):
                    with self.subTest(viewport=label), tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
                        proc, ws_url = _launch_chrome_cdp(url, w, h, Path(td) / "prof")
                        cdp = None
                        try:
                            cdp = _CDPClient(ws_url)
                            cdp.call("Runtime.enable")
                            cdp.call("Emulation.setDeviceMetricsOverride", {"width": w, "height": h, "deviceScaleFactor": 1, "mobile": label == "mobile"})
                            cdp.call("Page.navigate", {"url": url})
                            for _ in range(100):
                                r = cdp.call("Runtime.evaluate", {"expression": "Boolean(document.getElementById('preview-btn') && document.querySelectorAll('#caps-box .capability').length >= 20)", "returnByValue": True})
                                if r.get("result", {}).get("value"):
                                    break
                                time.sleep(0.05)

                            # Trigger preview click and wait for draft to render
                            cdp.call("Runtime.evaluate", {"expression": "document.getElementById('preview-btn').click()"})
                            for _ in range(120):
                                r = cdp.call("Runtime.evaluate", {"expression": "document.getElementById('render-btn').disabled === false", "returnByValue": True})
                                if r.get("result", {}).get("value"):
                                    break
                                time.sleep(0.05)

                            metrics = cdp.call("Runtime.evaluate", {
                                "expression": """(() => ({
                                    innerW: window.innerWidth,
                                    scrollW: document.documentElement.scrollWidth,
                                    renderDisabled: document.getElementById('render-btn').disabled,
                                    hasDraft: document.getElementById('workspace').textContent.includes('Reviewed lesson draft'),
                                    capCount: document.querySelectorAll('#caps-box .capability').length
                                }))()""",
                                "returnByValue": True,
                            })["result"]["value"]
                            self.assertFalse(metrics["renderDisabled"], f"{label}: preview failed: {metrics}")
                            self.assertTrue(metrics["hasDraft"], f"{label}: draft missing: {metrics}")
                            self.assertLessEqual(metrics["scrollW"], metrics["innerW"] + 1, f"{label}: horizontal overflow: {metrics}")
                            self.assertGreaterEqual(metrics["capCount"], 20)

                            if label == "desktop":
                                # Existing compound API must be reachable from the real UI,
                                # with separate teacher inputs and no silent substitutions.
                                cdp.call("Runtime.evaluate", {"expression": """(() => {
                                    const set=(id,v)=>{const el=document.getElementById(id);el.value=v;el.dispatchEvent(new Event('input'));el.dispatchEvent(new Event('change'));};
                                    set('grade','2');
                                    document.getElementById('exact_mode').click();
                                    set('exact_count','2');
                                    set('exact_cap','addition_concrete');
                                    set('exact_cap_1','subtraction_concrete');
                                    set('exact_a','5');set('exact_b','6');
                                    set('exact_total_1','13');set('exact_take_away_1','4');
                                    set('duration','3.0');
                                    document.getElementById('preview-btn').click();
                                })()"""})
                                for _ in range(150):
                                    result = cdp.call("Runtime.evaluate", {"expression": "document.getElementById('render-btn').disabled === false", "returnByValue": True})
                                    if result.get("result", {}).get("value"):
                                        break
                                    time.sleep(0.05)
                                compound = cdp.call("Runtime.evaluate", {
                                    "expression": """({enabled: !document.getElementById('render-btn').disabled,
                                        inputs: typeof draft !== 'undefined' && draft ? draft.modules.map(m=>m.worked_inputs) : null})""",
                                    "returnByValue": True,
                                })["result"]["value"]
                                self.assertTrue(compound["enabled"], compound)
                                self.assertEqual(compound["inputs"], [{"a":5,"b":6},{"total":13,"take_away":4}])
                            shot = cdp.call("Page.captureScreenshot", {"format": "png"})
                            img_path = out_dir / f"ui_{label}.png"
                            img_path.write_bytes(base64.b64decode(shot["data"]))
                            self.assertGreater(img_path.stat().st_size, 0)
                        finally:
                            if cdp is not None:
                                cdp.close()
                            close_process(proc)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()

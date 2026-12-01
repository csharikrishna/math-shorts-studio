"""Regression tests for workspace job recovery, corrupt index preservation, and browser security boundaries."""
from __future__ import annotations

import json
import tempfile
import unittest
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from unittest.mock import patch

from studio.education import studio_app as app
from studio.education.release_gate import _verify_hd_media
from studio.renderers.hyperframes.browser import _is_local_resource
from studio.renderers.hyperframes.capture import _validated_step_length


class TestBrowserBoundaries(unittest.TestCase):
    def test_local_resource_requires_actual_loopback_host(self):
        for url in ("http://127.0.0.1:8770/index.html",
                    "http://localhost:8770/font.woff2", "data:image/png;base64,AA",
                    "about:blank", "blob:http://127.0.0.1:8770/abc"):
            with self.subTest(url=url):
                self.assertTrue(_is_local_resource(url))
        for url in ("http://localhost.example.com:8770",
                    "http://127.0.0.1.example.com:8770",
                    "http://localhost:8770@example.org/",
                    "http://user@localhost:8770/",
                    "http://localhost:bad/", "https://example.com",
                    "file:///etc/passwd", "http://127.0.0.1/"):
            with self.subTest(url=url):
                self.assertFalse(_is_local_resource(url))

    def test_malformed_frame_counts_are_not_clamped(self):
        self.assertEqual(_validated_step_length({"changed": False, "runLen": 12}, 20, 0), 12)
        for invalid in (None, {}, {"runLen": 1, "changed": "false"},
                        {"runLen": True, "changed": True},
                        {"runLen": 0, "changed": False},
                        {"runLen": 21, "changed": False},
                        {"runLen": 1.5, "changed": False},
                        {"runLen": 1, "changed": True, "issues": "bad"}):
            with self.subTest(invalid=invalid), self.assertRaises(RuntimeError):
                _validated_step_length(invalid, 20, 0)


class TestWorkspaceRecovery(unittest.TestCase):
    def test_corrupt_job_index_is_preserved(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "studio_jobs.json"
            original = b'{"unfinished":'
            path.write_bytes(original)
            with patch.object(app, "JOBS_STORE_PATH", path), patch.object(app, "_JOBS", {}), patch.object(app, "_JOB_STORE_ERROR", None):
                with self.assertLogs(app._LOG, level="ERROR"):
                    app._load_persisted_jobs()
                self.assertIsNotNone(app._JOB_STORE_ERROR)
                with self.assertRaises(OSError):
                    app._persist_jobs_locked()
                self.assertEqual(path.read_bytes(), original)

    def test_restart_recovers_interrupted_jobs(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "studio_jobs.json"
            path.write_text(json.dumps({"j":{"job_id":"j","status":"rendering","draft_id":"draft"}}), encoding="utf-8")
            with patch.object(app, "JOBS_STORE_PATH", path), patch.object(app, "_JOBS", {}), patch.object(app, "_JOB_STORE_ERROR", None):
                app._load_persisted_jobs()
                self.assertEqual(app._JOBS["j"]["status"], "interrupted_recoverable")
                self.assertEqual(app._JOBS["j"]["draft_id"], "draft")
                self.assertIsNone(app._JOB_STORE_ERROR)

    def test_workspace_assets_and_content_policy(self):
        srv, url = app.create_studio_server(port=0, use_llm=False)
        try:
            with urllib.request.urlopen(url, timeout=5) as response:
                page = response.read().decode("utf-8")
                policy = response.headers["Content-Security-Policy"]
                self.assertNotIn("unsafe-inline", policy)
                self.assertIn('src="/assets/studio.js"', page)
                self.assertIn('href="/assets/studio.css"', page)
                self.assertNotIn("onclick=", page)
                self.assertNotIn("<style>", page)
            for name, mime in (("studio.js", "application/javascript"), ("studio.css", "text/css")):
                with urllib.request.urlopen(url+"assets/"+name, timeout=5) as response:
                    self.assertEqual(response.headers.get_content_type(), mime)
                    self.assertGreater(len(response.read()), 100)
            with self.assertRaises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(url+"assets/unknown.js", timeout=5)
            self.assertEqual(error.exception.code, 404)
        finally:
            srv.shutdown()
            srv.server_close()


class TestMediaEvidence(unittest.TestCase):
    def test_manifest_cannot_replace_live_media_probe(self):
        good = {"width":1920,"height":1080,"fps":60.0,
                "v_dur":10.0,"a_dur":10.0,"sample_rate":48000,"channels":2}
        manifest = {"format_name":"widescreen_hd","stream_info":good}
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "test.zip"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("sample.mp4", b"not actual media")
            with zipfile.ZipFile(path) as archive:
                for actual in ({}, {**good,"width":1280}, {**good,"fps":30.0},
                               {**good,"a_dur":0}, {**good,"a_dur":9.5},
                               {**good,"channels":1}):
                    with self.subTest(actual=actual), patch("studio.provenance.probe_mp4_streams", return_value=actual):
                        with self.assertRaises(ValueError):
                            _verify_hd_media(archive,"sample.mp4",manifest)
                with patch("studio.provenance.probe_mp4_streams", return_value=good):
                    _verify_hd_media(archive,"sample.mp4",manifest)


if __name__ == "__main__":
    unittest.main()

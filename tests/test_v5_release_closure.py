"""Regression coverage for the bounded release-closure recovery path."""
from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from studio.renderers.hyperframes import assembly, browser
from studio.renderers.hyperframes.capture import EncoderFailure


class EncoderRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.out = self.root / "lesson.mp4"
        self.out.write_bytes(b"previous valid output")
        self.cancel = threading.Event()
        self.flags = ["-c:v", "h264_nvenc", "-preset", "p2"]
        self.command = ["ffmpeg", "-i", "-", *self.flags, "-fps_mode", "cfr", str(self.out)]
        self.evidence = self.root / "semantic_evidence.json"

    def check_cancelled(self):
        if self.cancel.is_set():
            raise RuntimeError("Cancelled")

    def run_encode(self):
        return assembly._encode_with_retry(
            port=1, prof=None, audio_timeline=None, ff_cmd=self.command,
            out_mp4=self.out, bdir=self.root, semantic_schedule=[],
            semantic_evidence_path=self.evidence, cancel_event=self.cancel,
            enc_name="h264_nvenc", codec_flags=self.flags, video_only=False,
            progress=None, check_cancelled=self.check_cancelled,
        )

    def test_transient_pipe_failure_retries_from_zero_on_cpu(self):
        calls = []

        def capture(**kwargs):
            command = list(kwargs["ff_cmd"])
            calls.append((command, kwargs["force_cold"], kwargs["tmp_profile"]))
            partial = Path(command[-1])
            if len(calls) == 1:
                partial.write_bytes(b"partial")
                self.evidence.write_text("stale", encoding="utf-8")
                raise EncoderFailure(1, "encoder device unavailable", frame=20)
            self.assertFalse(partial.exists())
            self.assertFalse(self.evidence.exists())
            partial.write_bytes(b"new complete output")
            self.evidence.write_text("new", encoding="utf-8")
            return 12, 600, []

        with patch.object(assembly, "capture_frames_to_ffmpeg", side_effect=capture), patch.object(assembly, "close_warm_browser") as close:
            result = self.run_encode()
        self.assertEqual(result[3], "libx264")
        self.assertEqual(len(result[-1]), 2)
        self.assertEqual(self.out.read_bytes(), b"new complete output")
        self.assertEqual(self.command[-1], str(self.out))
        self.assertEqual(calls[0][0][3], "-c:v")
        self.assertIn("h264_nvenc", calls[0][0])
        self.assertIn("libx264", calls[1][0])
        self.assertFalse(calls[0][1])
        self.assertTrue(calls[1][1])
        self.assertNotEqual(calls[0][2], calls[1][2])
        close.assert_called_once()
        records = json.loads((self.root / "encoder_attempts.json").read_text())
        self.assertEqual(records[0]["returncode"], 1)
        self.assertEqual(records[0]["frame"], 20)
        self.assertEqual(records[1]["success"], True)
        self.assertFalse(list(self.root.glob(".hf_encode_*")))

    def test_persistent_failure_is_bounded_and_preserves_previous_output(self):
        error = EncoderFailure(1, "device unavailable", frame=20)
        with patch.object(assembly, "capture_frames_to_ffmpeg", side_effect=error) as capture, patch.object(assembly, "close_warm_browser"):
            with self.assertRaises(EncoderFailure):
                self.run_encode()
        self.assertEqual(capture.call_count, 2)
        self.assertEqual(self.out.read_bytes(), b"previous valid output")
        self.assertFalse(list(self.root.glob(".hf_encode_*")))

    def test_disk_failure_does_not_retry(self):
        with patch.object(assembly, "capture_frames_to_ffmpeg", side_effect=EncoderFailure(1, "No space left on device", frame=20)) as capture:
            with self.assertRaises(EncoderFailure):
                self.run_encode()
        capture.assert_called_once()

    def test_cancellation_prevents_retry(self):
        def fail(**kwargs):
            self.cancel.set()
            raise EncoderFailure(1, "closed pipe", frame=20)
        with patch.object(assembly, "capture_frames_to_ffmpeg", side_effect=fail) as capture:
            with self.assertRaisesRegex(RuntimeError, "Cancelled"):
                self.run_encode()
        capture.assert_called_once()
        self.assertEqual(self.out.read_bytes(), b"previous valid output")

    def test_cold_lease_does_not_change_environment(self):
        import os
        from unittest.mock import Mock
        process = Mock()
        with patch.dict(os.environ, {"STUDIO_CHROME_WARM":"1"}), patch.object(browser, "_warm_target") as warm, patch.object(browser, "_launch_chrome_cdp", return_value=(process, "ws://example")), patch.object(browser, "close_process"):
            with browser.browser_lease("about:blank", 720, 1280, self.root, force_cold=True):
                self.assertEqual(os.environ["STUDIO_CHROME_WARM"], "1")
            warm.assert_not_called()


class CompletedArtifactTests(unittest.TestCase):
    def test_only_completed_job_artifacts_are_accessible(self):
        from studio.education import studio_app as app
        from studio.provenance import sha256_file

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            jid = "a" * 32
            folder = root / ("prod_" + jid)
            folder.mkdir()
            video = folder / "lesson_widescreen_hd.mp4"
            video.write_bytes(b"video")
            review = folder / "REVIEW.json"
            review.write_text('{"approved":true}', encoding="utf-8")
            caption = folder / "lesson.srt"
            caption.write_text("1\n00:00:00,000 --> 00:00:01,000\nLesson\n", encoding="utf-8")
            video.with_suffix(".manifest.json").write_text(json.dumps({
                "renderer_config": {"qa_evidence_sha256": sha256_file(review)},
            }), encoding="utf-8")
            jobs = {jid: {"status": "completed", "video_path": str(video)}}
            with patch.object(app, "OUTPUT_DIR", root), patch.object(app, "_JOBS", jobs):
                self.assertEqual(app._artifact_path(jid, "review"), review.resolve())
                self.assertEqual(app._artifact_path(jid, "srt"), caption.resolve())
                for kind in ("../REVIEW.json", "vtt", "plan"):
                    with self.subTest(kind=kind), self.assertRaises(FileNotFoundError):
                        app._artifact_path(jid, kind)
                review.write_text("tampered", encoding="utf-8")
                with self.assertRaises(ValueError):
                    app._artifact_path(jid, "review")
                jobs[jid]["status"] = "failed"
                with self.assertRaises(FileNotFoundError):
                    app._artifact_path(jid, "srt")


if __name__ == "__main__":
    unittest.main()

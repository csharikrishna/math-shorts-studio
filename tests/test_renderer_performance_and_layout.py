"""Renderer performance, fallback recovery, and visual presentation regression tests."""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from studio.audio import tts
from studio.renderers.hyperframes import browser
from studio.renderers.hyperframes.typography import display_math_text
from studio.education.math_engine import generate_worked_example
from studio.education.planner import _compact_replay


class PerformanceAndPresentationTests(unittest.TestCase):
    def test_cpu_device_override(self):
        with patch.dict(os.environ, {"STUDIO_KOKORO_DEVICE": "cpu"}):
            self.assertEqual(tts._kokoro_device(), "cpu")

    def test_gpu_launch_failure_retries_with_fresh_profile(self):
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ, {"STUDIO_CHROME_GPU": "gpu"}):
            root = Path(td)
            result = (Mock(), "ws://127.0.0.1:9999/devtools/page/test")
            with patch.object(browser, "_launch_chrome_once", side_effect=[RuntimeError("GPU startup failed"), result]) as launch:
                self.assertEqual(browser._launch_chrome_cdp("about:blank", 720, 1280, root), result)
                self.assertTrue(launch.call_args_list[0].kwargs["gpu"])
                self.assertFalse(launch.call_args_list[1].kwargs["gpu"])
                self.assertEqual(launch.call_args_list[1].args[-1], root / "cpu_fallback")

    def test_cold_browser_lease_always_reaps(self):
        process = Mock()
        with patch.dict(os.environ, {"STUDIO_CHROME_WARM": "0"}), patch.object(browser, "_launch_chrome_cdp", return_value=(process, "ws://example")), patch.object(browser, "close_process") as close:
            with self.assertRaises(RuntimeError):
                with browser.browser_lease("about:blank", 720, 1280, Path(".")) as ws:
                    self.assertEqual(ws, "ws://example")
                    raise RuntimeError("capture failed")
            close.assert_called_once_with(process)

    def test_display_math_is_not_expression_rewriting(self):
        self.assertEqual(display_math_text("x**2 -> 3 * 4"), "x² → 3 × 4")
        self.assertEqual(display_math_text("5 - 2"), "5 − 2")
        self.assertEqual(display_math_text("8/3"), "8/3")
        self.assertEqual(display_math_text("step-by-step"), "step-by-step")

    def test_compact_calculus_replay_retains_results_and_marks(self):
        we = generate_worked_example("definite_integral_area", grade=12, expr="x^2", a=0, b=2)
        text = _compact_replay(we)
        for token in ("show_int", "four_ready", "refine_int", "eight_ready", "2.625", "2.65625", "8/3"):
            self.assertIn(token, text)

    def test_linear_replay_does_not_claim_approximation_error(self):
        we = generate_worked_example("definite_integral_area", grade=12, expr="x", a=0, b=2)
        text = _compact_replay(we)
        self.assertNotIn("approximately", text)


if __name__ == "__main__":
    unittest.main()

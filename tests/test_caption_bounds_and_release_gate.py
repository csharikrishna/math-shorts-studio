"""Regression tests for multi-line caption fitting, release gate enforcement, and CUDA-to-CPU TTS fallback."""
from __future__ import annotations

import contextlib
import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from studio.ai.scene_schema import AnimationEvent, SceneObject, SceneV3, VideoPlanV3
from studio.audio import tts
from studio.captions import CaptionCue, CaptionIR, CaptionWord
from studio.config import FORMATS
from studio.design.spec import default_design_spec
from studio.education.release_gate import audit_bundle
from studio.renderers.hyperframes.browser import _CDPClient, _launch_chrome_cdp, _start_loopback_server, close_process
from studio.renderers.hyperframes.compiler import compile_plan_to_html


class TestCaptionBoundsAndReleaseGate(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("STUDIO_RUN_BROWSER_TESTS") == "1", "Set STUDIO_RUN_BROWSER_TESTS=1 to run Chromium caption tests")
    def test_multiline_captions_never_clip_across_orientations_and_resolutions(self):
        long_text = "Divide the sum by the number of measurements to locate the average level."
        extra_long = "Compare the four-slice midpoint approximation with the eight-slice sum to verify exact convergence."
        plan = VideoPlanV3(
            topic="Caption Safe Zone Regression",
            strategy="k12_capability_lesson",
            scenes=[
                SceneV3(
                    scene_id="s1_cap",
                    purpose="Multi-line caption fit check",
                    narration=f"{long_text} {extra_long}",
                    objects=[SceneObject(id="card", kind="concept_card", label="Title", steps_list=["Step 1"])],
                    events=[AnimationEvent(op="reveal", target_id="card")],
                )
            ],
        )
        timeline = SimpleNamespace(
            beats=[
                SimpleNamespace(
                    id="s1_cap",
                    start_time=0.0,
                    end_time=10.0,
                    speech_end=9.5,
                    marks={},
                    words=[],
                    speaker=None,
                )
            ],
            total_duration=10.0,
        )
        caption_ir = CaptionIR(
            style="editorial",
            cues=[
                CaptionCue(
                    cue_id="c1",
                    beat_id="s1_cap",
                    start_s=0.0,
                    end_s=5.0,
                    lines=["At p the gradient is (-0.535, -0.268),", "with length 0.5984."],
                    words=[
                        CaptionWord(text=w, start_s=i * 0.5, end_s=(i + 1) * 0.5, emphasis=("0.535" in w or "0.268" in w))
                        for i, w in enumerate("At p the gradient is (-0.535, -0.268), with length 0.5984.".split())
                    ],
                ),
                CaptionCue(
                    cue_id="c2",
                    beat_id="s1_cap",
                    start_s=5.0,
                    end_s=10.0,
                    lines=[
                        "Compare the four-slice midpoint",
                        "approximation with the eight-slice sum",
                        "to verify exact convergence.",
                    ],
                ),
            ],
        )

        for fmt in ("widescreen_hd", "shorts_hd", "widescreen_fast", "shorts_fast"):
            prof = FORMATS[fmt]
            with self.subTest(fmt=fmt), tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
                root = Path(td)
                html_str, _ = compile_plan_to_html(
                    plan,
                    default_design_spec(fmt, "light"),
                    audio_timeline=timeline,
                    caption_ir=caption_ir,
                )
                (root / "index.html").write_text(html_str, encoding="utf-8")
                server, port = _start_loopback_server(root)
                proc = None
                cdp = None
                try:
                    profile_dir = root / "chrome_profile"
                    profile_dir.mkdir(parents=True, exist_ok=True)
                    proc, ws_url = _launch_chrome_cdp(f"http://127.0.0.1:{port}/index.html", prof.pixel_width, prof.pixel_height, profile_dir)
                    cdp = _CDPClient(ws_url)
                    cdp.call("Emulation.setDeviceMetricsOverride", {
                        "width": prof.pixel_width,
                        "height": prof.pixel_height,
                        "deviceScaleFactor": 1,
                        "mobile": False,
                    })
                    cdp.call("Page.navigate", {"url": f"http://127.0.0.1:{port}/index.html"})
                    for _ in range(100):
                        ready = cdp.call("Runtime.evaluate", {"expression": "typeof window.__HF_STEP === 'function'", "returnByValue": True})
                        if ready.get("result", {}).get("value"):
                            break
                        import time as _time
                        _time.sleep(0.05)
                    for t_check in (2.0, 7.0):
                        ev = cdp.call("Runtime.evaluate", {
                            "expression": f"""(() => {{
                                window.__HF_STEP({t_check});
                                const band = document.getElementById('caption-band');
                                const txt = document.getElementById('caption-text');
                                const bRect = band.getBoundingClientRect();
                                const tRect = txt.getBoundingClientRect();
                                return {{
                                    scrollH: txt.scrollHeight,
                                    clientH: txt.clientHeight,
                                    scrollW: txt.scrollWidth,
                                    clientW: txt.clientWidth,
                                    bandBottom: bRect.bottom,
                                    textBottom: tRect.bottom,
                                    innerH: window.innerHeight,
                                    fontSize: parseFloat(getComputedStyle(txt).fontSize),
                                    inlineFs: txt.style.fontSize,
                                }};
                            }})()""",
                            "returnByValue": True,
                        })
                        metrics = ev["result"]["value"]
                        self.assertLessEqual(metrics["scrollH"], metrics["clientH"] + 1, f"{fmt}@{t_check}s clipped vertically: {metrics}")
                        self.assertLessEqual(metrics["scrollW"], metrics["clientW"] + 1, f"{fmt}@{t_check}s clipped horizontally: {metrics}")
                        self.assertLessEqual(metrics["bandBottom"], metrics["innerH"], f"{fmt}@{t_check}s band exceeds viewport: {metrics}")
                        self.assertLessEqual(metrics["textBottom"], metrics["innerH"], f"{fmt}@{t_check}s text exceeds viewport: {metrics}")
                        if t_check == 2.0 and fmt in ("widescreen_hd", "shorts_hd"):
                            self.assertEqual(metrics["inlineFs"], "", f"{fmt}@{t_check}s unexpectedly shrank emphasized caption: {metrics}")
                            self.assertGreaterEqual(metrics["fontSize"], 44.0, f"{fmt}@{t_check}s font too small: {metrics}")
                finally:
                    if cdp is not None:
                        try:
                            cdp.close()
                        except Exception:
                            pass
                    if proc is not None:
                        close_process(proc)
                    server.shutdown()
                    server.server_close()

    def test_release_gate_rejects_fast_draft_and_missing_render_jobs(self):
        commit = "b" * 40
        with tempfile.TemporaryDirectory() as td:
            zpath = Path(td) / "draft_bundle.zip"
            with zipfile.ZipFile(zpath, "w") as z:
                z.writestr("manifests/s1.manifest.json", json.dumps({
                    "git_commit_sha": commit,
                    "git_dirty": False,
                    "working_tree_fingerprint": "clean",
                    "qa_approved": True,
                    "production_state": "publication_approved",
                    "format_name": "widescreen_fast",
                    "stream_info": {"width": 1280, "height": 720, "fps": 30.0},
                    "renderer_config": {},
                }))
                z.writestr("tests/full_suite.log", "Ran 10 tests in 1.0s\n\nOK\n")
                z.writestr("release_evidence.json", json.dumps({
                    "evaluated_commit": commit,
                    "critical_defects": [],
                    "full_suite_log_sha256": "deadbeef",
                    "planning_jobs": [{"job_id": f"j{i}", "commit": commit, "success": True, "duration_s": 0.1, "peak_rss_mb": 50.0} for i in range(100)],
                    "reviewers": [],
                }))
            rep = audit_bundle(zpath, commit)
            self.assertFalse(rep["approved"])
            self.assertTrue(any("1080p/60fps HD format" in i for i in rep["issues"]))
            self.assertTrue(any("genuine MP4 rendering workload jobs" in i for i in rep["issues"]))

    def test_kokoro_cuda_init_failure_falls_back_to_cpu(self):
        import numpy as np

        tts._KOKORO_PIPELINES.clear()
        tts._KOKORO_CUDA_FAILED = False
        calls = []

        class _FakeKPipeline:
            def __init__(self, lang_code="a", device="cpu", **_kwargs):
                calls.append(("init", device))
                self.device = device

            def __call__(self, text, voice="af_heart", speed=1.0):
                calls.append(("call", self.device))
                if self.device == "cuda":
                    raise RuntimeError("CUDA out of memory")
                yield SimpleNamespace(audio=np.sin(np.linspace(0.0, 20.0, 4800, dtype=np.float32)) * 0.25, tokens=[])

        fake_kokoro = SimpleNamespace(KPipeline=_FakeKPipeline)
        fake_torch = SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: True),
            inference_mode=contextlib.nullcontext,
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_wav = Path(tmp) / "fallback.wav"
            with patch.dict(os.environ, {"STUDIO_KOKORO_DEVICE": "auto"}):
                with patch.dict("sys.modules", {"kokoro": fake_kokoro, "torch": fake_torch}):
                    tokens, dur, _ = tts._synth_kokoro_trimmed("Two plus two equals four.", "af_heart", 1.0, out_wav)
                    self.assertTrue(out_wav.exists())
                    self.assertGreater(dur, 0.0)
                    self.assertEqual(tokens, [])
                    self.assertTrue(tts._KOKORO_CUDA_FAILED)
                    self.assertEqual(calls, [("init", "cuda"), ("call", "cuda"), ("init", "cpu"), ("call", "cpu")])
        tts._KOKORO_PIPELINES.clear()
        tts._KOKORO_CUDA_FAILED = False


if __name__ == "__main__":
    unittest.main()

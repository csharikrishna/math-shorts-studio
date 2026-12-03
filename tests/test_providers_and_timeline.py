"""Unit tests for AI providers, pronunciation normalization, timelines, knowledge trees, and job caching."""

import tempfile
import unittest
from pathlib import Path

from studio.ai.knowledge import KnowledgeClaim, KnowledgeNode, KnowledgeTree
from studio.audio.pronounce import normalize_for_speech
from studio.audio.tts import AudioTimeline, SyncedBeat
from studio.paths import build_dir, output_dir, plan_path
from studio.providers import FreeOnlyPolicyError, NvidiaProvider, OpenRouterProvider, get_provider
from studio.qa.engine import QualityReport, safe_sympy_from_expr, verify_storyboard_image, verify_symbolic_derivative
from studio.storage.cache import JobStore
from studio.timeline import MasterTimeline


class TestProvidersAndTimeline(unittest.TestCase):
    def test_openrouter_free_only_guard(self):
        p = OpenRouterProvider(api_key="dummy-key", free_only=True)
        with self.assertRaises(FreeOnlyPolicyError):
            p._validate_model("openai/gpt-4o")
        p._validate_model("google/gemma-3-27b-it:free")

    def test_provider_factory(self):
        p = get_provider("ollama", model="qwen2.5:7b")
        self.assertEqual(p.name, "ollama")
        self.assertTrue(p.free_only)

    def test_nvidia_provider_wiring_and_structured_repair(self):
        import os
        from unittest.mock import patch
        from pydantic import BaseModel
        from studio.ai.env import nvidia_api_key

        with patch.dict(os.environ, {"NVIDIA_API_KEY": "nvapi-test-token"}):
            self.assertEqual(nvidia_api_key(), "nvapi-test-token")
            nv = get_provider("nvidia")
        self.assertIsInstance(nv, NvidiaProvider)
        self.assertEqual(nv.name, "nvidia")
        self.assertEqual(nv.default_model, "nvidia/nemotron-3.5-lightning-30b-a3b")
        self.assertEqual(nv.base_url, "https://integrate.api.nvidia.com/v1")

        class _MiniSchema(BaseModel):
            topic: str
            steps: int

        seen_payloads: list[dict] = []

        def _fake_post(payload: dict) -> dict:
            seen_payloads.append(payload)
            if len(seen_payloads) == 1:
                content = 'Here is the JSON:\n```json\n{"topic": "Pendulum"}\n```'
            else:
                content = '{"topic": "Pendulum", "steps": 3}'
            return {"choices": [{"message": {"content": content}}], "usage": {"prompt_tokens": 12, "completion_tokens": 8}}

        nv._post = _fake_post  # type: ignore[method-assign]
        parsed, resp = nv.generate_structured("Describe pendulum", _MiniSchema)
        self.assertEqual((parsed.topic, parsed.steps), ("Pendulum", 3))
        self.assertEqual(resp.provider, "nvidia")
        self.assertEqual(nv.usage.requests, 2)
        self.assertEqual(seen_payloads[0]["response_format"], {"type": "json_object"})
        self.assertEqual(seen_payloads[0]["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(seen_payloads[0]["max_tokens"], 16384)

    def test_pronunciation_normalizer(self):
        self.assertIn("sine of 3x", normalize_for_speech("Look at sin(3x)"))
        self.assertIn("the sum", normalize_for_speech("Compute Σ"))
        self.assertIn("as x approaches infinity", normalize_for_speech("x → ∞"))

    def test_master_timeline_and_exports(self):
        audio = AudioTimeline(
            voice="am_michael",
            rate="-4%",
            master_voice_wav="voice.wav",
            total_duration=4.0,
            beats=[
                SyncedBeat("b1", "Hello world.", "Hello world", "b1.wav", 0.25, 2.0, 1.5, 1.75, [["Hello", 0.25, 0.8, False]], {}),
                SyncedBeat("b2", "Second beat.", "Second beat", "b2.wav", 2.0, 4.0, 1.75, 2.0, [["Second", 2.0, 2.5, True]], {}),
            ],
        )
        mt = MasterTimeline(audio=audio)
        self.assertEqual(mt.validate(), [])
        with tempfile.TemporaryDirectory() as td:
            files = mt.export_subtitles(Path(td), "test")
            self.assertTrue(files["vtt"].read_text(encoding="utf-8").startswith("WEBVTT"))
            self.assertIn("Hello world", files["srt"].read_text(encoding="utf-8"))
            self.assertIn("Second beat.", files["transcript"].read_text(encoding="utf-8"))

    def test_knowledge_tree_and_repurposing(self):
        tree = KnowledgeTree(
            topic="Fourier Analysis",
            nodes=[
                KnowledgeNode(
                    node_id="gibbs",
                    title="Gibbs Phenomenon",
                    claims=[KnowledgeClaim(statement="Overshoot approaches 8.949%", kind="identity")],
                    short_hook_idea="Why does a sharp corner always overshoot by 9%?",
                )
            ],
        )
        shorts = tree.derive_short_topics()
        self.assertEqual(len(shorts), 1)
        self.assertEqual(shorts[0]["node_id"], "gibbs")

    def test_sqlite_job_store_and_cache(self):
        with tempfile.TemporaryDirectory() as td:
            store = JobStore(Path(td) / "jobs.db")
            store.upsert_job("j1", "Fourier", "render", "done", {"fps": 60})
            job = store.get_job("j1")
            self.assertIsNotNone(job)
            self.assertEqual(job["status"], "done")
            h = store.content_hash({"a": 1})
            self.assertEqual(len(h), 16)
            store.close()

    def test_sympy_and_visual_qa(self):
        chk = verify_symbolic_derivative("sin(3*x)", "3*cos(3*x)")
        self.assertTrue(chk.passed)
        # Malicious input must be rejected by AST whitelist
        with self.assertRaises(ValueError):
            safe_sympy_from_expr("__import__('os').system('echo pwn')")
        # Empty QualityReport must never silently pass
        self.assertFalse(QualityReport().passed)
        sb = build_dir() / "AI_explain_simply_step_by_step_how_adding_smooth_si_shorts_hd" / "AI_explain_simply_step_by_step_how_adding_smooth_si_raw.storyboard.png"
        if sb.exists():
            vchk = verify_storyboard_image(sb)
            self.assertTrue(vchk.passed)

    def test_video_plan_v2_validation(self):
        from studio.ai.multi_schema import VideoPlan
        from studio.ai.validate_multi import validate_video_plan

        v2 = VideoPlan.model_validate_json(plan_path("fourier_multi_scene.json").read_text(encoding="utf-8"))
        self.assertEqual(validate_video_plan(v2), [])

        # Negative test: duplicate scene_id and negative harmonic
        bad = v2.model_copy(deep=True)
        bad.scenes[1].scene_id = bad.scenes[0].scene_id
        bad.scenes[-1].primitive.harmonics = [-1, 3]
        issues = validate_video_plan(bad)
        self.assertTrue(any("unique" in i for i in issues))
        self.assertTrue(any("positive harmonics" in i for i in issues))

    def test_taylor_v21_math_consistency_and_bar_chart(self):
        from studio.ai.multi_schema import VideoPlan
        from studio.ai.validate_multi import validate_video_plan

        t_plan = VideoPlan.model_validate_json(
            plan_path("taylor_series_cos_x.json").read_text(encoding="utf-8")
        )
        self.assertEqual(validate_video_plan(t_plan), [])
        s6 = next(s for s in t_plan.scenes if s.scene_id == "s6_degree_eight")
        self.assertIn("P_8", s6.formula or "")
        s7 = next(s for s in t_plan.scenes if s.scene_id == "s7_factorials")
        self.assertEqual(s7.primitive.kind, "bar_chart")
        self.assertTrue(s7.primitive.log_scale)
        self.assertAlmostEqual(s7.primitive.values[2], 1.0 / 24.0, places=6)

        # Negative test: bar_chart with log_scale=True and non-positive value must fail
        bad_bar = t_plan.model_copy(deep=True)
        bad_bar.scenes[6].primitive.values = [1.0, 0.0]
        self.assertTrue(any("strictly positive" in i for i in validate_video_plan(bad_bar)))

    def test_media_streams_qa_on_existing_video(self):
        from studio.qa.engine import verify_media_streams

        v = output_dir() / "V2_fourier_v2_benchmark_shorts_hd.mp4"
        if v.exists():
            chk = verify_media_streams(v)
            self.assertEqual(chk.name, "media_streams")


if __name__ == "__main__":
    unittest.main()

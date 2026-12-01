"""Regression gates for the reviewed K-12 workspace (no GPU or paid API needed)."""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import sympy as sp

from studio.education.safe_math import choice_key, numeric_value, parse_school_expression
from studio.education.workspace_store import DraftStore, atomic_json, digest
from studio.education.profiles import LessonRequest
from studio.education.capabilities import resolve_topic_capability
from studio.education.reviewed_lesson import build_reviewed_draft, check_request, read_render_draft
from studio.education import studio_app


class TestDraftStore(unittest.TestCase):
    def test_roundtrip_and_deduplication(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = DraftStore(Path(tmp))
            payload = {"plan": {"scenes": [1, 2]}, "seed": 42, "name": "π"}
            key = store.put(payload)
            self.assertEqual(key, store.put(dict(reversed(list(payload.items())))))
            self.assertEqual(key, digest(payload))
            self.assertEqual(store.get(key), payload)
            self.assertNotEqual(key, store.put({**payload, "seed": 43}))

    def test_corruption_and_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = DraftStore(Path(tmp))
            key = store.put({"x": 1})
            (Path(tmp) / (key + ".json")).write_text('{"x":2}')
            with self.assertRaises(ValueError):
                store.get(key)
            with self.assertRaises(ValueError):
                store.put({"x": 1})
            for key in ("../secret", "a" * 63, "A" * 64, "a" * 64 + "\n"):
                with self.assertRaises(ValueError):
                    store.get(key)

    def test_failed_serialization_preserves_previous_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "jobs.json"
            atomic_json(p, {"old": True})
            with self.assertRaises(ValueError):
                atomic_json(p, {"new": float("nan")})
            self.assertEqual(json.loads(p.read_text()), {"old": True})
            self.assertEqual(len(list(Path(tmp).iterdir())), 1)


class TestSafeMath(unittest.TestCase):
    def test_exact_arithmetic(self):
        self.assertEqual(choice_key("1/2"), choice_key("2/4"))
        self.assertEqual(choice_key("0.5"), choice_key("50%"))
        self.assertEqual(choice_key("x = 3, x = 4"), choice_key("x = 4, x = 3"))
        self.assertAlmostEqual(numeric_value("-sqrt(2)/2"), -2**0.5/2)
        self.assertNotEqual(choice_key("1/1000000"), choice_key("1/1000001"))

    def test_polynomials(self):
        x = sp.Symbol("x", real=True)
        p = parse_school_expression("0.5*x^2+2*x-1", variable=x)
        self.assertEqual(sp.diff(p, x).subs(x, 2), 4)
        self.assertEqual(sp.integrate(p, (x, 0, 2)), sp.Rational(10, 3))

    def test_unsafe_or_unbounded_expressions(self):
        x = sp.Symbol("x")
        for expr in ('__import__("os").getcwd()', "x.__class__", "1/0", "sqrt(-1)",
                     "9**999999", "(x**8)**8", "1/x", "x**0.5", "[1,2]", "1e999", "2**(2**8)"):
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                parse_school_expression(expr, variable=x)


class TestReviewedLessons(unittest.TestCase):
    def setUp(self):
        self.req = LessonRequest(grade=5, board="curriculum_neutral",
                                 topic="Equivalent fractions", duration_minutes=3)
        self.topics = ["Equivalent fractions", "Adding fractions with different denominators"]

    def test_compound_plan_contains_distinct_objectives_and_unique_ids(self):
        draft = build_reviewed_draft(self.req, topics=self.topics, seed=71)
        _, plan = read_render_draft(draft)
        self.assertEqual(draft["topics"], self.topics)
        self.assertEqual(len(draft["modules"]), 2)
        self.assertEqual(plan.target_duration_s, 180)
        self.assertEqual([m["worked_seed"] for m in draft["modules"]], [71, 1080])
        self.assertEqual([m["instructional_plan"]["capability_id"] for m in draft["modules"]],
                         ["equivalent_fractions", "fraction_addition"])
        ids = [o.id for scene in plan.scenes for o in scene.objects]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(any(s.scene_id.startswith("m01__") for s in plan.scenes))
        self.assertTrue(any(s.scene_id.startswith("m02__") for s in plan.scenes))
        self.assertEqual(draft["preflight"]["issues"], [])
        for module in draft["modules"]:
            self.assertEqual(module["spec"]["curriculum_ref"]["board"], "curriculum_neutral")
            ip = module["instructional_plan"]
            self.assertNotEqual(ip["worked_example"]["problem"], ip["practice_question"]["question"])

    def test_seed_and_tamper_detection(self):
        req = self.req.model_copy(update={"duration_minutes": 1.5})
        a = build_reviewed_draft(req, seed=71)
        b = build_reviewed_draft(req, seed=72)
        self.assertNotEqual(digest(a), digest(b))
        self.assertEqual(a["modules"][0]["worked_seed"], 71)
        bad = copy.deepcopy(a)
        bad["plan"]["title"] += " edited"
        with self.assertRaises(ValueError):
            read_render_draft(bad)
        bad = copy.deepcopy(a)
        bad["source_commit"] = "changed"
        with self.assertRaises(ValueError):
            read_render_draft(bad)

    def test_explicit_scope_and_time_budget(self):
        for req, topics in (
            (self.req, [self.topics[0], self.topics[0]]),
            (self.req.model_copy(update={"duration_minutes": 1.5}), self.topics),
            (self.req.model_copy(update={"grade": 1}), self.topics),
            (self.req.model_copy(update={"language": "Tamil"}), self.topics),
            (self.req, ["Add 2/3 + 1/5"]),
            (self.req, ["Find area of 5 by 9 rectangle"]),
            (self.req, ["Decimal subtraction"]),
        ):
            with self.subTest(topics=topics), self.assertRaises(ValueError):
                check_request(req, topics, 71)

    def test_unsupported_nearby_operations(self):
        for topic, grade in (("Decimal subtraction", 5), ("Multiplication of fractions", 5),
                             ("HCF and LCM", 6), ("Percentage discounts", 7),
                             ("Coordinate midpoint", 9), ("Trigonometric identities", 10),
                             ("Sine and cosine identities", 10), ("Negative exponents", 8)):
            with self.subTest(topic=topic):
                self.assertFalse(resolve_topic_capability(topic, grade).supported)


class TestWorkspaceHTTP(unittest.TestCase):
    def test_preview_then_render_uses_same_saved_seed(self):
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(studio_app, "JOBS_STORE_PATH", Path(tmp) / "jobs.json"), \
                patch.object(studio_app, "OUTPUT_DIR", Path(tmp) / "output"), \
                patch.object(studio_app, "_JOBS", {}), \
                patch.object(studio_app, "_CANCEL_EVENTS", {}), \
                patch.object(studio_app.threading.Thread, "start") as start:
            # No HTTP thread is needed to test submission: the persisted draft and
            # queue contract are tested directly, with the worker start suppressed.
            req = LessonRequest(grade=5, topic="Equivalent fractions")
            payload = build_reviewed_draft(req, seed=71)
            draft_id = studio_app._draft_store().put(payload)
            with patch.object(studio_app, "build_reviewed_draft", side_effect=AssertionError("must not replan")):
                job = studio_app._enqueue(draft_id)
            job_id = job["job_id"]
            self.assertEqual(studio_app._JOBS[job_id]["seed"], 71)
            self.assertEqual(studio_app._JOBS[job_id]["plan_sha256"], payload["plan_sha256"])
            self.assertEqual(studio_app._JOBS[job_id]["draft_id"], draft_id)
            self.assertEqual(json.loads((Path(tmp) / "jobs.json").read_text())[job_id]["seed"], 71)

    def test_http_rejects_unreviewed_render_and_cross_origin(self):
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(studio_app, "JOBS_STORE_PATH", Path(tmp) / "jobs.json"), \
                patch.object(studio_app, "OUTPUT_DIR", Path(tmp) / "output"):
            server, url = studio_app.create_studio_server(port=0, use_llm=False)
            try:
                for body, origin, status in (({"topic": "Equivalent fractions"}, None, 400),
                                             ({"draft_id": "a"*64}, None, 404),
                                             ({"draft_id": "a"*64}, "https://example.org", 403)):
                    headers = {"Content-Type": "application/json"}
                    if origin:
                        headers["Origin"] = origin
                    req = Request(url + "api/jobs", data=json.dumps(body).encode(), headers=headers, method="POST")
                    with self.assertRaises(HTTPError) as err:
                        urlopen(req, timeout=5)
                    self.assertEqual(err.exception.code, status)
            finally:
                server.shutdown()
                server.server_close()

    def test_two_pass_loudnorm_and_limiter_graph(self):
        import math
        import struct
        import wave
        from studio.audio.master import build_audio_mix_graph, measure_loudnorm_filter, prepare_synchronized_audio
        from studio.audio.tts import find_ffmpeg
        from studio.qa.engine import verify_audio_loudness

        graph_pass1 = build_audio_mix_graph(0, 1, sfx_idx=None)
        self.assertIn("[0:a]", graph_pass1)
        self.assertIn("[1:a]", graph_pass1)
        self.assertNotIn("[2:a]", graph_pass1)
        assembly_src = (Path(__file__).resolve().parents[1] / "studio" / "renderers" / "hyperframes" / "assembly.py").read_text(encoding="utf-8")
        master_src = (Path(__file__).resolve().parents[1] / "studio" / "audio" / "master.py").read_text(encoding="utf-8")
        self.assertIn("prepare_synchronized_audio(", assembly_src)
        self.assertIn("build_audio_mix_graph(0, 1, sfx_idx=None", master_src)
        self.assertIn("alimiter=limit=-2.0dB", master_src)
        with tempfile.TemporaryDirectory() as tmp:
            v_wav, b_wav = Path(tmp) / "v.wav", Path(tmp) / "b.wav"
            samples = b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * 440 * i / 48000))) for i in range(48000))
            for p in (v_wav, b_wav):
                with wave.open(str(p), "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(48000)
                    wf.writeframes(samples)
            ln = measure_loudnorm_filter(find_ffmpeg(), ["-i", str(v_wav), "-i", str(b_wav)], graph_pass1)
            self.assertIn("measured_I=", ln)
            self.assertIn(":linear=true", ln)
            mastered = prepare_synchronized_audio(find_ffmpeg(), v_wav, b_wav, Path(tmp) / "master.wav", samples=48000)
            with wave.open(str(mastered), "rb") as wf:
                self.assertEqual((wf.getnframes(), wf.getframerate(), wf.getnchannels()), (48000, 48000, 2))
            loudness = verify_audio_loudness(mastered)
            self.assertTrue(loudness.passed, loudness.detail)


if __name__ == "__main__":
    unittest.main()

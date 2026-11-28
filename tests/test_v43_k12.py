"""Mandatory V4.3 behavioral regression tests for capability-based K-12 planning and semantic truthfulness."""

from __future__ import annotations

import json
import unittest
import urllib.error
import urllib.request

from studio.ai.v3_schema import SceneObject, SceneV3, VideoPlanV3
from studio.ai.visual_intelligence import verify_beat_narration_semantics
from studio.education import LessonRequest, resolve_topic_capability
from studio.education.math_engine import _canonical_choice_key, generate_practice_question, generate_worked_example
from studio.education.planner import UnsupportedTopicError, generate_k12_lesson_plan
from studio.education.studio_app import create_studio_server


class TestV43CapabilityAndTruthfulness(unittest.TestCase):
    def test_rejects_topic_substitution_failures(self) -> None:
        # 1. Class 1 concrete addition must resolve addition_concrete, NOT negative integer addition
        r1 = resolve_topic_capability("Addition using objects", 1)
        self.assertTrue(r1.supported)
        assert r1.capability is not None
        self.assertEqual(r1.capability.capability_id, "addition_concrete")
        _, p1, inst1 = generate_k12_lesson_plan(LessonRequest(grade=1, topic="Addition using objects"))
        self.assertEqual(inst1.capability_id, "addition_concrete")
        self.assertGreaterEqual(inst1.worked_example.params["a"], 0)
        self.assertGreaterEqual(inst1.worked_example.params["b"], 0)
        self.assertNotIn("-", inst1.worked_example.final_answer)

        # 2. Class 4 equivalent fractions must resolve equivalent_fractions, NOT fraction_addition
        r4 = resolve_topic_capability("Equivalent fractions", 4)
        self.assertTrue(r4.supported)
        assert r4.capability is not None
        self.assertEqual(r4.capability.capability_id, "equivalent_fractions")
        _, _, inst4 = generate_k12_lesson_plan(LessonRequest(grade=4, topic="Equivalent fractions"))
        self.assertEqual(inst4.capability_id, "equivalent_fractions")

        # 3. Class 10 trigonometry must resolve right_triangle_trig, NOT secant_to_tangent calculus
        r10 = resolve_topic_capability("Trigonometric ratios in right triangles", 10)
        self.assertTrue(r10.supported)
        assert r10.capability is not None
        self.assertEqual(r10.capability.capability_id, "right_triangle_trig")
        _, p10, inst10 = generate_k12_lesson_plan(LessonRequest(grade=10, topic="Trigonometric ratios in right triangles"))
        self.assertEqual(inst10.capability_id, "right_triangle_trig")
        joined_nar = " ".join(s.narration.lower() for s in p10.scenes)
        self.assertIn("triangle", joined_nar)
        self.assertNotIn("derivative", joined_nar)

        # 4. Unsupported topics must fail explicitly instead of silently falling back to calculus
        with self.assertRaises(UnsupportedTopicError):
            generate_k12_lesson_plan(LessonRequest(grade=9, topic="Stokes theorem on differential manifolds"))

    def test_no_raw_dicts_or_json_in_narration_or_captions(self) -> None:
        _, p12, inst12 = generate_k12_lesson_plan(LessonRequest(grade=12, topic="Derivatives and tangent lines"))
        self.assertEqual(inst12.capability_id, "secant_to_tangent")
        for sc in p12.scenes:
            self.assertNotIn("[{", sc.narration)
            self.assertNotIn("secant_slope", sc.narration)
        self.assertEqual(verify_beat_narration_semantics(p12), [])

        bad = VideoPlanV3(
            topic="Bad",
            scenes=[
                SceneV3(
                    scene_id="s_raw",
                    purpose="Leak test",
                    narration="Look at [{'h': 1.0, 'secant_slope': 3.0}].",
                    objects=[SceneObject(id="c1", kind="concept_card", label="Bad", steps_list=["x"])],
                )
            ],
        )
        self.assertTrue(any("raw programming dict" in msg for msg in verify_beat_narration_semantics(bad)))

    def test_independent_practice_distinct_and_non_equivalent_choices(self) -> None:
        for cap_id in ("addition_concrete", "place_value", "multiplication_array", "equivalent_fractions", "fraction_addition", "linear_equation", "quadratic_equation", "right_triangle_trig", "secant_to_tangent"):
            we = generate_worked_example(cap_id)
            pq = generate_practice_question(cap_id, grade=7, seed=19, worked=we)
            self.assertNotEqual(pq.question, we.problem)
            keys = [_canonical_choice_key(ch) for ch in pq.choices]
            self.assertEqual(len(keys), 4)
            self.assertEqual(len(set(keys)), 4, f"Equivalent choices found in {cap_id}: {pq.choices}")
            self.assertEqual(pq.choices[pq.correct_index], pq.correct_answer)

        # Confirm seed randomizes answer placement away from always index 0
        positions = {generate_practice_question("fraction_addition", grade=5, seed=sd).correct_index for sd in range(1, 15)}
        self.assertGreater(len(positions), 1)

    def test_standard_lesson_word_count_covers_3_to_8_min(self) -> None:
        spec, plan, _ = generate_k12_lesson_plan(
            LessonRequest(grade=5, topic="Adding fractions with different denominators", duration_minutes=4.5)
        )
        self.assertEqual(spec.production_mode, "standard_lesson")
        self.assertGreaterEqual(len(plan.scenes), 7)
        words = sum(len(s.narration.split()) for s in plan.scenes)
        self.assertGreaterEqual(words, 360)

    def test_studio_api_rejects_unsupported_topic_and_exposes_capabilities(self) -> None:
        srv, url = create_studio_server(port=0, use_llm=False)
        try:
            with urllib.request.urlopen(url + "api/capabilities", timeout=5) as r:
                caps = json.loads(r.read().decode("utf-8"))["capabilities"]
                self.assertGreaterEqual(len(caps), 11)
            bad_req = urllib.request.Request(
                url + "api/generate",
                data=json.dumps({"grade": 10, "topic": "Fourier optics diffraction integrals"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(bad_req, timeout=5)
            self.assertEqual(ctx.exception.code, 422)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()

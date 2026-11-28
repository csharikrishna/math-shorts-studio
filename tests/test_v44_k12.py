"""Behavioral regression tests for V4.4 intelligent K-12 teaching, keyframed math animations, and Studio cancellation."""

from __future__ import annotations

import json
import unittest
import urllib.request

from studio.ai.v3_schema import SceneObject, SceneV3, VideoPlanV3
from studio.ai.visual_intelligence import verify_beat_narration_semantics
from studio.education import (
    MATH_CAPABILITIES,
    LessonRequest,
    generate_worked_example,
    resolve_topic_capability,
)
from studio.education.planner import UnsupportedTopicError, generate_k12_lesson_plan, verify_narration_preserves_math
from studio.education.studio_app import create_studio_server
from studio.renderers.hyperframes.compiler import compile_plan_to_html
from studio.design.spec import default_design_spec


class TestV44IntelligentTeaching(unittest.TestCase):
    def test_seeded_problem_variation_and_grade_enforcement(self) -> None:
        self.assertGreaterEqual(len(MATH_CAPABILITIES), 19)
        # Same seed reproducible; different seeds vary actual problem parameters
        w1 = generate_worked_example("addition_concrete", grade=1, difficulty="foundational", seed=1)
        w1b = generate_worked_example("addition_concrete", grade=1, difficulty="foundational", seed=1)
        w2 = generate_worked_example("addition_concrete", grade=1, difficulty="challenge", seed=9)
        self.assertEqual(w1.params, w1b.params)
        self.assertNotEqual(w1.params, w2.params)

        # Severe grade mismatch (Class 2 child asking for Derivatives) must be blocked without override
        res_bad = resolve_topic_capability("Derivatives and tangent lines", 2)
        self.assertFalse(res_bad.supported)
        self.assertFalse(res_bad.grade_appropriate)
        with self.assertRaises(UnsupportedTopicError):
            generate_k12_lesson_plan(LessonRequest(grade=2, topic="Derivatives and tangent lines"))

        # Explicit advanced override allows it with grade_fit_warning
        _, _, inst_adv = generate_k12_lesson_plan(
            LessonRequest(grade=2, topic="Derivatives and tangent lines"),
            allow_out_of_band=True,
        )
        self.assertTrue(bool(inst_adv.grade_fit_warning))

    def test_fixed_v43_visuals_and_true_keyframed_animations(self) -> None:
        # Class 1: matching block icons + progressive count & number line hop keyframes
        _, p1, _ = generate_k12_lesson_plan(LessonRequest(grade=1, topic="Addition using objects"), worked_seed=3)
        s1_objs = {o.id: o for o in p1.scenes[0].objects}
        self.assertNotIn("star", s1_objs["grp_b"].text or "")
        self.assertNotIn("stars", p1.scenes[0].narration.lower())
        s2_objs = {o.id: o for o in p1.scenes[1].objects}
        self.assertGreaterEqual(len(s2_objs["grp_sum"].sweep_keyframes), 3)
        self.assertGreaterEqual(len(s2_objs["nl_sum"].sweep_keyframes), 2)

        # Class 4 & 5: continuous subdivision keyframes
        _, p4, _ = generate_k12_lesson_plan(LessonRequest(grade=4, topic="Equivalent fractions"), worked_seed=5)
        self.assertGreaterEqual(len(p4.scenes[0].objects[0].sweep_keyframes), 2)
        self.assertEqual(verify_beat_narration_semantics(p4), [])

        # Class 10: dynamic right triangle labels (not hardcoded 3-4-5 when legs vary)
        _, p10, inst10 = generate_k12_lesson_plan(LessonRequest(grade=10, topic="Trigonometric ratios in right triangles"), worked_seed=12)
        opp, adj = inst10.worked_example.params["opp"], inst10.worked_example.params["adj"]
        obj_ids_10 = {o.id: o for o in p10.scenes[0].objects}
        self.assertIn("tr_right_sq", obj_ids_10)
        self.assertIn("tr_theta_arc", obj_ids_10)
        self.assertIn(f"{opp:g}", obj_ids_10["tr_poly"].label)
        self.assertIn(f"{adj:g}", obj_ids_10["tr_poly"].label)

        # Class 12: true parameter-driven secant convergence keyframes + HTML compile
        _, p12, _ = generate_k12_lesson_plan(LessonRequest(grade=12, topic="Derivatives and tangent lines"), worked_seed=8)
        objs_12 = {o.id: o for o in p12.scenes[0].objects}
        self.assertGreaterEqual(len(objs_12["c_secant"].sweep_keyframes), 4)
        self.assertGreaterEqual(len(objs_12["c_secant_pt"].sweep_keyframes), 4)
        self.assertEqual(verify_beat_narration_semantics(p12), [])
        html_12, _ = compile_plan_to_html(p12, default_design_spec("widescreen_hd", "midnight_studio"))
        self.assertIn("Pause & Think", html_12)

        # Practice think pause & countdown timer enabled
        s_prac = next(s for s in p12.scenes if s.scene_id == "s3_practice_think")
        self.assertGreaterEqual(s_prac.think_pause_s, 3.0)
        self.assertTrue(s_prac.countdown_timer)

    def test_semantic_animation_qa_and_narration_preservation_guard(self) -> None:
        bad_secant = VideoPlanV3(
            topic="Derivatives",
            scenes=[
                SceneV3(
                    scene_id="s_static",
                    purpose="Static secant",
                    narration="As the second point slides closer, the secant rotates right onto the tangent!",
                    objects=[SceneObject(id="ln", kind="line", coords=[0.0, 0.0], end_coords=[1.0, 1.0])],
                )
            ],
        )
        self.assertTrue(any("secant/point sweep_keyframes" in m for m in verify_beat_narration_semantics(bad_secant)))

        _, plan, inst = generate_k12_lesson_plan(LessonRequest(grade=5, topic="Adding fractions with different denominators"))
        corrupted = {sc.scene_id: sc.narration.replace(inst.practice_question.correct_answer, "99/100") for sc in plan.scenes}
        ok, errs = verify_narration_preserves_math(corrupted, plan.scenes, inst.worked_example, inst.practice_question)
        self.assertFalse(ok)
        self.assertTrue(any("missing verified answer" in e for e in errs))

    def test_expanded_capabilities_and_studio_endpoints(self) -> None:
        for g, topic in [
            (2, "Subtraction using objects"),
            (4, "Division sharing equal groups"),
            (5, "Decimals on hundredths grids"),
            (6, "Factors and multiples"),
            (7, "Area and perimeter of rectangles"),
            (8, "Exponents and powers"),
            (8, "Coordinate plane slope"),
            (9, "Statistics mean and median"),
            (12, "Definite integrals and Riemann sums"),
        ]:
            _, pl, ins = generate_k12_lesson_plan(LessonRequest(grade=g, topic=topic))
            self.assertEqual(verify_beat_narration_semantics(pl), [], f"Semantic error on {topic}")
            self.assertTrue(ins.worked_example.verified)

        srv, url = create_studio_server(port=0, use_llm=False)
        try:
            req = urllib.request.Request(
                url + "api/export-exercises",
                data=json.dumps({"grade": 7, "topic": "Ratios and percentages", "seed": 77}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as r:
                ex_data = json.loads(r.read().decode("utf-8"))
                self.assertIn("worked_example", ex_data)
                self.assertIn("practice_question", ex_data)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()

"""Acceptance gates for linear midpoint exactness, Riemann precision, constructive slope keyframes, and QA coverage caps."""
from __future__ import annotations

import unittest
from fractions import Fraction

from studio.ai.scene_schema import AnimationEvent, SceneObject, SceneV3, VideoPlanV3
from studio.ai.validate_scene import validate_scene_plan
from studio.education.math_engine import (
    exact_coordinate_slope,
    exact_definite_integral,
    exact_statistics_mean_median,
    generate_worked_example,
)
from studio.education.planner import _build_hook_and_visual_scenes, generate_k12_lesson_plan
from studio.education.profiles import LessonRequest
from studio.education.visual_progressions import median_indices, midpoint_rectangles, sorting_states
from studio.qa.engine import audit_educational_quality


class TestCompositionalAcceptanceGates(unittest.TestCase):
    def test_riemann_precision_and_linear_midpoint_exactness(self):
        # Mandatory nonlinear case: x^2 on [0, 2]
        quad = exact_definite_integral("x**2", 0, 2)
        self.assertEqual(quad["riemann_n4"], 2.625)
        self.assertEqual(quad["riemann_n8"], 2.65625)
        self.assertEqual(quad["integral_exact_text"], "8/3")
        self.assertFalse(quad["midpoint_exact"])

        # Mandatory decimal-bound case: x^2 on [0.5, 1.5]
        dec = exact_definite_integral("x**2", 0.5, 1.5)
        self.assertEqual(dec["integral_exact_text"], "13/12")
        self.assertFalse(dec["midpoint_exact"])

        # Mandatory linear case: x on [0, 2] -> midpoint is already exact!
        lin = exact_definite_integral("x", 0, 2)
        self.assertEqual(lin["riemann_n4"], 2.0)
        self.assertEqual(lin["riemann_n8"], 2.0)
        self.assertEqual(lin["integral_exact_text"], "2")
        self.assertTrue(lin["midpoint_exact"])

        # Verify planner narration for linear function does not falsely claim approximation error reduction
        req = LessonRequest(grade=12, topic="Definite integral")
        spec, _, _ = generate_k12_lesson_plan(req)
        worked = generate_worked_example("definite_integral_area", grade=12, expr="x", a=0, b=2)
        s1, _ = _build_hook_and_visual_scenes("definite_integral_area", spec, worked, "16:9")
        self.assertIn("already exact", s1.narration.lower())
        info = next(o for o in s1.objects if o.id == "int_info")
        self.assertTrue(any("exact for linear" in step.lower() for step in info.steps_list))

        # Signed midpoint rectangles and invalid bounds
        signed_rects = midpoint_rectangles(lambda x: x - 1.0, 0.0, 2.0, 4)
        self.assertEqual(len(signed_rects), 4)
        self.assertLess(signed_rects[0][1], 0.0)
        self.assertGreater(signed_rects[-1][3], 0.0)
        with self.assertRaises(ValueError):
            midpoint_rectangles(lambda x: x, 2.0, 1.0, 4)

    def test_constructive_slope_keyframes_and_vertical_rejection(self):
        with self.assertRaises(ValueError):
            exact_coordinate_slope(3, 1, 3, 5)
        with self.assertRaises(ValueError):
            exact_coordinate_slope(2, 4, 2, 4)

        req = LessonRequest(grade=8, topic="Coordinate points")
        spec, _, _ = generate_k12_lesson_plan(req)
        # Negative run & negative slope: (4, 1) -> (1, 7), dx = -3, dy = 6, slope = -2
        worked = generate_worked_example("coordinate_points", grade=8, x1=4, y1=1, x2=1, y2=7)
        self.assertEqual(worked.final_answer, "-2")
        s1, _ = _build_hook_and_visual_scenes("coordinate_points", spec, worked, "16:9")
        for oid in ("co_line", "co_run", "co_rise"):
            obj = next(o for o in s1.objects if o.id == oid)
            self.assertEqual(len(obj.sweep_keyframes), 9, f"{oid} should use intermediate keyframes")
            self.assertEqual(obj.sweep_keyframes[0].u, 0.0)
            self.assertEqual(obj.sweep_keyframes[-1].u, 1.0)
        # Zero rise: horizontal line has no co_rise/co_run
        worked_zero = generate_worked_example("coordinate_points", grade=8, x1=-2, y1=3, x2=4, y2=3)
        self.assertEqual(worked_zero.final_answer, "0")
        s1_zero, _ = _build_hook_and_visual_scenes("coordinate_points", spec, worked_zero, "16:9")
        self.assertFalse(any(o.id == "co_rise" for o in s1_zero.objects))

    def test_statistics_sorting_median_and_exact_fractional_mean(self):
        # Even-length unsorted with duplicates and nonterminating mean: [5, 2, 5, 1, 4, 2] -> sum=19, mean=19/6, median=3
        vals = [5, 2, 5, 1, 4, 2]
        states = sorting_states(vals)
        self.assertEqual(states[-1], sorted(vals))
        self.assertTrue(all(sorted(st) == sorted(vals) for st in states))
        self.assertEqual(median_indices(len(vals)), [2, 3])
        st = exact_statistics_mean_median(vals)
        self.assertEqual(st["mean"], "19/6")
        self.assertEqual(Fraction(st["mean"]), Fraction(19, 6))
        self.assertEqual(st["median"], "3")

    def test_zero_contract_k12_plan_capped_at_90_and_not_evaluated(self):
        plan = VideoPlanV3(
            topic="Static K12 Test",
            strategy="k12_capability_lesson",
            scenes=[
                SceneV3(
                    scene_id="s1",
                    purpose="Static card",
                    narration="Read this static card carefully.",
                    objects=[SceneObject(id="card", kind="concept_card", label="Title", steps_list=["One step"])],
                    events=[AnimationEvent(op="reveal", target_id="card")],
                )
            ],
        )
        self.assertEqual(validate_scene_plan(plan), [])
        rep = audit_educational_quality(plan=plan, topic="Static K12 Test", title="Static K12 Test", format_name="widescreen_hd")
        self.assertEqual(rep.category_statuses.get("semantic_state_alignment"), "not_evaluated")
        self.assertLessEqual(rep.overall_score, 90.0)


if __name__ == "__main__":
    unittest.main()

"""Acceptance gates for mandatory math cases, semantic fault injection, AI director fallback, and process cleanup."""
from __future__ import annotations

import subprocess
import sys
import unittest
from fractions import Fraction

from studio.ai.validate_scene import validate_scene_plan
from studio.education.capabilities import resolve_topic_capability
from studio.education.director import TeachingDirective, choose_directive
from studio.education.math_engine import (
    exact_definite_integral,
    generate_practice_question,
    generate_worked_example,
    ratio_and_percentage_steps,
)
from studio.education.planner import generate_k12_lesson_plan
from studio.education.profiles import LessonRequest
from studio.education.visual_progressions import percent_model, row_counts, sharing_states
from studio.renderers.hyperframes.browser import close_process
from studio.renderers.hyperframes.semantic_timeline import checkpoint, compare_observation


class _FakeProvider:
    def __init__(self, directive: TeachingDirective | None = None, *, error: Exception | None = None):
        self.directive = directive
        self.error = error
        self.provider_name = "gemini"
        self.name = "gemini"
        self.model = "gemini-2.5-flash"

    def generate_structured(self, prompt, schema, temperature=0.2):
        if self.error is not None:
            raise self.error
        return self.directive, type("Resp", (), {"prompt_tokens": 42, "completion_tokens": 18, "latency_s": 0.12})()


class TestSemanticAcceptanceGates(unittest.TestCase):
    def test_mandatory_mathematical_cases_and_unsupported_bounds(self):
        # 1. Division: 14 among 4 = 3 each, remainder 2
        div_we = generate_worked_example("division_sharing", grade=4, total=14, groups=4)
        self.assertEqual(div_we.final_answer, "3 remainder 2")
        states = sharing_states(14, 4)
        self.assertEqual(states[-1].distributed, 12)
        self.assertEqual(states[-1].remaining, 2)
        self.assertTrue(all(s.distributed + s.remaining == 14 for s in states))

        # 2. Percentages: 1/8 = 12.5%, 1/3 = 100/3%
        p_eighth = ratio_and_percentage_steps(1, 8)
        self.assertEqual(p_eighth["percent"], "12.5%")
        self.assertEqual(percent_model(1, 8), (Fraction(25, 2), None))
        p_third = ratio_and_percentage_steps(1, 3)
        self.assertEqual(p_third["percent"], "100/3%")
        self.assertEqual(percent_model(1, 3), (Fraction(100, 3), None))

        # 3. Multiplication 3 x 4 = 12 and progressive rectangular array
        mul_we = generate_worked_example("area_perimeter", grade=4, width=3, height=4)
        self.assertEqual(mul_we.final_answer, "12")
        self.assertEqual(row_counts(3, 4), [0, 4, 8, 12])

        # 4. Exact definite integral of x^2 from 0 to 2 = 8/3, plus decimal-bound integral
        integ = exact_definite_integral("x**2", 0, 2)
        self.assertEqual(integ["integral_exact_text"], "8/3")
        self.assertNotEqual(integ["integral_exact_text"], "2.6667")
        integ_dec = exact_definite_integral("x**2", 0.5, 1.5)
        self.assertEqual(integ_dec["integral_exact_text"], "13/12")

        # 5. Factors, powers, statistics, coordinate geometry produce valid exact practice
        for cap_id, grade in (("factors_multiples", 5), ("exponents_powers", 7), ("statistics_mean_median", 7), ("coordinate_points", 8)):
            q = generate_practice_question(cap_id, grade=grade, seed=17)
            self.assertEqual(len(q.choices), 4)
            self.assertEqual(q.choices[q.correct_index], q.correct_answer)

        # 6. Unsupported inputs fail cleanly
        with self.assertRaises(ValueError):
            sharing_states(5, 6)
        with self.assertRaises(ValueError):
            row_counts(25, 20)
        with self.assertRaises(ValueError):
            percent_model(3, 2)

    def test_controlled_semantic_fault_injections_rejected(self):
        # Bar height / bar value fault
        bar_elem = {
            "id": "p", "kind": "bar_chart", "box": [0, 0, 400, 200], "show_at": 0.0, "hide_at": 10.0,
            "bars": [{"val": 2}, {"val": 4}], "bars_max_val": 4,
            "sweep_frames_px": [{"u": 1.0, "param": 2, "bar_values": [2.0, 4.0]}],
        }
        bar_cp = checkpoint(scene_id="s1", element=bar_elem, u=1.0, expected_param=2, deadline=5.0, mark="a", completed_at=4.9)
        self.assertTrue(compare_observation(bar_cp["expected"], {"visible": True, "bar_count": 2, "bar_height_0": 50.0, "bar_value_0": "2", "bar_height_1": 124.0, "bar_value_1": "4"}))
        self.assertTrue(compare_observation(bar_cp["expected"], {"visible": True, "bar_count": 2, "bar_height_0": 62.0, "bar_value_0": "99", "bar_height_1": 124.0, "bar_value_1": "4"}))

        # Sharing count fault
        share_elem = {
            "id": "g", "kind": "counting_group", "box": [0, 0, 400, 200], "show_at": 0.0, "hide_at": 10.0,
            "counting_group": {"count": 14},
            "sweep_frames_px": [{"u": 1.0, "label": "3 each, 2 left", "param": 12}],
        }
        share_cp = checkpoint(scene_id="s1", element=share_elem, u=1.0, expected_param=12, deadline=5.0, mark="a", completed_at=4.9)
        self.assertTrue(compare_observation(share_cp["expected"], {"visible": True, "count": 11, "label": "3 each, 2 left"}))

        # Array filled count fault
        arr_elem = {
            "id": "arr", "kind": "array_grid", "box": [0, 0, 400, 200], "show_at": 0.0, "hide_at": 10.0,
            "array_grid": {"rows": 3, "cols": 4},
            "sweep_frames_px": [{"u": 1.0, "label": "3 x 4 = 12", "param": 12}],
        }
        arr_cp = checkpoint(scene_id="s1", element=arr_elem, u=1.0, expected_param=12, deadline=5.0, mark="a", completed_at=4.9)
        self.assertTrue(compare_observation(arr_cp["expected"], {"visible": True, "parts": 12, "filled": 10, "label": "3 x 4 = 12"}))

        # Percentage representation fault
        frac_elem = {
            "id": "f", "kind": "fraction_bar", "box": [0, 0, 400, 200], "show_at": 0.0, "hide_at": 10.0,
            "frac_bar": {"num": 1, "den": 8, "wholes": 1},
            "sweep_frames_px": [{"u": 1.0, "label": "1/8 = 12.5%", "param": 1}],
        }
        frac_cp = checkpoint(scene_id="s1", element=frac_elem, u=1.0, expected_param=1, deadline=5.0, mark="a", completed_at=4.9)
        self.assertTrue(compare_observation(frac_cp["expected"], {"visible": True, "parts": 8, "filled": 2, "label": "1/8 = 12.5%"}))

    def test_director_resilience_grade_guard_and_offline_fallback(self):
        req_g4 = LessonRequest(topic="division", grade=4, worked_seed=7, practice_seed=7)
        cap = resolve_topic_capability("division", grade=4).capability
        _, plan, _ = generate_k12_lesson_plan(req_g4)
        self.assertEqual(validate_scene_plan(plan), [])

        # Grade < 6 retrieval must be rejected and safely fall back to deterministic offline directive
        bad_provider = _FakeProvider(TeachingDirective(opening="observe", sequence="baseline", practice="solve", support="retrieval"))
        directive, trace = choose_directive(req=req_g4, cap=cap, plan=plan, provider=bad_provider)
        self.assertEqual(directive.support, "standard")
        self.assertFalse(trace["applied"])
        self.assertTrue(trace["fallback"])
        self.assertEqual(trace["failure_type"], "ValueError")

        # Provider timeout / quota failure falls back cleanly
        for err in (TimeoutError("timed out"), RuntimeError("429 quota exceeded"), ValueError("malformed json")):
            d_fb, t_fb = choose_directive(req=req_g4, cap=cap, plan=plan, provider=_FakeProvider(error=err))
            self.assertEqual(d_fb.support, "standard")
            self.assertFalse(t_fb["applied"])

        # Grade >= 6 with hint_first actually compiles and changes narration
        req_g7 = LessonRequest(topic="percentages", grade=7, worked_seed=11, practice_seed=11)
        _, p_hint, inst_hint = generate_k12_lesson_plan(
            req_g7,
            provider=_FakeProvider(TeachingDirective(opening="predict", sequence="baseline", practice="solve", support="hint_first")),
        )
        self.assertEqual(inst_hint.director_decision["support"], "hint_first")
        self.assertFalse(inst_hint.fallback_used)
        self.assertEqual(inst_hint.provider_trace[0]["provider"], "gemini")
        self.assertEqual(validate_scene_plan(p_hint), [])

    def test_close_process_reaps_process_and_closes_streams(self):
        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        close_process(proc, timeout=2.0)
        self.assertIsNotNone(proc.poll())
        self.assertTrue(proc.stdin.closed)
        self.assertTrue(proc.stdout.closed)
        self.assertTrue(proc.stderr.closed)


if __name__ == "__main__":
    unittest.main()

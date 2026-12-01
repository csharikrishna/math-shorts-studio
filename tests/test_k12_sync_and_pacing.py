"""Regression tests for parameterized K-12 visual solutions, anchor timing, and pacing integrity."""
import re
import unittest
from studio.education.planner import generate_k12_lesson_plan, verify_narration_preserves_math
from studio.education.capabilities import resolve_topic_capability
from studio.education.profiles import LessonRequest


class TestK12SyncAndPacing(unittest.TestCase):
    def test_practice_visuals_and_local_references(self):
        for grade, topic in [(1, "Addition using objects"), (4, "Equivalent fractions"),
                             (5, "Adding fractions with different denominators"),
                             (10, "Trigonometric ratios in right triangles"),
                             (12, "Derivatives and tangent lines")]:
            for seed in (42, 73):
                with self.subTest(topic=topic, seed=seed):
                    req = LessonRequest(grade=grade, topic=topic)
                    _, plan, inst = generate_k12_lesson_plan(req, practice_seed=seed)
                    self.assertEqual(plan.target_duration_s, req.duration_minutes * 60)
                    self.assertEqual(plan.strategy, "k12_capability_lesson")
                    self.assertEqual(inst.secondary_capability_ids, [])
                    self.assertNotEqual(inst.worked_example.problem, inst.practice_question.question)
                    answer = next(sc for sc in plan.scenes if sc.scene_id == "s4_answer_recap")
                    self.assertIn(inst.practice_question.correct_answer, answer.narration)
                    self.assertTrue(any(o.kind != "concept_card" for o in answer.objects))
                    solution = next(sc for sc in plan.scenes if sc.scene_id == "s5_practice_solution")
                    self.assertTrue(any(o.kind != "concept_card" for o in solution.objects))
                    all_ids = set()
                    for scene in plan.scenes:
                        ids = {o.id for o in scene.objects}
                        self.assertEqual(len(ids), len(scene.objects))
                        self.assertFalse(ids & all_ids, scene.scene_id)
                        all_ids.update(ids)
                        for obj in scene.objects:
                            if obj.axes_id:
                                self.assertIn(obj.axes_id, ids)
                        for event in scene.events:
                            self.assertIn(event.target_id, ids)
                            if event.anchor_mark:
                                self.assertIn(f"mark='{event.anchor_mark}'", scene.narration)

    def test_narration_guard(self):
        _, plan, inst = generate_k12_lesson_plan(LessonRequest(grade=1, topic="Addition using objects"))
        mapping = {s.scene_id: s.narration for s in plan.scenes}
        def check(m):
            return verify_narration_preserves_math(m, plan.scenes, inst.worked_example, inst.practice_question)
        ok, errors = check(mapping)
        self.assertTrue(ok, errors)
        first = next(s for s in plan.scenes if re.search(r"\d+", s.narration))
        bad = dict(mapping)
        bad[first.scene_id] = re.sub(r"\d+", "999", first.narration, count=1)
        self.assertFalse(check(bad)[0])
        marked = next(s for s in plan.scenes if "<bookmark" in s.narration)
        bad = dict(mapping)
        bad[marked.scene_id] += re.search(r"<bookmark\b[^>]*>", marked.narration).group()
        self.assertFalse(check(bad)[0])

    def test_geometry_scope(self):
        self.assertFalse(resolve_topic_capability("Area of triangles", 7).supported)
        self.assertFalse(resolve_topic_capability("Area and perimeter of rectangles and triangles", 7).supported)
        self.assertTrue(resolve_topic_capability("Area and perimeter of rectangles", 7).supported)
        self.assertTrue(resolve_topic_capability("Trigonometric ratios in right triangles", 10).supported)

    def test_secant_motion_survives_repair(self):
        _, plan, _ = generate_k12_lesson_plan(LessonRequest(grade=12, topic="Derivatives and tangent lines"))
        hook = plan.scenes[0]
        events = {e.target_id: e for e in hook.events if e.op == "animate_param"}
        self.assertEqual(events["c_secant"].anchor_mark, "show_tan")
        self.assertEqual(events["c_secant_pt"].anchor_mark, "show_tan")
        pause = next(s for s in plan.scenes if s.think_pause_s > 1)
        self.assertGreaterEqual(pause.think_pause_s, 18)

    def test_trig_arc_and_similarity(self):
        _, plan, inst = generate_k12_lesson_plan(LessonRequest(grade=10, topic="Trigonometric ratios in right triangles"))
        objects = {o.id: o for o in plan.scenes[0].objects}
        arc = objects["tr_theta_arc"]
        self.assertEqual(arc.kind, "parametric_curve")
        self.assertGreater(arc.t_range[1], 0)
        self.assertLess(arc.t_range[1], 1.571)
        leg = objects["tr_similar_leg"]
        self.assertEqual(leg.end_coords, [inst.worked_example.params["adj"] / 2, inst.worked_example.params["opp"] / 2])

    def test_standard_second_example_has_visual_solution(self):
        _, plan, _ = generate_k12_lesson_plan(LessonRequest(grade=5, topic="Adding fractions with different denominators", duration_minutes=4.0))
        for sid in ("s2b_guided_example_two", "s2b_guided_solution_two"):
            scene = next(sc for sc in plan.scenes if sc.scene_id == sid)
            self.assertTrue(any(o.kind == "fraction_bar" for o in scene.objects))

    def test_standard_lesson_strict_qa_across_dynamic_capabilities(self):
        from studio.qa.engine import audit_educational_quality

        for grade, topic in [
            (6, "Integers on a number line"),
            (8, "Slope between coordinate points"),
            (10, "Trigonometric ratios in right triangles"),
            (12, "Derivatives and tangent lines"),
            (12, "Definite integral area under a curve"),
        ]:
            with self.subTest(topic=topic):
                req = LessonRequest(grade=grade, topic=topic, duration_minutes=3.0)
                _, plan, _ = generate_k12_lesson_plan(req, practice_seed=42)
                rep = audit_educational_quality(
                    topic=plan.topic,
                    title=plan.title,
                    plan=plan,
                    look_name="editorial_light",
                    format_name="widescreen_hd",
                    backend="hyperframes",
                    target_duration_s=plan.target_duration_s,
                    strict_pacing=True,
                    strict_motion=True,
                )
                self.assertEqual(rep.notes, [], rep.notes)
                self.assertEqual(rep.category_statuses.get("math_accuracy"), "passed")
                self.assertEqual(rep.category_statuses.get("animation_meaningfulness"), "passed")

    def test_quick_high_school_calculus_stays_within_duration_budget(self):
        from studio.audio.pronounce import normalize_for_speech_with_map

        for topic, worked_inputs in [
            ("definite_integral_area", {"expr": "x + 1", "a": 1.0, "b": 3.5}),
            ("secant_to_tangent", {"expr": "0.5*x^2", "x0": 2}),
        ]:
            with self.subTest(topic=topic):
                req = LessonRequest(grade=12, topic=topic, duration_minutes=1.5)
                _, plan, inst = generate_k12_lesson_plan(req, worked_inputs=worked_inputs)
                spoken_words = sum(
                    len(str(normalize_for_speech_with_map(sc.narration)["spoken"]).split())
                    for sc in plan.scenes
                )
                pauses = sum(max(0.3, float(sc.think_pause_s)) for sc in plan.scenes)
                est_s = spoken_words / 2.05 + pauses
                self.assertLessEqual(est_s, 100.8, f"{topic}: {spoken_words} words + {pauses:.1f}s pauses = {est_s:.1f}s")
                answer = next(sc for sc in plan.scenes if sc.scene_id == "s4_answer_recap")
                self.assertIn(inst.practice_question.correct_answer, answer.narration)


if __name__ == "__main__":
    unittest.main()

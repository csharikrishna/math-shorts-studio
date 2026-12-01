"""Regression tests for adaptive panel spacing and truthful step-by-step visual progressions."""
from __future__ import annotations

import json
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

from studio.education.visual_progressions import sharing_states, row_counts, percent_model
from studio.layout.teaching_panels import allocate_panels
from studio.education.math_engine import (generate_worked_example, ratio_and_percentage_steps,
    exact_definite_integral, generate_practice_question)
from studio.education.safe_math import choice_key
from studio.education.planner import generate_k12_lesson_plan, _build_hook_and_visual_scenes
from studio.education.profiles import LessonRequest
from studio.education.director import TeachingDirective, apply_directive
from studio.ai.scene_schema import SceneObject
from studio.design.spec import default_design_spec
from studio.renderers.hyperframes.compiler import compile_plan_to_html
from studio.renderers.hyperframes.semantic_timeline import checkpoint, compare_observation


class TestVisualProgressions(unittest.TestCase):
    def test_sharing_conservation(self):
        for total in range(1,61):
            for groups in range(1,total+1):
                q,r=divmod(total,groups)
                states=sharing_states(total,groups)
                self.assertTrue(all(s.distributed+s.remaining==total and s.distributed==s.groups_filled*q for s in states))
                self.assertEqual(states[-1].remaining,r)

    def test_exact_percentages_and_grid_capacity(self):
        for whole in range(1,201):
            for part in range(whole+1):
                pct,cells=percent_model(part,whole)
                self.assertEqual(pct,Fraction(100*part,whole))
                self.assertEqual(cells,int(pct) if pct.denominator==1 else None)
        self.assertEqual(ratio_and_percentage_steps(1,3)["percent"],"100/3%")
        self.assertEqual(ratio_and_percentage_steps(1,8)["percent"],"12.5%")

    def test_row_progression(self):
        self.assertEqual(row_counts(3,4),[0,4,8,12])
        with self.assertRaises(ValueError):
            row_counts(40,40)

    def test_layout_ownership_and_nonoverlap(self):
        axes=SceneObject(id="ax",kind="axes",persist=False,panel_slot="left")
        curve=SceneObject(id="curve",kind="function_plot",axes_id="ax",persist=False,expr="x")
        card=SceneObject(id="card",kind="concept_card",persist=False,panel_slot="right",steps_list=["One","Two"])
        for portrait,stage in [(False,(30,40,1600,700)),(True,(30,40,900,1450))]:
            boxes=allocate_panels([axes,curve,card],stage,portrait=portrait,composition="side_by_side_comparison")
            self.assertEqual(boxes["ax"],boxes["curve"])
            a,b=boxes["ax"],boxes["card"]
            self.assertTrue(a[1]+a[3]<b[1] if portrait else a[0]+a[2]<b[0])
            for x,y,w,h in boxes.values():
                self.assertTrue(x>=stage[0] and y>=stage[1] and x+w<=stage[0]+stage[2]+1e-8 and y+h<=stage[1]+stage[3]+1e-8)
        self.assertEqual(allocate_panels([axes,curve],(0,0,800,800),portrait=False,composition="centered_focus"),{})

    def test_chart_geometry_fault(self):
        el={"id":"powers","kind":"bar_chart","box":[0,0,600,500],"show_at":0,"hide_at":10,
            "bars":[{},{}],"bars_max_val":9,"sweep_frames_px":[{"param":0,"u":0,"bar_values":[0,0]},{"param":2,"u":1,"bar_values":[3,9]}]}
        cp=checkpoint(scene_id="s",element=el,u=1,expected_param=2,deadline=5,mark="done",completed_at=4.9)
        observed={"visible":True,**cp["expected"]}
        self.assertEqual(compare_observation(cp["expected"],observed),[])
        observed["bar_height_0"]=0
        self.assertTrue(compare_observation(cp["expected"],observed))


class TestIntegratedTeaching(unittest.TestCase):
    def test_compile_new_semantic_capabilities(self):
        for grade,topic in [(3,"Multiplication using arrays"),(4,"Division by equal sharing"),(5,"Factors of whole numbers"),(7,"Ratios and percentages"),(8,"Exponents and powers")]:
            with self.subTest(topic=topic),tempfile.TemporaryDirectory() as tmp:
                req=LessonRequest(grade=grade,topic=topic)
                _,plan,_=generate_k12_lesson_plan(req,worked_seed=71,practice_seed=81)
                self.assertTrue(any(e.end_anchor_mark for s in plan.scenes for e in s.events))
                self.assertEqual(next(o.card_mode for s in plan.scenes if s.scene_id=="s3_practice_think" for o in s.objects),"practice")
                path=Path(tmp)/"schedule.json"
                html,_=compile_plan_to_html(plan,default_design_spec(format_name=req.format_name,look_name=req.theme),semantic_out_path=path)
                self.assertTrue(json.loads(path.read_text())["checkpoints"])
                self.assertIn("fitTeachingLabel",html)

    def test_exact_remainder_and_nonintegral_percentage_visual(self):
        req=LessonRequest(grade=4,topic="Division by equal sharing")
        spec,_,_=generate_k12_lesson_plan(req)
        worked=generate_worked_example("division_sharing",grade=4,total=14,groups=4)
        hook,_=_build_hook_and_visual_scenes("division_sharing",spec,worked,"16:9")
        self.assertEqual(worked.final_answer,"3 remainder 2")
        self.assertEqual([e.expected_end_param for e in hook.events],[12,2])
        req=LessonRequest(grade=7,topic="Ratios and percentages")
        spec,_,_=generate_k12_lesson_plan(req)
        worked=generate_worked_example("ratios_percentages",grade=7,part=1,whole=3)
        hook,_=_build_hook_and_visual_scenes("ratios_percentages",spec,worked,"16:9")
        self.assertFalse(any(o.kind=="array_grid" for o in hook.objects))
        self.assertEqual(worked.final_answer,"100/3%")

    def test_topic_specific_practice_choices_across_seeds(self):
        capabilities = [
            (7, "ratios_percentages"), (5, "area_perimeter"),
            (8, "exponents_powers"), (8, "coordinate_points"),
            (7, "statistics_mean_median"),
        ]
        for grade, capability in capabilities:
            for difficulty in ("foundational", "standard", "challenge"):
                for seed in range(20):
                    with self.subTest(capability=capability, difficulty=difficulty, seed=seed):
                        q = generate_practice_question(capability, grade=grade,
                                                       difficulty=difficulty, seed=seed)
                        self.assertEqual(len(q.choices), 4)
                        self.assertEqual(len({choice_key(c) for c in q.choices}), 4)
                        self.assertEqual(q.choices[q.correct_index], q.correct_answer)
                        if capability == "ratios_percentages":
                            self.assertTrue(all(c.endswith("%") for c in q.choices))
                        p = q.params
                        if capability == "ratios_percentages":
                            expected = Fraction(p["part"], p["whole"])
                        elif capability == "area_perimeter":
                            expected = Fraction(p["width"] * p["height"])
                        elif capability == "exponents_powers":
                            expected = Fraction(p["base"] ** p["exp"])
                        elif capability == "coordinate_points":
                            expected = Fraction(p["y2"] - p["y1"], p["x2"] - p["x1"])
                        else:
                            ordered = sorted(p["values"])
                            n = len(ordered)
                            expected = (Fraction(ordered[n//2]) if n % 2 else
                                        Fraction(ordered[n//2-1] + ordered[n//2], 2))
                        self.assertEqual(choice_key(q.correct_answer), choice_key(str(expected)))

    def test_exact_integral_is_not_rounded_for_students(self):
        result = exact_definite_integral("x^2", 0.0, 2.0)
        self.assertEqual(result["integral_exact_text"], "8/3")
        self.assertAlmostEqual(result["integral_numeric"], 8/3)
        self.assertEqual(result["area_exact"], 2.6667)  # legacy numeric field
        worked = generate_worked_example("definite_integral_area", grade=12,
                                          expr="x^2", a=0.0, b=2.0)
        self.assertEqual(worked.final_answer, "8/3")
        self.assertIn("exact definite integral is 8/3", " ".join(worked.steps))
        for expr in ("x", "x^2", "x + 1"):
            for b in (2.0, 3.0, 4.0):
                for seed in range(5):
                    question = generate_practice_question("definite_integral_area", grade=12,
                        expr=expr, a=0.0, b=b, seed=seed)
                    self.assertEqual(question.choices[question.correct_index], question.correct_answer)
                    self.assertEqual(len({choice_key(c) for c in question.choices}), 4)
        # Decimal bounds also preserve rational values.
        self.assertEqual(exact_definite_integral("x", 0.0, 0.5)["integral_exact_text"], "1/8")

    def test_practice_support_changes_actual_narration(self):
        _,plan,_=generate_k12_lesson_plan(LessonRequest(grade=7,topic="Ratios and percentages"))
        scene=next(s for s in plan.scenes if s.scene_id=="s3_practice_think")
        before=scene.narration
        actions=apply_directive(plan,TeachingDirective(support="retrieval"))
        self.assertIn("support:retrieval",actions)
        self.assertIn("Hint:",before)
        self.assertNotIn("Hint:",scene.narration)
        self.assertIn("think_hint",scene.narration)


if __name__=="__main__":
    unittest.main()

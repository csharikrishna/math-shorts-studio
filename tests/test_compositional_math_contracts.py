"""Contracts and integration tests for composable mathematical teaching primitives."""
from __future__ import annotations

import copy
import itertools
import json
import math
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from studio.education.visual_progressions import midpoint_rectangles, sorting_states, median_indices
from studio.education.math_engine import exact_statistics_mean_median, generate_worked_example
from studio.education.planner import generate_k12_lesson_plan, _build_hook_and_visual_scenes
from studio.education.profiles import LessonRequest
from studio.ai.validate_scene import verify_scene_plan_detailed
from studio.design.spec import default_design_spec
from studio.renderers.hyperframes.compiler import compile_plan_to_html
from studio.renderers.hyperframes.semantic_timeline import checkpoint, compare_observation, verify_plan_schedule


class TestGeometryPrimitives(unittest.TestCase):
    def test_midpoint_geometry_and_signed_values(self):
        for a, b in ((-2, 3), (0, 2), (.5, 1.5)):
            for n in (1, 4, 8, 64):
                for fn in (lambda x: x*x, lambda x: x, lambda x: 1-x*x):
                    r = midpoint_rectangles(fn, a, b, n)
                    self.assertEqual(len(r), n)
                    self.assertAlmostEqual(r[0][0], a)
                    self.assertAlmostEqual(r[-1][2], b)
                    for left, bottom, right, top in r:
                        self.assertAlmostEqual(right-left, (b-a)/n)
                        self.assertAlmostEqual(top+bottom, fn((left+right)/2))
                        self.assertTrue(bottom <= 0 <= top)
        for a, b, n in ((0,0,4), (2,0,4), (0,2,0), (0,2,65)):
            with self.assertRaises(ValueError):
                midpoint_rectangles(lambda x:x, a,b,n)
        with self.assertRaises(ValueError):
            midpoint_rectangles(lambda x:float("nan"), 0,2,4)

    def test_sorting_multiset_and_exact_median_mean(self):
        for n in range(2, 7):
            for values in itertools.product(range(3), repeat=n):
                states = sorting_states(list(values))
                self.assertEqual(states[0], list(values))
                self.assertEqual(states[-1], sorted(values))
                self.assertTrue(all(sorted(s)==sorted(values) for s in states))
                self.assertTrue(all(sum(x!=y for x,y in zip(a,b))==2
                                    for a,b in zip(states, states[1:])))
        self.assertEqual(median_indices(5), [2])
        self.assertEqual(median_indices(6), [2,3])
        self.assertEqual(Fraction(exact_statistics_mean_median([1,1,2])["mean"]), Fraction(4,3))

    def test_rect_geometry_faults(self):
        el = {"id":"r","kind":"rectangle_set","show_at":0,"hide_at":10,
              "sweep_frames_px":[{"u":0,"param":0,"rectangles_px":[]},
                {"u":1,"param":2,"rectangles_px":[[0,10,20,30],[20,5,20,35]]}]}
        cp = checkpoint(scene_id="s", element=el, u=1, expected_param=2,
                        deadline=5, mark="done", completed_at=4.9)
        observed = {"visible":True, **cp["expected"]}
        self.assertEqual(compare_observation(cp["expected"], observed), [])
        for field in ("rectangle_count","rect_0_height","rect_1_x","rect_1_width"):
            faulty = dict(observed)
            faulty[field] += 4
            self.assertTrue(compare_observation(cp["expected"], faulty))
        el["sweep_frames_px"][-1]["rectangles_px"].pop()
        with self.assertRaises(ValueError):
            checkpoint(scene_id="s", element=el, u=1, expected_param=2,
                       deadline=5, mark="done", completed_at=4.9)

    def test_bar_highlights_and_mean_faults(self):
        el = {"id":"b","kind":"bar_chart","show_at":0,"hide_at":10,
              "box":[0,0,600,500],"bars":[{}, {}, {}],"bars_max_val":4,
              "sweep_frames_px":[{"u":0,"param":0,"bar_values":[4,1,1]},
                {"u":1,"param":1,"bar_values":[1,1,4],"bar_highlight_indices":[1],
                 "bar_reference_value":2,"bar_reference_label":"Mean = 2"}]}
        cp = checkpoint(scene_id="s", element=el, u=1, expected_param=1,
                        deadline=5, mark="done", completed_at=4.9)
        good={"visible":True, **cp["expected"]}
        self.assertEqual(compare_observation(cp["expected"], good), [])
        for field,value in (("bar_highlight_indices",[0]),("bar_reference_y",0),
                            ("bar_reference_label","Mean = 3"),("bar_reference_y2",0),
                            ("bar_reference_present",False)):
            faulty=dict(good, **{field:value})
            self.assertTrue(compare_observation(cp["expected"], faulty))
        el["sweep_frames_px"][0]["bar_highlight_indices"] = []
        initial = checkpoint(scene_id="s", element=el, u=0, expected_param=0,
                             deadline=5, mark="initial", completed_at=4.9)
        self.assertFalse(initial["expected"]["bar_reference_present"])
        early = {"visible":True, **initial["expected"], "bar_reference_present":True}
        self.assertTrue(compare_observation(initial["expected"], early))


class TestTeachingIntegration(unittest.TestCase):
    def test_generated_contracts_in_both_formats(self):
        for grade, topic, kind, minimum in (
            (12,"Definite integrals","rectangle_set",2),
            (8,"Coordinate geometry","line",1),
            (7,"Mean and median","bar_chart",3),
        ):
            for fmt in ("widescreen_hd","shorts_hd"):
                with self.subTest(topic=topic, format=fmt), tempfile.TemporaryDirectory() as tmp:
                    req=LessonRequest(grade=grade, topic=topic, format_name=fmt)
                    _, plan, _=generate_k12_lesson_plan(req, worked_seed=71, practice_seed=81)
                    report=verify_scene_plan_detailed(plan, require_claims=True)
                    self.assertEqual(report["issues"], [])
                    self.assertEqual(report["failed"], [])
                    path=Path(tmp)/"schedule.json"
                    compile_plan_to_html(plan, default_design_spec(format_name=fmt, look_name=req.theme),
                                         semantic_out_path=path)
                    schedule=json.loads(path.read_text(encoding="utf-8"))["checkpoints"]
                    self.assertEqual(verify_plan_schedule(plan,schedule), [])
                    checks=[cp for cp in schedule if cp["kind"]==kind and cp["scene_id"]=="s1_hook_visual"]
                    self.assertGreaterEqual(len(checks),minimum)
                    if kind=="rectangle_set":
                        self.assertEqual([cp["expected"]["rectangle_count"] for cp in checks],[4,8])

    def test_tampered_world_space_integral_geometry_is_rejected(self):
        _, plan, _ = generate_k12_lesson_plan(LessonRequest(grade=12,topic="Definite integrals"))
        rectangle = next(o for s in plan.scenes for o in s.objects if o.kind=="rectangle_set")
        rectangle.sweep_keyframes[1].rectangles[0][3] += 2
        report=verify_scene_plan_detailed(plan)
        self.assertTrue(any("declared midpoint function" in issue for issue in report["issues"]))

    def test_slope_horizontal_and_negative_run(self):
        req=LessonRequest(grade=8, topic="Coordinate geometry")
        spec, _, _=generate_k12_lesson_plan(req)
        for coords in (dict(x1=3,y1=2,x2=-1,y2=2),dict(x1=3,y1=2,x2=-1,y2=-3)):
            worked=generate_worked_example("coordinate_points",grade=8,**coords)
            hook,_=_build_hook_and_visual_scenes("coordinate_points",spec,worked,"16:9")
            objects={obj.id:obj for obj in hook.objects}
            self.assertEqual(objects["co_line"].sweep_keyframes[-1].vector_end,[coords["x2"],coords["y2"]])
            if coords["y1"]==coords["y2"]:
                self.assertNotIn("co_rise",objects)
            else:
                self.assertEqual(objects["co_run"].sweep_keyframes[-1].vector_end,[coords["x2"],coords["y1"]])
                self.assertEqual(objects["co_rise"].sweep_keyframes[-1].vector_end,[coords["x2"],coords["y2"]])


if __name__ == "__main__":
    unittest.main()

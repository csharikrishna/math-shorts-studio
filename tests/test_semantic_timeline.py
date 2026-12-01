"""Regression gates for spoken bookmark deadlines and semantic mathematical state evidence."""
from __future__ import annotations

import copy
import json
import math
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

from studio.education.teaching_steps import linear_states
from studio.education.director import TeachingDirective, module_bridge
from studio.education.planner import generate_k12_lesson_plan
from studio.education.profiles import LessonRequest
from studio.education.reviewed_lesson import build_reviewed_draft, read_render_draft
from studio.ai.validate_scene import verify_scene_plan_detailed
from studio.design.spec import default_design_spec
from studio.renderers.hyperframes.compiler import compile_plan_to_html
from studio.renderers.hyperframes.semantic_timeline import (
    checkpoint, compare_observation, deadline_window, schedule_frames,
    select_keyframe, verify_evidence, verify_plan_schedule,
)


class TestTeachingStates(unittest.TestCase):
    def test_exact_linear_transformations_and_signs(self):
        cases = [(3,6,1,20), (2,-4,-3,1), (-3,2,1,-3), (4,0,0,5),
                 (1,0,0,7), (0,1,3,5)]
        for a,b,c,d in cases:
            with self.subTest(coefficients=(a,b,c,d)):
                states = linear_states(a,b,c,d)
                x = Fraction(d-b,a-c)
                for state in states:
                    self.assertEqual(state.solution,x)
                    self.assertEqual(state.a*x+state.b,state.c*x+state.d)
                self.assertEqual(states[-1].lhs,"x")
                self.assertEqual(states[-1].rhs,str(x))
        with self.assertRaises(ValueError):
            linear_states(2,3,2,8)
        self.assertEqual([(s.lhs,s.rhs) for s in linear_states(3,6,1,20)],
                         [("3x + 6","x + 20"),("2x + 6","20"),("2x","14"),("x","7")])

    def test_concept_bridge_does_not_invent_relationship(self):
        self.assertEqual(module_bridge("equivalent_fractions","fraction_addition")["relationship"],"equal_parts")
        self.assertEqual(module_bridge("decimal_arithmetic","ratios_percentages")["relationship"],"hundredths")
        self.assertEqual(module_bridge("integer_number_line","linear_equation")["relationship"],"signed_arithmetic")
        self.assertEqual(module_bridge("right_triangle_trig","place_value")["relationship"],"separate_objective")


def number_line_checkpoint():
    el = {"id":"int_nl", "kind":"number_line","show_at":0.0,"hide_at":20.0,
          "box":[0,0,1000,500],"number_line":{"xr":[-10,10]},
          "sweep_frames_px":[{"param":-3,"u":0.0,"label":"Pos: -3"},
                             {"param":0,"u":0.6,"label":"Pos: 0"},
                             {"param":2,"u":1.0,"label":"Pos: 2"}]}
    start,end,deadline = deadline_window({"move":10.0,"land":15.74},"move","land",0,20)
    return checkpoint(scene_id="integer", element=el,u=1.0,expected_param=2,
                      deadline=deadline,mark="land",completed_at=end)


class TestSemanticSchedule(unittest.TestCase):
    def test_observed_v46_failure_cannot_pass(self):
        cp = number_line_checkpoint()
        self.assertLess(cp["completed_at_s"],15.74)
        frames = schedule_frames([cp],60,1200)
        frame = next(iter(frames))
        self.assertEqual(frame,944)
        wrong = {"visible":True,"cx":500.0,"label":"Pos: 0"}
        self.assertTrue(compare_observation(cp["expected"],wrong))
        record = {**cp,"frame":frame,"time_s":frame/60,"observed":wrong}
        evidence = {"fps":60,"observations":[record]}
        self.assertTrue(verify_evidence([cp],evidence))
        record["observed"] = {"visible":True,**cp["expected"]}
        self.assertEqual(verify_evidence([cp],evidence),[])
        record["frame"] += 1
        self.assertTrue(verify_evidence([cp],evidence))

    def test_missing_duplicate_and_invisible_observations(self):
        cp=number_line_checkpoint()
        frame=math.floor(cp["deadline_s"]*60)
        record={**cp,"frame":frame,"time_s":frame/60,"observed":{"visible":True,**cp["expected"]}}
        for bad in (None, {"fps":60,"observations":[]}, {"fps":60,"observations":[record,record]}):
            self.assertTrue(verify_evidence([cp],bad))
        invisible=copy.deepcopy(record)
        invisible["observed"]["visible"]=False
        self.assertTrue(verify_evidence([cp],{"fps":60,"observations":[invisible]}))

    def test_window_errors_and_nonuniform_keyframes(self):
        for marks in ({"a":5}, {"a":5,"b":4}, {"a":5,"b":5.05},
                      {"a":5,"b":float("nan")}, {"a":0,"b":20}):
            with self.subTest(marks=marks), self.assertRaises(ValueError):
                deadline_window(marks,"a","b",0,20)
        frames=[{"u":0,"param":0},{"u":0.8,"param":1},{"u":1,"param":2}]
        self.assertEqual(select_keyframe(frames,0.55)["param"],1)
        with self.assertRaises(ValueError):
            select_keyframe([{"u":0.5},{"u":0.5}],0.5)

    def test_fraction_and_grid_contracts(self):
        base={"id":"p","show_at":0,"hide_at":10,"sweep_frames_px":[{"u":0,"param":3,"label":"3"},{"u":1,"param":7,"label":"7"}]}
        for el,expected in (
            ({**base,"kind":"array_grid","array_grid":{"rows":10,"cols":10}}, {"parts":100,"filled":7,"label":"7"}),
            ({**base,"kind":"fraction_bar","frac_bar":{"num":7,"den":6,"wholes":2,"sub":1,"mode":"fill_count"}}, {"parts":12,"filled":7,"label":"7"}),
        ):
            cp=checkpoint(scene_id="s",element=el,u=1,expected_param=7,deadline=5,mark="done",completed_at=4.9)
            self.assertEqual(cp["expected"],expected)
            with self.assertRaises(ValueError):
                checkpoint(scene_id="s",element=el,u=1,expected_param=6,deadline=5,mark="done",completed_at=4.9)


class TestSemanticPlans(unittest.TestCase):
    CASES = [(1,"Addition using objects"),(4,"Equivalent fractions"),
             (5,"Adding fractions with different denominators"),(5,"Decimal addition"),
             (8,"Integers on a number line"),(8,"Linear equations"),
             (12,"Derivatives and tangent lines")]

    def test_generated_contracts_and_preview_schedule(self):
        for grade,topic in self.CASES:
            with self.subTest(topic=topic), tempfile.TemporaryDirectory() as tmp:
                req=LessonRequest(grade=grade,topic=topic)
                _,plan,_=generate_k12_lesson_plan(req,worked_seed=71,practice_seed=81)
                contracts=[e for s in plan.scenes for e in s.events if e.end_anchor_mark]
                self.assertTrue(contracts)
                for scene in plan.scenes:
                    for event in scene.events:
                        if event.end_anchor_mark:
                            self.assertIn("mark='"+event.anchor_mark+"'",scene.narration)
                            self.assertIn("mark='"+event.end_anchor_mark+"'",scene.narration)
                report=verify_scene_plan_detailed(plan,require_claims=True)
                self.assertEqual(report["issues"],[])
                self.assertEqual(report["failed"],[])
                path=Path(tmp)/"schedule.json"
                html,duration=compile_plan_to_html(plan,default_design_spec(format_name=req.format_name,look_name=req.theme),semantic_out_path=path)
                schedule=json.loads(path.read_text())["checkpoints"]
                self.assertEqual(len(schedule),len(contracts))
                self.assertEqual(verify_plan_schedule(plan,schedule),[])
                self.assertIn("__HF_SEMANTIC_SNAPSHOT",html)
                schedule_frames(schedule,60,int(duration*60)+3)
                bad=copy.deepcopy(schedule)
                bad[0]["expected_param"]+=1
                self.assertTrue(verify_plan_schedule(plan,bad))

    def test_compound_namespace_and_bridge(self):
        req=LessonRequest(grade=8,topic="Integers on a number line",duration_minutes=3,board="curriculum_neutral")
        draft=build_reviewed_draft(req,topics=["Integers on a number line","Linear equations"],seed=71)
        _,plan=read_render_draft(draft)
        bridge=draft["modules"][1]["transition_from_previous"]
        self.assertEqual(bridge["relationship"],"signed_arithmetic")
        first=next(s for s in plan.scenes if s.scene_id.startswith("m02__"))
        self.assertTrue(first.narration.startswith(bridge["narration"]))
        all_ids=[o.id for s in plan.scenes for o in s.objects]
        self.assertEqual(len(all_ids),len(set(all_ids)))
        self.assertTrue(any(e.end_anchor_mark for s in plan.scenes if s.scene_id.startswith("m02__") for e in s.events))

    def test_deleted_or_wrong_contract_fails_preflight(self):
        _,plan,_=generate_k12_lesson_plan(LessonRequest(grade=8,topic="Integers on a number line"))
        broken=plan.model_copy(deep=True)
        event=next(e for s in broken.scenes for e in s.events if e.end_anchor_mark)
        event.expected_end_param+=1
        self.assertTrue(any("endpoint contradicts" in x for x in verify_scene_plan_detailed(broken)["issues"]))
        event.expected_end_param=None
        event.end_anchor_mark=None
        self.assertTrue(any("lacks a spoken endpoint contract" in x for x in verify_scene_plan_detailed(broken)["issues"]))

    def test_director_is_applied_and_provenanced(self):
        class FakeProvider:
            name="gemini"
            free_only=True
            def generate_structured(self,prompt,schema,**kwargs):
                return schema(opening="predict",sequence="principle_first",practice="justify"), SimpleNamespace(
                    provider="gemini",model="fake-test-model",prompt_tokens=10,completion_tokens=5,latency_s=0.1)
        req=LessonRequest(grade=5,topic="Adding fractions with different denominators",duration_minutes=4)
        _,plan,inst=generate_k12_lesson_plan(req,provider=FakeProvider())
        ids=[s.scene_id for s in plan.scenes]
        self.assertLess(ids.index("s1b_why_it_works"),ids.index("s1_hook_visual"))
        self.assertEqual(inst.director_decision["opening"],"predict")
        self.assertTrue(plan.instructional_provenance[0]["applied"])
        self.assertEqual(plan.instructional_provenance[0]["model"],"fake-test-model")
        self.assertIn("explain why",next(s.narration for s in plan.scenes if s.scene_id=="s3_practice_think"))
        class BrokenProvider:
            name="gemini"
            free_only=True
            def generate_structured(self,*args,**kwargs):
                raise RuntimeError("offline")
        _,fallback,inst=generate_k12_lesson_plan(req,provider=BrokenProvider())
        self.assertTrue(inst.fallback_used)
        self.assertFalse(fallback.instructional_provenance[0]["applied"])
        self.assertEqual(inst.provider_used,"deterministic_capability_engine")


if __name__=="__main__":
    unittest.main()

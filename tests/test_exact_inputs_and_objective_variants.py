"""Production-studio regressions: exact inputs, objective fidelity, safe jobs and release evidence."""
from __future__ import annotations

import copy
import json
import subprocess
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, Mock

from studio.education.capabilities import MATH_CAPABILITIES, resolve_topic_capability
from studio.education.worked_inputs import FIELDS, EXAMPLES, input_contract, validate_worked_inputs
from studio.education.objective_variants import VARIANTS, select_variant
from studio.education.math_engine import generate_worked_example, generate_practice_question
from studio.education.planner import generate_k12_lesson_plan
from studio.education.profiles import LessonRequest
from studio.education.reviewed_lesson import build_reviewed_draft, read_render_draft
from studio.education.safe_math import choice_key
from studio.ai.validate_scene import verify_scene_plan_detailed
from studio.design.spec import default_design_spec
from studio.renderers.hyperframes.compiler import compile_plan_to_html
from studio.renderers.hyperframes.semantic_timeline import summarize_semantic_scope, verify_plan_schedule
from studio.education.release_gate import audit_bundle, review_scores, DIMENSIONS
from studio.provenance import current_working_tree_state


def request_for(cid, **kwargs):
    grade=int(MATH_CAPABILITIES[cid].supported_grade_bands[0].split("-")[0])
    return LessonRequest(grade=grade,topic=cid,board="curriculum_neutral",**kwargs)


class TestExactInputs(unittest.TestCase):
    def test_registry_alignment_and_strict_type_rejection(self):
        self.assertEqual(set(FIELDS),set(MATH_CAPABILITIES))
        self.assertEqual(set(EXAMPLES),set(FIELDS))
        for cid,example in EXAMPLES.items():
            with self.subTest(cid=cid):
                self.assertEqual(validate_worked_inputs(cid,example),example)
                self.assertEqual({f["name"] for f in input_contract(cid)["fields"]},
                                 set(MATH_CAPABILITIES[cid].required_inputs))
                for key in example:
                    for wrong in (None,True,{}, "1"):
                        with self.assertRaises(ValueError):
                            validate_worked_inputs(cid,{**example,key:wrong})
                    with self.assertRaises(ValueError):
                        validate_worked_inputs(cid,{k:v for k,v in example.items() if k!=key})
                with self.assertRaises(ValueError):
                    validate_worked_inputs(cid,{**example,"unexpected":0})

    def test_reject_cross_field_invalidity(self):
        cases=[
            ("division_sharing",{"total":4,"groups":5}),
            ("decimal_arithmetic",{"a_hundredths":90,"b_hundredths":90}),
            ("coordinate_points",{"x1":1,"y1":0,"x2":1,"y2":4}),
            ("linear_equation",{"a":2,"b":3,"c":2,"d":4}),
            ("fraction_addition",{"a_num":1,"a_den":7,"b_num":1,"b_den":8}),
            ("definite_integral_area",{"expr":"x^2","a":2,"b":1}),
            ("definite_integral_area",{"expr":"x^2","a":.1,"b":1}),
            ("statistics_mean_median",{"values":[0,0,0,0,0]}),
            ("right_triangle_trig",{"opp":2,"adj":2}),
            ("quadratic_equation",{"a":1,"b":-4,"c":4}),
        ]
        for cid,params in cases:
            with self.subTest(cid=cid,params=params), self.assertRaises(ValueError):
                validate_worked_inputs(cid,params)

    def test_every_capability_exact_preview_and_compile(self):
        for cid,example in EXAMPLES.items():
            for fmt in ("widescreen_hd","shorts_hd"):
                with self.subTest(cid=cid,format=fmt), tempfile.TemporaryDirectory() as td:
                    req=request_for(cid,format_name=fmt)
                    draft=build_reviewed_draft(req,seed=71,worked_inputs=[example])
                    _,plan=read_render_draft(draft)
                    ip=draft["instructional_plan"]
                    self.assertEqual(ip["worked_example"]["params"],example)
                    self.assertNotEqual(ip["worked_example"]["problem"],ip["practice_question"]["question"])
                    self.assertEqual(plan.format,fmt)
                    self.assertEqual(verify_scene_plan_detailed(plan,require_claims=True)["issues"],[])
                    target=Path(td)/"schedule.json"
                    compile_plan_to_html(plan,default_design_spec(format_name=fmt,look_name=req.theme),
                                         semantic_out_path=target)
                    schedule=json.loads(target.read_text(encoding="utf-8"))["checkpoints"]
                    self.assertEqual(verify_plan_schedule(plan,schedule),[])
                    self.assertEqual(draft["semantic_scope"]["declared_endpoints"],len(schedule))

    def test_invalid_second_module_never_calls_provider(self):
        req=request_for("area_perimeter",duration_minutes=3)
        provider=Mock()
        with self.assertRaises(ValueError):
            build_reviewed_draft(req,topics=["area_perimeter","area_perimeter"],
                objective_variants=["area","perimeter"],
                worked_inputs=[EXAMPLES["area_perimeter"],{"width":5,"height":0}],provider=provider)
        provider.generate_structured.assert_not_called()


class TestObjectiveFidelity(unittest.TestCase):
    EXPECTED={
        "area_perimeter":{"area":"15","perimeter":"16"},
        "statistics_mean_median":{"median":"4","mean":"4.5","range":"6"},
        "right_triangle_trig":{"sin":"3/5","cos":"4/5","tan":"3/4"},
    }

    def test_all_variants_math_practice_and_plan(self):
        for cid, variants in VARIANTS.items():
            for variant in variants:
                with self.subTest(cid=cid,variant=variant):
                    req=request_for(cid)
                    worked=generate_worked_example(cid,grade=req.grade,objective_variant=variant,**EXAMPLES[cid])
                    self.assertEqual(choice_key(worked.final_answer),choice_key(self.EXPECTED[cid][variant]))
                    self.assertEqual(worked.objective_variant,variant)
                    for seed in range(20):
                        q=generate_practice_question(cid,grade=req.grade,seed=seed,worked=worked)
                        self.assertEqual(q.objective_variant,variant)
                        self.assertEqual(len({choice_key(v) for v in q.choices}),4)
                        self.assertEqual(q.choices[q.correct_index],q.correct_answer)
                    _,plan,inst=generate_k12_lesson_plan(req,worked_inputs=EXAMPLES[cid],objective_variant=variant)
                    self.assertEqual(inst.worked_example.objective_variant,variant)
                    self.assertEqual(inst.practice_question.objective_variant,variant)
                    self.assertEqual(verify_scene_plan_detailed(plan,require_claims=True)["issues"],[])
                    hook=next(s for s in plan.scenes if s.scene_id=="s1_hook_visual")
                    if variant=="perimeter":
                        self.assertEqual(len([e for e in hook.events if e.end_anchor_mark]),4)
                    if variant=="range":
                        self.assertTrue(any(e.end_anchor_mark=="range_ready" for e in hook.events))

    def test_natural_language_assessment_goal(self):
        for cid,topic,variant in (
            ("area_perimeter","Perimeter of a rectangle","perimeter"),
            ("statistics_mean_median","Average of data","mean"),
            ("right_triangle_trig","Cosine in a right triangle","cos"),
        ):
            req=request_for(cid).model_copy(update={"topic":topic})
            _,_,inst=generate_k12_lesson_plan(req)
            self.assertEqual(inst.worked_example.objective_variant,variant)

    def test_compound_distinct_goals_and_frozen_settings(self):
        req=request_for("area_perimeter",duration_minutes=3,format_name="shorts_hd",theme="midnight_studio")
        draft=build_reviewed_draft(req,topics=["area_perimeter","area_perimeter"],
            objective_variants=["area","perimeter"],worked_inputs=[EXAMPLES["area_perimeter"]]*2)
        _,plan=read_render_draft(draft)
        self.assertEqual(plan.format,"shorts_hd")
        self.assertEqual(plan.theme,"cinematic_dark")
        self.assertEqual(draft["objective_variants"],["area","perimeter"])
        self.assertEqual(len({o.id for s in plan.scenes for o in s.objects}),sum(len(s.objects) for s in plan.scenes))
        bad=copy.deepcopy(draft)
        bad["objective_variants"][0]="perimeter"
        with self.assertRaises(ValueError):
            read_render_draft(bad)

    def test_explicit_support_is_enforced(self):
        req=request_for("addition_concrete",practice_support="hint_first")
        _,plan,inst=generate_k12_lesson_plan(req)
        self.assertEqual(inst.director_decision["support"],"hint_first")
        practice=next(s for s in plan.scenes if s.scene_id=="s3_practice_think")
        self.assertIn("Hint:",practice.narration)
        bad=req.model_copy(update={"practice_support":"retrieval"})
        with self.assertRaises(ValueError):
            build_reviewed_draft(bad)


class TestProductionGates(unittest.TestCase):
    def test_job_publication_and_cancellation_are_exclusive(self):
        from studio.education import studio_app as app
        job={"status":"rendering","cancel_requested":False}
        with patch.object(app,"_JOBS",{"j":job}),patch.object(app,"_persist_jobs_locked"):
            cancelled=threading.Event();cancelled.set()
            app._finish_job("j",cancelled,video_path="video.mp4")
            self.assertEqual(app._JOBS["j"]["status"],"cancelled")
            self.assertNotIn("video_path",app._JOBS["j"])
            app._JOBS["j"]={"status":"rendering","cancel_requested":False}
            app._finish_job("j",threading.Event(),video_path="video.mp4")
            self.assertEqual(app._JOBS["j"]["status"],"completed")

    def test_failed_persistence_rolls_back_publication(self):
        from studio.education import studio_app as app
        with patch.object(app,"_JOBS",{"j":{"status":"rendering"}}),patch.object(app,"_persist_jobs_locked",side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                app._finish_job("j",threading.Event(),video_path="video.mp4")
            self.assertEqual(app._JOBS["j"]["status"],"rendering")
            self.assertNotIn("video_path",app._JOBS["j"])

    def test_concurrent_same_draft_is_deduplicated(self):
        from studio.education import studio_app as app
        payload={"seed":42,"plan_sha256":"abc"}
        with patch.object(app,"_JOBS",{}),patch.object(app,"_CANCEL_EVENTS",{}),patch.object(app,"_persist_jobs_locked"),patch.object(app,"_draft_store") as store,patch.object(app,"read_render_draft",return_value=(request_for("addition_concrete"),None)),patch.object(app.threading,"Thread") as thread:
            store.return_value.get.return_value=payload
            first=app._enqueue("draft")
            second=app._enqueue("draft")
            self.assertEqual(first["job_id"],second["job_id"])
            self.assertTrue(second["deduplicated"])
            thread.assert_called_once()

    def test_request_parser_rejects_typos_and_coercion(self):
        from studio.education.studio_app import _parse_lesson_request
        for bad in ({"topic":"Addition","worked_input":{}},{"topic":"Addition","grade":True},{"topic":"Addition","duration_minutes":"3"}):
            with self.assertRaises(ValueError):
                _parse_lesson_request(bad)

    def test_semantic_scope_does_not_hide_uncontracted_states(self):
        obj=SimpleNamespace(id="o",kind="line")
        e=SimpleNamespace(op="animate_param",target_id="o",end_anchor_mark="done")
        no=SimpleNamespace(op="animate_param",target_id="o",end_anchor_mark=None)
        plan=SimpleNamespace(scenes=[SimpleNamespace(scene_id="a",objects=[obj],events=[e]),SimpleNamespace(scene_id="b",objects=[obj],events=[no])])
        scope=summarize_semantic_scope(plan,[{}],{"observations":[{}]},alignment_status="passed")
        self.assertEqual(scope["declared_endpoints"],1)
        self.assertEqual(scope["verified_endpoints"],1)
        self.assertEqual(scope["uncontracted_state_events"],1)
        self.assertEqual(scope["uncontracted_visual_scenes"],1)

    def test_review_gate_requires_both_dimensions_from_each_reviewer(self):
        def reviewer(rid,score):
            return {"reviewer_id":rid,**{d:{c:{"score":score,"samples":["example"],"reason":"Inspected sample"} for c in cs} for d,cs in DIMENSIONS.items()}}
        result,issues=review_scores([reviewer("A",9),reviewer("B",8.5)],{"example"})
        self.assertEqual(issues,[])
        self.assertEqual(result,{"generalization":8.5,"direction":8.5})
        self.assertTrue(review_scores([reviewer("A",9),reviewer("B",8.4)],{"example"})[1])
        self.assertTrue(review_scores([reviewer("A",9),reviewer("A",9)],{"example"})[1])

    def test_dirty_release_manifest_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"bundle.zip"
            with zipfile.ZipFile(path,"w") as z:
                z.writestr("manifests/demo.manifest.json",json.dumps({"git_commit_sha":"a"*40,"git_dirty":True,"working_tree_fingerprint":"dirty","renderer_config":{}}))
            report=audit_bundle(path,"a"*40)
            self.assertFalse(report["approved"])
            self.assertTrue(any("exact clean evaluated revision" in issue for issue in report["issues"]))

    def test_untracked_source_changes_revision_fingerprint(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            def git(*args):
                subprocess.run(["git",*args],cwd=root,check=True,capture_output=True)
            git("init")
            (root/"source.py").write_text("x=1")
            git("add","source.py")
            git("-c","user.name=Test","-c","user.email=test@example.invalid","commit","-m","initial")
            self.assertEqual(current_working_tree_state(root),(False,"clean"))
            path=root/"new.py"
            path.write_text("x=2")
            dirty,first=current_working_tree_state(root)
            self.assertTrue(dirty)
            path.write_text("x=3")
            self.assertNotEqual(first,current_working_tree_state(root)[1])


if __name__=="__main__":
    unittest.main()

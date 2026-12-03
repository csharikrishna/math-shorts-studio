"""Tests for angle-aware shot mode: catalog loading, hooks, verification, pacing, and CLI."""

from __future__ import annotations

import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from studio.advanced.__main__ import main as adv_main
from studio.advanced.planner import LessonBuildError, build_shot, verify_plan
from studio.advanced.shots import (
    ShotError,
    ShotNotFoundError,
    ShotSpec,
    load_catalog_shots,
    load_roadmap,
    load_shot,
    validate_hook_override,
)
from studio.ai.scene_schema import VideoPlanV3
from studio.ai.validate_scene import verify_scene_plan_detailed
from studio.design.spec import default_design_spec
from studio.renderers.hyperframes.compiler import compile_plan_to_html


def _strip_marks(text: str) -> str:
    return re.sub(r"<bookmark\b[^>]*>", " ", text).strip()


def _last_beat_text(narration: str) -> str:
    parts = [p.strip() for p in re.split(r"<bookmark\b[^>]*>", narration) if p.strip()]
    return parts[-1] if parts else ""


def _first_beat_text(narration: str) -> str:
    parts = [p.strip() for p in re.split(r"<bookmark\b[^>]*>", narration) if p.strip()]
    return parts[0] if parts else ""


class TestShotLoaderAndHooks(unittest.TestCase):
    def test_unknown_shot_raises_clear_error(self):
        with self.assertRaises(ShotNotFoundError) as ctx:
            load_shot("nonexistent_angle_shot_999")
        self.assertIn("Unknown shot_id", str(ctx.exception))

    def test_override_validation_rejects_invented_number_and_markup(self):
        with self.assertRaises(ValueError):
            validate_hook_override("test.1", {"hook": "Use <b>bold</b> steps."})
        with self.assertRaises(ValueError):
            validate_hook_override(
                "test.1",
                {"payoff_line": "One two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen."},
            )
        spec = load_shot("linear_combinations.reveal.1")
        with TemporaryDirectory() as tmp:
            hooks_file = Path(tmp) / "hooks.json"
            hooks_file.write_text(
                json.dumps({"linear_combinations.reveal.1": {"hook": "Wait: 98765 vectors enter the plane!"}}),
                encoding="utf-8",
            )
            bad_spec = load_shot("linear_combinations.reveal.1", hooks_path=hooks_file)
            with self.assertRaises(LessonBuildError):
                build_shot(bad_spec)

            hooks_file.write_text(
                json.dumps(
                    {
                        "linear_combinations.reveal.1": {
                            "hook": "Scale u by 1.5 and add v in one motion.",
                            "payoff_line": "Linear combinations scale and add vectors tip to tail.",
                        }
                    }
                ),
                encoding="utf-8",
            )
            good_spec = load_shot("linear_combinations.reveal.1", hooks_path=hooks_file)
            plan = build_shot(good_spec)
            self.assertIn("Scale u by 1.5", plan.scenes[0].narration)
            self.assertIn("tip to tail", _last_beat_text(plan.scenes[-1].narration))


class TestShotAngleStructures(unittest.TestCase):
    def test_reveal_structure(self):
        plan = build_shot("linear_combinations.reveal.1")
        self.assertEqual(plan.scenes[0].scene_id, "reveal_visual")
        self.assertEqual(plan.scenes[-1].scene_id, "reveal_payoff")
        self.assertIn("Every point of the plane", _first_beat_text(plan.scenes[0].narration))
        self.assertLess(len(_last_beat_text(plan.scenes[-1].narration).split()), 15)

    def test_myth_structure(self):
        plan = build_shot("bayes_theorem.myth.1")
        first = _first_beat_text(plan.scenes[0].narration)
        self.assertTrue(first.lower().startswith("most people think"), first)
        card = next(o for o in plan.scenes[-1].objects if o.kind == "concept_card")
        self.assertTrue(any(s.startswith("Myth:") for s in card.steps_list))
        self.assertTrue(card.steps_list[-1].startswith("Actually:"))
        self.assertLess(len(_last_beat_text(plan.scenes[-1].narration).split()), 15)

    def test_predict_structure_hides_answer_until_after_pause(self):
        for sid, answer in (
            ("gradient_directional.predict.1", "0.5984"),
            ("bayes_theorem.predict.1", "680"),
        ):
            plan = build_shot(sid)
            s1, s2 = plan.scenes[0], plan.scenes[-1]
            self.assertGreaterEqual(s1.think_pause_s, 3.0)
            self.assertTrue(s1.countdown_timer)
            self.assertNotIn(answer, _strip_marks(s1.narration))
            for obj in s1.objects:
                self.assertNotIn(answer, " ".join(obj.steps_list))
                if obj.text:
                    self.assertNotIn(answer, obj.text)
            s2_card = next(o for o in s2.objects if o.kind == "concept_card")
            self.assertTrue(any(answer in row for row in s2_card.steps_list))
            self.assertIn(answer, s2.narration)
            self.assertLess(len(_last_beat_text(s2.narration).split()), 15)

    def test_regime_structure_carries_two_verified_runs(self):
        plan = build_shot("gaussian_elimination.regime.1")
        prov = plan.instructional_provenance[0]
        self.assertEqual(len(prov["runs"]), 2)
        self.assertNotEqual(prov["runs"][0]["evidence_sha256"], prov["runs"][1]["evidence_sha256"])
        s2_card = next(o for o in plan.scenes[-1].objects if o.kind == "concept_card")
        self.assertIn("unique -> infinite", s2_card.label)

    def test_versus_structure_dual_stage_and_two_verified_runs(self):
        plan_v = build_shot("runge_kutta.versus.1", format_name="shorts_hd")
        plan_w = build_shot("runge_kutta.versus.1", format_name="widescreen_hd")
        self.assertEqual(plan_v.scenes[0].composition, "stacked_comparison")
        self.assertEqual(plan_w.scenes[0].composition, "side_by_side_comparison")
        prov = plan_v.instructional_provenance[0]
        self.assertEqual(len(prov["runs"]), 2)
        self.assertEqual(
            prov["capabilities"],
            ["em.numerical_methods.forward_euler", "em.numerical_methods.runge_kutta"],
        )
        axes_slots = [o.panel_slot for o in plan_v.scenes[0].objects if o.kind == "axes"]
        self.assertEqual(axes_slots, ["top", "bottom"])
        self.assertLess(len(_last_beat_text(plan_v.scenes[-1].narration).split()), 15)

    def test_crossover_structure_math_then_ai_two_runs(self):
        plan = build_shot("scaled_dot_product_attention.crossover.1")
        prov = plan.instructional_provenance[0]
        self.assertEqual(len(prov["runs"]), 2)
        self.assertEqual(
            prov["capabilities"],
            ["em.linear_algebra.dot_projection", "ml.transformers.scaled_dot_product_attention"],
        )
        c0 = json.loads(plan.scenes[0].claims[0].statement)
        self.assertEqual(c0["capability_id"], "em.linear_algebra.dot_projection")
        c1 = json.loads(plan.scenes[1].claims[0].statement)
        self.assertEqual(c1["capability_id"], "ml.transformers.scaled_dot_product_attention")


class TestShotVerificationAndFrame0(unittest.TestCase):
    def test_tamper_detection_single_and_multi_capability(self):
        vs = build_shot("runge_kutta.versus.1")
        self.assertEqual(verify_plan(vs)["status"], "reproduced")

        # Edit narration
        bad_narr = json.loads(vs.model_dump_json())
        bad_narr["scenes"][0]["narration"] += " Extra uncomputed claim."
        with self.assertRaises(LessonBuildError):
            verify_plan(VideoPlanV3.model_validate(bad_narr))

        # Edit first capability's evidence
        bad_ev0 = json.loads(vs.model_dump_json())
        bad_ev0["instructional_provenance"][0]["runs"][0]["evidence_sha256"] = "0" * 64
        rep0 = verify_scene_plan_detailed(VideoPlanV3.model_validate(bad_ev0), require_claims=True)
        self.assertTrue(rep0["failed"])
        with self.assertRaises(LessonBuildError):
            verify_plan(VideoPlanV3.model_validate(bad_ev0))

        # Edit second capability's evidence
        bad_ev1 = json.loads(vs.model_dump_json())
        bad_ev1["instructional_provenance"][0]["runs"][1]["evidence_sha256"] = "f" * 64
        rep1 = verify_scene_plan_detailed(VideoPlanV3.model_validate(bad_ev1), require_claims=True)
        self.assertTrue(any("runge_kutta" in m for m in rep1["failed"]), rep1["failed"])
        with self.assertRaises(LessonBuildError):
            verify_plan(VideoPlanV3.model_validate(bad_ev1))

    def test_frame0_rule_across_all_angles(self):
        design = default_design_spec(format_name="shorts_hd", look_name="dark")
        for sid in (
            "linear_combinations.reveal.1",
            "bayes_theorem.myth.1",
            "gradient_directional.predict.1",
            "gaussian_elimination.regime.1",
            "runge_kutta.versus.1",
            "scaled_dot_product_attention.crossover.1",
        ):
            plan = build_shot(sid)
            html, _ = compile_plan_to_html(plan, design)
            m = re.search(r"const DATA\s*=\s*(\{.*?\});", html, re.S)
            self.assertIsNotNone(m, sid)
            data = json.loads(m.group(1))
            t0_visuals = [
                e for e in data["elements"]
                if e.get("show_at") == 0.0 and e.get("kind") not in ("axes", "concept_card", "equation")
            ]
            self.assertTrue(t0_visuals, f"{sid}: expected non-card visual element at t=0")

    def test_cli_shot_and_batch_month(self):
        with TemporaryDirectory() as tmp:
            out_one = Path(tmp) / "one.json"
            adv_main(["shot", "gaussian_elimination.regime.1", "--output", str(out_one), "--format", "shorts_hd"])
            self.assertTrue(out_one.exists())
            plan = VideoPlanV3.model_validate_json(out_one.read_text(encoding="utf-8"))
            self.assertEqual(verify_plan(plan)["status"], "reproduced")

            batch_dir = Path(tmp) / "m1"
            adv_main(["shots", "--month", "1", "--out-dir", str(batch_dir)])
            summary = json.loads((batch_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["failed"], 0, summary.get("failures"))
            self.assertEqual(summary["built"], summary["total"])

    def test_roadmap_months_1_to_8_all_build_and_verify(self):
        rm = load_roadmap()
        arcs = {a["arc_id"]: a for a in rm["arcs"]}
        m18_ids = {sid for m in rm["months"][:8] for vid in m["videos"] for sid in arcs[vid]["shot_ids"]}
        shots = [s for s in load_catalog_shots() if s.shot_id in m18_ids]
        self.assertEqual(len(shots), len(m18_ids))
        for spec in shots:
            plan = build_shot(spec, format_name="shorts_hd", theme="dark")
            rep = verify_plan(plan)
            self.assertEqual(rep["status"], "reproduced", spec.shot_id)
            self.assertGreaterEqual(plan.target_duration_s, 30.0, spec.shot_id)
            self.assertLessEqual(plan.target_duration_s, 70.0, spec.shot_id)
            self.assertLess(len(_last_beat_text(plan.scenes[-1].narration).split()), 15, spec.shot_id)


class TestShotHardeningAndAdversarial(unittest.TestCase):
    def test_decimal_aware_duration_and_runge_kutta_versus(self):
        from studio.advanced.shot_scenes import estimate_text_duration_s

        dense_s = estimate_text_duration_s("Euler gives 0.200226 and RK4 gives 0.000336.")
        plain_s = estimate_text_duration_s("Euler gives two and RK4 gives three.")
        self.assertGreater(dense_s, plain_s + 2.0)

        plan = build_shot("runge_kutta.versus.1", format_name="shorts_hd")
        self.assertGreaterEqual(plan.target_duration_s, 35.0)
        self.assertLessEqual(plan.target_duration_s, 65.0)

    def test_predict_spoiler_equivalents_and_segment_callout(self):
        from studio.advanced.shot_scenes import _answer_pattern, _contains_answer, _parse_answer_point
        from studio.advanced.visuals import PlotView, Segment

        pat_dec = _answer_pattern("0.279")
        self.assertTrue(_contains_answer("Roughly 27.9% of cases.", pat_dec))
        self.assertTrue(_contains_answer("It rounds to 0.28.", pat_dec))
        self.assertFalse(_contains_answer("Step 1 checks the input.", pat_dec))

        pat_frac = _answer_pattern("1/2")
        self.assertTrue(_contains_answer("That equals 0.50.", pat_frac))
        self.assertTrue(_contains_answer("Exactly 50%.", pat_frac))

        pv = PlotView(
            title="seg",
            beats=(),
            x_range=(0.0, 6.0),
            y_range=(0.0, 5.0),
            segments=(Segment("s1", start=(0.0, 0.0), end=(3.0, 4.0)),),
        )
        self.assertEqual(_parse_answer_point("5", pv), (3.0, 4.0))

    def test_heterogeneous_versus_and_non_plot_frame0(self):
        design_v = default_design_spec(format_name="shorts_hd", look_name="dark")
        for sid in (
            "gram_schmidt_qr.versus.1",
            "normal_and_exponential.versus.1",
            "knowledge_distillation.versus.1",
            "diagonalization.reveal.1",
            "artificial_neuron.reveal.1",
            "condition_number.reveal.1",
        ):
            for fmt in ("shorts_hd", "widescreen_hd"):
                plan = build_shot(sid, format_name=fmt)
                self.assertEqual(verify_plan(plan)["status"], "reproduced", f"{sid}/{fmt}")
                if fmt == "shorts_hd":
                    html, _ = compile_plan_to_html(plan, design_v)
                    m = re.search(r"const DATA\s*=\s*(\{.*?\});", html, re.S)
                    self.assertIsNotNone(m, sid)
                    data = json.loads(m.group(1))
                    t0 = [
                        e for e in data["elements"]
                        if e.get("show_at") == 0.0 and e.get("kind") not in ("axes", "concept_card", "equation")
                    ]
                    self.assertTrue(t0, f"{sid}: expected non-card visual at t=0")

    def test_regime_numeric_threshold_diff_and_invalid_example(self):
        from studio.advanced.shot_scenes import _default_diff_summary

        k, v0, v1 = _default_diff_summary({"determinant": 2.5, "other": 1.0}, {"determinant": 0.0, "other": 1.0})
        self.assertEqual((k, v0, v1), ("determinant", "2.5", "0"))

        bad_spec = ShotSpec(shot_id="gaussian_elimination.regime.bad", capability_id="em.linear_algebra.gaussian_elimination", angle="regime", example=99)
        with self.assertRaises(LessonBuildError):
            build_shot(bad_spec)

    def test_adversarial_tamper_and_malformed_catalog(self):
        from studio.advanced.shots import load_catalog_shots

        # 1. Invented number in hook override on ShotSpec
        base = load_shot("linear_combinations.reveal.1")
        tampered_hook = ShotSpec.from_dict({
            **base.to_dict(),
            "hook": "Watch 987654 vectors align.",
            "hook_overridden": True,
        })
        with self.assertRaises(LessonBuildError):
            build_shot(tampered_hook)

        # 2. Wrong capability_id in capability_evidence claim
        plan = build_shot("scaled_dot_product_attention.crossover.1")
        bad_claim = json.loads(plan.model_dump_json())
        stmt = json.loads(bad_claim["scenes"][1]["claims"][0]["statement"])
        stmt["capability_id"] = "em.linear_algebra.dot_projection"
        bad_claim["scenes"][1]["claims"][0]["statement"] = json.dumps(stmt)
        rep = verify_scene_plan_detailed(VideoPlanV3.model_validate(bad_claim), require_claims=True)
        self.assertTrue(rep["failed"])

        # 3. Missing capability_evidence claims across plan
        no_claims = json.loads(plan.model_dump_json())
        for sc in no_claims["scenes"]:
            sc["claims"] = []
        rep_nc = verify_scene_plan_detailed(VideoPlanV3.model_validate(no_claims), require_claims=True)
        self.assertTrue(rep_nc["issues"] or rep_nc["failed"] or rep_nc["unsupported"])

        # 4. Malformed catalog JSON
        with TemporaryDirectory() as tmp:
            bad_cat = Path(tmp) / "shot_catalog.json"
            bad_cat.write_text('{"shots": "not-a-list"}', encoding="utf-8")
            with self.assertRaises(ShotError):
                load_catalog_shots(bad_cat)


if __name__ == "__main__":
    unittest.main()

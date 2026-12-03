"""Registry-wide checks for advanced (engineering mathematics and AI/ML) capabilities.

Every registered capability is exercised generically: oracle agreement on all examples,
determinism, rejection of invalid inputs, lesson compilation for several audiences and
formats, claim recomputation, narrated-number traceability and tamper detection.
"""

from __future__ import annotations

import json
import unittest

from studio.advanced.capability import CapabilityInputError
from studio.advanced.curriculum import CURRICULUM, validate_topic_names
from studio.advanced.director import acceptable_rewrite, deterministic_plan, duration_tier, llm_refine
from studio.advanced.planner import LessonBuildError, build_lesson, verify_plan
from studio.advanced.registry import CapabilityNotFound, all_capabilities, resolve
from studio.advanced.report import check_capability
from studio.advanced.verification import untraceable_numbers
from studio.ai.scene_schema import VideoPlanV3


class TestRegistry(unittest.TestCase):
    def test_domains_are_independent_and_topics_are_curriculum_strings(self):
        caps = all_capabilities()
        self.assertTrue(caps)
        self.assertEqual(validate_topic_names(caps), [])
        for cap in caps:
            self.assertIn(cap.domain, CURRICULUM)
            self.assertIn(cap.category, CURRICULUM[cap.domain], cap.id)
            self.assertGreaterEqual(len(cap.examples), 3, cap.id)
            self.assertGreaterEqual(len(cap.invalid_examples), 1, cap.id)
            for prereq in cap.prerequisites:
                self.assertEqual(resolve(prereq).domain, cap.domain, f"{cap.id} crosses domains via {prereq}")

    def test_unsupported_topic_gives_suggestions(self):
        with self.assertRaises(CapabilityNotFound) as ctx:
            resolve("quantum chromodynamics lattice gauge")
        self.assertIn("Closest implemented", str(ctx.exception))

    def test_every_capability_passes_the_harness(self):
        failures = {}
        for cap in all_capabilities():
            rep = check_capability(cap, compile_renderer=False)
            if rep["errors"] or not rep["plan_verified"]:
                failures[cap.id] = rep["errors"][:2]
        self.assertEqual(failures, {})


class TestLessonContracts(unittest.TestCase):
    def setUp(self):
        self.cap = resolve("em.linear_algebra.eigenvectors_power_iteration")

    def test_tamper_detection(self):
        plan = build_lesson(self.cap.id, None)
        self.assertEqual(verify_plan(plan)["status"], "reproduced")
        data = json.loads(plan.model_dump_json())
        data["instructional_provenance"][0]["runs"][0]["evidence"]["estimate"] = 99.0
        with self.assertRaises(LessonBuildError):
            verify_plan(VideoPlanV3.model_validate(data))
        data = json.loads(plan.model_dump_json())
        data["scenes"][0]["narration"] = data["scenes"][0]["narration"].replace("dominant", "smallest")
        with self.assertRaises(LessonBuildError):
            verify_plan(VideoPlanV3.model_validate(data))

    def test_edited_evidence_fails_claim_recomputation(self):
        from studio.ai.validate_scene import verify_scene_plan_detailed

        data = json.loads(build_lesson(self.cap.id, None).model_dump_json())
        data["instructional_provenance"][0]["runs"][0]["evidence_sha256"] = "0" * 64
        rep = verify_scene_plan_detailed(VideoPlanV3.model_validate(data), require_claims=True)
        self.assertTrue(any("capability_evidence" in m for m in rep["failed"]))

    def test_invalid_inputs_and_unknown_parameters_are_rejected(self):
        with self.assertRaises(CapabilityInputError):
            build_lesson(self.cap.id, {"A": [[0.0, -1.0], [1.0, 0.0]]})
        with self.assertRaises(CapabilityInputError):
            build_lesson(self.cap.id, {"bogus": 1})
        with self.assertRaises(LessonBuildError):
            build_lesson(self.cap.id, None, format_name="nope")

    def test_duration_tiers_change_structure(self):
        short = build_lesson(self.cap.id, None, format_name="shorts_hd", duration_s=60)
        long = build_lesson(self.cap.id, None, audience="exam_preparation", duration_s=500)
        self.assertEqual([s.scene_id for s in short.scenes], ["main_visual", "summary"])
        self.assertGreater(len(long.scenes), len(short.scenes))
        self.assertTrue(any(s.scene_id.startswith("example_") for s in long.scenes))
        self.assertTrue(any(s.scene_id.startswith("practice_") for s in long.scenes))
        with self.assertRaises(ValueError):
            duration_tier(5)

    def test_number_traceability(self):
        self.assertEqual(untraceable_numbers(["the value is 3.142"], [{"x": 3.14159}]), [])
        self.assertEqual(untraceable_numbers(["the value is 2.718"], [{"x": 3.14159}]), ["2.718"])

    def test_recap_keeps_only_final_visible_elements_and_legend(self):
        from studio.advanced.planner import _panel_scene
        from studio.advanced.visuals import Beat, Curve, PlotView

        view = PlotView(
            title="Swapped curves", x_range=(0.0, 1.0), y_range=(-1.0, 1.0),
            curves=(
                Curve("wave", points=((0.0, 0.0), (1.0, 1.0)), label="target"),
                Curve("s1", points=((0.0, 0.0), (1.0, 0.2)), label="S1"),
                Curve("s3", points=((0.0, 0.0), (1.0, 0.5)), label="S3"),
                Curve("s5", points=((0.0, 0.0), (1.0, 0.8)), label="S5"),
            ),
            beats=(
                Beat("First target.", show=("wave",)),
                Beat("Show S1.", show=("s1",)),
                Beat("Swap to S3.", show=("s3",), hide=("s1",)),
                Beat("Swap to S5.", show=("s5",), hide=("s3",)),
            ),
        )
        recap = _panel_scene(view, "summary", "Summary", [("Final result", "The final approximation matches.")])
        curve_ids = {o.id for o in recap.objects if o.kind == "data_series"}
        self.assertEqual(curve_ids, {"summary_wave", "summary_s5"})

        plan = build_lesson("em.transforms_signals.fourier_series", None, format_name="widescreen_hd",
                            duration_s=150, style="formal_first")
        from studio.ai.visual_intelligence import apply_visual_intelligence_and_fit
        plan_fit = apply_visual_intelligence_and_fit(plan, aspect_label="16:9")
        for sc_id in ("derivation", "summary"):
            sc = next(s for s in plan_fit.scenes if s.scene_id == sc_id)
            series = [o for o in sc.objects if o.kind == "data_series"]
            self.assertEqual([o.label for o in series], ["square wave", "S15"])
            # Curves are labelled directly at their ends, so no legend box repeats them.
            self.assertTrue(all(o.point_label for o in series))
            ax = next(o for o in sc.objects if o.kind == "axes")
            self.assertFalse({"square wave", "S15"} & {item[0] for item in ax.legend_items})

    def test_kmeans_centroid_markers_and_legend(self):
        from studio.ai.visual_intelligence import apply_visual_intelligence_and_fit
        plan = apply_visual_intelligence_and_fit(
            build_lesson("ml.unsupervised.kmeans_clustering", None, format_name="shorts_hd", duration_s=60),
            aspect_label="9:16",
        )
        sc = plan.scenes[0]
        pts = [o for o in sc.objects if o.kind == "point"]
        movers = [o for o in pts if o.sweep_keyframes]
        dots = [o for o in pts if not o.sweep_keyframes]
        self.assertTrue(movers)
        self.assertTrue(all(o.marker_style == "cross" for o in movers))
        self.assertTrue(all(o.marker_style == "dot" for o in dots))
        ax = next(o for o in sc.objects if o.kind == "axes")
        labels = [item[0] for item in ax.legend_items]
        self.assertIn("centroid", labels)


class _FakeProvider:
    def __init__(self, directive):
        self.directive = directive

    def generate_structured(self, prompt, schema, **kw):
        if isinstance(self.directive, Exception):
            raise self.directive
        return schema.model_validate(self.directive), type("R", (), {"model": "fake-lite"})()


class TestDirector(unittest.TestCase):
    def test_llm_cannot_inject_numbers_and_falls_back(self):
        cap = resolve("em.linear_algebra.dot_projection")
        base = deterministic_plan(audience="ml_practitioner", duration_s=150, difficulty="introductory",
                                  has_prerequisites=True)
        teaching = cap.teach(cap.validate_inputs(None), cap.compute(cap.validate_inputs(None)))
        good = llm_refine(base, provider=_FakeProvider({"strategy": "formal_first", "rationale": "r", "rewrites": [
            {"field": "hook", "text": "How much do two arrows really agree with each other?"},
            {"field": "takeaway", "text": "The answer is exactly 42 units."}]}), capability=cap, teaching=teaching)
        self.assertEqual(good.strategy, "formal_first")
        self.assertEqual([f for f, _ in good.rewrites], ["hook"])
        down = llm_refine(base, provider=_FakeProvider(RuntimeError("429")), capability=cap, teaching=teaching)
        self.assertEqual(down.source, "deterministic")
        self.assertIn("fallback", down.rationale)
        plan = build_lesson(cap.id, None, teaching_plan=good)
        self.assertIn("How much do two arrows", plan.scenes[0].narration)
        self.assertFalse(acceptable_rewrite("short text here", "uses $x^2$ markup now"))


if __name__ == "__main__":
    unittest.main()

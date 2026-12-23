"""Regression coverage for paths, configuration and reusable render entry points."""
from __future__ import annotations

import ast
import json
import os
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from studio import pipeline
from studio.ai.env import load_project_env
from studio.ai.scene_schema import VideoPlanV3
from studio.audio.tts import (
    _atomic_copy, _read_cached_segment, _publish_shared_segment, _restore_shared_segment,
)
from studio.renderers.hyperframes import assembly

ROOT = Path(__file__).resolve().parents[1]


class RepositoryIntegrityTests(unittest.TestCase):
    def test_composable_scene_path_and_default_fixture(self):
        script = pipeline.COMPOSABLE_SCENE_SCRIPT
        self.assertEqual(script, ROOT / "scenes" / "composable_scene.py")
        self.assertTrue(script.is_file())
        tree = ast.parse(script.read_text(encoding="utf-8"))
        assignment = next(node for node in tree.body if isinstance(node, ast.Assign)
                          and any(isinstance(t, ast.Name) and t.id == "DEFAULT_SCENE_PLAN"
                                  for t in node.targets))
        self.assertIsInstance(assignment.value.right, ast.Constant)
        fixture = ROOT / "plans" / assignment.value.right.value
        plan = VideoPlanV3.model_validate_json(fixture.read_text(encoding="utf-8"))
        self.assertGreater(len(plan.scenes), 0)

    def test_saved_composable_routes_to_real_scene_and_preserves_environment(self):
        fixture = ROOT / "plans" / "euler_identity_rotation.json"
        with patch.object(pipeline, "run_pipeline", return_value=Path("out.mp4")) as render, \
             patch("studio.provenance.build_and_write_manifest"), \
             patch.dict(os.environ, {"STUDIO_SCENE_PLAN": "old.json"}):
            result = pipeline.run_plan(fixture, backend="manimgx", output_stem=None)
            self.assertEqual(os.environ["STUDIO_SCENE_PLAN"], "old.json")
        self.assertEqual(result, Path("out.mp4"))
        args, kwargs = render.call_args
        self.assertTrue(args[0].is_file())
        self.assertEqual(kwargs["scene_name"], "ComposableScene")
        self.assertEqual(kwargs["extra_env"]["STUDIO_SCENE_PLAN"], str(fixture))
        self.assertEqual(kwargs["output_stem"], "Scene_euler_identity_rotation")

    def test_saved_plan_backends_receive_voice_and_keep_renderer_manifest(self):
        fixture = ROOT / "plans" / "euler_identity_rotation.json"
        for backend, prefix in (("hyperframes", "HF"), ("hybrid", "HYB")):
            with self.subTest(backend=backend), patch("studio.renderers.get_backend") as get, \
                 patch("studio.provenance.build_and_write_manifest") as manifest:
                renderer = get.return_value
                renderer.render.return_value = SimpleNamespace(video_path=Path("out.mp4"))
                result = pipeline.run_plan(fixture, backend=backend, output_stem=None,
                                           voice="af_heart", rate="-2%", allow_edge_fallback=False)
                get.assert_called_once_with(backend)
                kwargs = renderer.render.call_args.kwargs
                self.assertEqual(kwargs["voice"], "af_heart")
                self.assertEqual(kwargs["rate"], "-2%")
                self.assertFalse(kwargs["allow_edge_fallback"])
                self.assertTrue(kwargs["out_path"].name.startswith(prefix + "_"))
                self.assertEqual(result, Path("out.mp4"))
                manifest.assert_not_called()

    def test_reject_unsafe_output_stems(self):
        for stem in ("../escape", "..", "a/b", "a\\b", "C:drive", "NUL", "COM1", "name.", "name "):
            with self.subTest(stem=stem), self.assertRaises(ValueError):
                pipeline._validate_output_stem(stem)
        self.assertEqual(pipeline._validate_output_stem("My lesson_01"), "My lesson_01")

    def test_dotenv_allowlist_and_process_precedence(self):
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ, {"STUDIO_ENCODER": "cpu"}, clear=True):
            env = Path(td) / ".env"
            env.write_text("STUDIO_ENCODER=nvenc\nSTUDIO_KOKORO_VOICE=af_heart # voice\n"
                           "OPENROUTER_API_KEY=example-only\nPATH=bad\nPYTHONPATH=bad\n", encoding="utf-8")
            load_project_env(env)
            self.assertEqual(os.environ["STUDIO_ENCODER"], "cpu")
            self.assertEqual(os.environ["STUDIO_KOKORO_VOICE"], "af_heart")
            self.assertEqual(os.environ["OPENROUTER_API_KEY"], "example-only")
            self.assertNotIn("PATH", os.environ)
            self.assertNotIn("PYTHONPATH", os.environ)

    def test_cache_rejects_truncated_audio_and_malformed_words(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wav, words = root / "voice.wav", root / "words.json"
            with wave.open(str(wav), "wb") as out:
                out.setnchannels(1)
                out.setsampwidth(2)
                out.setframerate(48000)
                out.writeframes(b"\x00\x01" * 480)
            words.write_text(json.dumps([["word", 0.0, 0.01]]), encoding="utf-8")
            self.assertEqual(_read_cached_segment(wav, words)[0], 0.01)
            copy = root / "copy.wav"
            _atomic_copy(wav, copy)
            self.assertEqual(copy.read_bytes(), wav.read_bytes())
            self.assertFalse(list(root.glob(".cache-*")))
            words.write_text('[["word", NaN, 0.01]]', encoding="utf-8")
            self.assertIsNone(_read_cached_segment(wav, words))
            words.write_text('[["word", 0, 0.01]]', encoding="utf-8")
            wav.write_bytes(wav.read_bytes()[:-20])
            self.assertIsNone(_read_cached_segment(wav, words))

    def test_shared_audio_snapshot_is_atomic_and_validated(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wav, words, raw = (root / n for n in ("voice.wav", "words.json", "raw.json"))
            with wave.open(str(wav), "wb") as out:
                out.setnchannels(1)
                out.setsampwidth(2)
                out.setframerate(48000)
                out.writeframes(b"\x00\x01" * 480)
            words.write_text('[["word", 0, 0.01]]', encoding="utf-8")
            raw.write_text('[["word", 0, 0.01]]', encoding="utf-8")
            archive = root / "shared.zip"
            _publish_shared_segment(archive, wav, words, raw)
            restored = tuple(root / ("restored-" + p.name) for p in (wav, words, raw))
            self.assertEqual(_restore_shared_segment(archive, *restored)[0], 0.01)
            self.assertEqual([p.read_bytes() for p in restored], [p.read_bytes() for p in (wav, words, raw)])
            archive.write_bytes(b"incomplete zip")
            self.assertIsNone(_restore_shared_segment(archive, *restored))
            self.assertFalse(list(root.glob(".voice-*")))

    def test_dotenv_quoted_values_and_comments(self):
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ, {}, clear=True):
            env = Path(td) / ".env"
            env.write_text('STUDIO_ENCODER=cpu # encoder mode\n'
                           'STUDIO_CHROME_BIN="C:/Program Files/Chrome#1/chrome.exe" # path\n'
                           "STUDIO_HEADER_FONT='Source Sans 3'\n", encoding="utf-8")
            load_project_env(env)
            self.assertEqual(os.environ["STUDIO_ENCODER"], "cpu")
            self.assertEqual(os.environ["STUDIO_CHROME_BIN"], "C:/Program Files/Chrome#1/chrome.exe")
            self.assertEqual(os.environ["STUDIO_HEADER_FONT"], "Source Sans 3")

    def test_all_static_project_imports_resolve(self):
        # Inspect source without importing GPU scenes or executing optional providers.
        missing = []
        for directory in ("studio", "scenes", "scripts", "tests"):
            for path in sorted((ROOT / directory).rglob("*.py")):
                package = path.relative_to(ROOT).parent.parts
                for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
                    if isinstance(node, ast.Import):
                        modules = [alias.name for alias in node.names]
                    elif isinstance(node, ast.ImportFrom):
                        if node.level:
                            base = package[:len(package) - node.level + 1]
                            modules = [".".join((*base, *([node.module] if node.module else [])))]
                        else:
                            modules = [node.module or ""]
                    else:
                        continue
                    for module in modules:
                        if module.split(".")[0] not in ("studio", "scenes"):
                            continue
                        target = ROOT.joinpath(*module.split("."))
                        if not target.with_suffix(".py").is_file() and not (target / "__init__.py").is_file():
                            missing.append(f"{path.relative_to(ROOT)}:{node.lineno}: {module}")
        self.assertEqual(missing, [])

    def test_unknown_hyperframes_format_fails_before_media_work(self):
        with self.assertRaisesRegex(ValueError, "Unknown video format"):
            assembly.HyperFramesBackend().render(None, slug="unused", format_name="unknown")

    def test_unknown_hybrid_format_fails_before_media_work(self):
        from studio.renderers.hybrid import HybridRenderBackend

        fixture = ROOT / "plans" / "euler_identity_rotation.json"
        plan = VideoPlanV3.model_validate_json(fixture.read_text(encoding="utf-8"))
        with self.assertRaisesRegex(ValueError, "Unknown video format"):
            HybridRenderBackend().render(plan, slug="unused", format_name="unknown")

    def test_saved_plan_backends_respect_out_dir_override(self):
        fixture = ROOT / "plans" / "euler_identity_rotation.json"
        with tempfile.TemporaryDirectory() as td, patch("studio.renderers.get_backend") as get:
            renderer = get.return_value
            renderer.render.return_value = SimpleNamespace(video_path=Path(td) / "HF_clip.mp4")
            pipeline.run_plan(fixture, backend="hyperframes", out_dir=Path(td), output_stem="clip")
            self.assertEqual(renderer.render.call_args.kwargs["out_path"].parent, Path(td))

    def test_openai_compat_rejects_non_http_base_url(self):
        from studio.providers.openai_compat import OpenAICompatProvider

        with self.assertRaisesRegex(ValueError, "Unsupported provider base_url scheme"):
            OpenAICompatProvider(base_url="file:///etc/passwd", default_model="local")

    def test_stochastic_ensemble_handles_short_t_range(self):
        from studio.ai.simulation import run_stochastic_ensemble

        res = run_stochastic_ensemble(
            state_vars=["x"],
            drift_exprs=["-0.5 * x"],
            diffusion_stds=[0.1],
            initial_state=[1.0],
            t_range=[0.0],
            steps=10,
            n_paths=3,
        )
        self.assertEqual(len(res["mean_curve"]), 11)
        self.assertEqual(res["mean_curve"][0][0], 0.0)
        self.assertEqual(res["mean_curve"][-1][0], 6.0)

    def test_periodicity_validation_handles_stationary_orbit_without_type_error(self):
        from studio.ai.linked_models import LinkedMathModelSpec
        from studio.ai.scene_schema import SceneV3, StructuredClaim
        from studio.ai.validate_scene import verify_scene_plan_detailed

        plan = VideoPlanV3(
            topic="Stationary Equilibrium",
            title="Equilibrium Check",
            math_models=[
                LinkedMathModelSpec(
                    model_id="eq_model",
                    kind="dynamical_simulation",
                    state_vars=["x", "y"],
                    rhs_exprs=["0", "0"],
                    initial_state=[1.0, 0.0],
                    t_range=[0.0, 2.0],
                    steps=24,
                )
            ],
            scenes=[
                SceneV3(
                    scene_id="s1",
                    purpose="Check periodic claim rejection cleanly",
                    narration="Look at the equilibrium point staying fixed in place.",
                    claims=[
                        StructuredClaim(
                            kind="periodicity",
                            statement="Trajectory returns periodically",
                            model_id="eq_model",
                        )
                    ],
                )
            ],
        )
        rep = verify_scene_plan_detailed(plan, require_claims=True)
        self.assertTrue(rep["failed"])
        self.assertTrue(any("near-periodic return" in issue for issue in rep["issues"]))

    def test_composable_scene_has_no_undefined_theme_references(self):
        source = (ROOT / "scenes" / "composable_scene.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ComposableScene")
        fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_build_data_series_mob")
        assigned = {
            node.id
            for stmt in ast.walk(fn)
            if isinstance(stmt, ast.Name) and isinstance(stmt.ctx, ast.Store)
            for node in (stmt,)
        }
        self.assertIn("T", assigned)

    def test_centralized_paths_respect_env_overrides_and_chrome_discovery(self):
        from studio import paths

        with tempfile.TemporaryDirectory() as tmp:
            custom_build = Path(tmp) / "custom_build"
            custom_out = Path(tmp) / "custom_output"
            custom_chrome = Path(tmp) / "chrome.exe"
            with patch.dict(
                os.environ,
                {
                    "STUDIO_BUILD_DIR": str(custom_build),
                    "STUDIO_OUTPUT_DIR": str(custom_out),
                    "STUDIO_CHROME_BIN": str(custom_chrome),
                },
            ):
                self.assertEqual(paths.build_dir(), custom_build)
                self.assertEqual(paths.output_dir(), custom_out)
                self.assertEqual(paths.default_chrome_candidates()[0], str(custom_chrome))

    def test_active_python_modules_stay_under_1000_loc(self):
        oversized: list[str] = []
        for folder in ("studio", "scenes", "scripts"):
            for py in sorted((ROOT / folder).rglob("*.py")):
                n_lines = len(py.read_text(encoding="utf-8").splitlines())
                if n_lines >= 1000:
                    oversized.append(f"{py.relative_to(ROOT).as_posix()}: {n_lines} LOC")
        self.assertEqual(oversized, [], f"Found oversized Python modules: {oversized}")

    def test_canonical_json_and_digest_preserve_non_ascii_contracts(self):
        import hashlib
        from studio import io_utils
        from studio.advanced import verification

        payload = {"b": "π − α → β", "a": [1, 2.5]}
        expected_utf8 = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        )
        expected_ascii = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
        )
        self.assertEqual(io_utils.canonical_json(payload), expected_utf8)
        self.assertEqual(io_utils.canonical_bytes(payload), expected_utf8.encode("utf-8"))
        self.assertEqual(
            io_utils.digest(payload),
            hashlib.sha256(expected_utf8.encode("utf-8")).hexdigest(),
        )
        self.assertEqual(verification.canonical_json(payload), expected_ascii)
        self.assertEqual(
            verification.digest(payload),
            hashlib.sha256(expected_ascii.encode("utf-8")).hexdigest(),
        )
        self.assertNotEqual(io_utils.digest(payload), verification.digest(payload))

    def test_audio_package_does_not_import_creative(self):
        from studio.audio import tts
        from studio.creative import dialogue

        self.assertIs(dialogue.is_kokoro_voice, tts.is_kokoro_voice)
        self.assertTrue(tts.is_kokoro_voice("af_heart"))
        self.assertFalse(tts.is_kokoro_voice("en-US-AndrewNeural"))
        offenders: list[str] = []
        for py in sorted((ROOT / "studio" / "audio").rglob("*.py")):
            tree = ast.parse(py.read_text(encoding="utf-8-sig"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("studio.creative"):
                    offenders.append(f"{py.relative_to(ROOT).as_posix()}:{node.lineno}")
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.startswith("studio.creative"):
                            offenders.append(f"{py.relative_to(ROOT).as_posix()}:{node.lineno}")
        self.assertEqual(offenders, [])


if __name__ == "__main__":
    unittest.main()

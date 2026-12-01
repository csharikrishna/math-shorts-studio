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


if __name__ == "__main__":
    unittest.main()

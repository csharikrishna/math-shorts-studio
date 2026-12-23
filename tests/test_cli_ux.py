"""Focused unit tests for studio.pipeline and studio.advanced CLI contracts."""

from __future__ import annotations

import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

from studio import pipeline
from studio.advanced.__main__ import main as adv_main
from studio.config import FORMATS


class TestPipelineCliUx(unittest.TestCase):
    def test_deprecated_grade_and_board_flags_removed(self) -> None:
        for flag_args in (["--grade", "8"], ["--board", "ICSE"]):
            with self.subTest(flag_args=flag_args), \
                 patch("sys.argv", ["studio.pipeline", "--plan", "dummy.json", *flag_args]), \
                 patch("sys.stderr", io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    pipeline.main()
                self.assertEqual(ctx.exception.code, 2)

    def test_resolve_plan_backend_defaults_and_overrides(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STUDIO_BACKEND", None)
            self.assertEqual(pipeline._resolve_plan_backend({"schema_version": "3.0"}, None), "hyperframes")
            self.assertEqual(pipeline._resolve_plan_backend({"schema_version": "2.0"}, None), "manimgx")
            self.assertEqual(pipeline._resolve_plan_backend({}, None), "manimgx")
            self.assertEqual(pipeline._resolve_plan_backend({"schema_version": "3.0"}, "manimgx"), "manimgx")
            self.assertEqual(pipeline._resolve_plan_backend({"schema_version": "3.0"}, "auto"), "hybrid")
            with self.assertRaisesRegex(ValueError, "Unknown render backend"):
                pipeline._resolve_plan_backend({"schema_version": "3.0"}, "unknown")
        with patch.dict(os.environ, {"STUDIO_BACKEND": "hybrid"}):
            self.assertEqual(pipeline._resolve_plan_backend({"schema_version": "3.0"}, None), "hybrid")

    def test_resolve_default_voice_pairs_with_tts_engine(self) -> None:
        with patch.dict(os.environ, {"STUDIO_KOKORO_VOICE": ""}, clear=False):
            self.assertEqual(pipeline._resolve_default_voice("kokoro", None), "am_michael")
            self.assertEqual(pipeline._resolve_default_voice("edge", None), "en-US-AndrewNeural")
            self.assertEqual(pipeline._resolve_default_voice("kokoro", "af_heart"), "af_heart")
            self.assertEqual(pipeline._resolve_default_voice("edge", "en-US-AvaNeural"), "en-US-AvaNeural")
        with patch.dict(os.environ, {"STUDIO_KOKORO_VOICE": "bm_george"}):
            self.assertEqual(pipeline._resolve_default_voice("kokoro", None), "bm_george")
            self.assertEqual(pipeline._resolve_default_voice("edge", None), "en-US-AndrewNeural")

    def test_studio_flag_passes_port_and_offline(self) -> None:
        srv = MagicMock()
        for argv, exp_port, exp_llm in (
            (["studio.pipeline", "--studio"], 8770, True),
            (["studio.pipeline", "--studio", "--port", "9123", "--offline"], 9123, False),
        ):
            with self.subTest(argv=argv), \
                 patch("sys.argv", argv), \
                 patch("studio.education.studio_app.create_studio_server", return_value=(srv, "http://127.0.0.1")) as create, \
                 patch("time.sleep", side_effect=KeyboardInterrupt):
                pipeline.main()
                create.assert_called_once_with(port=exp_port, use_llm=exp_llm)

    def test_plan_cli_forwards_paired_voice_and_none_backend_when_unset(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STUDIO_BACKEND", None)
            os.environ.pop("STUDIO_KOKORO_VOICE", None)
            with patch("sys.argv", ["studio.pipeline", "--plan", "p.json"]), \
                 patch.object(pipeline, "run_plan", return_value=Path("out.mp4")) as rp:
                pipeline.main()
            _, kwargs = rp.call_args
            self.assertIsNone(kwargs["backend"])
            self.assertEqual(kwargs["tts_engine"], "kokoro")
            self.assertEqual(kwargs["voice"], "am_michael")

            with patch("sys.argv", ["studio.pipeline", "--plan", "p.json", "--tts", "edge"]), \
                 patch.object(pipeline, "run_plan", return_value=Path("out.mp4")) as rp:
                pipeline.main()
            _, kwargs = rp.call_args
            self.assertEqual(kwargs["tts_engine"], "edge")
            self.assertEqual(kwargs["voice"], "en-US-AndrewNeural")


class TestAdvancedCliUx(unittest.TestCase):
    def test_shot_and_plan_refuse_overwrite_without_force(self) -> None:
        with TemporaryDirectory() as tmp:
            shot_out = Path(tmp) / "shot.json"
            shot_out.write_text("{}\n", encoding="utf-8")
            with patch("sys.stderr", io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    adv_main(["shot", "gaussian_elimination.regime.1", "--output", str(shot_out)])
                self.assertEqual(ctx.exception.code, 2)
            self.assertEqual(shot_out.read_text(encoding="utf-8"), "{}\n")

            adv_main(["shot", "gaussian_elimination.regime.1", "--output", str(shot_out), "--force"])
            self.assertIn("gaussian_elimination", shot_out.read_text(encoding="utf-8"))

            plan_out = Path(tmp) / "plan.json"
            plan_out.write_text("{}\n", encoding="utf-8")
            with patch("sys.stderr", io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    adv_main(["plan", "em.linear_algebra.gaussian_elimination", "--output", str(plan_out)])
                self.assertEqual(ctx.exception.code, 2)
            self.assertEqual(plan_out.read_text(encoding="utf-8"), "{}\n")

            adv_main(["plan", "em.linear_algebra.gaussian_elimination", "--output", str(plan_out), "--force"])
            self.assertIn("gaussian_elimination", plan_out.read_text(encoding="utf-8"))

    def test_format_choices_validated_on_all_plan_building_commands(self) -> None:
        bad_fmt = "invalid_fmt_xyz"
        self.assertNotIn(bad_fmt, FORMATS)
        for cmd in (
            ["shot", "gaussian_elimination.regime.1", "--output", "x.json", "--format", bad_fmt],
            ["shots", "--month", "1", "--out-dir", "out", "--format", bad_fmt],
            ["plan", "em.linear_algebra.gaussian_elimination", "--output", "x.json", "--format", bad_fmt],
        ):
            with self.subTest(cmd=cmd), patch("sys.stderr", io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    adv_main(cmd)
                self.assertEqual(ctx.exception.code, 2)


if __name__ == "__main__":
    unittest.main()

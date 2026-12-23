"""Final release tests: publication copy, exact PCM/MP4 clocks and voice-first audio."""
from __future__ import annotations

import io
import json
import shutil
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from studio.audio.bgm import generate_ambient_bgm
from studio.audio.master import frame_budget, prepare_synchronized_audio
from studio.creative.publication import PublicationText, publication_copy
from studio.education.worked_inputs import FIELDS
from studio.education.objective_variants import VARIANTS


def _module(cid, variant=None):
    return {"objective_variant": variant, "instructional_plan": {
        "capability_id": cid, "learning_objectives": ["Understand the worked example."]}}


class PublicationTests(unittest.TestCase):
    def test_offline_copy_covers_every_supported_objective(self):
        for cid in FIELDS:
            for variant in VARIANTS.get(cid, (None,)):
                with self.subTest(cid=cid, variant=variant):
                    data = publication_copy(title="Worked example", topic=cid, narration=["Explain the result."], modules=[_module(cid, variant)])
                    self.assertEqual(data["source"], "deterministic")
                    self.assertTrue(data["review_required"])
                    self.assertIn("?", data["hook"])
                    self.assertGreaterEqual(len(data["hashtags"]), 3)
                    PublicationText.model_validate({k:data[k] for k in PublicationText.model_fields})

    def test_provider_success_and_invalid_copy_fallback(self):
        class Provider:
            name = "fake"
            free_only = True
            def generate_structured(self, prompt, schema, **kwargs):
                self.prompt = prompt
                return {"title": "Fraction addition", "hook": "Why do fractions need equal parts?",
                        "caption": "See why equivalent fractions let us add unlike denominators.",
                        "hashtags": ["#Fractions", "#LearnMath"]}, SimpleNamespace(provider="fake")

        provider = Provider()
        kwargs = dict(title="Adding fractions", topic="Fractions", narration=["Add one half and one third."], modules=[_module("fraction_addition")], provider=provider)
        data = publication_copy(**kwargs)
        self.assertEqual(data["source"], "provider")
        self.assertIn("Add one half and one third.", provider.prompt)
        provider.generate_structured = lambda *a, **kw: ({"title":"Guaranteed viral"}, None)
        self.assertEqual(publication_copy(**kwargs)["source"], "deterministic")
        provider.free_only = False
        self.assertEqual(publication_copy(**kwargs)["source"], "deterministic")

    def test_compound_copy_does_not_claim_unverified_connections(self):
        data = publication_copy(title="Two lessons", topic="Math", narration=[], modules=[
            _module("area_perimeter", "perimeter"), _module("statistics_mean_median", "range")])
        self.assertIn("around", data["hook"])
        self.assertIn("2 lesson objectives", data["caption"])
        self.assertIn("#Statistics", data["hashtags"])
        self.assertNotIn("connected", data["caption"])


class EncoderWatchdogTests(unittest.TestCase):
    def test_stalled_pipe_is_terminated_without_leaving_a_worker(self):
        import sys
        import time
        from studio.renderers.hyperframes.capture import _PipeWatchdog
        from studio.renderers.hyperframes.browser import close_process
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"],
                                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        watchdog = _PipeWatchdog(proc, None, timeout=.25)
        start = time.monotonic()
        try:
            with self.assertRaises(OSError):
                watchdog.write(b"x" * (4 * 1024 * 1024))
            self.assertTrue(watchdog.timed_out)
            self.assertLess(time.monotonic()-start, 5)
        finally:
            watchdog.close()
            close_process(proc)
        self.assertFalse(watchdog.thread.is_alive())


class AudioClockTests(unittest.TestCase):
    def test_master_video_uses_192k_aac_and_300s_timeout(self):
        from unittest.mock import patch
        from studio.audio import master
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw_v = root / "raw.mp4"
            voice = root / "voice.wav"
            bgm = root / "bgm.wav"
            out = root / "out.mp4"
            for p in (raw_v, voice, bgm, out):
                p.write_bytes(b"")
            with (
                patch.object(master, "find_ffmpeg", return_value="ffmpeg"),
                patch.object(master, "_pick_encoder", return_value=("libx264", ["-c:v", "libx264"])),
                patch.object(master, "_has_audio_stream", return_value=False),
                patch.object(master, "measure_loudnorm_filter", return_value="loudnorm=I=-15.0:TP=-3.0:LRA=7.0"),
                patch.object(master.subprocess, "run") as run_mock,
            ):
                master.master_video(raw_v, voice, bgm, out)
            self.assertEqual(run_mock.call_count, 1)
            cmd = run_mock.call_args.args[0]
            ba_idx = cmd.index("-b:a")
            self.assertEqual(cmd[ba_idx + 1], "192k")
            self.assertEqual(run_mock.call_args.kwargs["timeout"], 300)

    def test_kokoro_and_edge_overrides_are_not_confused(self):
        import os
        from unittest.mock import patch
        from studio.creative.dialogue import resolve_speaker_voices
        with patch.dict(os.environ, {"STUDIO_KOKORO_VOICE": ""}):
            self.assertEqual(resolve_speaker_voices(voice_override="af_heart")["narrator"],
                             ("af_heart", "en-US-AndrewNeural"))
            self.assertEqual(resolve_speaker_voices(voice_override="en-US-AvaNeural")["narrator"],
                             ("am_michael", "en-US-AvaNeural"))
        with patch.dict(os.environ, {"STUDIO_KOKORO_VOICE": "bm_george"}):
            self.assertEqual(resolve_speaker_voices()["narrator"][0], "bm_george")

    def test_frame_budget_is_sample_exact(self):
        for fps in (30, 60):
            for n in (1, 800, 801, 1600, 48000, 72037, 180*48000+1):
                frames, samples = frame_budget(n/48000, fps)
                self.assertGreaterEqual(samples, n)
                self.assertLess(samples - n, 48000//fps)
                self.assertEqual(samples, frames*(48000//fps))
        for duration in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                frame_budget(duration, 60)

    def test_bgm_exact_duration_deterministic_and_faded(self):
        with tempfile.TemporaryDirectory() as td:
            a, b = Path(td)/"a.wav", Path(td)/"b.wav"
            for path in (a,b):
                generate_ambient_bgm(path, duration=2.5, tail_padding_s=0)
            self.assertEqual(a.read_bytes(), b.read_bytes())
            with wave.open(str(a), "rb") as w:
                self.assertEqual((w.getnframes(), w.getnchannels(), w.getframerate()), (120000,2,48000))
                pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
            self.assertGreater(np.max(np.abs(pcm)), 0)
            self.assertLessEqual(np.max(np.abs(pcm)), 10500)
            self.assertEqual(tuple(pcm[:2]), (0,0))
            self.assertEqual(tuple(pcm[-2:]), (0,0))

    @unittest.skipUnless(shutil.which("ffmpeg"), "Requires FFmpeg")
    def test_real_ffmpeg_consumes_every_frame_with_synchronized_audio(self):
        from studio.provenance import probe_mp4_streams
        ff = shutil.which("ffmpeg")
        probe = shutil.which("ffprobe")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for fps in (30,60):
                with self.subTest(fps=fps):
                    n=72037
                    frames,samples=frame_budget(n/48000,fps)
                    t=np.arange(n)/48000
                    voice=np.zeros(n)
                    on=(t>=.25)&(t<1.0)
                    voice[on]=.22*np.sin(2*np.pi*210*t[on])
                    v=root/"voice.wav"; bg=root/"bgm.wav"; out=root/"master.wav"
                    with wave.open(str(v),"wb") as w:
                        w.setnchannels(1);w.setsampwidth(2);w.setframerate(48000)
                        w.writeframes((voice*32767).astype("<i2").tobytes())
                    generate_ambient_bgm(bg,duration=samples/48000,tail_padding_s=0)
                    prepare_synchronized_audio(ff,v,bg,out,samples=samples)
                    with wave.open(str(out),"rb") as w:
                        self.assertEqual((w.getnframes(),w.getnchannels(),w.getframerate()),(samples,2,48000))
                        mixed = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float64).reshape(-1, 2) / 32768.0
                    voice_seg = mixed[int(0.35 * 48000):int(0.90 * 48000)]
                    bgm_only = mixed[int(1.10 * 48000):int(1.40 * 48000)]
                    voice_rms = float(np.sqrt(np.mean(voice_seg ** 2)))
                    bgm_rms = float(np.sqrt(np.mean(bgm_only ** 2)))
                    self.assertGreater(20.0 * np.log10(max(voice_rms, 1e-9) / max(bgm_rms, 1e-9)), 16.0)
                    jpeg=io.BytesIO()
                    Image.new("RGB",(320,180),"white").save(jpeg,format="JPEG")
                    video=root/"out.mp4"
                    subprocess.run([ff,"-hide_banner","-loglevel","error","-y","-f","image2pipe","-vcodec","mjpeg","-framerate",str(fps),"-i","-","-i",str(out),"-map","0:v:0","-map","1:a:0","-c:v","libx264","-pix_fmt","yuv420p","-fps_mode","cfr","-c:a","aac","-ar","48000","-movflags","+faststart",str(video)], input=jpeg.getvalue()*frames,check=True,capture_output=True,timeout=60)
                    if probe:
                        streams=json.loads(subprocess.check_output([probe,"-v","error","-show_streams","-of","json",str(video)],timeout=15))["streams"]
                        vstream=next(s for s in streams if s["codec_type"]=="video")
                        astream=next(s for s in streams if s["codec_type"]=="audio")
                        self.assertEqual(int(vstream["nb_frames"]),frames)
                        self.assertLessEqual(abs(float(vstream["duration"])-float(astream["duration"])),.025)
                        self.assertLessEqual(abs(float(vstream["start_time"])-float(astream["start_time"])),.025)
                    else:
                        info = probe_mp4_streams(video)
                        self.assertEqual(int(info["nb_frames"]), frames)
                        self.assertLessEqual(abs(float(info["v_dur"]) - float(info["a_dur"])), 0.085)


if __name__ == "__main__":
    unittest.main()

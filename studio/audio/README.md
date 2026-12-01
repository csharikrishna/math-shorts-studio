# `studio/audio/` — Voice-First Speech, Math Normalization & Mastering

Handles narration synthesis, pronunciation normalization, procedural sound effects, ambient BGM, and EBU R128 loudness mastering.

| File | Role |
|---|---|
| `__init__.py` | Package marker and audio module exports |
| `tts.py` | Parses `<bookmark/>` tags & `*emphasis*` (`parse_script`), synthesizes speech via local **Kokoro-82M** (with CUDA-to-CPU fallback) or **Edge-TTS**, aligns word timings (`align_words`), and builds `AudioTimeline` / `SyncedBeat` |
| `pronounce.py` | Normalizes mathematical notation, operators, fractions, Greek letters, and symbols into spoken text while tracking map offsets |
| `sfx.py` | Procedural NumPy stereo SFX synthesizer (`SfxLibrary`, `riser_soft`) with deterministic caching under `build/` |
| `bgm.py` | Procedural NumPy stereo ambient background music generator (`generate_ambient_bgm`) |
| `demo_signals.py` | Deterministic WAV sonification of mathematical signal trajectories (`LinkMathModelSpec` spectral/waveform audio demos) |
| `master.py` | Two-pass FFmpeg EBU R128 `loudnorm` + `sidechaincompress` ducking + `-3.5 dB` `alimiter` + `192k` AAC mastering (`prepare_synchronized_audio`, `master_video`, `cinematic_video_filter`) |

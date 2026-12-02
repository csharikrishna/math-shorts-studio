# `studio/captions/` — Caption Intermediate Representation & Export

Generates canonical word-timed captions shared across HTML5/SVG overlays, ManimGX HUD captions, and subtitle exports.

| File | Role |
|---|---|
| `__init__.py` | Public package re-exports (`CaptionIR`, `CaptionPreset`, `build_caption_ir`, `export_ass`, etc.) |
| `model.py` | Pydantic `CaptionIR`, `CaptionCue`, `WordTiming`, and `CaptionPreset` models (`editorial`, `kinetic`, `minimal`, `dialogue`, `accessible`, `off`) |
| `layout.py` | Converts `AudioTimeline` word boundaries into wrapped, non-overlapping cues (`build_caption_ir`) and identifies semantic technical emphasis tokens |
| `ass.py` | Exports styled ASS subtitle tracks (`export_ass`) from `CaptionIR` for FFmpeg burn-in or standalone sidecar distribution |

## Must Not Do
- Never invent timing outside measured audio/TTS word boundaries or allow captions to encroach on visual safe zones.

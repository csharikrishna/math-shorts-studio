# `studio/qa/` — Automated Educational & Visual QA Engine

Performs strict pre-render and post-render verification across rendered videos, audio tracks, captions, and DOM semantic checkpoints.

## Files

- `engine.py`:
  - `audit_educational_quality()` — Evaluates 11 categories (`math_accuracy`, `scientific_factual_accuracy`, `visual_layout_legibility`, `theme_contrast_readability`, `caption_synchronization`, `audio_quality_loudness`, `animation_meaningfulness`, `scene_composition_variety`, `rendering_media_integrity`, `duration_pacing_accuracy`, and `semantic_state_alignment`) and sets `production_state` (`publication_approved`, `review_required`, or `rejected`).
  - `verify_audio_loudness()`, `verify_media_streams()`, `verify_caption_synchronization()`, `verify_longform_bundle()`, `verify_symbolic_derivative()`.
- `frames.py`:
  - Samples actual decoded MP4 frames via FFmpeg + Pillow, checking interior axes coverage, clipping/edge overflows, theme contrast, inter-frame dynamic deltas, and generating contact sheets.

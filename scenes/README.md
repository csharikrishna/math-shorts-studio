# `scenes/` — ManimGX Scene Modules

ManimGX `StoryScene` and `Story3DScene` implementations rendered via `python -m studio.pipeline` or `ManimGXBackend`.

## Files

| File | Role |
|---|---|
| `composable_scene.py` & `composable/` | Authoritative `ComposableScene` renderer for `VideoPlanV3` (`schema_version = "3.0"`, configured via `STUDIO_SCENE_PLAN`) |
| `multi_scene.py` | *Frozen-legacy compatibility:* `MultiSceneVideo` renderer for multi-scene primitive plans (`VideoPlan` 2.0/2.1, configured via `STUDIO_V2_PLAN`) |
| `ai_short.py` | *Frozen-legacy compatibility:* template-based renderers (`AIShort`, `AIShort3D`, `AIShortPolytope`) for `ShortPlan` JSONs |
| `taylor_series.py` | Handwritten calculus showcase scene (Taylor polynomials converging to `sin(x)`) |
| `fourier_square_wave.py` | Handwritten harmonic calculus showcase scene |
| `hessian_saddle_3d.py` | Handwritten 3D multivariable calculus saddle surface showcase |

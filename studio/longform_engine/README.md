# `studio/longform_engine/` — Long-Form Documentary & Short Derivation Engine

Modular orchestration for autonomous multi-chapter educational documentaries (`widescreen_hd`) and native 9:16 portrait Short derivation (`shorts_hd`), re-exported through `studio/longform.py`.

## Modules

- `__init__.py`: Public exports (`KOKORO_EFFECTIVE_WPS`, `_allocate_chapter_budgets`, `_probe_duration`, `build_longform_video`, `chapter_cache_key`, `create_longform_plan`, `derive_recomposed_short`).
- `common.py`: Shared schema models (`_LongFormOutline`), chapter duration budget allocation, atomic JSON writes, FFmpeg duration probing, and dependency cache key helpers.
- `planning.py`: `create_longform_plan()` — generates `CreativeBrief`, `ScriptIR`, `LongFormPlan`, and per-chapter validated `VideoPlanV3` plans.
- `rendering.py`: `build_longform_video()` — multi-stage dependency-cached chapter rendering, audio loudness/stream QA, and documentary MP4 assembly.
- `shorts.py`: `derive_recomposed_short()` — derives a native 9:16 portrait Short from a verified long-form chapter without 16:9 cropping.

## Verification

```powershell
uv run --frozen python -W error::ResourceWarning -m unittest tests/test_longform.py -v
```

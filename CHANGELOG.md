# Changelog

All notable changes to Math Shorts Studio are documented in this file. Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- Angle-aware vertical Shot mode (`studio/advanced/shots.py`, `studio/advanced/shot_scenes.py`, `studio/advanced/shot_planner.py`) compiling `reveal`, `myth`, `predict`, `regime`, `versus`, and `crossover` shots into verified `45–60 s` (`30–70 s` bounded) vertical Shorts with Frame-0 visual motion, `< 12 s` beats, and `< 15`-word final payoffs.
- Multi-capability provenance and `verify_evidence_claim` binding (`studio/advanced/verification.py`, `studio/advanced/planner.py`) so `regime`, `versus`, and `crossover` plans bind every scene claim to its exact capability and run, plus tamper tests in `tests/test_shot_mode.py`.
- CLI subcommands `python -m studio.advanced shot <shot_id>` and `python -m studio.advanced shots --month <n> --out-dir <dir>` (`studio/advanced/__main__.py`).
- Catalog renderability reporting (`renderable` / `renderable_reason` + per-angle counts in `scripts/build_shot_catalog.py`), verified writer overrides (`docs/content/hooks.json`, covering all 79 `regime`/`versus`/`crossover` shots), and HyperFrames support for `trace` duration, `Myth:` -> `Actually:` strike-through styling, and portrait `Pause & Think` countdown placement.
- Professional lesson design system for advanced lessons:
  - Borderless step panel (`card_mode="panel"`) rendered with KaTeX. `$...$` segments in `Step` lines are typeset, formula lines shrink to fit instead of wrapping mid-expression, prose wraps at full size, the current step is bright and earlier steps dim, and `x_k` / `x_{head}` become real subscripts.
  - Resolution-scaled type scale (ticks 24 px, axis labels 28 px, panel body 34 px, titles 40 px at 1080p), 3-5 round ticks, faint solid grid, no axes frame outline.
  - `plot_with_panel` composition (visual 60 % / panel 37 % in 16:9, stacked in 9:16).
  - Direct labels at the end of each labelled curve path, replacing legend boxes for curves.
  - `Callout` (text plus arrow to a computed point) and `Band` (shaded region between two computed curves, new `band` scene kind). Callout text is covered by the narrated-number traceability check.
  - Advanced bar charts show values to 4 significant figures (display and semantic frame check agree). K-12 bar charts are unchanged.
- Fourier series lesson: LaTeX-typeset coefficient formulas, shaded error band, and an engine-measured Gibbs overshoot callout.

### Fixed
- Filtered hidden elements from recap scenes (`_final_plot_view` in `studio/advanced/planner.py`) so derivation and summary scenes render only elements visible at the end of `view.beats` with accurate legends (verified on Fourier partial sums).
- Folded excess multi-target animations into the final recap row in `_panel_scene` so multi-centroid replays finish converging alongside single-curve animations.
- Added distinct marker shapes (`dot`, `ring`, `cross`, `diamond`) on `Marker`, `Mover`, `SceneObject`, and HyperFrames (`runtime.py`, `visual_intelligence.py`), giving K-means centroids, GMM means, and gradient-descent iterates clear visual separation and a `centroid` legend glyph.
- Centered `9:16` (`shorts_hd`) stacked visual + card groups vertically within the safe stage (`studio/layout/solver.py`, `components.py`, `runtime.py`).
- Replaced naive uniform axis tick rounding with nice-step selection (`niceTicks` + `fmtTick`), enlarged heatmap cell scaling, anchored heatmap titles above column headers, added traveling edge/node flow keyframes to `NetworkView`, and raised `MAX_CARD_LINE` (`96 -> 180`) to eliminate truncated takeaways.
- Consolidated canonical `sigmoid` and `softmax` into `studio/mathcore/ml/neural.py` (removing duplicate implementations from `models.py`) and replaced engine `vis.iou` calls inside the detection NMS oracle with independent scalar `ml_seq_ref.box_iou`.

### Changed
- Reorganized documentation for daily production onboarding: added top-level **Start Here — Daily Production Runbook** and **Active Product vs. Frozen/Legacy** boundary table to `README.md`, documented the Shot mode flow (`Capability -> ShotSpec -> VideoPlanV3 -> HyperFrames -> QA`) and aligned `192k` AAC mastering across backends in `docs/ARCHITECTURE.md`, updated `AGENTS.md`, `studio/README.md`, `studio/mathcore/README.md`, `studio/advanced/README.md`, `scenes/README.md`, `tests/README.md` (complete test catalog, runtime profile, and target lookup), `docs/DEVELOPMENT.md`, `plans/README.md`, and `docs/content/README.md`, and clarified gitignored `archives/` paths.
- Moved 13 curated sample MP4 renders from `output/output_samples_keep/` to `output/samples/` (local/gitignored) and removed stale `scenes/__pycache__/v3_scene.cpython-313.pyc`.
- Extracted shared `atomic_json`, `canonical_json`, `canonical_bytes`, and `digest` into `studio/io_utils.py` (breaking `studio.education <-> studio.renderers` and `studio.ai <-> studio.education` cycles, unifying `verification.py` canonical JSON with `ensure_ascii=True` hash preservation) and broke `studio.audio <-> studio.creative` by moving `is_kokoro_voice()` into `studio/audio/tts.py`.
- Hardened CLI reliability/discoverability (`_cmd_shots` non-zero exit on failures, `--benchmark-backends` resolved theme, bounded subprocess timeouts, removed dead `--grade`/`--board` flags, smart `--backend` default for V3/Shot/longform vs legacy, matched `--tts`/`--voice` defaults, `--port`/`--offline` on `--studio`, unified `--force` overwrite safety and `FORMATS` choices in `studio.advanced`, plus `tests/test_cli_ux.py`).
- Aligned `studio/audio/master.py` AAC bitrate from `160k` to `192k` to match HyperFrames (`hyperframes/assembly.py`) and verified GPU/CUDA fallback behavior is clean and environment-driven.
- Modularized oversized active functions across `hyperframes/compiler.py`, `renderers/hybrid.py`, `longform_engine/{rendering,planning}.py`, `qa/{engine,frames}.py`, `education/planner/visuals_secondary.py`, and `ai/validate_scene/claim_verifiers.py` with zero behavior change, and dropped unused imports across `studio/`, `scripts/`, and `tests/`.
- Authored verified conversational concept-first overrides in `docs/content/hooks.json` for all `79` previously `needs_writer` shots (`regime: 26`, `versus: 26`, `crossover: 27`), reducing `needs_writer` to `0` while keeping `622/622` catalog shots renderable.
- Reorganized root release and coverage documents under `docs/releases/` and `docs/curriculum-coverage.md`, merged V6 architecture notes into `docs/ARCHITECTURE.md`, cleaned unused imports, added `studio/mathcore/` package READMEs, and refreshed root `README.md` and `docs/DEVELOPMENT.md`.

## [6.0.0] - 2026-12-01

### Added
- Built pure NumPy/SymPy math engines (`studio/mathcore/`, `studio/mathcore/ml/`) and independent differential oracles (`studio/mathcore/reference/`).
- Built V6 curriculum capability framework (`studio/advanced/`): declarative `PlotView`/`HeatmapView`/`BarsView`/`MatrixView`/`TableView`/`NetworkView`, free-tier director, tamper-evident `verify_plan()`, and number traceability checks.
- Implemented 176 verified capabilities across 16 modules (`88` Engineering Mathematics in `studio/engineering_math/`, `88` AI/ML in `studio/ai_ml/`), covering `303 / 305` curriculum topics across `2,179` oracle checks.
- Added headless Chromium semantic checks for heatmaps, `9:16` `stacked_comparison` adaptation, and K-means / Conv2D / attention / RAG / backprop renders.

## [5.0.0] - 2026-11-28

### Added & Fixed
- Hardened Windows headless Chromium CDP cleanup (`taskkill /T /F`), atomic Kokoro audio cache snapshots, `.env` key allowlisting, and loopback HTTP security boundaries in `studio/education/`.
- Verified 20 K–12 capabilities (`Classes 1–12`), semantic bookmark deadlines, two-pass EBU R128 loudness mastering, `ProductionManifest` stream verification, and release gate checks (PR #8).

# Changelog

All notable changes to Math Shorts Studio are documented in this file. Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Fixed
- Filtered hidden elements from recap scenes (`_final_plot_view` in `studio/advanced/planner.py`) so derivation and summary scenes render only elements visible at the end of `view.beats` with accurate legends (verified on Fourier partial sums).
- Folded excess multi-target animations into the final recap row in `_panel_scene` so multi-centroid replays finish converging alongside single-curve animations.
- Added distinct marker shapes (`dot`, `ring`, `cross`, `diamond`) on `Marker`, `Mover`, `SceneObject`, and HyperFrames (`runtime.py`, `visual_intelligence.py`), giving K-means centroids, GMM means, and gradient-descent iterates clear visual separation and a `centroid` legend glyph.
- Centered `9:16` (`shorts_hd`) stacked visual + card groups vertically within the safe stage (`studio/layout/solver.py`, `components.py`, `runtime.py`).
- Replaced naive uniform axis tick rounding with nice-step selection (`niceTicks` + `fmtTick`), enlarged heatmap cell scaling, anchored heatmap titles above column headers, added traveling edge/node flow keyframes to `NetworkView`, and raised `MAX_CARD_LINE` (`96 -> 180`) to eliminate truncated takeaways.
- Consolidated canonical `sigmoid` and `softmax` into `studio/mathcore/ml/neural.py` (removing duplicate implementations from `models.py`) and replaced engine `vis.iou` calls inside the detection NMS oracle with independent scalar `ml_seq_ref.box_iou`.

### Changed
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

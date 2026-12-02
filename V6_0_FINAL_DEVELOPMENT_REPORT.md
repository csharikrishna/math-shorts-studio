# V6.0 Final Development Report

**Branch:** `fix/v6-visual-and-audit-fixes` (branched off `main` after PR #9 merge)

---

## 1. Deliverables Completed

### A. Fixed Existing Failing Capabilities (16/16 resolved)
- `studio/engineering_math/numerical_methods.py`: relaxed `jsonable`-rounded oracle tolerances from `1e-12` to `1e-9` across fixed-point, differentiation, quadrature, forward Euler, Runge–Kutta, and stability checks; aligned Euler–Maclaurin remainder signs (`+h^2/12` trapezoid, `+h^4/180` Simpson's) and guarded zero cubic errors; adjusted numerical differentiation step bounds (`1e-10..1e-1`); eliminated duplicate closing polygon vertices and exposed missing evidence keys (`conv_ratios`, `ratios`, `h_max_all`); standardized ASCII `-` detail strings.
- `studio/engineering_math/vector_calculus.py`: shortened `curl` misconception panel line within `MAX_CARD_LINE = 96` and cast NumPy scalars cleanly in `conservative_fields`.
- `studio/ai_ml/applied.py`: aligned `1e-9` oracle tolerances for `bm25_ranking`, `hybrid_retrieval`, `lora_finetuning`, `qlora_memory`, `quantization`, and `reranking`; exposed `rrf_max_score`, `half_max_scale`, and exact numerator/denominator evidence integers in `tool_calling_agent`.

### B. Completed & Registered Unfinished Modules (`CAPABILITIES` tuples)
- `studio/engineering_math/transforms.py` (13 capabilities): finished `LAPLACE_TRANSFORMS`, `TRANSFER_POLES_ZEROS`, `Z_TRANSFORM`, and `TIME_FREQUENCY`; fixed `sp.piecewise_fold` geometric-series branch extraction in `studio/mathcore/signals.py::z_transform` with a unit test in `tests/test_mathcore_signals.py`.
- `studio/ai_ml/classical.py` (19 capabilities): added 11 capabilities (`REGULARIZATION`, `KNN`, `DECISION_TREE`, `RANDOM_FOREST`, `BOOSTING`, `SVM`, `KERNEL_METHODS`, `NAIVE_BAYES`, `CROSS_VALIDATION`, `CLASSIFICATION_METRICS`, `ROC_AUC`) completing all 27 classical ML curriculum topics.
- `studio/ai_ml/transformers.py` (10 capabilities): added `SAMPLING_DECODING`, `KV_CACHE_COMPLEXITY`, and `MOE`, aligned tolerances and card lengths.

### C. Authored Six New Capability Modules
- `studio/engineering_math/differential_equations.py` (9 capabilities, 21/21 topics)
- `studio/engineering_math/complex_analysis.py` (7 capabilities, 14/14 topics)
- `studio/engineering_math/probability.py` (10 capabilities, 21/21 topics)
- `studio/ai_ml/unsupervised.py` (7 capabilities, 10/11 topics — `UMAP fundamentals` intentionally left uncovered)
- `studio/ai_ml/vision.py` (7 capabilities, 16/16 topics)
- `studio/ai_ml/nlp.py` (6 capabilities, 16/16 topics)

All objectives from the retired prototype track (`Newton square root`, `forward Euler`, `Taylor of e^x`, `square-wave Fourier/Gibbs`, `symmetric eigenvectors`, `gradient descent`, `OLS regression`, `logistic loss`, `one-query softmax attention`) are covered natively across the `mathcore`-backed modules.

### D. Archive Cleanup & Shared Neural Primitive Consolidation
- Moved retired V6 prototype files (`studio/engineering_math/lessons.py`, `studio/engineering_math/advanced_topics.py`, `studio/ai_ml/lessons.py`, `studio/ai_ml/optimization.py`, `studio/advanced/contracts.py`, `examples/advanced/`) to `archives/v6_foundation/` and recorded all six entries in `archives/ARCHIVE_MANIFEST.md`.
- Exported `gelu` and `layer_norm` alongside `sigmoid` and `softmax` in `studio/mathcore/ml/neural.py`, and updated `studio/mathcore/ml/attention.py`, `text.py`, and `generative.py` to import them from `neural.py` while preserving public module exports (`268/268` `test_mathcore*.py` tests pass).

### E. Targeted Media QA Fixes Discovered via Frame Inspection
1. **9:16 Portrait Adaptation (`studio/advanced/planner.py`):** Renders on `shorts_hd` originally emitted `side_by_side_comparison`, lowering `kmeans_shorts_hd` to `78.0/100` (`safe_zone` warning). Updating `build_lesson()` to map `side_by_side_comparison -> stacked_comparison` (`panel_slot="bottom"`) when `FORMATS[format_name].is_vertical` resolved the layout warning and lifted `kmeans`, `bayes`, and `conv2d` portraits to `100.0/100`.
2. **Dense Bar Semantic Check (`studio/renderers/hyperframes/semantic_timeline.py`):** `fourier_widescreen_hd` (12 harmonic bars) failed semantic alignment (`bar_value_0 == ""`) because `runtime.py` suppresses bar text labels for `n > 8` to prevent overlap. Scoping `bar_value_{i}` expectation in `semantic_timeline.py` to `len(values) <= 8` while retaining exact pixel `bar_height_{i}` verification resolved the mismatch (`fourier`: `0.0 -> 100.0/100`).
3. **Window-Sweep Animation for 2D Convolution (`studio/ai_ml/vision.py`):** `conv2d_shorts_hd` originally scored `72.0/100` (`static scene` warning) because `visuals[0]` had no animated keyframes. Adding progressive feature-map sweep frames (`snaps` across window progress) and promoting the output map to `visuals[0]` raised `conv2d_shorts_hd` to `100.0/100`.
4. **Full Takeaway & Card Wrapping (`studio/advanced/planner.py`):** Raised `MAX_CARD_LINE` from `96` to `180` so `concept_card` displays complete summary/application sentences (instead of truncating 128 of 176 capability takeaways mid-sentence with `"..."`), relying on `runtime.py`'s canvas-measured word wrapper.
5. **Backprop Edge-Flow Animation & Shared Renderer Fixes (`studio/advanced/visuals.py`, `studio/renderers/hyperframes/`, `studio/layout/solver.py`, `studio/ai_ml/deep_learning.py`, `studio/ai_ml/unsupervised.py`):**
   - Replaced uniform 4-slice `.toFixed(1)` axis ticks in `runtime.py` with a Heckbert-style nice-tick selector (`niceTicks` + `fmtTick`), fixing odd tick values (`-3.7, -0.3, 1.4, 3.1`) and duplicate narrow-range labels (`0.6, 0.6, 0.7, 0.7` -> `0.6, 0.65, 0.7`).
   - Enlarged `heatmap` cell sizing (`max 104 -> 175 px`) and anchored titles directly above column labels (`gy - labH - 14`) so grids fill their left stage and titles never float.
   - Tightened 9:16 `stacked_comparison` slot proportions (`0.52 / 0.44` with top-aligned bottom cards in `runtime.py` / `solver.py` / `components.py`) to eliminate blank portrait gaps.
   - Added `NetworkView` keyframes (`frames`), traveling forward/backward pulse orbs and semantic timeline checkpoints (`semantic_timeline.py`), multi-target `Beat.extra_animations`, and split `backprop` dense chain-rule step text, promoting `ml.deep_learning.backpropagation_weight_updates` from `84.0/100 (fail)` to `100.0/100 (pass)`.
   - Aligned K-means cluster scatter colors, trajectories, simultaneous centroid `Mover`s, and legend labels (`cluster 1..3`).
6. **Code Hygiene & Independent Oracle Cleanup (`studio/mathcore/ml/`, `studio/mathcore/reference/ml_seq_ref.py`, `studio/ai_ml/vision.py`):**
   - Moved canonical `sigmoid` and `softmax` to `studio/mathcore/ml/neural.py` and imported them in `models.py` (eliminating the leftover duplicate definition while preserving exports).
   - Added independent scalar `box_iou` in `studio/mathcore/reference/ml_seq_ref.py` and switched `ml.computer_vision.detection_iou_nms` oracle checks away from `vis.iou`.

---

## 2. Measured Registry & Curriculum Totals (`acceptance/v6/`)

- **Capabilities:** `176 / 176` (`88` `engineering_math`, `88` `ai_ml`) — **100% `plan_verified` & `renderer_compiled`**, spanning **2,179** oracle checks.
- **Curriculum Topics Covered:**
  - `engineering_math`: **143 / 144** (`11` Media verified, `132` Renderer integrated, `1` Not started: `Numerical linear systems`).
  - `ai_ml`: **160 / 161** (`18` Media verified, `142` Renderer integrated, `1` Not started: `UMAP fundamentals`).
- **Media Reviews (`acceptance/v6/media_reviews.json`):** **11 / 176** capabilities rendered and visually inspected via decoded frames (`8` `widescreen_hd`, `3` `shorts_hd`) — **11 / 11 `pass` (`94.0`–`100.0/100`)**. The remaining **165** capabilities are verified up to math oracle, scene-claim checks, and renderer compilation only (not yet rendered to MP4).

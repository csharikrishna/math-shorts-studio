# V6 development status

Branch `fix/v6-visual-and-audit-fixes` (off `main` following PR #9 merge).

## Architecture (math first, AI on top)

```text
studio/mathcore/            <- pure math/ML engines (NumPy + SymPy only)
studio/mathcore/reference/  <- independent oracles (SymPy, mpmath, Fractions, brute force, FD)
studio/engineering_math/*   <- 88 thin capabilities: inputs -> engine -> oracle -> teaching content
studio/ai_ml/*              <- 88 thin capabilities: inputs -> engine -> oracle -> teaching content
studio/advanced/            <- contract, visuals, director (AI layer), planner, registry, curriculum, reports, workspace
```

## Done
- **176 / 176 capabilities passing full harness** (`88` `engineering_math`, `88` `ai_ml`; `2,179` oracle checks; `100%` plan-verified across 3 configs and HyperFrames-compiled):
  - `engineering_math` (88): `linear_algebra` 16, `multivariable_calculus` 11, `vector_calculus` 9, `differential_equations` 9, `transforms_signals` 13, `complex_analysis` 7, `numerical_methods` 13, `probability_statistics` 10.
  - `ai_ml` (88): `classical_ml` 19, `unsupervised` 7, `deep_learning` 14, `computer_vision` 7, `nlp` 6, `transformers` 10, `generative_ai` 9, `applied_ai` 16.
- **Curriculum topic coverage (`V6_0_CURRICULUM_COVERAGE.md`):** `143 / 144` `engineering_math` topics covered (`11` Media verified, `132` Renderer integrated, `1` Not started: `Numerical linear systems`); `160 / 161` `ai_ml` topics covered (`18` Media verified, `142` Renderer integrated, `1` Not started: `UMAP fundamentals`).
- **Shared primitives, oracle hygiene & archive cleanup:** Canonical `softmax` and `sigmoid` live in `studio/mathcore/ml/neural.py` (`models.py`, `attention.py`, `text.py`, `generative.py` import them cleanly with public exports preserved). Independent `box_iou` oracle added in `studio/mathcore/reference/ml_seq_ref.py` replacing `vis.iou` inside `_det_oracle`. Legacy V6 foundation prototypes live in `archives/v6_foundation/` (`archives/ARCHIVE_MANIFEST.md`).
- **Targeted renders & visual QA fixes (`acceptance/v6/media_reviews.json`):** `11 / 176` capabilities rendered (`8` `widescreen_hd` + `3` `shorts_hd`) and inspected via `REVIEW.md` and decoded frames — **11 / 11 `pass` (`94.0`–`100.0/100`)**. Shared renderer fixes resolved non-round/duplicate axis ticks, small/floating heatmap titles, portrait `stacked_comparison` blank gaps, mid-sentence takeaway ellipsis truncation, K-means cluster/centroid color & legend mismatches, and static `NetworkView` diagrams (adding edge-flow pulses and promotion of `backprop` from `84.0` to `100.0`).
- **Engineering reports & docs:** `V6_0_ENGINEERING_MATH_AI_ML_ARCHITECTURE.md`, `V6_0_FINAL_DEVELOPMENT_REPORT.md`, `V6_0_FINAL_ACCEPTANCE_REPORT.md`, `V6_0_CURRICULUM_COVERAGE.md`, `README.md`, `docs/ARCHITECTURE.md`, `studio/engineering_math/README.md`, `studio/ai_ml/README.md`.

## Known Remaining Gaps
- `Numerical linear systems` (`engineering_math.numerical_methods`): iterative Krylov/relaxation solvers are not yet dedicated `mathcore` functions.
- `UMAP fundamentals` (`ai_ml.unsupervised`): deliberately unimplemented (`ml/cluster.py::NOT_IMPLEMENTED = ("umap",)`).
- **Render coverage scope:** `11 / 176` capabilities have rendered MP4s inspected frame-by-frame; the remaining `165 / 176` are verified up to math oracle, scene claims, and HyperFrames compilation only.
- **Minor visual note (`ml.applied_ai.rag_context_construction`):** Multi-word conceptual graph node labels (`context builder`) extend slightly past circle rims in `rag_60s.png` without overlapping nodes or failing layout bounds.

## Verify
```powershell
uv run --frozen python scripts/check_capabilities.py <domain> <id-substring>
uv run --frozen python -m unittest tests.test_advanced_education -v
uv run --frozen python -m studio.advanced coverage
```

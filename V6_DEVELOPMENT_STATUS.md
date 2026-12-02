# V6 development status

Branch `feature/v6-advanced-education` (PR #9 targeting `main`).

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
- **Curriculum topic coverage (`V6_0_CURRICULUM_COVERAGE.md`):** `143 / 144` `engineering_math` topics covered (`1` Not started: `Numerical linear systems`); `160 / 161` `ai_ml` topics covered (`1` Not started: `UMAP fundamentals`).
- **Shared primitives & archive cleanup:** `softmax`, `gelu`, `layer_norm`, and `sigmoid` exported from `studio/mathcore/ml/neural.py` (`attention.py`, `text.py`, `generative.py` all import from `neural.py` with public re-exports intact). Legacy V6 foundation prototypes moved to `archives/v6_foundation/` and indexed in `archives/ARCHIVE_MANIFEST.md`. `268/268` `test_mathcore*.py` tests pass.
- **Targeted renders & media inspection (`acceptance/v6/media_reviews.json`):** 11 videos rendered (`8` `widescreen_hd` + `3` `shorts_hd`) and inspected via `REVIEW.md` and decoded frames: 10 `pass` (`94.0`–`100.0/100`), 1 honest `fail` (`ml.deep_learning.backpropagation_weight_updates`, `84.0/100`, static `NetworkView`).
- **Engineering reports & docs:** `V6_0_ENGINEERING_MATH_AI_ML_ARCHITECTURE.md`, `V6_0_FINAL_DEVELOPMENT_REPORT.md`, `V6_0_FINAL_ACCEPTANCE_REPORT.md`, `V6_0_CURRICULUM_COVERAGE.md`, `README.md`, `docs/ARCHITECTURE.md`, `studio/engineering_math/README.md`, `studio/ai_ml/README.md`.

## Known Remaining Gaps
- `Numerical linear systems` (`engineering_math.numerical_methods`): iterative Krylov/relaxation solvers are not yet dedicated `mathcore` functions.
- `UMAP fundamentals` (`ai_ml.unsupervised`): deliberately unimplemented (`ml/cluster.py::NOT_IMPLEMENTED = ("umap",)`).
- `ml.deep_learning.backpropagation_weight_updates`: scored `84.0/100` (`review_required`) because `NetworkView` lacks animated forward/backward edge flow keyframes (`3/7` animated scenes).

## Verify
```powershell
uv run --frozen python scripts/check_capabilities.py <domain> <id-substring>
uv run --frozen python -m unittest tests.test_advanced_education -v
uv run --frozen python -m studio.advanced coverage
```

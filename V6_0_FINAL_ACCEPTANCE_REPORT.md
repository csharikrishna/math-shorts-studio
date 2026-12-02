# V6.0 Final Acceptance Report

**Branch:** `fix/v6-visual-and-audit-fixes` (branched off `main` after PR #9 merge)

---

## 1. Registry & Curriculum Coverage Summary

Generated strictly by `uv run --frozen python -m studio.advanced coverage` (`V6_0_CURRICULUM_COVERAGE.md`, `acceptance/v6/capability_registry.json`, `acceptance/v6/curriculum_coverage.json`):

| Domain | Capabilities | Plan Verified | Renderer Compiled | Media Verified | Topics Covered / Total |
|---|---:|---:|---:|---:|---|
| `engineering_math` | 88 | 88 | 88 | 5 | **143 / 144** (`11` Media verified, `132` Renderer integrated, `1` Not started) |
| `ai_ml` | 88 | 88 | 88 | 6 | **160 / 161** (`18` Media verified, `142` Renderer integrated, `1` Not started) |
| **Total** | **176** | **176** | **176** | **11** | **303 / 305** |

- **Total Independent Oracle Checks:** `2,179` checks passing deterministically across all capability examples.
- **Verification Scope (Honest Disclosure):** Only **11 / 176** capabilities were rendered to MP4 via HyperFrames and visually inspected via decoded frames (`acceptance/v6/media_reviews.json`). The remaining **165 / 176** capabilities are verified up to math oracle, scene-claim checks, and HyperFrames compilation only (their visual output on screen has not been rendered).
- **Uncovered Topics (Honest Scope):**
  1. `engineering_math / numerical_methods / Numerical linear systems`: direct linear solvers, LU, QR, and condition numbers are covered in `linear_algebra`, whereas iterative solvers (Jacobi / Gauss–Seidel / conjugate gradient) do not have dedicated functions in `studio/mathcore/`.
  2. `ai_ml / unsupervised / UMAP fundamentals`: deliberately unimplemented (`studio/mathcore/ml/cluster.py::NOT_IMPLEMENTED = ("umap",)`).

### Per-Category Capability & Topic Breakdown

| Domain | Category | Capabilities | Plan Verified | Renderer Compiled | Topics Total | Media Verified | Renderer Integrated | Not Started |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `engineering_math` | `linear_algebra` | 16 | 16 | 16 | 22 | 2 | 20 | 0 |
| `engineering_math` | `multivariable_calculus` | 11 | 11 | 11 | 16 | 2 | 14 | 0 |
| `engineering_math` | `vector_calculus` | 9 | 9 | 9 | 13 | 0 | 13 | 0 |
| `engineering_math` | `differential_equations` | 9 | 9 | 9 | 21 | 4 | 17 | 0 |
| `engineering_math` | `transforms_signals` | 13 | 13 | 13 | 20 | 1 | 19 | 0 |
| `engineering_math` | `complex_analysis` | 7 | 7 | 7 | 14 | 0 | 14 | 0 |
| `engineering_math` | `numerical_methods` | 13 | 13 | 13 | 17 | 0 | 16 | 1 |
| `engineering_math` | `probability_statistics` | 10 | 10 | 10 | 21 | 2 | 19 | 0 |
| `ai_ml` | `classical_ml` | 19 | 19 | 19 | 27 | 2 | 25 | 0 |
| `ai_ml` | `unsupervised` | 7 | 7 | 7 | 11 | 1 | 9 | 1 |
| `ai_ml` | `deep_learning` | 14 | 14 | 14 | 26 | 2 | 24 | 0 |
| `ai_ml` | `computer_vision` | 7 | 7 | 7 | 16 | 4 | 12 | 0 |
| `ai_ml` | `nlp` | 6 | 6 | 6 | 16 | 0 | 16 | 0 |
| `ai_ml` | `transformers` | 10 | 10 | 10 | 26 | 7 | 19 | 0 |
| `ai_ml` | `generative_ai` | 9 | 9 | 9 | 13 | 0 | 13 | 0 |
| `ai_ml` | `applied_ai` | 16 | 16 | 16 | 26 | 2 | 24 | 0 |

---

## 2. Rendered Media Reviews (`acceptance/v6/media_reviews.json`)

| Capability ID | Format | Duration (s) | QA Score | Verdict | Inspection Notes |
|---|---|---:|---:|---|---|
| `em.linear_algebra.transformations_determinant` | `widescreen_hd` | 73.16 | 100.0 | `pass` | `publication_approved`; 7/7 semantic endpoints verified; round `-4..4` ticks & sharp basis/shear geometry (`transform_20s.png`) |
| `em.multivariable_calculus.gradient_directional` | `widescreen_hd` | 120.68 | 100.0 | `pass` | `publication_approved`; 5/5 semantic endpoints; clean `0, 1, 2` / `0, 0.2, 0.4, 0.6` ticks & directional gradient sweep (`gradient_40s.png`) |
| `em.differential_equations.linear_phase_portraits` | `widescreen_hd` | 79.48 | 94.0 | `pass` | `publication_approved` (advisory 1 dynamic wording note on static `practice_0`); 3/3 semantic endpoints; `-2..2` ticks (`phase_35s.png`) |
| `em.transforms_signals.fourier_series` | `widescreen_hd` | 104.83 | 100.0 | `pass` | `publication_approved`; `-1, -0.5, 0, 0.5, 1` ticks & multi-harmonic convergence crisp (`fourier_45s.png`) |
| `em.probability_statistics.bayes_theorem` | `shorts_hd` | 40.23 | 100.0 | `pass` | `publication_approved` on 9:16 `stacked_comparison`; compact bottom card + complete takeaway (`bayes_18s.png`, `bayes_32s.png`) |
| `ml.classical_ml.logistic_regression` | `widescreen_hd` | 123.45 | 100.0 | `pass` | `publication_approved`; 3/3 semantic endpoints; round ticks (`-4..2`, `-1..2`) & decision region crisp (`logreg_35s.png`) |
| `ml.unsupervised.kmeans_clustering` | `shorts_hd` | 37.56 | 100.0 | `pass` | `publication_approved` on 9:16 portrait; cluster-matched centroid paths & dots, `cluster 1..3` legend, round ticks, compact bottom card, full takeaway (`kmeans_v2_23s.png`, `kmeans_v2_33s.png`) |
| `ml.deep_learning.backpropagation_weight_updates` | `widescreen_hd` | 139.38 | 100.0 | `pass` | Promoted from `84.0 fail` to `100.0`: 5/5 semantic endpoints, 4/7 animated scenes, animated forward/backward pulse orbs on `NetworkView`, distinct `0.6, 0.65, 0.7` y-ticks, clean step wrapping (`backprop_25s.png`, `backprop_45s.png`, `backprop_65s.png`) |
| `ml.computer_vision.conv2d_kernels` | `shorts_hd` | 38.48 | 100.0 | `pass` | `publication_approved` on 9:16 portrait; anchored heatmap title, enlarged grid, full takeaway (`conv2d_15s.png`, `conv2d_30s.png`) |
| `ml.transformers.scaled_dot_product_attention` | `widescreen_hd` | 141.88 | 100.0 | `pass` | `publication_approved`; 5/5 semantic endpoints; enlarged 4x4 heatmap + title anchored directly above column headers (`attention_30s.png`) |
| `ml.applied_ai.rag_context_construction` | `widescreen_hd` | 91.03 | 100.0 | `pass` | `publication_approved`; 3/3 semantic endpoints; token-budget bars & pipeline graph (`rag_30s.png`, `rag_60s.png`; minor cosmetic note: long node labels slightly extend past small circle rims) |

---

## 3. Verbatim `AGENTS.md` Verification Gate Output

Command executed:
```powershell
uv lock --check; uv build --wheel; uv run --frozen python -m compileall -q studio scenes scripts tests; $env:STUDIO_RUN_BROWSER_TESTS="1"; uv run --frozen python -W error::ResourceWarning -m unittest discover -s tests -v; git diff --check
```

Observed output (excerpts from start and full test summary; exit code `0`):
```text
Command exited with code 0.

Command output:
Resolved 143 packages in 242ms
Building wheel...
Successfully built dist\math_shorts_studio-0.1.0-py3-none-any.whl
test_llm_cannot_inject_numbers_and_falls_back (test_advanced_education.TestDirector.test_llm_cannot_inject_numbers_and_falls_back) ... ok
test_duration_tiers_change_structure (test_advanced_education.TestLessonContracts.test_duration_tiers_change_structure) ... ok
test_edited_evidence_fails_claim_recomputation (test_advanced_education.TestLessonContracts.test_edited_evidence_fails_claim_recomputation) ... ok
test_invalid_inputs_and_unknown_parameters_are_rejected (test_advanced_education.TestLessonContracts.test_invalid_inputs_and_unknown_parameters_are_rejected) ... ok
test_number_traceability (test_advanced_education.TestLessonContracts.test_number_traceability) ... ok
test_tamper_detection (test_advanced_education.TestLessonContracts.test_tamper_detection) ... ok
test_domains_are_independent_and_topics_are_curriculum_strings (test_advanced_education.TestRegistry.test_domains_are_independent_and_topics_are_curriculum_strings) ... ok
test_every_capability_passes_the_harness (test_advanced_education.TestRegistry.test_every_capability_passes_the_harness) ... ok
test_unsupported_topic_gives_suggestions (test_advanced_education.TestRegistry.test_unsupported_topic_gives_suggestions) ... ok
test_capture_state_at_spoken_deadlines (test_browser_compositional_checkpoints.TestBrowserCompositionalCheckpoints.test_capture_state_at_spoken_deadlines) ... ok
test_capture_state_at_spoken_deadlines (test_browser_semantic_checkpoints.TestBrowserSemantic.test_capture_state_at_spoken_deadlines) ... ok
...
test_manifest_cannot_replace_live_media_probe (test_workspace_recovery_and_security.TestMediaEvidence.test_manifest_cannot_replace_live_media_probe) ... ok
test_corrupt_job_index_is_preserved (test_workspace_recovery_and_security.TestWorkspaceRecovery.test_corrupt_job_index_is_preserved) ... ok
test_restart_recovers_interrupted_jobs (test_workspace_recovery_and_security.TestWorkspaceRecovery.test_restart_recovers_interrupted_jobs) ... ok
test_workspace_assets_and_content_policy (test_workspace_recovery_and_security.TestWorkspaceRecovery.test_workspace_assets_and_content_policy) ... ok

----------------------------------------------------------------------
Ran 522 tests in 330.452s

OK
```

- `uv lock --check`: **PASS**
- `uv build --wheel`: **PASS** (`dist\math_shorts_studio-0.1.0-py3-none-any.whl`)
- `compileall`: **PASS**
- Full `unittest` discovery (`522` tests incl. K–12, browser CDP semantic/UI, mathcore, and V6 registry): **522 / 522 OK** (zero `ResourceWarning`s)
- `git diff --check`: **PASS** (exit code `0`)

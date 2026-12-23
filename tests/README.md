# `tests/` — Automated Verification Suite

Modular `unittest` suite organized by functional domain. The CI log is the authoritative test count.

## Running Tests

```powershell
# Fast inner loop (~10–25s): repository integrity + core + K-12/Studio UI
uv run --frozen python -m unittest tests.test_repository_integrity tests.test_core tests.test_k12_engine_and_studio_ui -v

# Mathcore oracle suite (~48s total; slowest: probability 16.8s, ode 14.5s, signals 6.6s)
uv run --frozen python -m unittest discover -s tests -p "test_mathcore_*.py" -v

# Offline discovery (all non-Chromium tests; ~362s — 64% is 2 exhaustive harness tests below)
uv run --frozen python -m unittest discover -s tests -v

# Full CI gate (enables all opt-in Chromium CDP semantic, caption & responsive UI tests)
$env:STUDIO_RUN_BROWSER_TESTS="1"
uv run --frozen python -W error::ResourceWarning -m unittest discover -s tests -v
```

### Common Target Lookup

> Note: There is no `tests/test_studio_app.py`. Studio server/UI coverage is split by responsibility below.

| Area / Module | Test Target(s) |
|---|---|
| Studio HTTP server & UI (`studio/education/studio_app.py`) | `tests.test_k12_engine_and_studio_ui`, `tests.test_workspace_drafts_and_jobs`, `tests.test_workspace_recovery_and_security` |
| Responsive Studio browser QA (Chromium) | `tests.test_failure_injection_and_responsive_ui` (`STUDIO_RUN_BROWSER_TESTS=1`) |
| HyperFrames compiler, layout & renderer | `tests.test_typography_captions_and_layout`, `tests.test_renderer_performance_and_layout`, `tests.test_encoder_retry_and_artifacts` |
| Shot mode & roadmap verification | `tests.test_shot_mode` |
| V6 176-capability registry harness | `tests.test_advanced_education` |
| Mathcore numerical/symbolic oracles | `tests.test_mathcore_*` |
| Repo invariants, imports, paths & 1,000-LOC cap | `tests.test_repository_integrity` |

### Runtime Profile (Offline Suite)

Measured offline (`STUDIO_RUN_BROWSER_TESTS` unset): **543 tests in 361.69s** (`4` Chromium tests skipped, `0` failures). Four exhaustive tests dominate runtime (74.7% of total):

| Time | Test |
|---|---|
| `159.90s` | `test_advanced_education.TestRegistry.test_every_capability_passes_the_harness` (all 176 V6 capabilities) |
| `72.09s` | `test_shot_mode.TestShotVerificationAndFrame0.test_roadmap_months_1_to_8_all_build_and_verify` |
| `24.45s` | `test_exact_inputs_and_objective_variants.TestExactInputs.test_every_capability_exact_preview_and_compile` |
| `13.61s` | `test_failure_injection_and_responsive_ui.TestGeneralizationMatrix.test_all_capabilities_and_variants_exact_inputs_and_rejection` |

Heaviest `mathcore` modules: `test_mathcore_probability` (`16.82s`), `test_mathcore_ode` (`14.50s`), `test_mathcore_signals` (`6.55s`); all other `test_mathcore_*` modules complete in `<= 3.10s` each. No tests are skipped in the offline or CI loops — run the targeted commands above during iteration and the full CI gate before merging.

## Complete Test File Reference

### Core, Math Truth, Providers & Scene Contracts
| File | Coverage |
|---|---|
| `test_repository_integrity.py` | Saved-plan routing, static module references across all Python roots, portable filenames, configuration precedence and speech cache integrity |
| `test_cli_ux.py` | CLI flags, smart `--backend` and `--tts`/`--voice` defaults, `--studio --port/--offline`, `studio.advanced` `--force` overwrite safety and `FORMATS` choices |
| `test_core.py` | Safe AST expression evaluation, script parsing/alignment, video filters, and `ShortPlan` validation |
| `test_providers_and_timeline.py` | Free-only AI provider guards, NVIDIA structured repair, pronunciation normalization, `MasterTimeline` exports, SQLite `JobStore`, and `VideoPlan` checks |
| `test_scene_math_and_lifecycle.py` | SymPy math truth, object lifecycle validation, Pythagorean geometry proof verification, and clipped plotting |
| `test_geometric_proof_validation.py` | Polygon area conservation, triangle congruence, bookmark ordering, and malformed coordinate rejection |
| `test_scientific_claims_and_cache.py` | Gradient descent, CLT convolutions, Bayes posteriors, edge roles, and dependency cache invalidation |
| `test_spectral_and_linked_models.py` | Linked ODE/spectral models, trapezoidal centroids, cue alignment, KaTeX checks, and manifest tampering |
| `test_simulation_and_provenance.py` | Adaptive RK45 simulation bounds, spectral frequency bins, parameter sweeps, and certification provenance |
| `test_generalization.py` | Cross-domain computational engines, multi-domain constructions, creative `ScriptIR`, and cache security |

### Typography, Captions, Layout & Renderers
| File | Coverage |
|---|---|
| `test_typography_captions_and_layout.py` | Bundled SIL OFL fonts, WCAG contrast, `CaptionIR`, adaptive `PixelBox` solver, and HyperFrames compilation |
| `test_runtime_parity_and_qa.py` | Script-first pipeline ordering, component registry contracts, `SceneRuntimeState` parity, and QA gates |
| `test_visual_intelligence_and_repair.py` | Beat visual decisions, panel separation, repair loops, and manifest QA hash binding |
| `test_renderer_performance_and_layout.py` | Device/GPU launch fallback, display-math wrapping preservation, and calculus/linear replay integrity |
| `test_encoder_retry_and_artifacts.py` | Bounded NVENC-to-`libx264` retry, cancellation safety, and completed-job artifact isolation |

### K–12 Education, Semantic Timelines, Quality Gates & Studio Workspace
| File | Coverage |
|---|---|
| `test_k12_engine_and_studio_ui.py` | K–12 deterministic math engine, grade profiles, semantic QA checks, and local Studio HTTP roundtrip |
| `test_k12_curriculum_capabilities.py` | 20-capability resolution, MCQ choice verification, and unsupported topic rejection |
| `test_k12_animations_and_cancellation.py` | Keyframed math animations, cooperative render cancellation, and worker concurrency guards |
| `test_k12_sync_and_pacing.py` | Parameterized visual solutions, anchor timing, rectangle geometry scoping, and mandatory pacing gates |
| `test_workspace_drafts_and_jobs.py` | `DraftStore` atomic persistence, safe SymPy parsing, compound plans, HTTP origin/bounds checks, and mastering filters |
| `test_workspace_recovery_and_security.py` | Corrupt job-index preservation, crash recovery, CSP enforcement, loopback checks, and live media probing |
| `test_semantic_timeline.py` | Exact `LinearState` derivation, deadline windows, fault-injected evidence, concept bridges, and director provenance |
| `test_semantic_acceptance_gates.py` | Mandatory math acceptance cases, semantic fault injection, AI director resilience, and cleanup |
| `test_practice_question_quality.py` | Exact, unambiguous practice questions, distractors, and adaptive support framing |
| `test_visual_teaching_progressions.py` | Panel spacing bounds, row/grid/sharing geometry faults, and unrounded integral/percentage displays |
| `test_compositional_math_contracts.py` | Linear midpoint exactness, slope keyframes, bar highlights, and world-space integral checks |
| `test_compositional_acceptance_gates.py` | Riemann precision, vertical-line slope rejection, sorting/median/mean exactness, and zero-contract QA caps |
| `test_caption_bounds_and_release_gate.py` | Multi-line caption fitting across orientations, hardened `release_gate`, and CUDA-to-CPU TTS fallback |
| `test_publication_copy_and_audio_clock.py` | Offline/provider publication copy, encoder pipe watchdog, and exact PCM/MP4 audio clocks |
| `test_exact_inputs_and_objective_variants.py` | Strict typed worked inputs across all 20 capabilities, 8 assessment variants, deduplication, and release gate checks |
| `test_failure_injection_and_responsive_ui.py` | Provider 429 fallback, NVENC fallback, 409 queue saturation, generalization matrix, and Desktop/Tablet/Mobile Chromium UI QA |

### Advanced Education (V6), Shot Mode & Mathcore Oracle Suites
| File | Coverage |
|---|---|
| `test_advanced_education.py` | Registry-wide checks for all 176 engineering math & AI/ML capabilities (oracle agreement, determinism, invalid inputs, compilation, claims, traceability, tamper detection) |
| `test_shot_mode.py` | Angle-aware shot mode: catalog loading, writer hooks, verification, pacing, Frame-0 motion, multi-capability provenance, and CLI |
| `test_mathcore_calculus.py` | Calculus engine vs independent oracles (`mpmath`, exact `SymPy`, Monte Carlo) |
| `test_mathcore_complex.py` | Complex-analysis engine vs independent `SymPy` / closed-form oracles |
| `test_mathcore_linalg.py` | Linear-algebra engine vs independent exact oracles on seeded inputs |
| `test_mathcore_ml_attention_generative.py` | Attention/transformer and generative-model engines vs independent oracles |
| `test_mathcore_ml_models.py` | Supervised and unsupervised ML engines vs exact, brute-force, and `mpmath` oracles |
| `test_mathcore_ml_neural.py` | Neural-network engine vs finite differences, high-precision values, and hand-derived rules |
| `test_mathcore_ml_vision_text.py` | Vision, text, and retrieval ML engines vs independent loop, brute-force, and exact oracles |
| `test_mathcore_ode.py` | ODE/PDE engine vs `SymPy` `dsolve`, matrix exponential, series, and `mpmath` Taylor oracles |
| `test_mathcore_optimize.py` | Optimization engine vs closed forms, exact minimizers, and finite differences |
| `test_mathcore_probability.py` | Probability engine vs exact, quadrature, and brute-force oracles (fixed-seed bands) |
| `test_mathcore_roots_interp.py` | Root-finding and interpolation engine vs `mpmath` solvers and exact `SymPy` interpolation |
| `test_mathcore_signals.py` | Signals engine vs `numpy.fft`, exact `SymPy`, and closed-form transform pairs |

### Opt-In Real Chromium Suites (`STUDIO_RUN_BROWSER_TESTS=1`)
In addition to the two dedicated files below, `STUDIO_RUN_BROWSER_TESTS=1` also enables opt-in Chromium tests inside `test_caption_bounds_and_release_gate.py` and `test_failure_injection_and_responsive_ui.py`.

| File | Coverage |
|---|---|
| `test_browser_semantic_checkpoints.py` | Real headless Chromium DOM semantic snapshots (`window.__HF_SEMANTIC_SNAPSHOT`) and static-skipping midpoint checks |
| `test_browser_compositional_checkpoints.py` | Real Chromium DOM verification of compositional panels, adaptive geometry, and step keyframes |

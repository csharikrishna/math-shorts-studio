# `tests/` — Automated Verification Suite

Modular `unittest` suite organized by functional domain. The CI log is the authoritative test count.

## Running Tests

```powershell
# Fast offline tests (skips opt-in Chromium suites)
uv run --frozen python -m unittest discover -s tests -v

# Full CI gate (enables Chromium CDP semantic & responsive UI tests)
$env:STUDIO_RUN_BROWSER_TESTS="1"
uv run --frozen python -W error::ResourceWarning -m unittest discover -s tests -v
```

## Complete Test File Reference

### Core, Math Truth, Providers & Scene Contracts
| File | Coverage |
|---|---|
| `test_repository_integrity.py` | Saved-plan routing, static module references across all Python roots, portable filenames, configuration precedence and speech cache integrity |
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

### Opt-In Real Chromium Suites (`STUDIO_RUN_BROWSER_TESTS=1`)
| File | Coverage |
|---|---|
| `test_browser_semantic_checkpoints.py` | Real headless Chromium DOM semantic snapshots (`window.__HF_SEMANTIC_SNAPSHOT`) and static-skipping midpoint checks |
| `test_browser_compositional_checkpoints.py` | Real Chromium DOM verification of compositional panels, adaptive geometry, and step keyframes |

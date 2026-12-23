# AGENTS.md — Repository Engineering & Operations Guide

Authoritative instructions for AI coding agents and automated tooling working in **Math Shorts Studio**. Read this file alongside [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) before modifying source files.

---

## 1. Project Summary

Math Shorts Studio generates mathematically verified, beat-synchronized educational videos across two primary workflows:

1. **Reviewed K–12 & V6 Studio Workspace (`studio/education/`, `--studio`):** A loopback-only (`127.0.0.1`) workspace covering 20 K–12 capabilities (Classes 1–12) plus V6 Engineering Math & AI/ML domain selection, teacher-authored exact worked inputs, immutable draft snapshots, bounded AI instructional direction (with deterministic fallback), semantic spoken-bookmark deadlines, and strict pre/post-render QA.
2. **Shot Mode & Autonomous/Handwritten Scene Pipeline (`studio/advanced/`, `studio/pipeline.py`, `studio/longform.py`, `scenes/`):** Generates or loads `VideoPlanV3` (`studio/ai/scene_schema.py`, including `python -m studio.advanced shot|shots|plan`), `VideoPlan` (`studio/ai/multi_schema.py`), or `ShortPlan` (`studio/ai/schema.py`) specifications and renders them via **HyperFrames** (HTML5/SVG/KaTeX + headless Chromium CDP), **ManimGX** (Vulkan GPU), or **Hybrid** per-scene routing.

---

## 2. Authoritative Source Layout

Only modify active source under these tracked roots (`archives/`, `build/`, `output/`, `dist/` are excluded/generated):

| Path | Authoritative Role |
|---|---|
| `studio/config.py`, `studio/paths.py` & `studio/io_utils.py` | Format profiles (`FORMATS`), themes (`THEMES`), typography defaults, centralized project/artifact/Chromium path discovery (`STUDIO_*` env overrides), and shared `atomic_json` / `canonical_bytes` / `digest` utilities |
| `studio/pipeline.py` | Main CLI entry point (`python -m studio.pipeline`, `--studio`, `--plan`, `--topic`, `--longform`, `--benchmark-backends`) |
| `studio/longform.py` & `studio/longform_engine/` | Autonomous multi-chapter documentary orchestration (`common.py`, `planning.py`, `rendering.py`, `shorts.py`) + derived 9:16 short composition |
| `studio/advanced/` | Angle-aware shot compiler (`shots.py`, `shot_scenes.py`, `shot_planner.py`), lesson planner (`planner.py`), independent verification (`verification.py`), typed views (`visuals.py`), capability contract (`capability.py`, `registry.py`, `curriculum.py`, `director.py`, `report.py`, `workspace.py`, `__main__.py`) |
| `studio/mathcore/` | Pure numerical & symbolic math engines (`linalg`, `calculus/`, `optimize`, `ode/`, `probability/`, `signals.py`, `complex_analysis`, `roots_interp`, `ml/`) and independent oracles (`reference/`) |
| `studio/engineering_math/` & `studio/ai_ml/` | 176 registered advanced capability definitions (engineering mathematics and AI/ML) bound to `studio/mathcore/` engines and oracles |
| `studio/creative/` | Creative brief, dialogue normalization, and `ScriptIR` narrative tooling |
| `studio/repair.py` | Deterministic post-validation layout & timing repair |
| `studio/provenance.py` | `ProductionManifest` creation, FFprobe/MP4 stream probing, SHA-256 verification |
| `studio/education/` | K–12 capabilities (`capabilities.py`), exact rational math (`math_engine/`, `safe_math.py`, `teaching_steps.py`), teacher inputs (`worked_inputs.py`, `objective_variants.py`), planning (`planner/`, `director.py`), frozen drafts (`reviewed_lesson.py`, `workspace_store.py`), HTTP server (`studio_app.py`), UI (`workspace_ui/`), bundle gate (`release_gate.py`) |
| `studio/ai/` | Schemas (`scene_schema.py`, `multi_schema.py`, `schema.py`), validators (`validate_scene/`, `validate_multi.py`, `validate.py`), AST expression evaluator (`expr.py`), symbolic math checks (`math_truth.py`), geometric materialization (`world_model.py`), simulation solvers (`simulation.py`, `linked_models.py`), director (`director.py`), visual reasoning (`visual_intelligence.py`), env loading (`env.py`) |
| `studio/renderers/` | Shared `RenderBackend` base (`base.py`), selector (`__init__.py`), ManimGX adapter (`manimgx_backend.py`), Hybrid router (`hybrid.py`), state sync (`scene_state.py`), HyperFrames engine (`hyperframes/`: `compiler.py`, `components.py`, `runtime.py` + `runtime_js/`, `capture.py`, `assembly.py`, `semantic_timeline.py`, `svg_math.py`, `typography.py`, `captions.py`, `audit.py`, `browser.py`) |
| `studio/audio/` | Kokoro & Edge-TTS synthesis + word alignment (`tts.py`), speech normalization (`pronounce.py`), procedural SFX/BGM (`sfx.py`, `bgm.py`), two-pass loudnorm + limiter FFmpeg mastering (`master.py`) |
| `studio/captions/` & `studio/layout/` & `studio/design/` | `CaptionIR` model/layout/ASS export, adaptive pixel-box layout solver (`solver.py`), ManimGX UI components (`components/`), pinned OFL font verification |
| `studio/providers/` | Free-only enforced LLM providers (`gemini.py`, `openai_compat.py`, `base.py`) |
| `studio/qa/` & `studio/storyboard/` & `studio/registry/` & `studio/storage/` | 11-category educational QA engine (`qa/engine.py`, `qa/frames.py`), storyboard/review models, component registries, SQLite job/dependency cache |
| `docs/content/` | Shot-first content backlog (`shot_catalog.json`), 36-month schedule (`roadmap.json`), and validated writer overrides (`hooks.json`) |
| `scenes/` | `composable_scene.py` + `composable/` (`ComposableScene`), `multi_scene.py` (`MultiSceneVideo`), `ai_short.py` (`AIShort`/`3D`/`Polytope`), handwritten showcase scenes |
| `plans/` & `scripts/` | Active JSON fixture plans and standalone scripts (`check_capabilities.py`, `build_shot_catalog.py`, `benchmark_shot_scale.py`, `build_longform_demo.py`) |
| `tests/` | Descriptive feature-named `unittest` regression, browser CDP, security, and release-gate suites |
| `assets/` | Bundled offline SIL OFL fonts (`assets/fonts/`) and KaTeX `0.19.1` (`assets/vendor/katex/`) |

---

## 3. Execution & Data Flows

### K–12 Reviewed Workspace Flow

1. `POST /api/generate` in `studio/education/studio_app.py` calls `check_request()` and `build_reviewed_draft()` in `studio/education/reviewed_lesson.py`.
2. `build_reviewed_draft()` resolves `MathCapability` (`capabilities.py`), validates strict teacher parameters (`worked_inputs.py`), computes exact rational/symbolic solutions (`math_engine/`, `teaching_steps.py`), builds `SceneV3` sequences with `<bookmark/>` deadline contracts (`planner/`), applies bounded instructional direction (`director.py`), runs `verify_scene_plan_detailed(..., require_claims=True)`, and hashes the immutable payload (`plan_sha256`, git commit + working tree fingerprint).
3. `POST /api/jobs` queues a job whose worker executes `read_render_draft()` (refusing modified hashes or dirty/stale code revisions — **never regenerating lessons at render time**).
4. `HyperFramesBackend.render()` (`studio/renderers/hyperframes/assembly.py`) stages voice-first audio (`prepare_synchronized_audio`), compiles HTML/SVG + `semantic_schedule.json` (`compiler.py`), captures deterministic Chromium CDP frames with exact semantic DOM snapshots at spoken deadline frames (`capture.py`, `runtime.py` / `runtime_js/`), masters MP4 + AAC audio (`-3.5 dB` limiter, `192k` AAC), runs `audit_educational_quality()` (`REVIEW.json`/`REVIEW.md`), and writes `.manifest.json` (`provenance.py`).

### Autonomous & CLI Plan Flow

- `python -m studio.pipeline --plan <json>` inspects `"schema_version"`:
  - `"3.0"` → `VideoPlanV3` validated via `studio.ai.validate_scene.validate_scene_plan`, rendered via `HyperFramesBackend`, `ManimGXBackend` (`scenes/composable_scene.py` / `ComposableScene`), or `HybridRenderBackend`.
  - `"2.0"` / `"2.1"` → `VideoPlan` validated via `studio.ai.validate_multi.validate_video_plan`, rendered via `scenes/multi_scene.py`.
  - Otherwise → `ShortPlan` validated via `studio.ai.validate.validate_plan`, rendered via `scenes/ai_short.py`.

---

## 4. Non-Negotiable Engineering Invariants

1. **Zero Arbitrary Code Execution:** Never introduce `eval()`, `exec()`, `pickle.load`, `yaml.load`, or `shell=True`. Parse math expressions exclusively through `studio/ai/expr.py` (AST whitelist) and `studio/education/safe_math.py` (SymPy/Fraction).
2. **Free-Only AI Policy & Offline Resilience:** `free_only=True` is mandatory by default in `studio/providers/` and `studio/education/director.py`. Reviewed K–12 lessons must never delegate mathematical calculations or unverified math prose to an LLM and must fall back deterministically when offline.
3. **Exact Mathematical Sync Contracts:** Every declared `end_anchor_mark` / `expected_end_param` in `studio/education/planner/` must be strictly satisfied before spoken delivery (`semantic_timeline.py`), verified on exact decoded capture frames (`capture.py`), and enforced as a mandatory QA blocker in `studio/qa/engine.py`. Never bypass or weaken QA gates.
4. **Static-Skipping Safety in Capture:** `capture_frames_to_ffmpeg()` must never allow static-frame batching (`__HF_STEP_BATCH`) to step over any layout-audit midpoint or semantic checkpoint frame.
5. **Loopback & Security Boundaries:** `studio_app.py` binds exclusively to `127.0.0.1`, enforces CSP headers (`form-action 'none'`), rejects cross-origin POSTs (`403`) cleanly without truncating socket drains, limits POST size (`64 KiB`), and preserves corrupt `studio_jobs.json` rather than silently overwriting it.
6. **Clean Naming:** Do not introduce versioned filenames (`v4`, `v5`, `_new`, `_final`) for active modules or tests. Name files, classes, and tests by functional role.
7. **Archive Instead of Deleting:** Place obsolete or superseded artifacts in `archives/` (gitignored via `.gitignore`), updating `archives/ARCHIVE_MANIFEST.md` locally (local/gitignored, absent in clean checkouts) rather than deleting user/historical artifacts.

---

## 5. Standard Verification Gate

Always run these commands after any code or packaging edit and report exact observed outputs:

```powershell
# 1. Dependency lock check & wheel integrity
uv lock --check
uv build --wheel

# 2. Bytecode compile check across all Python roots
uv run --frozen python -m compileall -q studio scenes scripts tests

# 3. Full regression suite including Chromium DOM/UI checks
$env:STUDIO_RUN_BROWSER_TESTS="1"
uv run --frozen python -W error::ResourceWarning -m unittest discover -s tests -v

# 4. Working-tree whitespace hygiene
git diff --check
```

Note on Windows PowerShell: write multi-line Python checks as temporary scratch scripts outside the repo rather than passing complex quoted strings to `python -c "..."`.

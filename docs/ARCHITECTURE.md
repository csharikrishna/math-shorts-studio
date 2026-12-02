# System Architecture — Math Shorts Studio

Math Shorts Studio is a modular local video synthesis and K–12 mathematics authoring system built on three architectural pillars:

1. **Deterministic Mathematics Before Narration or Rendering:** Symbolic (`SymPy`), rational (`fractions.Fraction`), and adaptive numerical (Cash–Karp RK45) solvers compute verified mathematical truths and discrete teaching states first. LLMs choose bounded pedagogical framing or declarative plans only, never bypassing static/semantic validation.
2. **Voice-First Exact-Clock Timeline Synchronization:** Audio narration (`Kokoro-82M` / `Edge-TTS`), `<bookmark/>` word timestamps, and procedural audio stems establish an immutable clock (`AudioTimeline` / `MasterTimeline`) before animations are compiled into frame-accurate schedules.
3. **Dual Rendering & Cryptographic Provenance:** Declarative `VideoPlanV3` scenes execute identically in **HyperFrames** (offline HTML5/SVG/KaTeX + headless Chromium CDP) and **ManimGX** (Vulkan GPU `scenes/composable_scene.py`), followed by 11-category visual/audio/semantic QA (`REVIEW.json`, `REVIEW.md`) and SHA-256 bound `.manifest.json` artifacts.

---

## High-Level Data Flow

### Workflow A — Reviewed K–12 Educational Workspace (`--studio`)

```text
Browser UI (127.0.0.1:8770, studio/education/workspace_ui/)
  │  POST /api/preview (grade, topic/exact inputs, variants, support, duration, format, theme, seed)
  ▼
Request Validation & Scope Gate (studio/education/reviewed_lesson.py, worked_inputs.py)
  ├── Checks grade-band match, duration (>= 90s/objective), exact input bounds, up to 3 modules
  ▼
Deterministic Math & Visual Progressions (math_engine.py, teaching_steps.py, visual_progressions.py)
  ├── Computes exact worked example, distinct MCQ practice + distractors, SweepKeyframes
  ▼
Lesson Planner & Bounded AI Director (planner.py, director.py)
  ├── Builds scenes with spoken <bookmark/> start/result deadline contracts
  ├── Optional free-tier Gemini directive (opening/sequence/practice/support) with offline fallback
  ├── Generates publication copy metadata (studio/creative/publication.py)
  ▼
Immutable Draft Snapshot (build/lesson_drafts/<sha256>.json, workspace_store.py)
  │  Bound to plan_sha256, objective_variants, source commit, and working tree fingerprint
  │
  │  POST /api/render (renders exact saved draft without re-planning)
  ▼
HyperFramesBackend.render() (studio/renderers/hyperframes/assembly.py)
  ├── Voice-first audio + SFX + BGM preparation (studio/audio/tts.py, master.py)
  ├── HTML5/SVG/KaTeX compilation + semantic_schedule.json (compiler.py, semantic_timeline.py)
  ├── Chromium CDP deterministic batch capture + exact DOM semantic snapshots (capture.py, runtime.py)
  ├── Single-pass / voice-first FFmpeg mastering + bounded CPU retry on encoder pipe failure
  └── 11-category QA + ProductionManifest (.manifest.json) -> output/prod_<job_id>/
```

### Workflow B — Autonomous CLI & Handwritten Scenes (`studio.pipeline`)

```text
python -m studio.pipeline (--topic | --prompt | --plan | <script.py> | --longform)
  ├── Director (studio/ai/director.py, studio/providers/) -> JSON plan
  ├── Plan Router (studio/pipeline.py::run_plan):
  │     ├── schema_version == "3.0"     -> VideoPlanV3 (studio/ai/scene_schema.py) -> HyperFrames / ManimGX / Hybrid
  │     ├── schema_version in (2.0,2.1) -> VideoPlan (studio/ai/multi_schema.py)   -> scenes/multi_scene.py
  │     └── legacy ShortPlan            -> ShortPlan (studio/ai/schema.py)         -> scenes/ai_short.py
  └── Master Audio & QA (studio/audio/master.py, studio/qa/engine.py, studio/provenance.py)
```

### Workflow C — V6 Engineering Mathematics & AI/ML (`studio.advanced`)

```text
python -m studio.advanced plan <capability-or-topic> / Studio Domain Selector
  │
  ▼
Validation & Math Engines (studio/mathcore/*, studio/mathcore/ml/*)
  ├── Deterministic NumPy/SymPy state traces (shared softmax/gelu/layer_norm/sigmoid in neural.py)
  ▼
Independent Differential Oracles (studio/mathcore/reference/*)
  ├── Cross-checks computed evidence via SymPy, mpmath, Fractions, brute force, or FD gradients
  ▼
Lesson Compiler & Guardrails (studio/advanced/{visuals,director,planner,verification}.py)
  ├── Converts PlotView/HeatmapView/BarsView/TableView/MatrixView/NetworkView -> VideoPlanV3
  ├── Adapts portrait shorts_hd comparisons to stacked_comparison (`panel_slot="bottom"`)
  ├── Enforces untraceable_numbers() traceability & verify_plan() recomputation hashes
  └── Outputs verified VideoPlanV3 -> Workflow B HyperFrames rendering & QA
```

---

## Core Subsystems

| Subsystem | Key Modules | Responsibilities |
|---|---|---|
| **Educational Engine** | `studio/education/` | 20 K–12 capability contracts (`capabilities.py`), exact inputs (`worked_inputs.py`), assessment variants (`objective_variants.py`), rational arithmetic & MCQs (`math_engine.py`, `safe_math.py`), lesson assembly (`planner.py`, `reviewed_lesson.py`), loopback workspace server (`studio_app.py`), release gate (`release_gate.py`) |
| **V6 Math & AI/ML Tracks** | `studio/mathcore/`, `studio/engineering_math/`, `studio/ai_ml/`, `studio/advanced/` | Pure math/ML computation engines + independent `reference/` oracles backing 176 thin capabilities (88 Engineering Math, 88 AI/ML), declarative `visuals.py` views, tamper-evident `planner.py`, and machine-generated curriculum reports (`V6_0_CURRICULUM_COVERAGE.md`) |
| **Scene Schemas & Validation** | `studio/ai/` | Declarative `VideoPlanV3` (`scene_schema.py`), state-simulating validator (`validate_scene.py`), AST math sandbox (`expr.py`), symbolic verification (`math_truth.py`), geometric materialization (`world_model.py`), adaptive ODE/spectral solvers (`simulation.py`, `linked_models.py`), beat-level visual reasoning (`visual_intelligence.py`) |
| **Rendering Backends** | `studio/renderers/`, `scenes/` | Shared `RenderBackend` (`base.py`), HTML5/SVG/CDP backend (`hyperframes/`), GPU ManimGX backend (`manimgx_backend.py` + `scenes/composable_scene.py`), Hybrid router (`hybrid.py`), cross-renderer `SceneRuntimeState` parity (`scene_state.py`) |
| **Audio & Mastering** | `studio/audio/` | Kokoro-82M CPU/CUDA (with CPU retry) + Edge-TTS (`tts.py`), math speech normalization (`pronounce.py`), procedural DSP SFX/BGM (`sfx.py`, `bgm.py`), two-pass EBU R128 loudnorm (`-15 LUFS`) + `-3.5 dB` limiter (`master.py`) |
| **Captions, Layout & Typography** | `studio/captions/`, `studio/layout/`, `studio/design/` | Monotonic word-timed `CaptionIR` (`model.py`, `layout.py`, `ass.py`), adaptive pixel-box solver (`solver.py`), pinned offline SIL OFL-1.1 fonts & KaTeX `0.19.1` (`fonts.py`, `typography.py`) |
| **QA & Provenance** | `studio/qa/`, `studio/provenance.py`, `studio/storyboard/` | Pre/post-render 11-category QA (`audit_educational_quality`), decoded frame layout/contrast/overlap checks (`frames.py`), semantic DOM evidence reconciliation (`semantic_timeline.py`), SHA-256 `ProductionManifest` & FFprobe stream verification |
| **Archives** | `archives/` *(gitignored)* | Preserved historical milestone reports, raw intermediate plan dumps, legacy docs (`ARCHITECTURE_V2.md`, `CLAUDE_LEGACY.md`), and stray experimental directories — see local `archives/ARCHIVE_MANIFEST.md` |

---

## Security & Reliability Guarantees

- **Sandboxed Expression Evaluation:** Zero `eval()`, `exec()`, `pickle.load`, or `shell=True`. Expressions compile through AST node whitelisting (`studio/ai/expr.py`) or `SymPy` safe parsing (`studio/education/safe_math.py`).
- **Free-Only LLM Policy:** All providers (`studio/providers/`) default to `free_only=True` and reject billable models. Offline deterministic operation works with zero API keys for all reviewed K–12 lessons.
- **Offline Browser & Asset Isolation:** HyperFrames Chromium CDP serves fonts, KaTeX, and scenes exclusively over `127.0.0.1` loopback and blocks external network requests during capture.
- **Strict Publication & Release Gates:** Semantic schedule/evidence mismatches, unverified math claims, duration deviations (`> 12%` in K–12 lessons), clipping audio peaks (`> -1.0 dBFS`), or layout overlaps set `production_state = "rejected"` (`approved = False`). `studio/education/release_gate.py` independently re-probes MP4 streams and verifies bundle SHA-256 hashes before release sign-off.

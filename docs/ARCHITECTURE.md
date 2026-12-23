# System Architecture — Math Shorts Studio

Math Shorts Studio separates **mathematical truth**, **pedagogical structure**, and **deterministic visual rendering**:

1. **Pure Compute Engines (`studio/mathcore/`, `studio/education/math_engine/`):** Symbolic (`SymPy`), rational (`Fraction`), and bounded floating-point (`NumPy`) kernels compute every value, intermediate state, and trajectory first.
2. **Independent Differential Oracles (`studio/mathcore/reference/`):** Every V6 computation is verified against an independent mathematical method (closed forms, `mpmath`, `SymPy`, `Fraction` elimination, brute force, finite differences) without importing the engine under test.
3. **Bounded AI Instruction Layer (`director.py`):** Free-tier AI (`free_only=True`) may only select among approved teaching strategies or rephrase number-free prose (`acceptable_rewrite()` rejects digit or markup injection). Every number displayed or spoken must trace directly to verified evidence (`untraceable_numbers()`).
4. **Voice-First Clock & Dual Rendering (`studio/audio/`, `studio/renderers/`):** Audio synthesis (`Kokoro-82M` / `Edge-TTS`), `<bookmark/>` word timestamps, and procedural audio stems build an immutable timeline before HTML5/SVG/KaTeX Chromium CDP capture (**HyperFrames**) or GPU **ManimGX** rendering, followed by 11-category QA and SHA-256 `ProductionManifest` verification.

---

## Layer Diagram

```text
  Validated Inputs (K-12 worked_inputs.py  |  V6 Param schema + cross_check)
        │
        ▼
  Deterministic Compute Engines
    ├── studio/education/{math_engine/,safe_math.py,teaching_steps.py}    (20 K-12 skills)
    └── studio/mathcore/{linalg,calculus/,...,ml/*}                      (176 V6 skills)
        │
        ├──► Independent Reference Oracles (studio/mathcore/reference/*)
        │
        ▼
  Curriculum & Planning Guardrails
    ├── studio/education/{capabilities.py,planner/,reviewed_lesson.py}
    ├── studio/advanced/{capability,visuals,director,planner,verification}.py
    ├── Claim & Number Checks (verify_scene_plan_detailed, untraceable_numbers)
    └── Visual Adaptation (studio/ai/visual_intelligence.py, studio/layout/solver.py)
        │
        ▼
  Audio, Timeline & Render Backends
    ├── Voice-First Clock (studio/audio/{tts,pronounce,sfx,bgm,master}.py)
    ├── HyperFrames Backend (compiler -> semantic_timeline -> Chromium CDP capture -> FFmpeg)
    └── ManimGX / Hybrid Backend (scenes/composable_scene.py)
        │
        ▼
  Post-Render QA & Cryptographic Provenance
    ├── studio/qa/{engine,frames}.py  -> REVIEW.json / REVIEW.md / sheet.png
    └── studio/provenance.py          -> MP4 probe + .manifest.json + release_gate.py
```

---

## Request-to-MP4 Data Flows

### Workflow A — Reviewed K–12 Educational Studio (`--studio`)

```text
127.0.0.1:8770 UI  ->  POST /api/generate (reviewed_lesson.py, worked_inputs.py)
  -> Exact Fraction/SymPy solve + MCQ distractors -> SceneV3 + <bookmark/> deadlines
  -> Optional free-tier Gemini directive -> verify_scene_plan_detailed(..., require_claims=True)
  -> Frozen Snapshot (build/lesson_drafts/<sha256>.json, git commit + tree fingerprint)
  -> POST /api/jobs -> read_render_draft() (never regenerates at render time)
  -> HyperFramesBackend.render() -> Audio -> HTML5/SVG/KaTeX -> Chromium CDP -> FFmpeg MP4
```

### Workflow B — V6 Engineering Mathematics & AI/ML (`studio.advanced`)

```text
python -m studio.advanced plan <capability-or-topic>  (or Studio Domain Selector)
  -> validate_inputs() -> compute() in studio/mathcore/* -> oracle() in reference/*
  -> Teaching views (PlotView, HeatmapView, MatrixView, BarsView, TableView, NetworkView)
  -> _panel_scene() preserves only final Beat show/hide state + replays animations
  -> shorts_hd vertically centers stacked_comparison visual + card group in safe stage
  -> build_lesson() verifies untraceable_numbers() & capability_evidence hashes -> VideoPlanV3
  -> python -m studio.pipeline --plan <json> --backend hyperframes -> MP4 + REVIEW.md
```

### Workflow B2 — Angle-Aware Shot Mode (`studio.advanced shot` / `shots`)

```text
Capability (studio/engineering_math/*, studio/ai_ml/*)
  -> ShotSpec (docs/content/shot_catalog.json, loaded via studio/advanced/shots.py)
  -> build_shot() in studio/advanced/planner.py + shot_planner.py / shot_scenes.py
       (per-angle builder: reveal, myth, predict, regime, versus, crossover;
        multi-capability provenance, Frame-0 visual motion, 30-70 s duration bound,
        oracle agreement, untraceable_numbers(), verify_plan() tamper check)
  -> VideoPlanV3 JSON (build/*.json; batch `shots --month <n>` also writes summary.json)
  -> HyperFramesBackend.render() (compiler -> semantic_timeline -> Chromium CDP -> FFmpeg 192k AAC)
  -> studio/qa/{engine,frames}.py (REVIEW.json / REVIEW.md) + .manifest.json
```

### Workflow C — Autonomous CLI & Handwritten Scenes (`studio.pipeline`)

```text
python -m studio.pipeline (--topic | --prompt | --plan | <script.py> | --longform)
  -> Plan router (studio/pipeline.py::run_plan):
       schema_version == "3.0"     -> VideoPlanV3 (HyperFrames / ManimGX / Hybrid)
       schema_version in (2.0,2.1) -> VideoPlan   (scenes/multi_scene.py)
       legacy ShortPlan            -> ShortPlan   (scenes/ai_short.py)
```

---

## Verification Chain & AI Boundaries

1. **Oracle & Determinism Check (`verify_run`):** Re-runs `compute()` twice for byte-identical canonical JSON and requires every `Check` in `oracle()` to pass against an independent reference method (`SymPy`, `mpmath`, `Fraction`, brute force, finite differences).
2. **Static & Symbolic Plan Claims (`verify_scene_plan_detailed`):** Recomputes geometric, calculus, differential equation, and `capability_evidence` claims across scenes.
3. **Number Traceability (`untraceable_numbers`):** Audits every narrated sentence and card line so no hallucinated or uncomputed numeric literal reaches speech or screen text.
4. **Spoken-Deadline DOM Audit (`semantic_timeline.py`, `capture.py`, `runtime.py` + `runtime_js/`):** Captures decoded Chromium frames at spoken `<bookmark/>` deadlines and compares observed SVG geometry, heatmap cell values, bar heights, point styles, and network edge highlights against `semantic_schedule.json`.
5. **11-Category Quality Gate (`audit_educational_quality`):** Checks math accuracy, layout/overlap/clipping (`frames.py`), WCAG theme contrast, word-level caption sync, EBU R128 loudness (`-15 LUFS`, TruePeak `<= -1.0 dBFS`), animation meaningfulness, and MP4 stream integrity (`ProductionManifest`).
6. **Where AI Cannot Act:** AI providers never evaluate expressions, generate dataset/oracle values, alter timing contracts, or run inside `studio/mathcore/`, `studio/education/math_engine/`, or `studio/renderers/`.

---

## Core Subsystems & Extension Points

| Subsystem | Key Modules | Responsibility |
|---|---|---|
| **Pure Math & Oracles** | `studio/mathcore/`, `studio/mathcore/ml/`, `studio/mathcore/reference/` | NumPy/SymPy compute kernels (shared `sigmoid`/`softmax`/`gelu`/`layer_norm` in `neural.py`) + independent reference solvers |
| **V6 Capabilities** | `studio/engineering_math/*`, `studio/ai_ml/*` | 16 modules, **176 capabilities** (`88` + `88`), covering **303 / 305** curriculum topics (`Numerical linear systems` and `UMAP fundamentals` uncovered) |
| **V6 Compiler & Harness** | `studio/advanced/` | Typed views, free-tier director, portrait/recap planner, tamper check, `python -m studio.advanced coverage` -> [`docs/curriculum-coverage.md`](curriculum-coverage.md) |
| **K–12 Studio** | `studio/education/` | 20 curriculum contracts (Classes 1–12), exact worked inputs, frozen drafts, `127.0.0.1:8770` server, `release_gate.py` |
| **Rendering** | `studio/renderers/`, `scenes/` | `RenderBackend`, HyperFrames (verified renderer for V6 & K–12 lessons), ManimGX (`composable_scene.py`), Hybrid router |
| **Audio, Captions & QA** | `studio/audio/`, `studio/captions/`, `studio/layout/`, `studio/design/`, `studio/qa/`, `studio/io_utils.py` | Kokoro/Edge-TTS (no `studio.creative` import), two-pass mastering (AAC `192k` across both `hyperframes/assembly.py` and `audio/master.py`), `CaptionIR`/ASS, `PixelBox` adaptive solver, pinned OFL fonts + KaTeX `0.19.1`, unified canonical JSON/atomic JSON/hashing (`io_utils.py`), QA + manifest |

### Status Boundaries

- **Active Product:** `studio/advanced/` (incl. Shot mode), `studio/mathcore/`, `studio/engineering_math/`, `studio/ai_ml/`, `studio/renderers/hyperframes/`, `docs/content/shot_catalog.json`.
- **Active/Maintained K–12 & Shared Studio UI:** `studio/education/` (`studio_app.py` serves both K–12 and V6 capabilities; K–12 is parked in the adults-first shot roadmap).
- **Shared Infrastructure:** `studio/io_utils.py` (`atomic_json`, `canonical_bytes`, `digest`), `studio/config.py`, `studio/paths.py`, `studio/ai/` (`scene_schema.py`, `validate_scene/`, `expr.py`, etc.), `studio/audio/`, `studio/captions/`, `studio/layout/`, `studio/design/`, `studio/providers/`, `studio/qa/`, `studio/provenance.py`, `studio/longform.py` + `studio/longform_engine/`, `studio/repair.py`, `studio/timeline.py`.
- **Frozen-Legacy Compatibility:** `studio/ai/{schema,validate,multi_schema,validate_multi}.py` and `scenes/{ai_short,multi_scene}.py` (`ShortPlan`, `VideoPlan` 2.0/2.1).
- **Development/QA Infrastructure & Archived:** `tests/`, `scripts/`, `acceptance/`, `.github/`; `archives/` is local/gitignored.

### Primary Extension Points
- **New math/ML algorithm:** Add bounded function to `studio/mathcore/*` + independent reference method in `studio/mathcore/reference/*` + unit test in `tests/test_mathcore*.py`.
- **New V6 capability:** Author thin `Capability` following [docs/V6_CAPABILITY_GUIDE.md](V6_CAPABILITY_GUIDE.md) using exact topic strings from `studio/advanced/curriculum.py`.
- **New `SceneObject` kind:** Register cleanly in `scene_schema.py`, `validate_scene/`, `registry/visuals.py`, `hyperframes/{components.py,runtime.py,runtime_js/,semantic_timeline.py}` (and `scenes/composable_scene.py` + `scenes/composable/` when ManimGX-supported).
- **New K–12 capability:** Extend `studio/education/{capabilities.py,worked_inputs.py,math_engine/,teaching_steps.py,visual_progressions.py,planner/}` and add browser DOM + release-gate tests.

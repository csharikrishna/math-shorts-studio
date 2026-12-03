# `studio/education/` — K–12 Reviewed Lesson Engine & Local Studio

Powers the local loopback K–12 workspace (`python -m studio.pipeline --studio`) and exact-input lesson generation across **20 mathematical capabilities** (Classes 1–12).

## Key Files

| File | Responsibility |
|---|---|
| `capabilities.py` | `MATH_CAPABILITIES` contract registry (20 topics), grade-band gating, anti-keywords, `resolve_topic_capability()` |
| `worked_inputs.py` | Strict typed schema (`FIELDS`, `EXAMPLES`) and validation for teacher-authored worked examples |
| `objective_variants.py` | Assessment goal variants (`area`/`perimeter`, `median`/`mean`/`range`, `sin`/`cos`/`tan`) |
| `math_engine/` | Deterministic `Fraction`/`SymPy` problem generators (`models.py`, `solvers.py`, `examples.py`, `practice.py`), worked steps, and verified MCQ distractors |
| `teaching_steps.py` & `visual_progressions.py` | Progressive algebraic `LinearState` derivation and adaptive teaching panel layouts |
| `safe_math.py` | AST-restricted mathematical parsing and canonical choice equivalence checking |
| `profiles.py` | `LessonRequest`, `GradeProfile` (age/band pacing rules), and partial CBSE/NCERT curriculum index |
| `planner/` | Compiles verified examples (`claims.py`, `visuals_elementary.py`, `visuals_secondary.py`, `orchestrator.py`) into `VideoPlanV3` scenes with spoken `<bookmark/>` deadline contracts |
| `director.py` | Bounded instructional directive (`TeachingDirective`) + shared concept-family compound bridges with deterministic fallback |
| `reviewed_lesson.py` | Request scoping (`check_request`), immutable draft creation (`build_reviewed_draft`), compound composition, `plan_sha256` verification |
| `workspace_store.py` | Atomic JSON I/O (`atomic_json`), revision-bound `DraftStore` under `build/lesson_drafts/` |
| `studio_app.py` | Loopback-only (`127.0.0.1`) HTTP workspace server, CSP enforcement, bounded job queue, cooperative cancellation, crash recovery |
| `workspace_ui/` | Static workspace frontend (`index.html`, `studio.css`, `studio.js`) bundled in wheel releases |
| `release_gate.py` | CLI evidence verifier (`python -m studio.education.release_gate <bundle.zip> --commit <sha>`) |

## Extending

See [docs/DEVELOPMENT.md](../../docs/DEVELOPMENT.md) for the checklist when adding new capabilities, exact input contracts, or assessment variants.

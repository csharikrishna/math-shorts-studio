# Advanced education — engineering mathematics and AI/ML (V6)

Two independent domains (`engineering_math`, `ai_ml`) alongside the unchanged K–12 workspace.

## Layers

| Layer | Location | Rule |
|---|---|---|
| Math engines | `studio/mathcore/` (`linalg`, `calculus/`, `optimize`, `ode/`, `probability/`, `signals`, `complex_analysis`, `roots_interp`, `ml/*`) | Every algorithm is implemented once, bounded, seeded, and returns intermediate states for animation. |
| Independent oracles | `studio/mathcore/reference/` | Different method from the engine (exact SymPy, closed forms, brute force, finite differences). Never imports the engine it checks. |
| Capabilities | `studio/engineering_math/`, `studio/ai_ml/` | Thin layers: declared bounded parameters → engine call → oracle checks → teaching content (hook, intuition, steps, beat-synchronized visuals, misconception, practice). |
| Contract | `studio/advanced/capability.py` | `Capability`, `Param`, `Check`, `Teaching`, `Step`, `Practice`. |
| Visuals | `studio/advanced/visuals.py` | Typed views (plot, heatmap, matrix, table, bars, network) whose `Beat`s generate bookmarks and events, so narration and visuals cannot drift. |
| Director | `studio/advanced/director.py` | Deterministic pedagogy by audience × duration tier; optional free-tier LLM may only pick among allowed strategies and rephrase number-free sentences. |
| Shots | `studio/advanced/shots.py`, `studio/advanced/shot_scenes.py`, `studio/advanced/shot_planner.py` | `ShotSpec`, mtime-cached `load_shot()`, `validate_hook_override()`, pronunciation-aware duration estimation (`estimate_shot_duration_s`), and per-angle `build_shot()` handlers (`build_reveal_shot`, `build_myth_shot`, `build_predict_shot`, `build_regime_shot`, `build_versus_shot`, `build_crossover_shot`) with Frame-0 visual motion and multi-capability provenance. |
| Planner | `studio/advanced/planner.py` | Builds lessons (`build_lesson`) and shots (`build_shot`) only after oracle agreement, scene validation (recomputing single- or multi-capability `capability_evidence` claims) and narrated-number traceability; `verify_plan` rebuilds a saved plan and rejects any edit. |
| Registry / curriculum | `registry.py`, `curriculum.py`, `report.py` | Explicit module list; every mission topic tracked; coverage is generated, never hand-edited. |
| Workspace | `workspace.py` + `studio/education/studio_app.py` | Advanced drafts share the K–12 job queue; drafts are recomputed before rendering. |

## Usage

    uv run --frozen python -m studio.advanced list --domain ai_ml
    uv run --frozen python -m studio.advanced describe em.linear_algebra.svd_geometry
    uv run --frozen python -m studio.advanced plan em.linear_algebra.svd_geometry --output build/svd.json --audience postgraduate --duration 400 [--style <strategy>] [--llm] [--force]
    uv run --frozen python -m studio.advanced shot gaussian_elimination.regime.1 --output build/regime.json --format shorts_hd [--force]
    uv run --frozen python -m studio.advanced shots --month 1 --out-dir build/month1 --workers 4   # exits non-zero if any shot fails; --format validated against studio.config.FORMATS
    uv run --frozen python -m studio.advanced verify build/svd.json
    uv run --frozen python -m studio.pipeline --plan build/svd.json --backend hyperframes --format widescreen_hd --theme dark
    uv run --frozen python -m studio.advanced coverage          # harness + docs/curriculum-coverage.md

In the local studio (`python -m studio.pipeline --studio`) choose the domain, category and capability, edit the JSON parameters (bounds are enforced), pick audience, style and duration, preview the verified storyboard and render.

Durations: 30–90 s short (visual payoff + takeaway), 90–300 s explainer, 300–600 s tutorial (adds a recomputed second example and practice), 600–1200 s deep dive (more examples, practice, prerequisite recap for beginners).

## Adding a capability

Follow `studio/engineering_math/linear_algebra/` (`__init__.py`, `common.py`, `spaces_and_systems.py`, `decompositions.py`): no algorithm in the capability module, an oracle by a different method, ≥3 valid and ≥1 invalid example, topics as exact strings from `curriculum.py`, every displayed number taken from evidence. `tests/test_advanced_education.py` runs the whole registry through the harness automatically.

Plan verification is not media acceptance: rendered videos are reviewed separately (`acceptance/v6/media_reviews.json`).

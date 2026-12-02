# V6.0 Engineering Mathematics & AI/ML Architecture

Math Shorts Studio V6 extends the deterministic K–12 platform into **Engineering Mathematics** and **AI / Machine Learning** under a strict separation of duties: **every number, formula, intermediate trajectory, animation frame, and answer is computed in code and checked by an independent oracle before any scene is built.**

---

## 1. Architectural Stack

```text
  Validated Domain Parameters (Param schema + cross_check)
        │
        ▼
  studio/mathcore/               Pure computation engines (NumPy / SymPy only; zero LLM calls)
  studio/mathcore/ml/            Bounded ML, vision, text, attention, generative, retrieval engines
        │
        ├──► studio/engineering_math/*   88 thin Capability modules across 8 engineering-math categories
        ├──► studio/ai_ml/*              88 thin Capability modules across 8 AI/ML categories
        │
        ▼
  studio/mathcore/reference/*    Independent verification oracles (SymPy dsolve/calculus/residues,
        │                        mpmath 30–50-digit quadrature, exact Fractions, brute force, FD)
        ▼
  studio/advanced/
    ├── capability.py            Contract definitions, Param validators, Check helpers, fmt()
    ├── visuals.py               Declarative PlotView / HeatmapView / MatrixView / BarsView / TableView / NetworkView -> SceneV3
    ├── director.py              Deterministic teaching plan + optional free-tier Gemini wording rewrites
    ├── planner.py               build_lesson(), verify_plan() tamper check, portrait adaptation, traceability
    ├── verification.py          verify_run() oracle + determinism check, untraceable_numbers() guard
    ├── curriculum.py            CURRICULUM topic matrix + acceptance/v6/media_reviews.json loader
    ├── report.py                Whole-registry harness (2,179 oracle checks + 3-config compilation)
    └── workspace.py             Studio UI bridge for School / Engineering / AI-ML domains
        │
        ▼
  studio/pipeline.py + studio/renderers/hyperframes/
    ├── Audio-first TTS (Kokoro-82M) + <bookmark/> deadline clock + semantic DOM checkpoints
    ├── Deterministic Chromium CDP frame capture + two-pass loudness mastering
    └── 11-category QA (REVIEW.md / REVIEW.json) + ProductionManifest (.manifest.json)
```

---

## 2. Core Design Rules & Verification Layers

1. **Zero Algorithm Duplication in Capability Modules:**
   Capabilities under `studio/engineering_math/` and `studio/ai_ml/` are thin teaching adapters (`validate -> compute() -> oracle() -> teach()`). Shared neural primitives (`softmax`, `gelu`, `layer_norm`, `sigmoid`) reside once in `studio/mathcore/ml/neural.py` and are imported across `attention.py`, `text.py`, and `generative.py`.
2. **Independent Differential Verification:**
   Every capability defines an `oracle(inputs, evidence)` returning `Check` records verified against an independent method in `studio/mathcore/reference/*` (for example: SymPy `dsolve`/`residue`/`checkodesol`, exact `Fraction` rational arithmetic, brute-force combinatorics, central-difference numerical gradients, or closed-form matrix identities) with realistic numerical tolerances (typically `1e-9` relative for `jsonable(digits=12)` rounded outputs, wider where PDE/quadrature physics dictates).
3. **Number Traceability & Tamper Resistance (`planner.py`, `verification.py`):**
   - `untraceable_numbers()` scans every spoken and card-displayed string outside `{0..12}` and explicit formula assumptions, rejecting any uncomputed number.
   - `build_lesson()` records `capability_evidence` claims in `VideoPlanV3.instructional_provenance`, enforces deterministic recomputation via `verify_plan()`, and refuses edited or stale plans.
   - `director.py` enforces `free_only=True` and restricts any optional LLM assistance to teaching strategy choice and number-free prose rewrites (`acceptable_rewrite()` rejects digits or markup injection).
4. **Domain Independence:**
   School K–12 capabilities (`studio/education/`) remain cleanly separated from Engineering Math and AI/ML (`studio/advanced/`). Every prerequisite edge stays strictly inside its own domain.
5. **Visual Contracts & Portrait Adaptation (`visuals.py`, `planner.py`, `semantic_timeline.py`):**
   - Plots, heatmaps, bars, tables, matrices, and networks compile deterministically from computed states (`PlotView`, `HeatmapView`, `BarsView`, `TableView`, `MatrixView`, `NetworkView`).
   - Portrait `shorts_hd` renders (`FormatProfile.is_vertical`) automatically adapt split views to `stacked_comparison` with `panel_slot="bottom"`.
   - HyperFrames DOM semantic verification checks every bar height (`bar_height_{i}`), heatmap cell (`cell_value_{i}`), point, and vector at exact `<bookmark/>` endpoints (`bar_value_{i}` text labels checked for `<= 8` bars matching `runtime.py`'s density visibility rule).

---

## 3. Module Inventory (176 Capabilities Across 16 Modules)

| Domain | Module | Category Key | Capabilities | Topics Covered / Total |
|---|---|---|---:|---:|
| `engineering_math` | `linear_algebra.py` | `linear_algebra` | 16 | 22 / 22 |
| `engineering_math` | `calculus.py` | `multivariable_calculus` | 11 | 16 / 16 |
| `engineering_math` | `vector_calculus.py` | `vector_calculus` | 9 | 13 / 13 |
| `engineering_math` | `differential_equations.py` | `differential_equations` | 9 | 21 / 21 |
| `engineering_math` | `transforms.py` | `transforms_signals` | 13 | 20 / 20 |
| `engineering_math` | `complex_analysis.py` | `complex_analysis` | 7 | 14 / 14 |
| `engineering_math` | `numerical_methods.py` | `numerical_methods` | 13 | 16 / 17 |
| `engineering_math` | `probability.py` | `probability_statistics` | 10 | 21 / 21 |
| `ai_ml` | `classical.py` | `classical_ml` | 19 | 27 / 27 |
| `ai_ml` | `unsupervised.py` | `unsupervised` | 7 | 10 / 11 |
| `ai_ml` | `deep_learning.py` | `deep_learning` | 14 | 26 / 26 |
| `ai_ml` | `vision.py` | `computer_vision` | 7 | 16 / 16 |
| `ai_ml` | `nlp.py` | `nlp` | 6 | 16 / 16 |
| `ai_ml` | `transformers.py` | `transformers` | 10 | 26 / 26 |
| `ai_ml` | `generative.py` | `generative_ai` | 9 | 13 / 13 |
| `ai_ml` | `applied.py` | `applied_ai` | 16 | 26 / 26 |
| **Total** | **16 modules** | **16 categories** | **176** | **303 / 305** |

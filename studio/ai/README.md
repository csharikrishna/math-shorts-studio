# `studio/ai/` — Scene Schemas, Symbolic Math Truth, Simulation & Direction

Defines declarative video schemas, safe symbolic/numerical math verification, geometric constructions, and LLM creative direction under strict safety and validation boundaries.

## Key Files

| File | Responsibility |
|---|---|
| `scene_schema.py` | Authoritative composable object-and-event schema (`VideoPlanV3`, `SceneV3`, `SceneObject`, `AnimationEvent`, `SweepKeyframe`, `StructuredClaim`) |
| `validate_scene.py` | State-simulating validator (`validate_scene_plan`, `verify_scene_plan_detailed`) checking lifecycle, bookmarks, expressions, semantic contracts, and structured math claims |
| `world_model.py` | Deterministic constructive geometry (`pythagorean_dissection`, `materialize_constructions`, polygon/area invariants) |
| `math_truth.py` | SymPy verification for calculus, Taylor series, matrices/eigenvalues, Markov stochasticity, Bayes, and distributions |
| `simulation.py` & `linked_models.py` | Sandboxed NumPy/SymPy numerical solvers (Cash–Karp RK45 ODEs, frequency response, spectral peaks, gradient descent, Markov ensembles) |
| `expr.py` | AST-whitelisted mathematical expression compiler (`compile_expr`, zero `eval()`/`exec()`) |
| `visual_intelligence.py` | Beat-level layout/composition reasoning and semantic narration-to-visual consistency checks |
| `director.py` | Gemini / free-tier provider plan generation + validate/repair loop (`create_composable_plan`, `create_multi_scene_plan`, `create_plan`) |
| `multi_schema.py` & `validate_multi.py` | Second-generation multi-scene primitive schema (`VideoPlan`, `schema_version = "2.0" / "2.1"`) |
| `schema.py` & `validate.py` | Template-based legacy `ShortPlan` schema & static validator |
| `knowledge.py` & `env.py` | `KnowledgeTree` / `LongFormPlan` models and `.env` / environment API key loaders |

# `studio/registry/` — Enforceable Component, Animation & Math Contracts

Machine-readable capability registry governing what visual objects, animation operations, mathematical primitives, and multi-view compositions can be authored and verified.

| File | Role |
|---|---|
| `__init__.py` | Aggregates all registry specs, verifies contracts (`verify_registry_contracts()`), and renders compact prompt summaries (`capabilities_prompt_summary`) |
| `base.py` | Core `ComponentSpec` Pydantic contract model linking schemas, renderer bindings, math groundings, and self-test hooks |
| `visuals.py` | Visual component specifications (`axes`, `function_plot`, `fraction_bar`, `fraction_circle`, `array_grid`, `counting_group`, `equation_balance`, `concept_card`, `mechanical_body`, etc.) |
| `animations.py` | Animation operation specs (`create`, `draw`, `animate_param`, `set_param`, `trace`, `transform`, `morph`, `move`, `scale`, `rotate`, etc.) |
| `math_ops.py` | Symbolic/numerical math operation contracts backed by `math_truth.py` |
| `compositions.py` | Registered multi-panel layout patterns (`physical_system_displacement_graph`, `physical_system_phase_diagram`, `synchronized_time_series`, `parameter_sweep_response`, `state_conservation_view`, `multi_view_dashboard`) |

# Brief: writing V6 capability layers (Math Shorts Studio)

Run all commands from the repo root.

## Read first (in this order)
1. `studio/advanced/capability.py` – the Capability contract, Param helpers, Check helpers (`close`, `all_close`, `holds`), `fmt`.
2. `studio/advanced/visuals.py` – views (PlotView, HeatmapView, MatrixView, TableView, BarsView, NetworkView), elements (Curve, Marker, Segment, Region, Mover, MovingVector, Field) and `Beat(say, show=, step=, animate=(id, f0, f1))`.
3. `studio/engineering_math/linear_algebra.py` – THE reference pattern. Copy its style exactly.
4. `studio/advanced/curriculum.py` – exact topic strings and category keys.
5. The engine modules you will call (listed in your assignment) and their `studio/mathcore/reference/*_ref.py` oracles.

## Hard rules
- **Thin layer.** `compute` only validates/arranges inputs and calls `studio.mathcore` engines. No algorithm may be implemented in a capability module (no loops implementing a method, no hand-rolled solvers). If an engine lacks something, add it to an engine you own (see assignment) WITH a test in that engine's test file, or drop the capability.
- **Independent oracle.** `oracle` must use `studio.mathcore.reference.*`, a closed form, or a direct invariant (residual, normalization, reconstruction) – never the same engine call.
- **No padding.** One capability per genuinely distinct learning objective. Group curriculum topics when they share one objective (e.g. "Precision, recall and F1" + "Confusion matrices"). Do not create near-duplicates to raise counts. Topics you cannot implement honestly: leave uncovered and list them in your report.
- `id` = `em.<category>.<name>` or `ml.<category>.<name>`; `category` = the curriculum category key (e.g. `multivariable_calculus`, `classical_ml`). `topics` must be exact strings from curriculum.py for that domain.
- Bounded params with realistic ranges; ≥3 distinct valid `examples` (all must pass); ≥1 `invalid_examples` that must be rejected (by Param bounds, `cross_check`, or engine `EngineError`).
- Every number shown or spoken must come from evidence/inputs via `fmt(...)` (a traceability check rejects others; small integers 0–12 and numbers literally inside `Step.line` text are allowed). Put any derived display value (e.g. b+δb) into `compute`'s evidence.
- Evidence must be JSON-friendly (dict of numbers/lists/strings; numpy OK; no SymPy objects, no NaN/inf). Keep evidence small (< ~50 KB; subsample states).
- `result_kind`: exact | numerical | sampled | conceptual. Use `conceptual` only for system/architecture lessons, and say so in `limitations`.
- Seeds explicit (a `seed` int param) for any randomness.
- Teaching: hook = a real question; intuition before formalism; `steps` 2–4 lines (`Step(line, say)`; write formulas as `$LaTeX$` so the panel typesets them with KaTeX, plain text otherwise; `x_k` renders as a subscript); 1–3 visuals whose beats ANIMATE computed states where meaningful (Mover / MovingVector frames, HeatmapView/BarsView frames, `animate=(id, 0, n)`); misconception (belief, correction); ≥1 Practice with a computed answer; `application`. Narration ≤ 60 words per beat, ≤ 14 beats per view, card lines ≤ 96 chars. Clearly label simplified educational models.
- Prefer annotations on the graph over text: `Callout(id, target, text_at, text)` points at a computed feature (its number must come from evidence), `Band(id, upper, lower)` shades an error or difference between computed curves. Labelled curves are labelled at their ends automatically; do not add legend text for them.
- Plot ranges must contain what is drawn. Use `padded_range`. Heatmap ≤ 12×12, bars ≤ 16, network ≤ 24 nodes in [-3,3]².
- Module ends with `CAPABILITIES = (...)`. File names are fixed by `studio/advanced/registry.py` MODULES – use exactly the file you were assigned.

## Validation (must be clean before you finish)
```
uv run --frozen python scripts/check_capabilities.py <domain> <id-substring>
```
It must print no `ORACLE FAIL`, `RUN ERR`, `INVALID ACCEPTED` or `BUILD ERR` lines for your capabilities. Also run the unit tests of any engine you edited, and `uv run --frozen python -m compileall -q studio`.

## Final report (keep it SHORT – under 25 lines)
- capability ids → topics covered (one line each)
- curriculum topics in your categories left uncovered, with a one-phrase reason
- engine changes (if any) and test results
- pilot result line count / status

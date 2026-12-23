# Content engine: shots first, videos second

`scripts/build_shot_catalog.py` turns the live capability registry into a publishing backlog:

- `shot_catalog.json`: every distinct shot (one 45–60 s idea). Each shot has a hook, beginning, middle, payoff, angle, capability id and the example input it uses.
- `roadmap.json`: shots grouped into long-form arcs (about 12 shots each, by lane, in prerequisite or grade order), scheduled 5 videos a month. This file is the canonical schedule.

Regenerate after any capability change:

    uv run --frozen python scripts/build_shot_catalog.py               # adults-first plan (default)
    uv run --frozen python scripts/build_shot_catalog.py --workers 4   # parallel renderability check
    uv run --frozen python scripts/build_shot_catalog.py --include-k12 # also plan the parked K-12 lane

For 3,000–5,000+ shot scale: `shot_catalog.json` stays compact (~4.8 MB at 5,000 records, ~0.27 s cold parse, <18 ms deduplication, mtime-cached O(1) `load_shot()` lookups in `studio/advanced/shots.py`). Run `uv run --frozen python scripts/benchmark_shot_scale.py --scale 5000` to measure catalog throughput and memory.

The audience is adults on phones (18+), so K-12 is parked: its capabilities stay in the code and the K-12 studio, but its shots are not scheduled by default.

## Angles

Every angle comes from data the code already holds. The build fails if two shots of one capability share a body (middle and payoff), so no shot is a reskin of another.

| Angle | Source |
|---|---|
| reveal | capability `hook` → `intuition` → `takeaway`; the prerequisite recap is its opening line and the `application` its closing line |
| myth | `misconception` (belief, correction), run against the method's own derivation |
| predict | each `Practice` item (computed answer) |
| regime | an example whose computed outcome category differs (e.g. `status`, `regime`, `stable`); input echoes and formula text never count |
| versus / crossover | curated pairs in the script (head-to-head methods; math inside an AI model) |
| objective | K-12 learning objectives and objective variants (parked lane only) |

Shots flagged `needs_writer` carry draft hooks or payload briefs and need a writer pass before production. Any number in a final hook must come from that shot's computed evidence.

## Current measured supply

Adults-first catalog (with `docs/content/hooks.json` applied by `scripts/build_shot_catalog.py`):
- 622 distinct shots from 176 engineering-math and AI/ML capabilities (`622 / 622` renderable).
- Writer pass complete: `needs_writer: 0`, `writer_authored: 79` (`regime: 26`, `versus: 26`, `crossover: 27`), `derived: 543` (`reveal: 176`, `myth: 176`, `predict: 191`). Every override in `docs/content/hooks.json` passes markup, length, and computed-evidence number-traceability checks inside `build_shot()`.
- 497 shots are scheduled in months 1–8 (`40` full arcs, 5 videos and 59–65 shots a month; `reveal: 141, myth: 141, predict: 156, regime: 20, versus: 15, crossover: 24`).
- The remaining 125 shots sit in `4` unscheduled full arcs (`54` shots: `linear_algebra.4`, `classical_ml.4`, `classical_ml.5`, `applied_ai.4`) and `14` partial arcs (`71` shots).
- Total catalog renderable counts by angle: `reveal: 176/176`, `myth: 176/176`, `predict: 191/191`, `regime: 26/26`, `versus: 26/26`, `crossover: 27/27`.

## Expansion roadmap (multi-month authoring vs. repo cleanup)

Reaching the 36-month target of `2,160` shots (`1,538` gap shots; `308` new capabilities if built purely at 5 shots each) is a multi-month content-authoring program rather than a one-shot repository cleanup. Two levers close the gap:

1. **Deepen existing capabilities (`~528` shots):** add 2 more computed practice questions and 1 more misconception per capability across the 176 existing capabilities. Each new question must test a different skill and each new myth must target a different belief; new numbers on an existing question do not count.
2. **Add new applied engineering capabilities (`~202` capabilities after deepening, ~6/month):** prioritize the 12 applied engineering lanes: circuits, control, vibrations, robotics, structures, heat transfer, communications/DSP, reliability, fluids, design optimization, information theory, numerical simulation.

### Partial-arc closure priorities (`14` partial arcs, `71` shots)

Full arcs require `10–16` shots per lane chunk (so `10` is the minimum to unlock a scheduled video):

| Priority | Partial arcs | Shots | Needed to hit 10 |
|---|---|---|---|
| Near-full (9 shots) | `multivariable_calculus.3`, `numerical_methods.4`, `complex_analysis.2` | 9 each (27) | +1 shot each |
| Mid-full (6–8 shots) | `differential_equations.3` (8), `deep_learning.4` (7), `nlp.2` (7), `vector_calculus.3` (6) | 28 | +2 to +4 shots each |
| Small tails (1–4 shots) | `transforms_signals.4` (4), `linear_algebra.5` (3), `generative_ai.3` (3), `math_inside_ai.3` (3), `classical_ml.6` (1), `unsupervised.3` (1), `applied_ai.5` (1) | 16 | Wait for new lane capabilities or deepen |

Note: `regime` (26), `versus` (26), and `crossover` (27) are intentionally sparse compared to `reveal`/`myth`/`predict` (176–191) because regime shots require distinct categorical outcome flips across verified examples, and versus/crossover shots are curated pairs. Adding new capabilities and distinct categorical regimes naturally expands these angles alongside the 4 unscheduled full arcs (`54` shots) once an additional lane unlocks Month 9+.

## Product decisions

- **K–12 (`studio/education/`):** **Parked / maintenance-only** for the default adults-first (18+) roadmap. Code, loopback studio UI, and QA/release-gate tests stay intact and green; K–12 shots are planned only when explicitly invoked with `--include-k12`. Do not expand K–12 capability count or schedule K–12 shots by default.
- **Frozen-legacy formats (`ShortPlan`, `VideoPlan` 2.0–2.1):** **Read/render-only frozen legacy.** Existing renderers (`scenes/ai_short.py`, `scenes/multi_scene.py`), fixtures in `plans/`, and validation regression tests remain supported for backwards compatibility, but all active development and shot-mode / autonomous workflows target `VideoPlanV3` (`3.0`).

## Building and rendering a shot

Build one verified vertical Short plan (`30–70 s`, targeting `45–60 s`) and render it with HyperFrames:

    uv run --frozen python -m studio.advanced shot gaussian_elimination.regime.1 --output build/regime.json --format shorts_hd --theme dark
    uv run --frozen python -m studio.pipeline --plan build/regime.json --backend hyperframes --format shorts_hd --theme dark

Build every shot scheduled for a roadmap month plus `summary.json`:

    uv run --frozen python -m studio.advanced shots --month 1 --out-dir build/month1 --format shorts_hd --theme dark --workers 4

Every shot renders its computed visual on Frame 0 and passes oracle verification, `capability_evidence` recomputation (`require_claims=True`), narrated-number traceability, and deterministic `verify_plan()` tamper checks.

## Optional writer hook overrides

Place optional manual rewrites in `docs/content/hooks.json` mapping `shot_id -> {"hook": "...", "payoff_line": "..."}`:

- `hook`: plain text without markup (`<`, `>`, `$`, `[m:...]`), up to 45 words and 240 chars.
- `payoff_line`: plain text without markup, under 15 words (up to 14 words) and 160 chars.
- Number traceability is enforced: any override containing numbers outside the shot's computed evidence is rejected.

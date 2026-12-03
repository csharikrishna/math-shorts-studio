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

Run on 2026-12-03 (adults-first):
- 622 distinct shots from 176 engineering-math and AI/ML capabilities (`622 / 622` renderable).
- 497 of them are scheduled in months 1–8 (`497 / 497` renderable across 5 videos and 59–65 shots a month; `reveal: 141, myth: 141, predict: 156, regime: 20, versus: 15, crossover: 24`).
- Total catalog renderable counts by angle: `reveal: 176/176`, `myth: 176/176`, `predict: 191/191`, `regime: 26/26`, `versus: 26/26`, `crossover: 27/27`.
- Reaching 2,160 shots over 36 months needs two levers:
  - deepen every capability with 2 more computed practice questions and 1 more misconception (about 528 shots). Each new question must test a different skill and each new myth must be a different belief; new numbers on an existing question do not count;
  - add about 6 new capabilities a month in 12 applied engineering lanes: circuits, control, vibrations, robotics, structures, heat transfer, communications/DSP, reliability, fluids, design optimization, information theory, numerical simulation.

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

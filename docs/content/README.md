# Content engine: shots first, videos second

`scripts/build_shot_catalog.py` turns the live capability registry into a publishing backlog:

- `shot_catalog.json`: every distinct shot (one 45–60 s idea). Each shot has a hook, beginning, middle, payoff, angle, capability id and the example input it uses.
- `roadmap.json`: shots grouped into long-form arcs (about 12 shots each, by lane, in prerequisite or grade order), scheduled 5 videos a month.

Regenerate after any capability change:

    uv run --frozen python scripts/build_shot_catalog.py

## Angles

Every angle comes from data the code already holds. Nothing is reworded to inflate the count.

| Angle | Source |
|---|---|
| reveal | capability `hook` → `intuition` → `takeaway` |
| myth | `misconception` (belief, correction) |
| predict | each `Practice` item (computed answer) |
| use | `application` |
| regime | an example whose computed outcome category differs (e.g. `status`, `regime`, `stable`); input echoes and formula text never count |
| bridge | each prerequisite link |
| versus / crossover | curated pairs in the script (head-to-head methods; math inside an AI model) |
| objective | K-12 learning objectives and objective variants |

Shots flagged `needs_writer` carry draft hooks and need a writer pass before production. Any number in a final hook must come from that shot's computed evidence.

## Current measured supply

Run on 2026-12-03:
- 963 distinct shots from 196 teachable units.
- 822 of them are scheduled in months 1–14 (5 videos and 53–64 shots a month).
- The 2,160-shot, 36-month target needs about 7 new capabilities a month.

The full strategy (angles, month 1 in full, the 36-month roadmap, the production workflow and the risks) lives in the team's strategy doc. The JSON files here are the source of truth for schedules.

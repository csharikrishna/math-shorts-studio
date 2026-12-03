# Content engine: shots first, videos second

`scripts/build_shot_catalog.py` turns the live capability registry into a publishing backlog:

- `shot_catalog.json`: every distinct shot (one 45–60 s idea). Each shot has a hook, beginning, middle, payoff, angle, capability id and the example input it uses.
- `roadmap.json`: shots grouped into long-form arcs (about 12 shots each, by lane, in prerequisite or grade order), scheduled 5 videos a month. This file is the canonical schedule.

Regenerate after any capability change:

    uv run --frozen python scripts/build_shot_catalog.py

## Angles

Every angle comes from data the code already holds. The build fails if two shots of one capability share a body (middle and payoff), so no shot is a reskin of another.

| Angle | Source |
|---|---|
| reveal | capability `hook` → `intuition` → `takeaway`; the prerequisite recap is its opening line and the `application` its closing line |
| myth | `misconception` (belief, correction), run against the method's own derivation |
| predict | each `Practice` item (computed answer) |
| regime | an example whose computed outcome category differs (e.g. `status`, `regime`, `stable`); input echoes and formula text never count |
| versus / crossover | curated pairs in the script (head-to-head methods; math inside an AI model) |
| objective | K-12 learning objectives and objective variants |

Shots flagged `needs_writer` carry draft hooks or payload briefs and need a writer pass before production. Any number in a final hook must come from that shot's computed evidence.

## Current measured supply

Run on 2026-12-03:
- 662 distinct shots from 196 teachable units.
- 562 of them are scheduled in months 1–9 (5 videos and 59–65 shots a month).
- Reaching 2,160 shots over 36 months needs two levers:
  - deepen every lesson with 2 more computed practice questions and 1 more misconception (about 588 shots). Each new question must test a different skill and each new myth must be a different belief; new numbers on an existing question do not count;
  - add about 6 new capabilities a month.

## Not yet producible

The planner renders only the reveal story as a Short today. The other angles, and K-12 shots under 90 s, need an angle-aware shot mode in the planner first.

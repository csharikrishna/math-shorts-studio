# V4.5 — Visual lesson integrity

Baseline: c64ca7da4d87ba10cb8bbb7f599f4c8b1e54d6b7

## Changes
- Use actual AnimationEvent.anchor_mark instead of ignored bookmark/t fields; synchronize counting, subdivision and secant sweeps.
- Preserve mathematical visuals in worked solutions, second examples and practice answers. Replay verified examples using their own parameters and namespace object references.
- Preserve valid point sweep keyframes through repair.
- Fix trigonometric angle arc and illustrate a half-size similar triangle.
- Reject unsupported triangle/circle/etc. area/perimeter requests instead of producing a rectangle lesson; rectangle area/perimeter remains supported.
- Guard numerical/math-token sequence and bookmark order during optional narration polishing. This is a conservative check, not proof of semantic equivalence.
- Improve browser concept-card layout using measured text width and explicit fit errors rather than silent truncation.
- Longer grade-based practice pauses; propagate requested duration and apply strict pacing/motion checks on the HyperFrames K–12 path.
- Do not report unexecuted secondary capabilities as completed coverage.

## Merge gate — pending local execution

GitHub source updates and source inspection were performed. A local git clone failed because DNS/network access is unavailable here. The changed files and test suite have not been executed together, and no updated videos have been rendered. Treat this PR as a candidate, not a release.

From the feature branch:
```sh
git diff --check origin/main...HEAD
uv run python -m compileall -q studio tests
uv run python -m unittest discover -s tests -p "test_v45_k12.py"
uv run python -m unittest discover -s tests
```

Run the repository's standard test command too if different. Inspect failures, repair causes, and rerun. In particular inspect actual scene-state validation after repair, replayed claim references, anchor timing, browser typography in split panels, and duration overshoot. Do not bypass strict QA to gain approval.

## Render acceptance
Re-render the seven V4.4 lessons at the same seeds, settings and aspect ratios, but use the supported rectangle-only request for the Class 7 lesson. Confirm the mixed rectangle/triangle request explicitly rejects. Test two further seeds for fractions, trigonometry and calculus. Inspect practice answer reveals, second examples, moving secant and point, mathematical angle arc and similarity line. Verify exact caption and media coverage, card bounds, configured thinking time, strict duration policy, and manifest/review consistency. If added teaching content exceeds the target, revise instructional pacing rather than weaken QA.

Record actual tests, render logs, approved scripts where available, generated plans, captions, QA reports and manifest hashes. No full curriculum, learner effectiveness, multi-capability execution or complete semantic verification claim is made.

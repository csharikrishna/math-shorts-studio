# V4.7 — Semantic teaching timelines: acceptance

Base: e09894c173adb8166524fe3a8bf69fdb1695c213 (merged V4.6).

## Motivation

V4.6's actual Class 8 compound render said "Land on 2" at approximately 15.74 s while its number-line marker was at 0. The correct expression was -3 + 5 = 2. The earlier compiler used a default sweep duration based on the remaining scene, rather than the spoken result. The algebra scene also failed to progressively display the transformations it described.

## Changes

- Explicit start and result speech bookmarks and expected mathematical endpoints in dynamic teaching events. Preflight rejects incomplete, unordered or contradictory contracts. Compilation uses aligned speech marks and reaches the result slightly early; no scene-duration fallback for declared contracts.
- Exact Fraction-based linear equation states, including negative coefficients/constants and rational roots. Progressive balance displays the applied operation and resulting sides.
- Contracted counting, number-line motion, fraction subdivision/accumulation, decimal grid fill and secant motion. Fraction bars can represent multiple wholes; decimal grid addition remains restricted to one whole.
- Semantic observations taken from SVG geometry, counts, fills and text at the actual capture-frame deadline. Capture cannot batch-skip these frames. Required QA category checks schedule identity, observation coverage, timing and state. Missing or conflicting evidence blocks approval for contracted animations.
- New semantic_schedule.json and semantic_evidence.json, included in workspace outputs and manifest verification.
- Optional free Gemini director selects bounded opening, sequence and practice choices actually applied to the verified plan. Deterministic fallback, provider decision and provenance recorded. No unverified provider-authored mathematical prose. Compound lessons receive explicit shared-concept transitions, or an honest separate-objective transition.

## Author verification

Remote branch edits and source inspection; extracted generated runtime JavaScript syntax checked in V8. Isolated exact linear transition module copied and verified against Git blob 5be27683dc0b8b8918902eb3626709b2690c4346: exhaustive coefficients -3 through 3, 2,058 unique equations preserved solution at each step and 343 nonunique equations rejected. Full checkout unavailable in author environment (GitHub hostname resolution); integration suite, real Chromium, Kokoro, MP4 rendering and live Gemini remain pending. Do not interpret new test files as passing tests.

## Independent local test gate

Use clean checkout and new build/output directories. Do not change main until user approves.

```powershell
git fetch origin
git switch --track origin/feature/v4.7-semantic-teaching-timeline
uv run python -m compileall -q studio tests
uv run python -m unittest discover -s tests -p "test_v47_semantic_timeline.py" -v
$env:STUDIO_RUN_BROWSER_TESTS="1"
uv run python -m unittest discover -s tests -p "test_v47_browser_semantic.py" -v
uv run python -m unittest discover -s tests
git diff --check origin/main...HEAD
```

If branch already exists locally, switch to it and fast-forward instead. Browser regression uses estimated preview speech timing, actual Chromium DOM, no audio/MP4 encoding; production renders must follow. Fix all failures on PR branch; preserve existing V4.6 regression tests and QA duration tolerance.

## Acceptance matrix

1. Re-render seven V4.6 baseline lessons and three compound lessons (fraction equivalence/addition, decimal/ratio, integer/algebra). Re-render six V4.6 seed variations for full parity. Use original requests/seeds/format where available, a clean source revision and fresh outputs.
2. Generate held-out subtraction, improper-fraction sum (within supported bounds), decimal addition, negative-coefficient/rational-root algebra via parameterized engine tests. Include different seeds and difficulty levels. Record unsupported inputs rather than silently changing the requested mathematics.
3. For every contracted animation, inspect the actual decoded MP4 frame at the deadline and surrounding frames against spoken narration and captions. Specifically reproduce -3 + 5 = 2 and verify arrival before "Land on 2"; verify successive equal equations for 3x + 6 = x + 20. Test fraction fill and grid counts, and secant final finite approximation versus exact tangent limit.
4. Deliberately perturb observed number-line marker, fraction count, equation side, frame index, remove/duplicate evidence, remove/misorder bookmarks. Verify semantic QA blocks publication, not merely report a warning. Verify frozen plan/schedule/evidence hashes and provenance. Test actual capture with static skipping.
5. Exercise real free Gemini director with allowed choices; confirm compiled scene sequence or framing actually changes and records model/usage. Also test offline failure and deterministic fallback. Do not add paid dependencies or require a provider.
6. Review portrait/landscape, light/dark, caption readability, practice pause, audio peaks, FPS, stream duration and rendering performance against V4.6. Investigate duration overshoots, not padding or bypassing QA. Confirm reviewed draft immutability, restart/recovery, cancellation and workspace download bundles remain functional.

Return V4_7_K12_samples_bundle.zip with MP4s, plans, reviewed drafts, instructional plans, CaptionIR, semantic schedule/evidence, QA reports, manifests, benchmark and test results, exact validated commit and known defects.

## Scope limits

This is a bounded teaching-state mechanism for specified component types, not comprehensive curriculum expansion or unrestricted AI pedagogy. DOM capture-frame evidence is not independent pixel recognition or phoneme-level alignment, and it does not prove every narration claim or student learning. Existing noncontracted components and other renderer paths do not automatically gain semantic verification. No production-ready claim until independent tests and real rendered output are audited.

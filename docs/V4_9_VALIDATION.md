# V4.9 — Compositional teaching engine acceptance

Base: V4.8 acceptance commit 67a8c58f4d0a91ebb61d455217180d3e660ce480.
Stacked development: do not merge to V4.8 or main until earlier PRs have independently been accepted and merged; retarget this PR after V4.8 lands. Preserve the V4.8 release provenance gate.

## Implemented scope

- Reusable world-space rectangle sets with typed sweep states, bounded geometry, axes ownership, SVG rendering, capture-time rectangle count/position/dimension observations, and preflight validation of declared midpoint-function geometry. The integral planner builds four then eight midpoint rectangles with separate spoken deadlines.
- Coordinate slope uses the existing reusable point and line primitives: two endpoints, a connecting segment, and separately contracted horizontal and vertical legs. Zero rise avoids a degenerate line; negative displacements retain their sign. All positions use a shared axes coordinate space.
- Reusable chart keyframes carry optional selected-bar indices and a numeric reference guide with a label. Statistics uses stable adjacent swaps, verifies the sorted state, highlights the median position(s), and draws a mean reference line. Exact nonterminating means remain fractions in instructional text.
- QA always exposes semantic_state_alignment; zero contracted endpoints are not evaluated, not implicitly passed. A K12 plan with zero endpoints cannot score above 90. This is a conservative coverage indicator, not a measurement of every educational claim or a new universal publication blocker for static scenes.
- Existing V4.8 contracts and components remain supported. No paid providers or new dependencies.

## Verified in author environment

- Direct Git checkout remains unavailable (github.com DNS failure).
- Executed isolated checks against Git-blob-matched visual_progressions.py (ab7ab9c333785af90ac08e31c22375cd322bd57c): 87,376 sorting input cases, 1,024 midpoint-rectangle geometry cases, and 64 median-index cases passed. These verify multiset conservation, adjacent swaps, order, interval coverage, widths, signed midpoint heights and middle positions.
- Extracted runtime JS from blob 75bd4a0e53a3faa6b76e09cd2b9dc3086d7fac7d passed V8 syntax checking with a placeholder payload and audit snippet omitted. This is not a browser execution.
- Added integration, fault-injection and opt-in real Chromium tests. These have not been executed in the complete repository here.

## Required local validation

```powershell
git fetch origin
git switch feature/v4.9-compositional-teaching-engine
git pull --ff-only
uv run python -m compileall -q studio tests
uv run python -m unittest discover -s tests -p "test_v49_compositional_teaching.py" -v
$env:STUDIO_RUN_BROWSER_TESTS="1"
uv run python -W default::ResourceWarning -m unittest discover -s tests -v
git diff --check origin/feature/v4.8-adaptive-visual-teaching...HEAD
```

If the local branch does not exist, use git switch --track origin/feature/v4.9-compositional-teaching-engine. Preserve local work. Fix confirmed failures without relaxing assertions.

## Production acceptance

1. Run all prior V4.8 cases and compare against matching baseline seeds. Regenerate rather than reuse cached renders for the acceptance matrix.
2. Force x^2 on [0,2] and [0.5,1.5], then linear curves and appropriate grade-level inputs. Inspect actual frames at four and eight rectangle checkpoints; verify widths, signed heights, count and shared axes. The exact answer must remain 8/3 and 13/12 respectively, not the midpoint approximations. Explicitly inspect curves that are exact under the midpoint rule.
3. Render positive, negative and zero slope, including negative run where supported; verify points, run, rise, labels, exact slope, and zero-rise handling. Check all four quadrants, light/dark, portrait and widescreen.
4. Render unsorted, sorted, duplicate, odd/even-length data. At each sorting state verify the multiset is conserved, median positions are correct, and the guide matches mean. Include nonterminating means with exact fractional labels. Inspect decoded frames, not just schedules.
5. Mutate a world-space midpoint height before compilation and a rendered rectangle count/height/width, slope endpoint, chart highlighted position, and mean guide height/text during capture. Ensure the relevant verifier fails. Preserve all existing semantic evidence checks.
6. Verify QA explicitly reports zero semantic coverage and does not award a perfect score to such a K12 plan. Confirm static uncontracted scenes are not falsely labeled verified.
7. Recheck duration/pacing, narration, audio, captions, frame timing, safe areas, compound namespace, long lessons, resource cleanup and Windows peak memory/VRAM. Test free Gemini when available; no paid APIs.
8. Commit all code before running final acceptance; record clean working tree and exact Git SHA in every export manifest. Store raw test logs, render configuration, baseline comparisons, resource measurements, representative decoded frames and semantic evidence. Do not claim current-revision acceptance using dirty or cached artifacts.

Deliver V4_9_K12_samples_bundle.zip and docs/V4_9_FINAL_ACCEPTANCE.md. No merge or readiness declaration before these gates pass.

## Limitations

The implementation covers discrete instructional state changes rather than general constraint-solved animation, and only the HyperFrames path is extended here. Chart selection and mean guides do not yet animate redistribution of mass. Semantic contracts check declared DOM geometry and labels, not independent pixel recognition, continuous trajectory accuracy, or exhaustive pedagogical quality. Preview speech and real Kokoro timing can differ. Full regression, browser and video validation remain pending.

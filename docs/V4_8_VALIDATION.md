# V4.8 — Adaptive visual teaching acceptance

Base: c02fb7f399323296aa57fed967b66ff1a092d458 (validated V4.7).
This is a stacked development branch until PR #3 is merged. Do not merge V4.8 into the V4.7 feature branch; merge PR #3 first, retarget V4.8 to main, and verify its diff and acceptance again.

## Scope

- Content-aware two-panel allocation using visual requirements and aspect ratio; axes-bound children keep their owner's coordinate space. Ambiguous or persistent layouts retain the existing layout path.
- Larger counting and grid objects, measured mathematical labels, and practice cards without redundant choice numbering.
- Exact sharing progression conserves the total at every step, including remainders. Progressive rectangular arrays cover multiplication, factor illustrations and rectangle area. Addition counts start at the declared initial quantity.
- Percentage answers retain exact values. A hundred-cell representation is used only when the number of filled cells is integral; otherwise use an exact fraction bar and explanation. No rounded whole-cell equality.
- Progressive powers chart and explicit bar-height/value observations extend semantic contracts beyond the earlier component set.
- Bounded instructional director can change the spoken hint strategy; effective actions are recorded. No arbitrary provider-generated equations or paid dependencies.
- Chromium startup/cleanup and FFmpeg process cleanup: eliminate undrained Chromium pipes, reap processes and close owned streams. Investigate process descendants on the target OS before claiming leak-free behavior.

## Author checks

The Git-blob-matched visual_progressions.py (b09c6eb38c0bae9958da3c8064a113e3d991f8aa) passed 1,830 sharing cases, 20,300 percentage cases, and 1,230 valid rectangular-array cases; oversized array inputs were also rejected. Extracted runtime JavaScript passed V8 syntax checking. Full repository checkout still fails DNS resolution in the author environment. New integration tests are written, not executed there; browser rendering, live provider, and MP4 acceptance are pending.

## Local merge gate

```powershell
git fetch origin
git switch --track origin/feature/v4.8-adaptive-visual-teaching
uv run python -m compileall -q studio tests
uv run python -m unittest discover -s tests -p "test_v48_visual_teaching.py" -v
$env:STUDIO_RUN_BROWSER_TESTS="1"
uv run python -m unittest discover -s tests -v
git diff --check origin/feature/v4.7-semantic-teaching-timeline...HEAD
```

If the branch exists locally, switch and fast-forward instead. After merging PR #3 and retargeting this PR, compare against origin/main instead. Repair confirmed defects on the V4.8 branch; preserve semantic gates and previous regressions. Run real Chromium tests with ResourceWarning reporting and inspect browser/encoder process cleanup on success, startup failure and cancellation.

## Production acceptance

1. Reproduce V4.7's baseline lessons and compound lessons with the same requests/seeds, and all prior seed variations for parity. Compare actual portrait and landscape visuals, light/dark themes, narration, captions, frame timing, and QA.
2. Render multiplication arrays, division sharing with remainder, factors, rectangle area, percentages and powers. Include new seeds/difficulty levels, both aspect ratios and long text cards. Verify every newly contracted endpoint using actual decoded frames, not just schedule files.
3. Direct parameterized regression: 14 items among 4 groups gives 3 each and 2 left, 1/8 equals 12.5%, 1/3 equals (100/3)%, 3x4 array gives 12. Verify fraction bars and grids agree, no false equality or out-of-panel clipping. Test 100-cell and 400-cell limits, invalid arrays and unsupported requests.
4. Perturb a bar height/value, sharing count, array filled count and percentage representation. Semantic evidence must reject contradictions. Preserve V4.7 checkpoint integrity and prior timing checks.
5. Test free Gemini's standard, hint-first and retrieval choices. Verify actual narration and provenance; younger students cannot be assigned retrieval without a spoken hint. Offline fallback remains deterministic.
6. Verify immutable draft hashes, export artifacts, cancellation, retry, bounded jobs, and manifest consistency. Benchmark render time, memory, resource cleanup and all audio/video quality gates.
7. Package V4_8_K12_samples_bundle.zip with videos, exact revision, plans, reviewed drafts, CaptionIR, semantic schedules/evidence, QA, manifests, performance and test reports. Include representative decoded frames and all known limitations.

## Limits

The layout solver covers independent two-panel scenes, not arbitrary visual graphs. Mathematical progression adds depth to existing capabilities rather than complete new curriculum coverage. Semantic checks verify contracted DOM states, not independent pixel recognition or every pedagogical claim. The director remains bounded and does not generate arbitrary lessons. No measured visual improvement or performance gain is claimed before rendered acceptance. Do not mark ready until full integration and video tests pass.

## Exact-answer follow-up

Definite integrals now preserve the symbolic result independently of the legacy rounded rendering field. For example, x^2 from 0 to 2 is exactly 8/3, not 2.6667. Midpoint sums are explicitly described as approximations; the correct answer, claim statement, visual card, narration and topic-specific practice choices use the exact value. Added regression coverage for nine generated integral families/bounds and decimal bounds. Full repository tests and rendered acceptance are still required.

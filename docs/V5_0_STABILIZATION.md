# V5.0 stabilization checklist

Scope: maintain existing functionality; no new capabilities, paid dependencies or speculative abstractions.

## Maintenance changes

- Separate workspace markup, styles and behavior; serve only known assets with a restrictive content policy.
- Validate browser resource hosts and frame batch responses.
- Preserve corrupt job indexes and recover interrupted workers without publishing incomplete output.
- Probe archived MP4s and bind rendering workload evidence to unique verified artifacts.
- Preserve previous acceptance reports as historical evidence, not certification of this revision.

## Release verification

Run from a clean checkout:

```powershell
uv sync --frozen --extra kokoro
uv run --frozen python -m compileall -q studio tests
uv run --frozen python -m unittest discover -s tests -p "test_v5_stabilization.py" -v
$env:STUDIO_RUN_BROWSER_TESTS="1"
uv run --frozen python -W default::ResourceWarning -m unittest discover -s tests -v
git diff --check
```

Check packaged wheel includes workspace_ui HTML/CSS/JS. Test workspace at desktop, tablet and narrow viewport widths; exercise keyboard navigation, exact input, preview invalidation, render, playback, cancellation and retry. Check browser console and content policy violations. Test disk errors, corrupted state, restart recovery, malformed requests, queue saturation and process cleanup.

Render all existing acceptance examples from the final clean revision, including both HD orientations and themes. Inspect actual video, captions, semantic endpoints and narration. Compare performance with the last accepted revision using matched settings. Do not lower QA thresholds to pass.

## Dead code and organization

Inventory tracked files and imports, entry points, dynamic registrations, render dispatch, assets, tests and documentation. Use static analysis as a candidate generator, not proof of non-use. Delete only when all callers and supported workflows are accounted for. Do not remove compatibility paths or alternative backends without explicit scope approval. Keep historical evidence distinct from current instructions. Avoid cosmetic repository-wide churn.

## Acceptance

Require zero known critical defects, no mandatory skipped tests, genuine media-backed render records and independent teaching reviews at least 8.5/10 for both generalization and direction. The executable gate's minimum ten HD jobs is a pilot evidence threshold; the original sustained workload target remains 100 consecutive genuine render jobs with at least 99% success. Record process-tree and system memory separately. Actual CUDA TTS remains optional and must not be reported as tested unless exercised.

Regenerate the evidence bundle and acceptance report for the final code SHA. Keep PR #6 draft until validation passes and stacked ancestry is reconciled. No claim of defect-free operation or exhaustive dead-code removal is justified by static inspection alone.

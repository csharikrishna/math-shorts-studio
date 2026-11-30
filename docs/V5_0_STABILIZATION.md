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

## Release-closure changes after the 98/100 workload

The reported broken pipe failures establish that FFmpeg stopped accepting frames; they do not establish a driver or GPU exhaustion root cause. The capture loop now retains an exit code, frame index and bounded stderr tail. Assembly stages output privately, retries an encoder failure at most once, recycles the warm browser and switches NVENC to CPU encoding for that retry. Known disk/permission/configuration errors, cancellation and invalid scene state are not retried. First-attempt and recovered outcomes are saved in encoder_attempts.json and successful manifests record the actual encoder and attempt count. A new FFmpeg process already runs per video, and the optional warm browser already rotates after eight leases; an unconditional cooldown is not added without measured evidence.

Workspace controls are full-width where text previously clipped. Exact-input forms expose the existing one-to-three objective contract. Live capture progress uses submitted frame counts and a capture-only time estimate; audio, compilation, finalization, retry and QA are labeled stages with no fabricated percentages. The existing QA JSON and SRT/VTT files are available to completed local jobs through bounded, allowlisted endpoints.

### Existing CLI compatibility

The apparent legacy files are not all dead: studio/pipeline.py dispatches saved V2 and V3 plans; studio/ai/director.py imports validate.py, validate_v2.py and validate_v3.py; studio/longform.py depends on V3 validation; the ManimGX backend uses the V3 scene path. The scenes/ and plans/ directories include executable examples referenced by the CLI documentation. Keep these paths until a separately approved compatibility deprecation includes usage evidence, migrations and regression coverage. Do not archive working modules solely because their names contain older version numbers.

### CUDA validation and capture performance

Keep the committed CPU-compatible lockfile intact. Use a disposable, separately resolved environment with a CUDA-enabled PyTorch wheel compatible with the installed Python, GPU architecture and NVIDIA driver. Record the exact wheel, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0), compute capability, and an actual CUDA tensor operation. Run Kokoro CPU/CUDA with identical text and voice, separately recording cold initialization, uncached synthesis, cache hits, peak process/system memory, VRAM and output audio checks. Do not change the production lockfile or assert CUDA availability based on nvidia-smi alone. The current CPU-only run is a supported fallback.

The deterministic CDP step-batch path already avoids unchanged screenshots and batches static-frame writes. Do not replace it with asynchronous screencast/shared-memory capture without a measured prototype proving exact frame order, no dropped frames, equivalent decoded geometry, caption timing and semantic evidence on both orientations and the target hardware. This is not a release prerequisite.

### CI and closure

The Windows verification workflow runs locked install, compilation, full browser-enabled unittest suite and wheel asset inspection. It is not a substitute for real GTX 1650/NVENC/CUDA testing. Confirm CI actually completes; do not infer success from workflow creation.

On the final clean revision, run the new recovery tests, exercise compound exact inputs and completed artifact access in Chromium, then rerun the full suite, 14 HD acceptance videos and 100 genuine rendering jobs. Report first-attempt successes separately from recovered successes; require at least 99% end-to-end success without relabeling old artifacts. Preserve failed-attempt diagnostics. Reconcile stacked PRs and keep PR #6 draft until the remaining evidence is complete.

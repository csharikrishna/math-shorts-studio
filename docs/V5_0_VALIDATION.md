# V5.0 production studio — validation and handover

Status: implemented development branch, NOT production-certified. Stacked on V4.9. Do not merge before V4.9 acceptance and this branch's independent acceptance.

## Product and teaching direction

- Explicit capability identifiers and strict teacher-supplied problem values for 20 capability contracts. Bounds intentionally narrower than the standalone arithmetic engine. No arbitrary expression execution or silent substitution.
- Explicit assessment variants: area/perimeter; median/mean/range; sine/cosine/tangent. Independent practice, exact math, compound goal and format preservation, teacher-controlled support and offline deterministic fallback.
- Semantic evidence scope and coverage-aware QA; cancellation/publication locking, active duplicate suppression, provenance fingerprint includes untracked files.
- Release gate: two independent reviewers each score both generalization and direction >=8.5/10, all 20 exact-input capabilities and all variants rendered, clean commit evidence, full regression logs, 100+ measured consecutive jobs and >=99% success. The gate checks evidence consistency, not reviewer authenticity or every pixel.

## Performance changes and configuration

- Kokoro: explicit auto CUDA selection when PyTorch reports availability; one language/device pipeline cached; CUDA RuntimeError/OSError retries the entire segment on CPU. Cache schema v5. No guaranteed VRAM or speed improvement without measurements.
- STUDIO_KOKORO_DEVICE=cpu forces CPU; auto (default) and cuda try available CUDA. Restart process to retry a device after failure. GPU-capable PyTorch build required.
- STUDIO_CHROME_GPU=auto (default: GPU attempt on Windows, software on other platforms); gpu attempts GPU on any platform; cpu forces software. Failed GPU startup retries once in a fresh profile. A successful startup does not prove hardware compositing; inspect Chromium system information.
- STUDIO_CHROME_WARM=1 enables experimental warm reuse: at most one active lease, new isolated browser context per job, restart after eight jobs, retire on failure, explicit close_warm_browser() and exit cleanup. Default off until resource, privacy and capture parity are validated.
- Existing static screenshot reuse preserved, including forced screenshots on semantic checkpoints and countdown updates. Transform signature fixed; no stale frame for scale/translate. Existing JPEG image2pipe remains (FFmpeg still decodes each repeated frame).
- 720p/30 FPS fast drafts and 1080p/60 FPS production selectable in workspace. Final timing compiler still waits for real aligned audio; font/KaTeX staging overlaps audio preparation.
- NVENC probe retained. HyperFrames full-master defaults p1/CQ26 for fast drafts and p2/CQ22 for HD; STUDIO_NVENC_PRESET=p1..p7 and STUDIO_HF_NVENC_CQ=0..51 override. These are provisional quality/speed settings, not measured optimal GTX 1650 values. Existing CPU encoder fallback on failed probe. Single-pass JPEG pipe preserved.
- Telemetry records audio/asset preparation, compilation, encoder flags, frame count and FPS. External process-tree RAM and GPU measurements are required separately.

## Presentation

- Display-only math symbols in concept cards; stacked simple fractional answer rows. Original calculation strings, claims and semantic attributes remain intact.
- Shared axis arrowheads, endpoint coordinate badges, dashed directional run and solid rise, bounded integral area gradient, stronger rectangle fills, moving adjacent bars with data-value conservation, mean guide pill, median outlines, progressive spoken-bookmark card steps and active highlighting. No arbitrary CSS animation clock.
- Caption-band scrim and increased portrait separation inside existing stage safe zones. Shorter repeated calculus/statistics/slope narration with semantic anchors preserved.
- Still requires decoded-frame inspection and tests for overlapping point badges, fraction line wrapping, bar crossing, and card deadlines. No blanket assertion of zero clipping or improved pacing. Avoid expensive glow/shadows unless measurement supports them.

## Mandatory validation

Run from a clean checkout after reconciling latest V4.9:
```powershell
git fetch origin
git switch feature/v5.0-production-teaching-studio
git pull --ff-only
uv run python -m compileall -q studio tests
uv run python -m unittest discover -s tests -p "test_v5*.py" -v
$env:STUDIO_RUN_BROWSER_TESTS="1"
uv run python -W default::ResourceWarning -m unittest discover -s tests -v
git diff --check
```
Record all failing and skipped tests. Fix root causes; never relax semantic or pacing gates for convenience. Compare matching V4.9 seeds, format, voice, settings, cache status and code revision. V4.9 report records 177 tests passing but 8 of 12 rendered samples not publication-approved (pacing and/or portrait harness). Reproduce these cases first.

Benchmark same requests with cold and warm TTS cache, CPU versus CUDA, CPU versus GPU Chromium, warm versus cold browser, 30 versus 60 FPS, NVENC versus CPU. Measure end-to-end, audio, compilation, capture/encode, system/process-tree peak RSS, peak VRAM, disk usage, output size and quality. Use repeated runs (at least 3 per configuration where practical), report medians and p95 with sample count. Do not compare cached and uncached timings as if equivalent. Verify CUDA OOM fallback, GPU startup failure, cancelled queued/running jobs, worker saturation, browser context isolation, process cleanup, crash recovery, NVENC unavailable, invalid input, no-network provider fallback, both themes and both orientations. Check actual MP4s, captions, all semantic endpoint frames, mid-swap frames, progressive card states, signed slope and integral geometry, and exact fractional labels. Ensure current render signature changes for every animated transition and remains stable on true holds.

Target: 100 consecutive valid generation jobs, >=99% success, no known critical defects, no mandatory skipped gates, reliable operation on 16GB/GTX 1650. Benchmark thresholds are release targets, not claims of achieved performance.

## Release deliverables

Produce V5_0_K12_samples_bundle.zip and docs/V5_0_FINAL_ACCEPTANCE.md. Follow studio/education/release_gate.py for exact ZIP member paths (manifests/<id>.manifest.json, videos/<id>.mp4, artifacts/<id>/..., tests/full_suite.log, release_evidence.json). Preserve raw test logs, measured process-tree memory/VRAM, benchmark configurations, independent reviewer rubrics and reasons, representative decoded PNG frames, exact module inputs, actual video and evidence hashes. Include at least one compound render and both HD orientations and themes. Include all 20 exact-input capabilities and all supported variants. Run:
```powershell
uv run python -m studio.education.release_gate V5_0_K12_samples_bundle.zip --commit <evaluated-clean-40-hex-commit>
```
Review scores are not to be invented or inferred from automated QA. Release is blocked until both independent dimensions >=8.5, full regressions, real render checks, workload and evidence checks pass. No automatic merge. No paid dependencies.

## Author-side limits

Direct checkout was attempted and failed (github.com DNS). JavaScript template syntax checks were performed; full Python suite, Chromium, CUDA, NVENC and MP4 validation were not executed here. The V4.9 branch advanced concurrently; preserve its acceptance fixes and report, and reconcile the stacked ancestry before merge. The production release gate and performance improvements require independent execution on the target system.

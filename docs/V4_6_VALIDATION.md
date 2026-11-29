# V4.6 — Reviewed lesson production (candidate)

## Scope and rationale

The V4.5 bundle contains thirteen complete renders, each with a deterministic instructional plan. The seven baseline lessons and six seed variants show improved worked/practice visuals, but seed variation is not unseen-topic generalization. The reports were short score summaries. The previous studio also regenerated a lesson on submission, potentially changing the teacher-reviewed examples and ignoring the selected seed.

V4.6 makes the reviewed lesson, not a topic string, the unit of production. The local studio supports one to three explicitly selected, distinct existing learning objectives with at least 90 seconds per objective, at most 510 seconds total, and strict grade-band checks. Each module retains its own worked example, practice problem, curriculum reference, seed, and scene IDs. Multi-module compilation is restricted to independent, scene-local objects. Cross-module mathematical continuity, arbitrary prompt-to-lesson generation, exact user-specified problem solving, comprehensive curriculum coverage, custom notes and non-English delivery are not implemented by this PR.

Optional Gemini narration polishing remains available; the unused director request is removed because its proposals were discarded. No paid provider or new external service is required. Reviewed workspace rendering uses local Kokoro without silently falling back to a network TTS service.

## Local workspace

Start the existing studio entry point and use its loopback URL (127.0.0.1, not a publicly exposed server). Enter one supported objective per line, select the grade, duration, theme and seed, preview the resulting modules and storyboard, and render the reviewed draft. Changing inputs invalidates the current preview.

- POST /api/generate accepts the existing lesson request fields plus optional topics (list of strings) and seed (integer).
- It returns a content-addressed draft_id, the frozen plan, plan hash, preflight evidence and the modules.
- POST /api/jobs now requires exactly {"draft_id": "..."}; clients that previously passed a lesson request must preview first.
- GET /api/jobs lists status, seed and frozen plan hash. POST /api/jobs/<id>/cancel requests cooperative cancellation. POST /api/jobs/<id>/retry creates a new job using the saved draft.
- One renderer, at most three active jobs and one preview at a time. Restarted in-flight jobs become interrupted_recoverable; retry starts a new render, not a frame-level resume.
- Drafts and the job index live under build/. Source revision or tracked working-tree changes invalidate old drafts. Do not run multiple studio server processes against the same storage.
- Completed reviewed productions include the MP4, manifest, reviewed_lesson.json, plan.json, instructional_plan.json, CaptionIR, REVIEW.md, REVIEW.json, and available SRT/VTT. The studio releases jobs only after checking the output and evidence hashes.
- The library distinguishes completed production from QA approval. Playback is loopback-only and uses bounded range requests. Older outputs can remain visible without the new playback endpoint.

## Required acceptance before merging

From a fresh local checkout of this PR:

    uv run python -m compileall -q studio tests
    uv run python -m unittest discover -s tests -p "test_v46_workspace.py"
    uv run python -m unittest discover -s tests
    git diff --check origin/main...HEAD

The six isolated storage/arithmetic tests passed in the assistant environment. The full repository suite, new integration tests, provider behavior, local UI and GPU renders have not yet been executed there: GitHub hostname resolution prevented a local clone. This is a draft implementation, not a certified release.

1. Re-render the same seven V4.5 benchmark lessons using their existing settings and seeds. Compare actual frames, narration, captions, timing and mathematical results. Include the six variant seeds where resources permit.
2. Through the actual workspace, preview and render Class 5: Equivalent fractions + Adding fractions with different denominators (three minutes; curriculum neutral; seed 71). Both objectives must be visible and independently exercised. Repeat with Class 7 decimal addition + ratios/percentages, and Class 8 integer number line + linear equations. Confirm global scene/object ID uniqueness and no lost module references.
3. Generate two different seeds and inspect their examples, then render only one saved draft. The rendered plan hash, reviewed_lesson hash, examples, seed and narration must match that draft. Editing controls must invalidate the preview. Test deterministic and optional Gemini polishing separately.
4. Cancel a queued job, cancel an active render, restart the studio during an active job, retry the recovered job and check that no cancelled/failed output is released. Exercise a full queue, an invalid draft ID, a tampered draft, an expired source revision, and invalid/cross-origin requests.
5. Test browser playback seeking, portrait and landscape scaling, integer number-line ticks, small fraction subdivisions and long cards. Confirm no raw user/provider strings become executable HTML or JavaScript.
6. Test unsupported operations and grade mismatch: HCF/LCM, decimal subtraction, fraction multiplication, discount, coordinate midpoint, trigonometric identities and exact numerical requests. The engine must explicitly decline, not teach a different operation.
7. Check bounded symbolic arithmetic and exact answer-choice equivalence. Reject arbitrary function calls, attributes, huge exponents and unsupported expressions before SymPy evaluation.
8. Inspect REVIEW.json and REVIEW.md. Verify layout warnings from the renderer are not lost, and strict K-12 publication approval is withheld when layout or required gates fail. Independently inspect actual videos; a score is not a substitute for educational review.
9. Capture render duration, memory, CPU/GPU utilization, file sizes and any new QA failures. Validate long static-frame runs and encoder finalization; prove failure and cancellation do not hang indefinitely. Confirm no unintentional online TTS fallback.
10. Record the exact validated commit, test counts, failed cases and sample output paths. Do not mark ready or merge until integration defects are repaired.

## Known limitations

This change targets the local single-process workflow. The JSON store is not a database, an authentication system, or a multi-user/multi-worker job scheduler. Cooperative cancellation does not preempt every external process or a blocked OS pipe write. Scope guards are conservative keyword-based checks, not a general math-language parser. Numerical examples and their animation models remain bounded by the existing capabilities. New math safety rules cover the K-12 math engine rather than every symbolic subsystem. Visual improvements are code changes pending rendered evidence; the full teaching curriculum and high-quality continuous narration remain future work. No claims of improved runtime performance, universal mathematical correctness, or production certification are made before the acceptance run.

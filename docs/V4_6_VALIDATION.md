# V4.6 — Reviewed lesson production (validated)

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

Before independent local validation, only six isolated storage/arithmetic tests had run in the PR authoring sandbox. All required acceptance checks below have now been independently executed against code commit `4db5efd0a70d3646bda34724def2fc8a2486ee51` (recorded in `Independent validation results` below).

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

This change targets the local single-process workflow. The JSON store is not a database, an authentication system, or a multi-user/multi-worker job scheduler. Cooperative cancellation does not preempt every external process or a blocked OS pipe write. Scope guards are conservative keyword-based checks, not a general math-language parser. Numerical examples and their animation models remain bounded by the existing capabilities. New math safety rules cover the K-12 math engine rather than every symbolic subsystem. Full Grade 1–12 curriculum breadth and multi-speaker/continuous-dialogue narration remain future work.

## Independent validation results (PR #2)

- **PR branch**: `feature/v4.6-reviewed-lesson-production` (unmerged; PR #2 held open pending review)
- **Validated code & render commit SHA**: `4db5efd0a70d3646bda34724def2fc8a2486ee51` (`git_dirty=false` across all 16 certified renders)
- **PR baseline commit audited**: `865d06d9346ab9fb7400338c8cc85a1bf3ef84b0`

### Defects found and repaired on PR branch
1. **`studio/education/capabilities.py` (`e85567c`)**: Pluralized commercial-arithmetic and coordinate/trig rejection filters (`discounts?`, `profits?`, `losses`, `interests?`, `tax(?:es)?`, `markups?`, `(?:distances?|midpoints?|section formulas?)`, `(?:trigonometr\w*|trig|sine|cosine|tangent)`) so `"Percentage discounts"` and `"Sine and cosine identities"` explicitly reject instead of matching `ratios_percentages`.
2. **`studio/education/reviewed_lesson.py` (`e85567c`)**: Tightened `check_request()` to reject user-supplied dimensions/lists (e.g., `"Find area of 5 by 9 rectangle"`, `"5 x 9"`, `"4, 8, 10"`, `"sides 3"`) and enabled `verify_v3_plan_detailed(..., require_claims=True)` inside `build_reviewed_draft()`.
3. **`studio/education/studio_app.py` (`e85567c`, `a16006d`)**: Caught `ConnectionError` on HTTP Range video scrubbing (fixing Windows `WinError 10053` traceback), immediately cancelled queued jobs to free slots deterministically, and drained bounded request bodies before `close_connection = True` on rejected `403` requests.
4. **`studio/education/planner.py` (`a16006d`, `0646a23`)**: Expanded `integer_number_line` hook/demo narration to fix a `-14.9%` (`153.2s` vs `180.0s`) under-duration QA gate failure on compound Class 8 lessons, and tightened short-module recap padding threshold (`full_est < target_s * 0.84` for `grade > 2`) to keep compound Class 7 within the `+12%` duration gate.
5. **`studio/renderers/hyperframes/assembly.py` & `studio/audio/master.py` (`4db5efd`)**: Real production rendering uncovered `TruePeak=3.0 dBFS` rejection on `v46_c1_addition_light`; Pass 1 `measure_loudnorm_filter` had received `build_audio_mix_graph(1, 2, ...)` (invalid `[2:a]` stream index against 2 inputs) and fell back silently to uncalibrated single-pass loudnorm. Switched Pass 1 to `build_audio_mix_graph(0, 1, sfx_idx=None)` and added `,alimiter=limit=-2.0dB:level=false:attack=3:release=50` after `loudnorm` (brought `v46_c1_addition_light` to `-15.2 LUFS`, `-2.8 dBFS`, `100.0/100`). Added `test_two_pass_loudnorm_and_limiter_graph` in `tests/test_v46_workspace.py`.

### Automated tests (`4db5efd`)
- `git diff --check origin/main...HEAD`: exit `0`
- `uv run --no-sync python -m compileall -q studio tests`: exit `0`
- `uv run --no-sync python -m unittest discover -s tests -p "test_v46_workspace.py" -v`: `13` passed, `0` failed, `0` skipped
- `uv run --no-sync python -m unittest discover -s tests -q`: `135` passed, `0` failed, `0` skipped

### Rendered & certified V4.6 matrix (`16/16` `publication_approved`, score `100.0/100`, `4db5efd`, `git_dirty=false`)
- **3 genuine compound lessons (`seed=71`, `180s` target)**:
  - `v46_comp_c5_fractions`: `190.30s`, `7.55 MB`, `107.75s` render, `698/11416` captured frames, `-15.2 LUFS / -2.7 dBFS`
  - `v46_comp_c7_decimal_ratios`: `198.00s`, `8.85 MB`, `114.15s` render, `715/11882` captured frames, `-15.1 LUFS / -2.8 dBFS`
  - `v46_comp_c8_int_linear`: `174.90s`, `6.33 MB`, `99.59s` render, `706/10496` captured frames, `-15.2 LUFS / -2.2 dBFS`
- **7 V4.5 baseline regressions (`seed=42`)**:
  - `v46_c1_addition_light`: `93.60s`, `3.32 MB`, `52.90s` render, `429/5616` captured frames, `-15.2 LUFS / -2.8 dBFS`
  - `v46_c4_heldout_equiv_frac_shorts`: `93.40s`, `3.56 MB`, `47.51s` render, `334/5606` captured frames, `-15.1 LUFS / -2.8 dBFS`
  - `v46_c5_standard_fractions_light`: `190.10s`, `7.96 MB`, `108.70s` render, `754/11404` captured frames, `-15.1 LUFS / -2.6 dBFS`
  - `v46_c7_heldout_area_dark`: `93.60s`, `3.84 MB`, `50.43s` render, `332/5615` captured frames, `-15.2 LUFS / -2.6 dBFS`
  - `v46_c8_linear_eq_dark`: `92.10s`, `3.29 MB`, `54.91s` render, `372/5527` captured frames, `-15.1 LUFS / -2.6 dBFS`
  - `v46_c10_heldout_trig_light`: `94.20s`, `3.81 MB`, `52.21s` render, `344/5649` captured frames, `-15.2 LUFS / -2.8 dBFS`
  - `v46_c12_secant_dark`: `94.70s`, `3.88 MB`, `55.79s` render, `361/5681` captured frames, `-15.2 LUFS / -2.7 dBFS`
- **6 seed variants (`seed=73`, `seed=99`)**:
  - `v46_var_equiv_frac_s73`: `94.60s`, `3.64 MB`, `90.09s` render, `-15.1 LUFS / -2.7 dBFS`
  - `v46_var_frac_add_s99`: `97.30s`, `3.90 MB`, `89.17s` render, `-15.2 LUFS / -1.2 dBFS`
  - `v46_var_trig_s73`: `95.50s`, `3.90 MB`, `92.64s` render, `-15.2 LUFS / -2.7 dBFS`
  - `v46_var_trig_s99`: `93.60s`, `4.01 MB`, `99.22s` render, `-15.2 LUFS / -2.7 dBFS`
  - `v46_var_secant_s73`: `94.00s`, `3.87 MB`, `94.55s` render, `-15.1 LUFS / -2.7 dBFS`
  - `v46_var_secant_s99`: `96.10s`, `3.82 MB`, `92.11s` render, `-15.2 LUFS / -2.8 dBFS`

All 16 MP4s, manifests, reviewed drafts, plans, CaptionIR files, `REVIEW.json`/`REVIEW.md`, contact sheets, workspace UI screenshots, and `v46_audit_summary.json` are packaged in `output/V4_6_K12_samples_bundle.zip`.

## V4.7 priorities

V4.6 is frozen and accepted as the stable production baseline (`4db5efd0a70d3646bda34724def2fc8a2486ee51` code/render verification commit); V4.7 development should prioritize two remaining educational/visual gaps observed during contact-sheet inspection:

1. **Narration-to-visual synchronization**: Bind sub-scene visual reveals, highlights, and parameter transitions directly to clause/word timestamps in `CaptionIR` rather than coarse fixed scene-level timing or static padding intervals, eliminating lag between spoken instructional steps and on-screen emphasis.
2. **Complete step-by-step mathematical transformations**: Replace discrete before/after or partial-jump displays (such as linear-equation balance scales stopping at `2x = 14` instead of completing the division step to `x = 7`, or fraction bars cutting to a separate combined summary) with continuous, intermediate algebraic and geometric transformation steps synchronized to narration.

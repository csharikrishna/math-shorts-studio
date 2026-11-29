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

## Merge gate — PASSED (local validation & acceptance renders complete)

Validation executed on `feature/v4.5-visual-lesson-integrity` (implementation base `bc5c653`, corrective commits `7d45bab` and `ede2edd`):
- `git diff --check origin/main...HEAD`: clean exit `0`
- `uv run --no-sync python -m compileall -q studio tests`: clean exit `0`
- `uv run --no-sync python -m unittest discover -s tests -p "test_v45_k12.py" -v`: **`7 tests OK`** (`0.841s`)
- `uv run --no-sync python -m unittest discover -s tests -q`: **`122 tests OK`** (`20.481s`, 0 failures, 0 skipped)
- Pre-render 20-capability QA sweep (60 cases across `1.5m widescreen_hd`, `1.5m shorts_hd`, `3.0m standard_lesson`): `0` failures (`strict_pacing=True`, `strict_motion=True`)
- Chromium CDP card-fit DOM audit across 13 configs (`16:9` & `9:16`): `0` JS exceptions, `0` layout issues
- Class 7 scope gate (`generate_k12_lesson_plan` & Studio `POST /api/generate`): explicitly rejects `"Area of triangles"`, `"Area and perimeter of rectangles and triangles"`, and `"Area of circles"` (`UnsupportedTopicError` / HTTP `422`), while `"Area and perimeter of rectangles"` renders at **`100.0/100` (`publication_approved`)**.

## Render acceptance (`output/V4_5_K12_samples_bundle.zip` — `54,826,620` bytes, `91` files, `testzip=None`)

All 7 benchmarks (`practice_seed=42`) and 6 additional parameter variations (`48000 Hz`, `60.00 fps`, `drift=0.00s`, `-15.7` to `-15.9 LUFS`, TruePeak `-2.6` to `-2.8 dBFS`, `CaptionIR` `passed`, `git_dirty=False`, `identity_verified=True`, `production_certified=True`) scored **`100.0/100` (`publication_approved`)**:

- `v45_c1_addition_light_widescreen_hd.mp4`: `93.30s` (render `90.45s`, `441/5599` frames, `38` cues / `220` words, MP4 `1d68215c2fad...`, QA `122aa690596ce330...`, commit `7d45bab`)
- `v45_c4_heldout_equiv_frac_shorts_shorts_hd.mp4`: `93.60s` (render `81.04s`, `335/5618` frames, `35` cues / `179` words, MP4 `d6849cef522a...`, QA `006ac20bf47ecfc9...`, commit `7d45bab`)
- `v45_c5_standard_fractions_light_widescreen_hd.mp4`: `191.40s` (render `138.05s`, `750/11486` frames, `69` cues / `361` words, MP4 `493ac6751dde...`, QA `1e948bbb807a20eb...`, commit `ede2edd`)
- `v45_c7_heldout_area_dark_widescreen_hd.mp4`: `93.20s` (render `80.56s`, `331/5593` frames, `34` cues / `180` words, MP4 `9cc05d7f66c8...`, QA `8b19138238af337a...`, commit `7d45bab`)
- `v45_c8_linear_eq_dark_widescreen_hd.mp4`: `93.80s` (render `82.04s`, `370/5630` frames, `31` cues / `164` words, MP4 `89a59792d274...`, QA `e4623ddc1a6c891c...`, commit `7d45bab`)
- `v45_c10_heldout_trig_light_widescreen_hd.mp4`: `95.30s` (render `82.19s`, `346/5720` frames, `39` cues / `140` words, MP4 `45b0f11c0436...`, QA `55a60e84be570730...`, commit `7d45bab`)
- `v45_c12_secant_dark_widescreen_hd.mp4`: `94.70s` (render `86.76s`, `361/5679` frames, `27` cues / `144` words, MP4 `b095bb23cce0...`, QA `a9b67297b0d1663b...`, commit `7d45bab`)
- Additional seed variations (`ede2edd`): `v45_var_equiv_frac_s73` (`94.10s`, `7b9546d3e69c...`), `v45_var_frac_add_s99` (`95.60s`, `a8bab9387f7f...`), `v45_var_trig_s73` (`92.10s`, `2aea19aa7790...`), `v45_var_trig_s99` (`95.70s`, `4a29dd7d61eb...`), `v45_var_secant_s73` (`93.20s`, `3368777ecfec...`), `v45_var_secant_s99` (`96.40s`, `ee6c7391b4ed...`).

Known limitations: single primary capability per lesson (`secondary_capability_ids=[]`), rectangle-only geometry for `area_perimeter`, and live classroom/student testing remains unconducted (`human_review_required`).

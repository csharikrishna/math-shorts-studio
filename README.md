# Math Shorts Studio

A local educational video workspace for creating mathematically verified K–12 lessons. Choose a supported topic or enter a worked example, review the lesson, and render a narrated video with captions and practice questions.

V5.0 is in release stabilization. The last evaluated stabilization revision reported 214 passing tests, 14 HD acceptance samples and 98/100 sustained render successes. Subsequent release-closure changes require fresh verification. See [stabilization report](docs/V5_0_FINAL_STABILIZATION_REPORT.md).

## Install and run

Requirements: Python 3.13 or newer, uv, FFmpeg (FFprobe recommended), and local Chrome, Chromium or Edge. Kokoro speech synthesis uses PyTorch and may download model assets on first use. A GPU is optional; available CUDA and NVENC acceleration depend on the installed drivers and dependencies.

```bash
uv sync --frozen --extra kokoro
uv run --frozen python -m studio.pipeline --studio
```

Open the loopback URL printed by the command (normally http://127.0.0.1:8770/). The workspace is for one local user, not an internet-facing service.

## Create a lesson

1. Select a grade, supported mathematical objective, difficulty, duration, theme and format.
2. Optionally choose exact inputs for the worked example. Values outside the implemented bounds are rejected rather than silently replaced.
3. Preview the instructional plan, worked solution, independent practice, storyboard and suggested publication copy (title, hook, caption and hashtags).
4. Render the reviewed draft. Changing settings requires a new preview.
5. Review the completed video and its QA evidence before publishing. Completed workspace jobs provide caption downloads, suggested publication copy and the QA category breakdown. Capture progress shows actual submitted frames and a capture-only estimate, not a guaranteed end-to-end ETA.

The browser and reviewed lesson API support one to three exact-input objectives; each must fit the selected grade and duration. There are 20 bounded mathematical capabilities, not unrestricted coverage of every K–12 topic. The workspace uses local Kokoro speech without Edge fallback. Optional Gemini direction can fall back to deterministic teaching; mathematical results are not delegated to the model.

| Format | Resolution | FPS |
|---|---|---:|
| widescreen_hd | 1920 × 1080 | 60 |
| shorts_hd | 1080 × 1920 | 60 |
| widescreen_fast | 1280 × 720 | 30 |
| shorts_fast | 720 × 1280 | 30 |

Use fast formats for iteration and HD formats for publication.

## Other existing workflows

The autonomous CLI and handwritten scene renderer remain supported entry points, distinct from the reviewed K–12 workflow.

```bash
uv run python -m studio.pipeline --help
uv run python -m studio.pipeline --topic "Why 0.999... equals 1" --format shorts_hd --ai
uv run python -m studio.pipeline --plan plans/zero_point_nine.json --look cinematic
uv run python -m studio.pipeline scenes/taylor_series.py --format widescreen_hd
```

Provider-backed CLI workflows require the relevant credentials and may be subject to external quotas or pricing. Keep API keys in environment variables or a local .env file; do not commit them. The [historical CLI reference](docs/legacy/V4_5_README.md) describes the older pipeline; use current CLI help for authoritative flags.

## Architecture

| Responsibility | Source |
|---|---|
| Capability registry and exact input constraints | studio/education/capabilities.py, worked_inputs.py |
| Mathematics and instructional planning | studio/education/math_engine.py, planner.py, director.py |
| Reviewed drafts and compound lessons | studio/education/reviewed_lesson.py, workspace_store.py |
| Local HTTP workspace | studio/education/studio_app.py |
| Workspace HTML, CSS and JavaScript | studio/education/workspace_ui/ |
| HyperFrames compiler, runtime and capture | studio/renderers/hyperframes/ |
| Audio synthesis and mastering | studio/audio/ |
| Editorial publication copy | studio/creative/publication.py |
| Captions and layout | studio/captions/, studio/layout/ |
| QA and artifact provenance | studio/qa/, studio/provenance.py |
| Release evidence verification | studio/education/release_gate.py |

Reviewed workflow: request validation → exact mathematical planning → instructional direction → frozen draft → aligned speech and scene compilation → exact-clock voice-first mastering → frame capture and encoding → QA and artifact manifest.

The workspace stores drafts and job state under build/ and completed video artifacts under output/. Back up these directories before clearing caches or updating code. Saved reviewed drafts are revision-bound; a code update can require previewing again.

## Troubleshooting

- **Missing voice or browser:** install the Kokoro extra and a supported local browser. Verify FFmpeg is available.
- **Voice choice:** set STUDIO_KOKORO_VOICE=af_heart (or am_michael/bm_george) for English Kokoro narration. Review actual pronunciation and audio mix before publishing.
- **GPU failure:** try STUDIO_KOKORO_DEVICE=cpu and STUDIO_CHROME_GPU=cpu. Warm Chromium reuse is opt-in (STUDIO_CHROME_WARM=1); keep it off if unstable.
- **Interrupted job:** retry its saved draft if the application revision has not changed.
- **Corrupt job index:** stop the workspace, back up build/studio_jobs.json, repair or explicitly replace it, then restart. The application will not silently overwrite the corrupt index.
- **QA not approved:** inspect the actual video and REVIEW.json / REVIEW.md. A completed render does not automatically mean publication approval.

## Verify a change

```powershell
uv run --frozen python -m compileall -q studio tests
$env:STUDIO_RUN_BROWSER_TESTS="1"
uv run --frozen python -W default::ResourceWarning -m unittest discover -s tests -v
git diff --check
```

See [validation protocol](docs/V5_0_VALIDATION.md) and [stabilization checklist](docs/V5_0_STABILIZATION.md). No release claim is valid without fresh evidence for the evaluated commit. Automated QA does not replace decoded-video inspection or independent teaching review.

## Credits

Built with ManimGX, Manim, Kokoro, FFmpeg and Chromium. See the historical CLI reference for project links and acknowledgments.

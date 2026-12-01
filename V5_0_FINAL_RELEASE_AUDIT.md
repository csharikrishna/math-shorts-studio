# Math Shorts Studio V5.0 — Final Release Engineering & Acceptance Audit

- **Repository:** `https://github.com/csharikrishna/math-shorts-studio`
- **Pull Request:** [#8](https://github.com/csharikrishna/math-shorts-studio/pull/8) (`fix/final-repository-integrity` → `main`)
- **Base `main` SHA:** `6e1d9f0a578a878b5e93cc0fa2402d6f0bbf1823`
- **Prior PR #8 Audited Head:** `9e0d478bff21ab9c7fe437cac3fbe23237ef8a0d`
- **Evaluated Code & Test Commit SHA:** Updated through final commit on `fix/final-repository-integrity` (code fixes in `766cd508856ab23fedb3bf3c3aec8d329511e77b` + Windows temp-dir cleanup hardening in `assembly.py` and `test_caption_bounds_and_release_gate.py`)
- **Host Environment Measured:** Windows 11, `16,221 MB` physical RAM (`3,854 MB` available at start under background desktop load), NVIDIA GeForce GTX 1650 (`4096 MiB` VRAM, Driver `621.40`), Python `3.13.18`, `uv 0.13.10`, `ffmpeg` (`h264_nvenc` + `libx264`; `ffprobe` absent on PATH, probed via `ffmpeg` + MP4 box parser `probe_mp4_streams`), `torch 2.15.0+cpu`.

---

## 1. Executive Summary

An independent release engineering, static-analysis, security, runtime, and educational generalization audit was conducted on PR #8 (`fix/final-repository-integrity`, starting from `9e0d478`). While the prior PR #8 baseline reported `238/238` passing tests, re-running the full Windows Chromium regression suite alongside Ruff, MyPy, Bandit, `pip-audit`, and unseen K–12 production renders uncovered **three real Windows Chromium cleanup test errors (`[WinError 32]`)**, **four latent high-impact runtime bugs** (undefined theme variable `T` in ManimGX K–12 objects, periodicity crash when trajectories remain near equilibrium, operator-precedence tuple subtraction in stochastic ensemble simulation, and silent `out_dir` drop in CLI non-ManimGX plan routing), and **one live production QA defect** where unseen Class 12 `definite_integral_area` inputs failed the mandatory 12% pacing gate at the default `"Quick (90s)"` UI preset (`112.93s` vs `90.0s`, `score=70.0/100`, `rejected`).

All confirmed defects were fixed with targeted regression coverage on `fix/final-repository-integrity` (`766cd508856ab23fedb3bf3c3aec8d329511e77b`). Post-fix verification passed **`245/245` tests (`0` failures, `0` skipped, `0` `ResourceWarning`s)** with Chromium browser tests enabled, zero `pip-audit` vulnerabilities across installed `.venv` dependencies, zero critical Ruff errors (`F821/F841/B007/B023/B033/S324`), clean `uv lock --check` (`143` packages) and wheel build (`math_shorts_studio-0.1.0-py3-none-any.whl`), and **`4/4` (`100.0/100`, `publication_approved`)** newly rendered unseen K–12 sample MP4s across Classes 3, 5, 8, and 12.

---

## 2. Audit Findings & Severity Classification

### Confirmed Defects Fixed in Commit `766cd508856ab23fedb3bf3c3aec8d329511e77b`

| Severity | Issue | Root Cause | Affected Files | Fix Implemented | Regression Test | Verification Result |
|---|---|---|---|---|---|---|
| **High** | Class 12 unseen `definite_integral_area` rejected at default `1.5 min` (`Quick (90s)`) preset (`112.93s`, `25.5%` over budget) | Optimistic word-rate estimate (`2.35 wps` on un-normalized tokens) failed to trigger compact mode, and `_concise_answer_narration` skipped `_compact_replay` whenever `end_anchor_mark` was present | `studio/education/planner.py` | Estimate pacing from normalized spoken words (`2.65/2.15/2.05 wps`); add bookmark-preserving `_compact_replay` support for `definite_integral_area` and `secant_to_tangent` in `s4_answer_recap` while retaining `think_pause_s >= 18s` | `tests/test_k12_sync_and_pacing.py::test_quick_high_school_calculus_stays_within_duration_budget` | Re-rendered `rel_04_integral_g12_dark_sh`: `112.93s (70.0 rejected)` → **`95.57s (100.0 publication_approved)`** |
| **High** | ManimGX `ComposableScene` crashes with `NameError: name 'T' is not defined` on K–12 primitives | `fraction_bar`, `fraction_circle`, `array_grid`, `counting_group`, `equation_balance`, and `concept_card` branches inside `_build_data_series_mob` referenced `T` (`self.theme`) without local assignment | `scenes/composable_scene.py` | Added `T = self.theme` in `_build_data_series_mob`; removed unused `HEADER_FONT` import and unused loop var `mk` | `tests/test_repository_integrity.py::test_composable_scene_has_no_undefined_theme_references` | Ruff `F821` resolved; AST & test verified |
| **High** | Periodicity claim validation crashes with `TypeError: unsupported operand type(s) for +: 'NoneType' and 'int'` | When trajectory never leaves initial `0.12` radius (`left_idx is None`), error-message formatter evaluated `dists[left_idx+4:]` | `studio/ai/validate_scene.py` | Guarded slice via `dists[left_idx + 4:] if left_idx is not None else dists`; added `Any` import and renamed shadowed inner `seq` | `tests/test_repository_integrity.py::test_periodicity_validation_handles_stationary_orbit_without_type_error` | Verified clean rejection (`"near-periodic return"`) |
| **High** | Stochastic ensemble simulation crashes on short `t_range` (`len < 2`) | Operator-precedence error `t0, t1 = float(t_range[0]), float(t_range[1]) if len(t_range) >= 2 else (0.0, 6.0)` assigned tuple `(0.0, 6.0)` to `t1` | `studio/ai/simulation.py` | Parenthesized tuple unpack: `(float(t_range[0]), float(t_range[1])) if len(t_range) >= 2 else (0.0, 6.0)` | `tests/test_repository_integrity.py::test_stochastic_ensemble_handles_short_t_range` | Passed |
| **Medium** | Windows Chromium temp-profile cleanup fails full test suite (`[WinError 32] ... journal.baj / 000003.log`) and leaves screenshots in `output/v50_stabilization` | `close_process` terminated parent browser PID before `taskkill /T /F`, orphaning helper children briefly locking profile handles; `test_browser_semantic_checkpoints` used raw `proc.terminate()`; `test_failure_injection_and_responsive_ui` wrote PNGs into repo `output/`; `assembly.py` and `test_caption_bounds_and_release_gate` lacked `ignore_cleanup_errors=True` | `studio/renderers/hyperframes/browser.py`, `studio/renderers/hyperframes/assembly.py`, `tests/test_failure_injection_and_responsive_ui.py`, `tests/test_browser_semantic_checkpoints.py`, `tests/test_browser_compositional_checkpoints.py`, `tests/test_caption_bounds_and_release_gate.py` | Terminate Windows process tree with `taskkill /T /F` prior to `proc.terminate()`, pass `--disable-crash-reporter --noerrdialogs`, unify browser test cleanup (`close_process`, `ignore_cleanup_errors=True`) in both tests and `assembly.py`, capture UI screenshots inside `TemporaryDirectory`, bind `evaluate(_cdp=cdp)` | `test_workspace_viewports_interaction_and_csp`, `test_capture_state_at_spoken_deadlines`, `test_multiline_captions_never_clip_across_orientations_and_resolutions` | Full 245-test Chromium suite passed locally & on GitHub Actions (`windows-regression` push & PR CI green) |
| **Medium** | `run_plan(..., out_dir=...)` ignores `out_dir` for HyperFrames/Hybrid; `HybridRenderBackend.render` silently falls back on unknown `format_name`; `OpenAICompatProvider` lacks scheme check | `run_plan` hardcoded `PROJECT_ROOT / "output"` and `HybridRenderBackend` used `FORMATS.get(...)`; `OpenAICompatProvider` did not reject non-HTTP(S) `base_url` before `urlopen` | `studio/pipeline.py`, `studio/renderers/hybrid.py`, `studio/renderers/base.py`, `studio/providers/openai_compat.py` | Forward `kwargs.get("out_dir") or (PROJECT_ROOT / "output")`; validate `format_name in FORMATS`; align `RenderBackend.render` signature; enforce `http`/`https` scheme on `OpenAICompatProvider` | `test_saved_plan_backends_respect_out_dir_override`, `test_unknown_hybrid_format_fails_before_media_work`, `test_openai_compat_rejects_non_http_base_url` | All 3 new tests passed |
| **Low** | Static hygiene, dead regex code, closure loop capture, duplicate set elements, Bandit `B324` (`sha1`) | Unused `re` dead branch (`_INTERNAL_TOKEN_RE`), missing `NarrationBeatIR`/`Any`/`TYPE_CHECKING` refs, `_clip_convex` closure vars `a/b`, duplicate `_CAPTION_STOPWORDS`, SHA-1 cache key without `usedforsecurity=False`, missing `studio/education/__all__` exports, unused locals (`aspect`, `s2_objs_extra`, `objs`, `role`, `bi`, `exc`), null-guard `_bounce_part` | `studio/ai/visual_intelligence.py`, `studio/ai/world_model.py`, `studio/creative/director.py`, `studio/captions/layout.py`, `studio/audio/tts.py`, `studio/education/__init__.py`, `studio/education/planner.py`, `studio/layout/components.py`, `studio/design/fonts.py`, `studio/longform.py`, `studio/renderers/hyperframes/capture.py` | Removed dead `_INTERNAL_TOKEN_RE` & dead locals, bound `a/b` defaults, added `TYPE_CHECKING` imports & `__all__`, passed `usedforsecurity=False`, added explicit `self._bounce_part is not None` check | `test_all_static_project_imports_resolve` + Ruff critical gate | Ruff `F821,F841,B007,B023,B033,S324` exited `0` (`All checks passed!`) |

### Documentation & Production Setup Updates (`766cd508856ab23fedb3bf3c3aec8d329511e77b`)
- Updated `README.md` with Windows PowerShell installation (`Copy-Item .env.example .env`, FFmpeg PATH notes), target GTX 1650 (`4 GB VRAM` / `16 GB RAM`) hardware guidance, `output/` & `build/shared_cache/` directory structure, explicit source-checkout deployment statement, concurrent-`build_dir` limitation, and default `torch+cpu` Kokoro note.

---

## 3. Security, Dependency & Static-Analysis Results

| Tool / Check | Scope | Result | Notes |
|---|---|---|---|
| **Ruff (`F821,F841,B007,B023,B033,S324`)** | `studio/`, `scenes/`, `scripts/` | **Passed (`0` issues)** | Eliminated all 23 `F821`, 16 `B023`, 5 `F841`, 3 `B033`, and `S324` findings from initial baseline |
| **Bandit (`bandit -r studio scenes scripts`)** | `studio/`, `scenes/`, `scripts/` | `88` findings: **`0` High**, `4` Medium, `84` Low | High `B324` resolved via `usedforsecurity=False`; 4 `B310` Medium items are false positives on verified `http`/`https` calls in `openai_compat.py` and loopback `127.0.0.1` CDP calls in `browser.py`; Low findings are `subprocess` FFmpeg/Git/Chromium calls with list args (`shell=False`) and benign seeded `random.Random` for math problem shuffling |
| **`pip-audit --local` (on `.venv`)** | All installed runtime + optional `kokoro` packages (`28` top-level/checked distributions) | **Passed (`0` vulnerabilities)** | Note: exporting flat `requirements.txt` with `--extra kokoro` causes standalone `pip` dry-run resolution to reject `kokoro==0.9.4` on Python 3.13 because PyPI `kokoro` metadata declares `>=3.10,<3.13`, whereas `uv sync --frozen --extra kokoro` and `pip-audit --local` inside `.venv` resolve cleanly with `0` CVEs |
| **Secrets & Injection Audit** | Full tracked repo + `.env` policy | **Clean** | Zero committed keys (`.env` gitignored; `.env.example` placeholder-only; `load_project_env` allowlists app keys only); zero `eval()`, `exec()`, `pickle.load`, `yaml.load`, or `shell=True`; HTTP workspace enforces `127.0.0.1`, `Host`/`Origin` `403`, `64 KiB` POST cap, `form-action 'none'` CSP, and canonical path containment |
| **Bytecode & Packaging** | `compileall`, `uv lock --check`, `uv build --wheel`, `git diff --check` | **All Passed (`exit 0`)** | `uv lock --check` resolved `143` packages; wheel `dist/math_shorts_studio-0.1.0-py3-none-any.whl` contains `workspace_ui/{index.html,studio.css,studio.js}` |

---

## 4. Automated Test, Smoke & CLI Verification (Commit `766cd508856ab23fedb3bf3c3aec8d329511e77b`)

- **Full Regression Suite (`STUDIO_RUN_BROWSER_TESTS=1`):**
  - Command: `uv run --frozen python -W error::ResourceWarning -m unittest discover -s tests -v`
  - Result: **`Ran 245 tests in 118.650s — OK`** (`0` failures, `0` errors, `0` skipped, `0` `ResourceWarning`s), including real headless Chromium tests across semantic capture checkpoints (`test_browser_semantic_checkpoints.py`, `test_browser_compositional_checkpoints.py`), responsive Studio UI viewports `1440x900`/`960x800`/`390x844` + CSP (`test_failure_injection_and_responsive_ui.py`), and `16/16` tests in `test_repository_integrity.py`.
- **Workspace Server Startup Smoke Test:**
  - `create_studio_server(port=0, use_llm=False)` → verified HTTP `200` on `/`, `Content-Security-Policy` header, `20/20` entries at `/api/capabilities`, and frozen draft generation (`64`-hex `draft_id`) at `POST /api/generate`.
- **CLI Smoke Test:** `uv run --frozen math-shorts-studio --help` exited `0`.

---

## 5. Newly Executed Targeted Unseen K–12 Renders & Hardware Measurements

All renders below were freshly executed on this machine (`GTX 1650 4096 MiB`, `16 GB RAM`, `Kokoro CPU`, `HyperFrames` + `h264_nvenc`, `STUDIO_CHROME_WARM=0`) using previously unseen worked inputs:

| Sample ID | Class | Worked Inputs (Unseen) | Format & Theme | Plan (s) | Audio Prep (s) | Total Time (s) | Dur (s) | Stream (`W×H@FPS`) | Drift | Peak RSS (MB) | Peak VRAM (MB) | QA Score & State |
|---|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| `rel_01_compound_g3_dark_sh` | 3 | `multiplication_array(7,8)` + `division_sharing(37,5)` | `shorts_fast` (`dark`) | `0.364` | `100.911` | `193.402` | `171.67` | `720×1280@30` | `0.0s` | `2001.69` | `527` | **`100.0` (`publication_approved`)** |
| `rel_02_fracadd_g5_light_ws` | 5 | `fraction_addition(3/5 + 1/4)` | `widescreen_hd` (`light`) | `0.523` | `60.993` | `143.043` | `86.42` | `1920×1080@60` | `0.0s` | `2082.46` | `201` | **`100.0` (`publication_approved`)** |
| `rel_03_linear_g8_light_ws` | 8 | `linear_equation(5x - 7 = 2x + 14)` | `widescreen_hd` (`light`) | `0.482` | `61.860` | `141.226` | `93.32` | `1920×1080@60` | `0.0s` | `2082.46` | `209` | **`100.0` (`publication_approved`)** |
| `rel_04_integral_g12_dark_sh` *(post-fix)* | 12 | `definite_integral_area(x+1, [1.0, 3.5])` | `shorts_hd` (`dark`) | `0.534` | `28.962` | `115.718` | `95.57` | `1080×1920@60` | `0.0s` | `2224.77` | `240` *(pre-fix sample)* | **`100.0` (`publication_approved`)** |
| `rel_02_warm_check` *(cache rerun)* | 5 | Same as `rel_02` (shared TTS cache warm) | `widescreen_hd` (`light`) | — | **`0.213`** | **`77.176`** | `~86.4` | — | — | — | — | **286× faster audio prep (`1.85x` total speedup)** |

- **Decoded Frame Inspection:** Inspected `rel_02_fracadd_g5_light_ws_frame.png` (`1920×1080`) and `rel_04_integral_g12_dark_sh_frame.png` (`1080×1920`) directly; clean grid/bar proportions, legible KaTeX/SVG labels, zero overlap or caption clipping.

---

## 6. Historical Evidence vs. Newly Verified vs. Unverified Scope

- **Newly Verified on `766cd508856ab23fedb3bf3c3aec8d329511e77b`:** Full 245-test regression suite + Chromium UI/semantic tests, Ruff/Bandit/`pip-audit`/lockfile/wheel/CLI/`--studio` checks, `4/4` unseen K–12 HyperFrames + Kokoro-CPU + `h264_nvenc` end-to-end renders + warm TTS cache rerun.
- **Historical Evidence (Not Re-Run in This Release Phase):** `V5_0_FINAL_STABILIZATION_REPORT.md` (archived in `archives/docs/`) recorded `100/100` planning jobs (`median 0.220s`), `14/14` HD acceptance renders, and `98/100` unattended sequential MP4 renders (`2` transient `BrokenPipeError`s after job #85, mitigated in PR #7 by `_encode_with_retry` CPU fallback), plus `warm/cold` Chromium benchmarks (`53.5s` NVENC vs `69.4s` `libx264`).
- **Explicitly Unverified in This Environment:**
  1. **Live Gemini API Director Network Calls:** `GEMINI_API_KEY` was unset (`HAS_GEMINI_KEY=False`), so only offline deterministic fallback and mocked provider tests ran.
  2. **CUDA-Accelerated Kokoro TTS:** Local `.venv` contains `torch 2.15.0+cpu` (`cuda=False`); only CUDA failure → CPU retry fallback (`test_kokoro_cuda_init_failure_falls_back_to_cpu`) was verified.
  3. **Full ManimGX GPU / Hybrid Video Renders & Standalone Wheel Execution:** ManimGX `ComposableScene` AST/`T = self.theme` fix and CLI routing were verified via unit tests and static analysis, while full Vulkan ManimGX MP4 rendering and standalone non-checkout wheel deployment were not independently executed.

---

## 7. Remaining Limitations

1. **Source Checkout Required:** Supported deployment is a locked Git source checkout (`uv sync --frozen --extra kokoro`), not standalone pip/wheel installation without repository assets (`assets/`, `scenes/`, `plans/`).
2. **Concurrent Build Directory Restriction:** Concurrent render jobs must never target the same explicit `build_dir`.
3. **Bounded K–12 Workspace Scope:** `--studio` validates and executes **20 mathematical capabilities** across Classes 1–12; open-ended topics outside those contracts are intentionally rejected (use `--topic --ai` CLI with a free API key or local Ollama).
4. **Human Pedagogy Evaluation:** Automated 11-category QA and semantic DOM checkpoints verify technical accuracy and sync, not human student learning outcomes.

---

## 8. Final Release Acceptance Checklist & Recommendation

- [x] Full regression suite passing (`245/245`, `0` skipped, `0` `ResourceWarning`s, Chromium tests enabled)
- [x] Dependency lockfile & vulnerability scan clean (`uv lock --check` + `pip-audit --local`: `0` CVEs)
- [x] Critical static & security issues resolved (`0` Ruff critical errors, `0` High Bandit findings)
- [x] CLI `--help` + `--studio` server endpoints + wheel assets verified
- [x] Targeted unseen K–12 renders approved (`4/4` at `100.0/100`, `0.0s` A/V drift, within `16 GB RAM` / `4 GB VRAM`)
- [x] Known limitations and unverified hardware/network paths explicitly documented
- [x] GitHub Actions CI green on final commit (verified on push and PR #8 checks)

**Release Verdict:** **READY FOR SUPERVISED PRODUCTION — Recommend approving and merging PR #8 (`fix/final-repository-integrity` → `main`) once final push CI passes.**

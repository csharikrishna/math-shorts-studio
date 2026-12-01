# Math Shorts Studio — V5.0 Final Production Acceptance Report

- **Repository:** `csharikrishna/math-shorts-studio`
- **Branch:** `feature/v5.0-production-teaching-studio` (PR #6 — `DRAFT`)
- **Evaluated Code Commit (Artifact-Generation Provenance):** `aa07554075d3f8d845b0d20109ed708dcf9c8351`
- **Documentation Provenance Note:** All 14 HD sample MP4s, manifests, decoded frames, benchmarks, full regression log (`202/202` passing), and `output/V5_0_K12_samples_bundle.zip` were generated from clean committed code revision `aa07554075d3f8d845b0d20109ed708dcf9c8351` (`git_dirty: false`). This acceptance report commit is a code-equivalent documentation-only follow-up; no artifacts were silently relabeled.
- **Target Hardware:** Windows 11, 16 GB RAM, NVIDIA GeForce GTX 1650 (4096 MiB VRAM, Driver 621.40)

---

## 1. Mandatory Corrections Verification Summary

1. **Multi-line Caption Clipping Fixed (`studio/layout/solver.py`, `studio/renderers/hyperframes/compiler.py`, `studio/renderers/hyperframes/runtime.py`):**
   - Reproduced vertical clipping at `162.45s` in `v50_09_stats_med_mean_light_ws.mp4` (`"of measurements to locate the average level."`).
   - Root cause: `caption_band_px` reserved `113.4px` (`max-height: 105px` with `overflow: hidden`) while two-line captions at `46px` required `~126px`, and `720p` (`widescreen_fast`) did not scale `caption_px` properly.
   - Fix: Increased landscape caption reserve (`>= 0.135`, `caption_h >= 140px` landscape / `172px` portrait when captions != `"off"`), scaled `font-size` and `max-height` in `compiler.py`, and added dynamic `fontSize` step-down in `runtime.py` if `scrollHeight > clientHeight + 1`.
   - Automated regression: `tests/test_v5_acceptance_corrections.py::test_multiline_captions_never_clip_across_orientations_and_resolutions` passed across all 4 formats (`widescreen_hd`, `shorts_hd`, `widescreen_fast`, `shorts_fast`) in headless Chromium.
   - Decoded frame verification: `v50_09_stats_med_mean_light_ws/frames/frame_02_162.45s.png` (`1920x1080`) and `v50_10_stats_range_slope_dark_sh/frames/frame_02_162.45s.png` (`1080x1920`) inspected directly; zero clipping or overlap.

2. **All 14 Acceptance Samples Regenerated in 1080p/60fps Production HD (`output/V5_0_K12_samples_bundle.zip`, `174.88 MiB`):**
   - Replaced all 12 fast-draft (`widescreen_fast`/`shorts_fast`) samples with `widescreen_hd` (`1920x1080 @ 60.0 fps`) and `shorts_hd` (`1080x1920 @ 60.0 fps`).
   - Verified every MP4 stream via `ffmpeg` (`width`, `height`, `fps`, `sample_rate=48000`, `channels=2`, `drift_s=0.0`).

3. **Separated Planning Workload (`planning_jobs`) vs End-to-End MP4 Rendering Workload (`render_jobs`):**
   - `planning_jobs`: **100/100** consecutive draft/compile jobs passed (`median = 0.2204s`, `max peak_rss_mb = 142.69 MB`).
   - `render_jobs`: **14/14** consecutive genuine end-to-end HD MP4 renders passed (`median = 113.86s`, `total_bytes = 195,256,235 B`, `max peak_rss_mb = 129.92 MB`).
   - Cancellation & duplicate-job check (`cancellation_and_cleanup_check`): `duplicate_rejected: true`, `cancel_marked: true`, `temp_dir_clean: true`.

4. **Hardened `studio/education/release_gate.py`:**
   - Rejects fast-draft formats (`format_name` must be `widescreen_hd` or `shorts_hd`) and requires matching `stream_info` (`1920x1080` or `1080x1920`, `fps >= 59.9`).
   - Requires `render_jobs >= 10` backed by valid 64-hex `mp4_sha256`, `file_size_bytes > 0`, `duration_s > 0`, and `peak_rss_mb > 0`, separate from `planning_jobs >= 100`.
   - Verified by `tests/test_v5_acceptance_corrections.py::test_release_gate_rejects_fast_draft_and_missing_render_jobs` and live `audit_bundle` (`approved: true`, `issues: []`).

5. **Kokoro PyTorch Environment & CUDA->CPU Fallback Validation:**
   - Local `.venv` carries `torch 2.15.0+cpu` (`cuda_available: false`), so Kokoro TTS executes on CPU (`12.706s` cold / `1.777s` warm for `2.868s` audio; peak RSS `1393.27 MB`).
   - CUDA failure -> CPU fallback path (`_synth_kokoro_trimmed` -> `_disable_kokoro_cuda()` -> CPU retry) is verified by `tests/test_v5_acceptance_corrections.py::test_kokoro_cuda_init_failure_falls_back_to_cpu`.

---

## 2. Full Regression Test Suite

- Command: `STUDIO_RUN_BROWSER_TESTS=1 uv run --frozen python -W default::ResourceWarning -m unittest discover -s tests -v`
- Result: **Ran 202 tests in 105.265s — `OK`** (`0` failures, `0` skipped, `0` `ResourceWarning`s).
- `compileall -q studio tests` and `git diff --check`: clean.

---

## 3. Isolated Hardware Benchmarks (GTX 1650 + 16 GB RAM)

All rendering benchmarks use identical `seed=42`, `voice="af_heart"`, `theme="light"`, `topic="addition_concrete"`, `duration_minutes=1.5` (`5,711` total frames at `60 fps` / `2,857` at `30 fps`):

| Benchmark Configuration | Format | Warm Browser | Chromium GPU | Encoder | Elapsed (s) | Size (B) | Peak RSS (MB) | Peak VRAM (MB) | Peak System RAM (MB) |
|---|---|---:|---|---|---|---|---:|---:|---:|
| `cold_cpu_nvenc_60fps` | `widescreen_hd` | `0` | `cpu` | `h264_nvenc` | `60.282` | `5,905,219` | `2091.17` | `105` | `12514.36` |
| `warm_cpu_nvenc_60fps` | `widescreen_hd` | `1` | `cpu` | `h264_nvenc` | `63.252` | `5,911,350` | `2092.91` | `105` | `13296.76` |
| `warm_gpu_nvenc_60fps` | `widescreen_hd` | `1` | `auto` | `h264_nvenc` | `58.022` | `5,835,420` | `2092.91` | `105` | `12599.54` |
| `warm_gpu_libx264_60fps` | `widescreen_hd` | `1` | `auto` | `libx264` | `85.505` | `3,482,682` | `2092.91` | `0` | `12730.36` |
| `warm_gpu_nvenc_30fps_draft` | `widescreen_fast` | `1` | `auto` | `h264_nvenc` | `31.589` | `3,390,494` | `2092.91` | `77` | `11810.32` |

- **TTS Cold vs Warm (`torch 2.15.0+cpu`):** `12.706s` cold vs `1.777s` warm (`7.15x` warm speedup).
- **NVENC vs `libx264`:** `h264_nvenc` (`58.022s`) is **`1.47x` faster** end-to-end than `libx264` (`85.505s`).
- **30 FPS Draft vs 60 FPS HD:** `widescreen_fast` (`31.589s`) is **`1.84x` faster** than `widescreen_hd` (`58.022s`).

---

## 4. 1080p/60fps Production Acceptance Samples (14/14 Verified)

| Sample ID | Format | Stream (`W x H @ FPS`) | Duration (s) | A/V Drift | QA Score |
|---|---|---|---:|---:|---:|
| `v50_01_add_sub_light_ws` | `widescreen_hd` | `1920x1080 @ 60.0` | `169.3` | `0.0s` | `100.0` |
| `v50_02_pv_div_dark_sh` | `shorts_hd` | `1080x1920 @ 60.0` | `167.0` | `0.0s` | `100.0` |
| `v50_03_mul_fac_light_ws` | `widescreen_hd` | `1920x1080 @ 60.0` | `171.7` | `0.0s` | `100.0` |
| `v50_04_eqfrac_fracadd_dark_sh` | `shorts_hd` | `1080x1920 @ 60.0` | `167.2` | `0.0s` | `100.0` |
| `v50_05_dec_ratio_light_ws` | `widescreen_hd` | `1920x1080 @ 60.0` | `206.9` | `0.0s` | `100.0` |
| `v50_06_int_lin_dark_ws` | `widescreen_hd` | `1920x1080 @ 60.0` | `167.8` | `0.0s` | `100.0` |
| `v50_07_quad_exp_light_sh` | `shorts_hd` | `1080x1920 @ 60.0` | `175.8` | `0.0s` | `100.0` |
| `v50_08_area_perim_dark_ws` | `widescreen_hd` | `1920x1080 @ 60.0` | `209.9` | `0.0s` | `100.0` |
| `v50_09_stats_med_mean_light_ws` | `widescreen_hd` | `1920x1080 @ 60.0` | `180.5` | `0.0s` | `100.0` |
| `v50_10_stats_range_slope_dark_sh` | `shorts_hd` | `1080x1920 @ 60.0` | `191.5` | `0.0s` | `100.0` |
| `v50_11_trig_sin_cos_light_ws` | `widescreen_hd` | `1920x1080 @ 60.0` | `188.4` | `0.0s` | `90.0` |
| `v50_12_trig_tan_secant_dark_ws` | `widescreen_hd` | `1920x1080 @ 60.0` | `193.8` | `0.0s` | `100.0` |
| `v50_13_integral_quad_dark_ws` | `widescreen_hd` | `1920x1080 @ 60.0` | `114.0` | `0.0s` | `100.0` |
| `v50_14_integral_dec_light_sh` | `shorts_hd` | `1080x1920 @ 60.0` | `128.8` | `0.0s` | `100.0` |

- **Release Gate (`studio.education.release_gate`):** `approved: true`, `verified_samples: 14`, `exact_capabilities: 20/20`, `objective_variants: 8/8`, `compound_samples: 12`, `workload_success_rate: 1.0`, `render_workload_success_rate: 1.0`, `minimum_reviewer_scores: {"generalization": 9.175, "direction": 8.95}`, `issues: []`.

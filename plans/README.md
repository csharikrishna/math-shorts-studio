# `plans/` — Verified Sample & Fixture Plans

Active JSON plan fixtures referenced by documentation, CLI examples, and regression tests. Unreferenced intermediate raw/repair dumps are preserved in `archives/plans/` (local/gitignored, absent in clean checkouts).

| File | Schema | Purpose |
|---|---|---|
| `zero_point_nine.json` | `ShortPlan` | Offline default example (`Why 0.999... equals 1`) for CLI `--plan` demos |
| `why_0_999_equals_1.json` | `ShortPlan` | Saved ShortPlan validation test fixture |
| `fourier_multi_scene.json` | `VideoPlan` (`2.0`) | Default fixture for `scenes/multi_scene.py` and multi-scene validation tests |
| `taylor_series_cos_x.json` | `VideoPlan` (`2.1`) | Math consistency and `bar_chart` error validation test fixture |
| `euler_identity_rotation.json` | `VideoPlanV3` (`3.0`) | Validated composable scene plan for HyperFrames / ManimGX benchmarks & tests |
| `pythagorean_dissection_proof.json` | `VideoPlanV3` (`3.0`) | Verified geometric dissection proof fixture (`validate_scene_plan` passes cleanly) |
| `pythagorean_theorem_bad_proof.json` | `VideoPlanV3` (`3.0`) | Deliberately flawed legacy proof fixture kept for negative geometric QA regression testing |

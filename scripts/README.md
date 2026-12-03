# `scripts/` — Standalone Utility, Verification & Catalog Scripts

Contains standalone scripts outside the core runtime package.

- `check_capabilities.py`: Runs the full capability verification harness across all 176 advanced capabilities (`studio.advanced.registry`).
- `build_shot_catalog.py`: Derives `docs/content/shot_catalog.json` and `docs/content/roadmap.json` from the live registry, checks zero-reskin uniqueness, and validates per-shot renderability (supports `--workers N` and `--include-k12`).
- `benchmark_shot_scale.py`: Synthetic & real-plan scalability benchmark measuring 5,000-shot catalog serialization, O(1) mtime-cached lookup, deduplication, memory footprint, and `build_shot()` throughput.
- `build_longform_demo.py`: Constructs and renders a deterministic multi-chapter `widescreen_hd` mathematical documentary (`"From Right Triangles to Fourier Waves"`) using `studio.longform.build_longform_video`.

Run from the repository root:

```powershell
uv run --frozen python scripts/check_capabilities.py
uv run --frozen python scripts/build_shot_catalog.py --workers 4
uv run --frozen python scripts/benchmark_shot_scale.py --scale 5000 --sample-builds 60
```

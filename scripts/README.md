# `scripts/` — Standalone Utility & Demo Scripts

Contains standalone helper scripts outside the core runtime package.

- `build_longform_demo.py`: Constructs and renders a deterministic multi-chapter `widescreen_hd` mathematical documentary (`"From Right Triangles to Fourier Waves"`) using `studio.longform.build_longform_video`.

Run from the repository root:

```powershell
uv run --frozen python scripts/build_longform_demo.py
```

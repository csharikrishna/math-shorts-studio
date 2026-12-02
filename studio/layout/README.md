# `studio/layout/` — Stage Safe Zones, Adaptive Panel Solver & ManimGX HUD

Computes geometry-aware stage coordinates across `16:9` and `9:16` formats so visual panels, equations, and captions never collide.

| File | Role |
|---|---|
| `__init__.py` | Public re-exports (`SafeLayout`, `HeaderBanner`, `CaptionCard`, `StatBadge`, `fit_mobject`, `wrap_text`, etc.) |
| `components.py` | ManimGX HUD components (`SafeLayout`, `HeaderBanner`, `CaptionCard`, `StatBadge`), ambient grid, glow halos, and text wrapping |
| `solver.py` | Unified `PixelBox` adaptive layout solver (`compute_adaptive_zones`, `resolve_composition_layout`, `fit_axes_pixel_box`, `resolve_non_overlapping_boxes`) shared by ManimGX and HyperFrames |
| `teaching_panels.py` | Pure-geometry panel allocator for independent K–12 visual components across `16:9` landscape and `9:16` portrait frames |

## Must Not Do
- Never compute symbolic/numerical truth values here or overlap captions, equations, and visual stages.

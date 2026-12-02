# `studio/design/` — Offline Typography & Design System Tokens

Centralizes theme palettes, contrast validation, font resolution, and typography integrity checks shared by ManimGX and HyperFrames.

| File | Role |
|---|---|
| `__init__.py` | Package marker and token exports |
| `fonts.py` | Verifies bundled `assets/fonts/` against `FONT_MANIFEST.json` (`verify_pinned_fonts`), computes pixel-to-Manim scaling, and exposes local font paths |
| `spec.py` | Defines `DesignSpec`, `LookPalette`, WCAG contrast checking (`validate_look_contrast`), theme lookup (`resolve_look`), and `DESIGN.md` export |

## Must Not Do
- Never load remote/unpinned fonts or emit color combinations failing WCAG AA readability thresholds.

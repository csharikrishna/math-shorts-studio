# `assets/` — Bundled Offline Typography & Mathematical Typesetting Assets

Contains all offline static assets staged locally by the renderer and verified by `studio/design/fonts.py` and `studio/renderers/hyperframes/typography.py`. External CDN requests are disabled during rendering.

## Directory Contents

- **`fonts/`** — Pinned SIL OFL-1.1 font files and SHA-256 manifest:
  - `Inter-Variable.ttf` & `Inter-OFL.txt` — Display/UI headings (`Inter`)
  - `SourceSans3-Variable.ttf` & `SourceSans3-OFL.txt` — Body text and captions (`Source Sans 3`)
  - `STIXTwoText-Variable.ttf`, `STIX2Math.otf`, & `STIXTwo-OFL.txt` — Editorial math serif and Unicode glyphs (`STIX Two Text`, `STIX Two Math`)
  - `FONT_MANIFEST.json` — Verified filename, version, license, size, and SHA-256 table
- **`vendor/katex/`** — Vendored offline KaTeX `0.19.1` distribution:
  - `katex.min.js` & `katex.min.css` — Local LaTeX rendering runtime and stylesheet
  - `KATEX_MANIFEST.json` & `LICENSE` — Integrity manifest and MIT license
  - `fonts/` — 20 `KaTeX_*.woff2` font files staged directly into rendered HyperFrames output sites

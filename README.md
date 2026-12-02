# Math Shorts Studio

![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-3776AB?logo=python&logoColor=white)
![Package Manager uv](https://img.shields.io/badge/uv-locked-5A45FF)
![Free-Only AI Policy](https://img.shields.io/badge/AI%20Policy-Free%20Tier%20%2F%20Offline%20Fallback-1E8E3E)

Math Shorts Studio generates mathematically verified, narration-synchronized educational videos. Numerical, symbolic, and rational math engines compute every intermediate state and final answer first; an independent differential oracle verifies every computation; an optional free-tier AI layer selects pedagogical ordering and number-free phrasing; and deterministic renderers (**HyperFrames** HTML5/SVG/KaTeX via headless Chromium CDP and **ManimGX** GPU) produce mastered MP4s with 11-category QA and SHA-256 provenance.

---

## Domains

1. **K–12 Educational Studio (`studio/education/`, `--studio`):** 20 curriculum capabilities across Classes 1–12 with exact rational/symbolic math, teacher-authored worked inputs, immutable draft locking, and a loopback (`127.0.0.1:8770`) web workspace.
2. **Engineering Mathematics (`studio/engineering_math/`):** 88 capabilities across 8 categories (linear algebra, multivariable calculus, vector calculus, differential equations, transforms & signals, complex analysis, numerical methods, probability & statistics) covering 143/144 curriculum topics.
3. **AI & Machine Learning (`studio/ai_ml/`):** 88 capabilities across 8 categories (classical ML, unsupervised learning, deep learning, computer vision, NLP, transformers, generative AI, applied AI) covering 160/161 curriculum topics.

---

## Verification Philosophy

1. **Engines compute everything; LLMs compute nothing:** All displayed and spoken values come from `studio/mathcore/` or `studio/education/math_engine.py`. Optional AI providers default to `free_only=True` and fall back deterministically offline.
2. **Independent differential oracles:** Every capability cross-checks engine outputs against an independent method (`SymPy`, `mpmath`, exact `Fraction`, brute-force enumeration, or finite differences) in `studio/mathcore/reference/`.
3. **Traceable numbers & tamper-evident plans:** Spoken narration and cards reject uncomputed numbers (`untraceable_numbers()`), and saved `VideoPlanV3` JSON plans carry deterministic recomputation hashes (`verify_plan()`).
4. **Spoken-deadline DOM contracts:** Visual transitions (`<bookmark/>` events) are audited at exact decoded capture frames via headless Chromium DOM snapshots (`semantic_timeline.py`, `capture.py`).
5. **Strict post-render QA:** Every rendered video passes 11 automated QA categories (`audit_educational_quality`), frame-level overlap/clipping inspection, loudness normalization (`-15 LUFS`, `<= -1.0 dBFS`), and `ProductionManifest` probing.

---

## Hardware & Prerequisites

- **OS & Python:** Windows 11 (primary tested target), Python `3.13+`, [`uv`](https://docs.astral.sh/uv/)
- **Media & Browser:** `ffmpeg` (`ffprobe` recommended on `PATH`) and Google Chrome, Chromium, or Microsoft Edge for HyperFrames capture and browser tests
- **Tested Hardware Baseline:** 16 GB system RAM, NVIDIA GTX 1650 (4 GB VRAM); HyperFrames falls back automatically to CPU Chromium compositing, CPU `Kokoro-82M` TTS, and `libx264` encoding when GPU/CUDA is unavailable

---

## Install (uv)

```powershell
git clone https://github.com/csharikrishna/math-shorts-studio.git
cd math-shorts-studio

uv sync --frozen --extra kokoro
Copy-Item .env.example .env   # Optional: API keys, voice, or encoder overrides
```

Run commands directly from the Git checkout; rendering depends on `assets/`, `scenes/`, `plans/`, and Git provenance.

---

## Quick Start

### 1. Reviewed K–12 Web Studio

```powershell
uv run --frozen python -m studio.pipeline --studio
# Open http://127.0.0.1:8770/ in your browser
```

### 2. Engineering Math & AI/ML CLI (`studio.advanced`)

```powershell
# List or inspect a capability
uv run --frozen python -m studio.advanced list --domain engineering_math
uv run --frozen python -m studio.advanced describe em.transforms_signals.fourier_series

# Build & verify a plan (deterministic offline)
uv run --frozen python -m studio.advanced plan em.transforms_signals.fourier_series --output build/fourier.json --duration 150 --format widescreen_hd
uv run --frozen python -m studio.advanced verify build/fourier.json

# Render MP4 via HyperFrames
uv run --frozen python -m studio.pipeline --plan build/fourier.json --backend hyperframes --format widescreen_hd --theme dark --output-stem fourier
```

### 3. Saved Fixture & Autonomous CLI (`studio.pipeline`)

```powershell
# Saved fixture (no network calls)
uv run --frozen python -m studio.pipeline --plan plans/zero_point_nine.json --look cinematic
uv run --frozen python -m studio.pipeline --plan plans/euler_identity_rotation.json --backend hyperframes

# Autonomous topic video (requires configured free-tier LLM or local Ollama)
uv run --frozen python -m studio.pipeline --topic "Fourier Series" --format shorts_hd
```

---

## Project Layout

| Directory | Responsibility | Guide |
|---|---|---|
| [`studio/`](studio/README.md) | Core CLI, audio synthesis/mastering, captions, layout, QA, provenance | [`studio/README.md`](studio/README.md) |
| [`studio/mathcore/`](studio/mathcore/README.md) | Pure NumPy/SymPy compute engines (`ml/` + `reference/` differential oracles) | [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) |
| [`studio/engineering_math/`](studio/engineering_math/README.md) | 88 verified Engineering Mathematics capability modules | [`docs/curriculum-coverage.md`](docs/curriculum-coverage.md) |
| [`studio/ai_ml/`](studio/ai_ml/README.md) | 88 verified AI & Machine Learning capability modules | [`docs/curriculum-coverage.md`](docs/curriculum-coverage.md) |
| [`studio/advanced/`](studio/advanced/README.md) | V6 contracts, declarative visuals, free-tier director, planner, harness | [`docs/V6_CAPABILITY_GUIDE.md`](docs/V6_CAPABILITY_GUIDE.md) |
| [`studio/education/`](studio/education/README.md) | K–12 capability contracts, exact rational math, frozen drafts, studio HTTP UI | [`docs/K12_EVALUATION_AND_COVERAGE.md`](docs/K12_EVALUATION_AND_COVERAGE.md) |
| [`studio/renderers/`](studio/renderers/README.md) | Shared `RenderBackend` + HyperFrames (HTML5/SVG/KaTeX/CDP), ManimGX, Hybrid | [`studio/renderers/README.md`](studio/renderers/README.md) |
| [`scenes/`](scenes/README.md) | ManimGX scene implementations and handwritten showcase scripts | [`scenes/README.md`](scenes/README.md) |
| [`plans/`](plans/README.md) | Active sample & test fixture JSON plans (7 files) | [`plans/README.md`](plans/README.md) |
| [`scripts/`](scripts/README.md) | Maintained developer tools (`check_capabilities.py`, `build_longform_demo.py`) | [`scripts/README.md`](scripts/README.md) |
| [`tests/`](tests/README.md) | Regression, Chromium semantic/UI, mathcore, V6, and release-gate suites | [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md) |
| [`docs/`](docs/README.md) | Architecture, dev guide, curriculum coverage, K–12 rubric, release reports | [`docs/README.md`](docs/README.md) |
| [`assets/`](assets/fonts/FONT_MANIFEST.json) | Bundled offline SIL OFL-1.1 fonts & vendored KaTeX `0.19.1` | [`docs/LICENSE_MANIFEST.md`](docs/LICENSE_MANIFEST.md) |

---

## Documentation

- [System Architecture (`docs/ARCHITECTURE.md`)](docs/ARCHITECTURE.md)
- [Developer Guide (`docs/DEVELOPMENT.md`)](docs/DEVELOPMENT.md)
- [V6 Capability Authoring Guide (`docs/V6_CAPABILITY_GUIDE.md`)](docs/V6_CAPABILITY_GUIDE.md)
- [V6 Curriculum Coverage Matrix (`docs/curriculum-coverage.md`)](docs/curriculum-coverage.md)
- [K–12 Evaluation & Coverage (`docs/K12_EVALUATION_AND_COVERAGE.md`)](docs/K12_EVALUATION_AND_COVERAGE.md)
- [V6.0 Acceptance Report (`docs/releases/v6.0-acceptance-report.md`)](docs/releases/v6.0-acceptance-report.md)
- [Changelog (`CHANGELOG.md`)](CHANGELOG.md)

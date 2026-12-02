# Math Shorts Studio

![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-3776AB?logo=python&logoColor=white)
![Package Manager uv](https://img.shields.io/badge/uv-locked-5A45FF)
![Free-Only AI Policy](https://img.shields.io/badge/AI%20Policy-Free%20Tier%20%2F%20Offline%20Fallback-1E8E3E)

**Math Shorts Studio** is a local educational video engineering platform and K–12 mathematical studio for creating verified, beat-synchronized, narration-aligned explanatory math videos. It pairs deterministic symbolic and rational mathematics (`SymPy` and Python `Fraction`) with dual rendering backends (**HyperFrames** HTML5/SVG + Chromium CDP and **ManimGX** Vulkan GPU), local **Kokoro** speech synthesis, **FFmpeg** two-pass loudness mastering, and strict pre/post-render quality assurance.

---

## Key Capabilities

- **Reviewed K–12 Educational Workspace (`--studio`):** Loopback web studio (`127.0.0.1:8770`) covering **20 executable mathematical capabilities** across Classes 1–12, exact teacher-supplied worked examples, assessment objective variants, compound multi-objective lessons (1–3 modules), immutable draft locking, recoverable background jobs, and publication copy generation.
- **V6 Engineering Mathematics & AI/ML Tracks (`studio/mathcore/`, `studio/advanced/`):** **176 capabilities** (**88** `engineering_math` + **88** `ai_ml` across 16 curriculum categories, covering 303/305 topics) backed by NumPy/SymPy engines in `studio/mathcore/` and verified against independent `studio/mathcore/reference/` oracles (`2,179` checks) with computed number traceability and `verify_plan()` tamper checks.
- **Composable Mathematical Scene Engine (`studio/ai/scene_schema.py`):** Declarative object-and-event `VideoPlanV3` schema (`schema_version = "3.0"`) with geometric constructions, linked dynamical simulations (adaptive Cash–Karp RK45, frequency response, Markov chains, optimization, spectral analysis), and safe AST-whitelisted math expressions (zero `eval()` or `exec()`).
- **Semantic Teaching Timelines & Frame Verification:** Spoken `<bookmark/>` timestamps drive keyframed animations (counting groups, number-line hops, fraction subdivisions/accumulations, hundredths decimal grids, progressive equation balance steps, secant-to-tangent sweeps, Riemann rectangles) verified in the exact captured DOM frame.
- **Voice-First Audio & Caption Sync:** Local Kokoro-82M neural TTS (with optional Edge-TTS), pronunciation normalization, procedural NumPy SFX/BGM, two-pass `loudnorm` + `alimiter` mastering (`-15.1` to `-15.5 LUFS`, TruePeak `<= -1.0 dBFS`, `48 kHz`), and word-aligned `CaptionIR` / SRT / VTT exports.
- **Strict QA & Cryptographic Provenance:** 11-category `audit_educational_quality` evaluation producing `REVIEW.json` / `REVIEW.md` and contact sheets, plus SHA-256 bound `.manifest.json` artifacts and a formal `studio.education.release_gate` bundle verifier.

---

## Architecture Overview

```text
  Request / Topic / Exact Inputs
        │
        ▼
  Capabilities & Math Truth  ──►  studio/education/{capabilities,math_engine,worked_inputs}.py
        │                         studio/ai/{scene_schema,validate_scene,math_truth,world_model}.py
        ▼
  Reviewed Draft & Timeline  ──►  studio/education/{reviewed_lesson,planner,director}.py
        │
        ▼
  Speech & Clock Synthesis   ──►  studio/audio/{tts,pronounce,bgm,sfx,master}.py
        │
        ▼
  Dual Rendering Backends    ──►  studio/renderers/hyperframes/  (HTML5/SVG/KaTeX + Chromium CDP)
        │                         studio/renderers/manimgx_backend.py + scenes/composable_scene.py
        ▼
  QA, Provenance & Release   ──►  studio/qa/ + studio/provenance.py + studio/education/release_gate.py
```

| Directory | Responsibility | Guide |
|---|---|---|
| [`studio/`](studio/README.md) | Core Python engine, CLI (`studio.pipeline`), audio, captions, layout, QA, provenance | [studio/README.md](studio/README.md) |
| [`studio/education/`](studio/education/README.md) | K–12 curriculum capabilities, exact math engine, reviewed drafts, loopback HTTP workspace | [studio/education/README.md](studio/education/README.md) |
| [`studio/mathcore/`](studio/mathcore/) | Pure computation engines (`linalg`, `calculus`, `ode`, `signals`, `complex_analysis`, `probability`, `ml/*`) + `reference/` oracles | [V6_0_ENGINEERING_MATH_AI_ML_ARCHITECTURE.md](V6_0_ENGINEERING_MATH_AI_ML_ARCHITECTURE.md) |
| [`studio/engineering_math/`](studio/engineering_math/README.md) & [`studio/ai_ml/`](studio/ai_ml/README.md) | 88 Engineering Math + 88 AI/ML thin verified capability modules | [studio/engineering_math/README.md](studio/engineering_math/README.md) |
| [`studio/advanced/`](studio/advanced/README.md) | V6 capability contracts, `visuals.py`, deterministic/free-tier director, planner, curriculum coverage | [V6_0_CURRICULUM_COVERAGE.md](V6_0_CURRICULUM_COVERAGE.md) |
| [`studio/ai/`](studio/ai/README.md) | Scene schemas, static/semantic validators, AST expression compiler, simulation & AI director | [studio/ai/README.md](studio/ai/README.md) |
| [`studio/renderers/`](studio/renderers/README.md) | `RenderBackend` interface, HyperFrames SVG/CDP pipeline, ManimGX & Hybrid backends | [studio/renderers/README.md](studio/renderers/README.md) |
| [`scenes/`](scenes/README.md) | ManimGX scene implementations (`composable_scene.py`, templates, handwritten showcases) | [scenes/README.md](scenes/README.md) |
| [`plans/`](plans/README.md) | Saved sample & regression JSON plan fixtures | [plans/README.md](plans/README.md) |
| [`scripts/`](scripts/README.md) | Standalone demonstration and helper scripts | [scripts/README.md](scripts/README.md) |
| [`tests/`](tests/README.md) | Unit, integration, Chromium semantic/UI, failure-injection & release-gate suites | [tests/README.md](tests/README.md) |
| [`docs/`](docs/ARCHITECTURE.md) | Architecture, developer guide, K–12 rubric, and verified license manifest | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) |
| [`assets/`](assets/fonts/FONT_MANIFEST.json) | Bundled offline SIL OFL-1.1 fonts (`Inter`, `Source Sans 3`, `STIX Two`) and KaTeX `0.19.1` | [docs/LICENSE_MANIFEST.md](docs/LICENSE_MANIFEST.md) |

---

## Technology Stack

- **Language & Validation:** Python `>= 3.13`, Pydantic v2, SymPy, NumPy, Pillow
- **Rendering:** HyperFrames (offline HTML5 / SVG / KaTeX `0.19.1` + headless Chromium CDP over `websockets`) and ManimGX (`0.1.1`, Vulkan GPU)
- **Speech & Audio:** Kokoro (`0.9.4`, `en_core_web_sm`), Edge-TTS (`7.3.1`), SoundFile, FFmpeg / FFprobe (`h264_nvenc` or `libx264` fallback)
- **Optional AI Providers (Free-Only by Default):** Google Gemini (`google-genai`), NVIDIA NIM, OpenRouter (`:free` enforced), Ollama, `llama.cpp` — with deterministic offline fallback for reviewed K–12 lessons
- **Packaging:** `uv` + `hatchling`

---

## Prerequisites & Installation

### Prerequisites

1. **Python 3.13+** and **[uv](https://docs.astral.sh/uv/)**
2. **FFmpeg** (with **FFprobe** recommended on `PATH`; e.g., `winget install Gyan.FFmpeg` or `choco install ffmpeg` on Windows)
3. **Google Chrome, Chromium, or Microsoft Edge** (required for HyperFrames HTML5/SVG rendering and browser tests)
4. **Target Hardware:** 16 GB system RAM (tested on Windows 11 with NVIDIA GTX 1650, 4 GB VRAM for optional NVENC / Chromium GPU compositing / ManimGX Vulkan acceleration; HyperFrames renders cleanly with CPU fallback)

### Fresh Install

```powershell
git clone https://github.com/csharikrishna/math-shorts-studio.git
cd math-shorts-studio

# Install locked dependencies + local Kokoro neural TTS
uv sync --frozen --extra kokoro
Copy-Item .env.example .env   # PowerShell (use `cp` on macOS/Linux)
```

Run from the source checkout (the editable installation may also expose `math-shorts-studio`). The wheel is a Python packaging artifact, not a standalone distribution: rendering requires the checkout's `assets/`, `scenes/` and `plans/`, and reviewed production evidence requires Git provenance.

*(Note: On first Kokoro run, `hexgrad/Kokoro-82M` weights are downloaded and cached locally; subsequent runs are offline.)*

---

## Configuration & Environment Variables

Copy `.env.example` to `.env` and fill in optional values as needed. Supported settings load at startup; process environment variables take precedence. Restart the studio after editing `.env`. Quoted values and whitespace-delimited inline comments are supported. **Never commit `.env` or API keys.**

```bash
cp .env.example .env
```

Key environment variables (see [`.env.example`](.env.example) for the complete list):

| Variable | Purpose | Default |
|---|---|---|
| `GEMINI_API_KEY` | Optional free-tier Gemini API key for AI director modes | *(unset — deterministic fallback for K–12)* |
| `STUDIO_KOKORO_VOICE` | Kokoro narrator voice (`af_heart`, `am_michael`, `bm_george`, `af_bella`) | Engine default |
| `STUDIO_KOKORO_DEVICE` | Force Kokoro compute device (`auto`, `cpu`, `cuda`) | `auto` |
| `STUDIO_CHROME_BIN` | Custom path to Chrome/Chromium/Edge executable | Auto-detected |
| `STUDIO_CHROME_GPU` | Chromium compositing mode (`auto`, `gpu`, `cpu`) | `auto` |
| `STUDIO_ENCODER` | Video encoder selection (`auto`, `nvenc`, `cpu`) | `auto` |
| `STUDIO_RUN_BROWSER_TESTS` | Set to `1` to enable real Chromium semantic/UI regression tests | `0` |

---

## Usage

### 1. Local K–12 Educational Studio (`--studio`)

```bash
uv run --frozen python -m studio.pipeline --studio
```

Open **`http://127.0.0.1:8770/`** in your browser:

1. Select **Class (1–12)**, **Board** (`CBSE/NCERT` or `curriculum_neutral`), **Objective**, **Difficulty**, **Practice Support**, **Duration**, **Theme**, and **Format**.
2. Optionally enable exact teacher-authored worked inputs (strictly validated; out-of-range inputs are rejected cleanly).
3. Click **Preview lesson** to inspect objectives, worked steps, independent practice MCQs, storyboard, and publication copy.
4. Click **Render reviewed lesson** to render the exact frozen draft to `output/` with QA reports (`REVIEW.json`, `REVIEW.md`), semantic evidence, and `.manifest.json`.

| Format | Resolution | FPS | Recommended Use |
|---|---:|---:|---|
| `widescreen_hd` | `1920 × 1080` | `60` | Landscape HD publication |
| `shorts_hd` | `1080 × 1920` | `60` | Portrait 9:16 HD publication |
| `widescreen_fast` | `1280 × 720` | `30` | Fast landscape iteration |
| `shorts_fast` | `720 × 1280` | `30` | Fast portrait iteration |

### 2. Autonomous CLI & Handwritten Scenes

```bash
# View all CLI flags
uv run --frozen python -m studio.pipeline --help

# Render a saved plan JSON cleanly without any AI call
uv run --frozen python -m studio.pipeline --plan plans/zero_point_nine.json --look cinematic

# Render a saved composable scene plan using HyperFrames
uv run --frozen python -m studio.pipeline --plan plans/euler_identity_rotation.json --backend hyperframes

# Render an autonomous topic (requires provider key / local Ollama)
uv run --frozen python -m studio.pipeline --topic "Why 0.999... equals 1" --format shorts_hd --ai

# Render a handwritten showcase scene directly
uv run --frozen python -m studio.pipeline scenes/taylor_series.py --format widescreen_hd
```

### 3. Release Evidence Verification & V6 Coverage CLI

```bash
uv run --frozen python -m studio.education.release_gate path/to/bundle.zip --commit <40-hex-sha>

# List / plan / verify / report V6 Engineering Math & AI/ML capabilities
uv run --frozen python -m studio.advanced list --domain ai_ml
uv run --frozen python -m studio.advanced plan ml.transformers.scaled_dot_product_attention --output build/v6/attn.json --duration 150
uv run --frozen python -m studio.advanced coverage
```

---

## Running Tests & Verification

```powershell
# Syntax & bytecode compile check
uv run --frozen python -m compileall -q studio scenes scripts tests

# Full regression suite (including real Chromium semantic & responsive UI tests)
$env:STUDIO_RUN_BROWSER_TESTS="1"
uv run --frozen python -W error::ResourceWarning -m unittest discover -s tests -v

# Check trailing whitespace / diff hygiene and lockfile sync
git diff --check
uv lock --check
```

---

## Cache, Output Layout & Known Limitations

- **Output Directory (`output/`):** Reviewed studio renders publish into `output/prod_<job_id>/` alongside frozen `reviewed_lesson.json`, `plan.json`, `instructional_plan.json`, `semantic_schedule.json`, `semantic_evidence.json`, `REVIEW.json`, `REVIEW.md`, `PUBLICATION.json`, `.manifest.json`, and `.srt`/`.vtt` captions. CLI plan renders write `output/{HF|HYB|Scene}_<stem>_<format>.mp4`.
- **Cache Management (`build/`):** Shared atomic TTS speech archives live under `build/shared_cache/voice_segments/` (disable via `STUDIO_SHARED_CACHE=0`), frozen drafts under `build/lesson_drafts/`, and studio queue state in `build/studio_jobs.json`.
- **Supported Deployment & Known Limitations:**
  - Use a Git source checkout (`uv sync --frozen --extra kokoro`); wheel builds test Python packaging and UI assets but are not standalone distributions.
  - Concurrent jobs must never target the same explicit `build_dir`.
  - Default `uv.lock` installs CPU PyTorch (`torch+cpu`), so Kokoro CUDA acceleration is inactive unless CUDA PyTorch wheels are separately installed (CPU fallback runs cleanly).
  - Reviewed K–12 Studio supports **20 verified capability families** across Classes 1–12; open-ended topics outside those capabilities are explicitly rejected in `--studio` (use autonomous CLI `--topic --ai` with a free provider key or local Ollama).

---

## Troubleshooting

- **Missing browser or Kokoro model:** Ensure Chrome/Chromium/Edge and FFmpeg are installed, and run `uv sync --frozen --extra kokoro`. Set `STUDIO_CHROME_BIN` if the browser lives in a non-standard directory.
- **GPU / NVENC startup failures:** Set `STUDIO_KOKORO_DEVICE=cpu`, `STUDIO_CHROME_GPU=cpu`, or `STUDIO_ENCODER=cpu`. Warm Chromium reuse (`STUDIO_CHROME_WARM=1`) is opt-in and off by default.
- **Corrupt workspace job index:** Stop `--studio`, back up `build/studio_jobs.json`, inspect/repair it manually, and restart. The server intentionally refuses to overwrite a corrupt index.
- **QA state is `rejected` or `review_required`:** Inspect `build/<slug>/REVIEW.json`, `REVIEW.md`, and decoded frames—never relax QA gates or publish unapproved outputs.

---

## Contributing & Additional Docs

- Developers: see [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
- AI coding agents: read [AGENTS.md](AGENTS.md) before modifying code.
- Third-party dependency licenses and bundled offline fonts/KaTeX manifests: [docs/LICENSE_MANIFEST.md](docs/LICENSE_MANIFEST.md).
- Superseded historical milestone reports, raw plan dumps, and experimental assets are preserved in local `archives/` (ignored by Git via `.gitignore`).

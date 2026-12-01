# Developer Guide — Setup, Workflows, and Extending Math Shorts Studio

## 1. Local Development Setup

### Prerequisites
- Python **3.13+**
- **[uv](https://docs.astral.sh/uv/)** package manager
- **FFmpeg** and **FFprobe** on `PATH`
- **Google Chrome**, **Chromium**, or **Microsoft Edge** (used for HyperFrames rendering & browser QA)

### Setup Commands

```bash
git clone https://github.com/csharikrishna/math-shorts-studio.git
cd math-shorts-studio
uv sync --frozen --extra kokoro
cp .env.example .env   # Optional: configure GEMINI_API_KEY or override voice/encoder settings
```

### Dependency & Lockfile Hygiene
`uv.lock` is checked into version control and enforced in CI (`uv sync --frozen --extra kokoro`). Whenever you modify `pyproject.toml`, always regenerate and verify the lockfile and built wheel:

```powershell
uv lock
uv lock --check
uv build --wheel
```

---

The supported production installation is a Git source checkout with the locked editable environment. Building a wheel checks Python packaging and UI assets; it does not certify a standalone deployment with external assets or Git-based provenance. Do not install the wheel alone and assume rendering is supported.

## 2. Running the Studio & CLI

### Local Educational Studio
```powershell
uv run --frozen python -m studio.pipeline --studio
# Open http://127.0.0.1:8770/
```

### CLI Examples
```powershell
# Render a saved fixture without network calls
uv run --frozen python -m studio.pipeline --plan plans/zero_point_nine.json --look cinematic
uv run --frozen python -m studio.pipeline --plan plans/euler_identity_rotation.json --backend hyperframes

# Render a handwritten showcase scene
uv run --frozen python -m studio.pipeline scenes/taylor_series.py --format widescreen_hd

# Compare ManimGX vs HyperFrames on a plan
uv run --frozen python -m studio.pipeline --plan plans/euler_identity_rotation.json --benchmark-backends

# Autonomous multi-chapter long-form documentary (requires provider key / Ollama)
uv run --frozen python -m studio.pipeline --topic "Fourier Series" --longform --duration 300 --derive-short
```

---

## 3. Running Tests & CI Checks

Matches [`.github/workflows/verification.yml`](../.github/workflows/verification.yml):

```powershell
# Bytecode check
uv run --frozen python -m compileall -q studio scenes scripts tests

# Full suite (with real headless Chromium checks enabled)
$env:STUDIO_RUN_BROWSER_TESTS="1"
uv run --frozen python -W error::ResourceWarning -m unittest discover -s tests -v

# Git whitespace check
git diff --check
```

---

## 4. Extending the System Safely

### Adding a New K–12 Capability or Assessment Variant
1. **Capability Contract (`studio/education/capabilities.py`):** Define `MathCapability` with grade bands, `required_inputs`, valid input ranges, learning objectives, and anti-keywords so unsupported topics stay explicitly rejected.
2. **Exact Input & Variant Contracts (`studio/education/worked_inputs.py`, `objective_variants.py`):** Define strict typed field constraints (`int`/`number`/`choice`/`int_list`), examples, and cross-field validation.
3. **Deterministic Math & Steps (`studio/education/math_engine.py`, `teaching_steps.py`):** Implement exact `Fraction`/`SymPy` computation and MCQ generation with distinct verified distractors (zero `eval()`).
4. **Lesson Planner & Visual Contracts (`studio/education/planner.py`, `visual_progressions.py`):** Emit `SceneV3` sequences with `<bookmark mark='...'/>` deadlines (`end_anchor_mark`, `expected_end_param`) and `StructuredClaim` records.
5. **Publication Copy (`studio/creative/publication.py`):** Add deterministic templates covering the new capability/variant.
6. **Tests (`tests/`):** Add exact-input, cross-field rejection, semantic deadline, Chromium DOM snapshot, and QA fault-injection tests covering both `widescreen_hd` and `shorts_hd`.

### Adding a New `SceneObject` Kind
Update in lockstep:
- `studio/ai/scene_schema.py` (`ObjectKind` / `SceneObject`)
- `studio/registry/visuals.py` (`VISUAL_COMPONENT_SPECS`)
- `studio/renderers/hyperframes/components.py` and `runtime.py` (+ `semantic_timeline.py` if contracted)
- `scenes/composable_scene.py` (`ComposableScene._build_object`) if ManimGX-supported
- `studio/ai/validate_scene.py` (`validate_scene_plan` / `verify_scene_plan_detailed`)

---

## 5. Cache and configuration lifecycle

The project `.env` loads only recognized application settings at startup, with explicit process settings taking precedence. Restart after changes. Shared TTS entries now publish WAV and word-boundary evidence in a single atomic archive; incomplete entries are regenerated. Existing valid legacy cache pairs can still be read. Do not run concurrent jobs in the same explicit build directory. Captions are regenerated from the current timeline on each HyperFrames render.

## 6. Archiving Instead of Deleting

When retiring outdated scripts, legacy documents, or experimental prototypes, move them into a descriptive subfolder inside `archives/` (`archives/` is listed in `.gitignore`) and document them in `archives/ARCHIVE_MANIFEST.md`. Never delete user outputs (`output/`) or historical drafts silently.

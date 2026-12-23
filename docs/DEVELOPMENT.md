# Developer Guide — Setup, Workflows, and Rules

## 1. Local Development Setup

### Prerequisites
- **Python 3.13+** and **[uv](https://docs.astral.sh/uv/)**
- **FFmpeg** and **FFprobe** on `PATH`
- **Google Chrome**, **Chromium**, or **Microsoft Edge** (HyperFrames rendering and browser QA)

### Environment Setup

```powershell
git clone https://github.com/csharikrishna/math-shorts-studio.git
cd math-shorts-studio
uv sync --frozen --extra kokoro
Copy-Item .env.example .env   # Optional: API keys, voice, or encoder overrides
```

Run from a full Git source checkout with the locked `.venv`. The built wheel checks Python packaging and `workspace_ui` assets and is not a standalone renderer binary (rendering depends on `assets/`, `scenes/`, `plans/`, and Git provenance).

---

## 2. Standard Verification Gate (`AGENTS.md`)

Run these commands cleanly from the repo root in Windows PowerShell before opening or updating a PR:

```powershell
uv lock --check
uv build --wheel
uv run --frozen python -m compileall -q studio scenes scripts tests
$env:STUDIO_RUN_BROWSER_TESTS="1"
uv run --frozen python -W error::ResourceWarning -m unittest discover -s tests -v
uv run --frozen python -m studio.advanced coverage
uv run --frozen python scripts/check_capabilities.py
git diff --check
```

---

## 3. Adding an Engine Function (`studio/mathcore/`)

1. Add the bounded pure-Python/NumPy/SymPy implementation to the relevant module in `studio/mathcore/` or `studio/mathcore/ml/` (share canonical activations from `studio/mathcore/ml/neural.py`; never duplicate).
2. Add an independent differential solver or invariant check using a **different mathematical method** in `studio/mathcore/reference/` (never importing `studio/mathcore/`).
3. Add deterministic unit tests in `tests/test_mathcore*.py` comparing the engine against the oracle plus invalid-input rejection tests.

---

## 4. Adding a V6 Capability (`engineering_math` / `ai_ml`)

Follow [docs/V6_CAPABILITY_GUIDE.md](V6_CAPABILITY_GUIDE.md) strictly alongside the reference package [linear_algebra/](../studio/engineering_math/linear_algebra/__init__.py):

1. Validate inputs with declarative `Param` constraints and `cross_check`.
2. Call `studio/mathcore/` in `compute()` (never implement math algorithms inside a capability module) and record all displayed/spoken values in `evidence` formatted via `fmt()`.
3. Verify against `studio/mathcore/reference/`, closed forms, or SymPy in `oracle()` with `1e-9` relative tolerances and plain ASCII `-` in `Check.detail` strings.
4. Use exact curriculum topic strings from `studio/advanced/curriculum.py`, provide `>= 3` valid examples and `>= 1` invalid example, and register the capability in `CAPABILITIES = (...)`.
5. Run:
   ```powershell
   uv run --frozen python scripts/check_capabilities.py <domain> <id-substring>
   uv run --frozen python -m unittest tests.test_advanced_education -v
   uv run --frozen python -m studio.advanced coverage
   ```

*(For K–12 workspace additions, see `studio/education/capabilities.py`, `worked_inputs.py`, `math_engine/`, `teaching_steps.py`, and `planner/`.)*

---

## 5. Rendering & Reviewing Media

```powershell
# 1. Build a verified plan (use matching --format for plan and pipeline)
uv run --frozen python -m studio.advanced plan ml.unsupervised.kmeans_clustering --output build/v6/kmeans.json --duration 60 --format shorts_hd --theme dark

# 2. Render via HyperFrames (verified renderer for advanced & K-12 lessons)
uv run --frozen python -m studio.pipeline --plan build/v6/kmeans.json --backend hyperframes --format shorts_hd --theme dark --output-stem v6_kmeans

# 3. Inspect QA review & extract frames across scenes with ffmpeg
Get-Content build/backend_hyperframes_v6_kmeans_shorts_hd/REVIEW.md
ffmpeg -y -ss 8 -i output/HF_v6_kmeans_shorts_hd.mp4 -frames:v 1 build/v6/frame_08s.png
```

Inspect `REVIEW.md` and extracted frames directly across all scenes (including recap/summary scenes). Record honest verdicts in `acceptance/v6/media_reviews.json` (`pass` only if no overlapping text, truncated labels, confusing markers, or stale stacked curves exist) and regenerate `docs/curriculum-coverage.md` with `python -m studio.advanced coverage`.

---

## 6. Coding Rules

- **Security & Isolation:** Zero `eval()`, `exec()`, `pickle.load`, `yaml.load`, or `shell=True`. Parse math expressions only through `studio/ai/expr.py` or `studio/education/safe_math.py`. Keep HTTP/CDP servers loopback-only (`127.0.0.1`).
- **Free-Only AI Policy:** Enforce `free_only=True` in `studio/providers/` and `studio/advanced/director.py`; never bill paid APIs or let LLMs invent numbers.
- **No Unnecessary Dependencies:** Work within `pyproject.toml` and `uv.lock`; run `uv lock --check` and `uv build --wheel` if dependencies change.
- **Clean Naming & Archiving:** Name active modules and tests by functional role (no `_v2`, `_new`, `_final` suffixes). Move retired files into `archives/` (`.gitignore`d) and record them in `archives/ARCHIVE_MANIFEST.md` (local/gitignored, absent in clean checkouts).
- **Single Build Directory Safety:** Do not run concurrent render jobs against the same explicit build directory; `.env` loads allowlisted keys at startup.

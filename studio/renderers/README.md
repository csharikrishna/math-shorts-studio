# `studio/renderers/` — Video Rendering Backends

Implements the unified `RenderBackend` abstraction so identical `VideoPlanV3` plans can render through HTML5/SVG (HyperFrames), Vulkan GPU (ManimGX), or per-scene Hybrid routing.

## Key Modules

| Path | Responsibility |
|---|---|
| `__init__.py` | `get_backend()` selector (`manimgx`, `hyperframes`, `hybrid`) and `benchmark_backends()` comparison helper |
| `base.py` | `RenderBackend` abstract interface and `BackendRenderResult` telemetry model |
| `manimgx_backend.py` | Executes `scenes/composable_scene.py` (`ComposableScene`) via `manimgx` + mastering |
| `hybrid.py` | Routes individual scenes cleanly between HyperFrames and ManimGX while preserving segment continuity |
| `scene_state.py` | Cross-renderer `SceneRuntimeState` parity model |
| `hyperframes/` | Offline HTML5/SVG/KaTeX renderer + Chromium CDP capture pipeline |

## `hyperframes/` Pipeline

- `compiler.py` & `components.py` & `svg_math.py`: Compiles `VideoPlanV3` scenes and `LinkedMathModel` sweeps into standalone HTML/SVG, `scene_frame_metadata.json`, and `semantic_schedule.json`.
- `runtime.py` (`runtime_js/`) & `audit.py`: Deterministic browser step runtime (`__HF_STEP_BATCH`), DOM layout overflow/overlap checks, and `window.__HF_SEMANTIC_SNAPSHOT`.
- `semantic_timeline.py`: Maps spoken `<bookmark/>` deadlines to expected DOM states (`number_line`, `counting_group`, `fraction_bar`, `fraction_circle`, `array_grid`, `equation_balance`, `point`, `line`) and reconciles `semantic_evidence.json`.
- `browser.py` & `capture.py`: Loopback HTTP staging (fonts + vendored KaTeX `0.19.1`), headless Chromium CDP management, static-frame batch capture (stopping cleanly on all semantic/audit frames), FFmpeg pipe watchdog, and bounded CPU retry on encoder failure (`assembly.py`).
- `typography.py` & `captions.py`: Offline font/KaTeX staging and `CaptionIR` HTML cue rendering.

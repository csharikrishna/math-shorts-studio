# `studio/renderers/hyperframes/` — HTML5/SVG/KaTeX + Chromium CDP Render Engine

Self-contained offline HTML5/SVG/KaTeX rendering engine capturing deterministic Chromium DevTools Protocol (CDP) frames directly into FFmpeg.

| File | Role |
|---|---|
| `__init__.py` | Re-exports `HyperFramesBackend`, compiler, browser, typography, and path safety helpers |
| `assembly.py` | Orchestrates voice-first audio preparation, HTML/semantic compilation, Chromium CDP capture with bounded CPU/encoder retry (`_encode_with_retry`), QA audit, and `.manifest.json` emission |
| `compiler.py` | Compiles `VideoPlanV3` scenes and `LinkedMathModelSpec` sweeps into standalone HTML5, `scene_frame_metadata.json`, and `semantic_schedule.json` |
| `components.py` | Translates `SceneObject` specs and `SweepKeyframe` series into positioned SVG/DOM element payloads |
| `svg_math.py` | Renders deterministic mathematical plots, Riemann regions, polygons, axes, and curves inside SVG viewports |
| `runtime.py` & `runtime_js/` | Embedded offline browser JS engine (`renderAtTime`, `__HF_STEP_BATCH`, `__HF_SEMANTIC_SNAPSHOT`, `__HF_SEEK`) |
| `audit.py` | Browser-side `AUDIT_JS_SNIPPET` (`window.__HF_AUDIT_LAYOUT`) detecting DOM clipping, overlap, and empty panels during capture |
| `semantic_timeline.py` | Spoken-bookmark deadline contracts (`deadline_window`, `checkpoint`, `schedule_frames`) and DOM observation verification (`verify_evidence`, `verify_plan_schedule`) |
| `browser.py` | Cross-platform Chrome/Chromium/Edge discovery, loopback HTTP server, CDP WebSocket client, optional opt-in warm browser lease, and OS process-tree RAM helpers |
| `capture.py` | Deterministic CDP frame-stepping loop, static-frame batching (never skipping audit or semantic deadline frames), `window.__HF_SEMANTIC_SNAPSHOT` collection, and `_PipeWatchdog` |
| `captions.py` | Converts `CaptionIR` beats/words into synchronized HTML caption tracks and active-word highlights |
| `typography.py` | Stages verified OFL fonts and offline KaTeX `0.19.1` assets into rendered site directories (`stage_fonts_to_site`, `stage_katex_to_site`) |

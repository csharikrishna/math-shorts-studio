# `studio/` — Core Video & Educational Engine

Authoritative Python package powering both the reviewed K–12 Educational Workspace (`studio.pipeline --studio`) and the autonomous/handwritten math rendering pipelines.

## Top-Level Modules & Subpackages

| Path | Responsibility |
|---|---|
| `pipeline.py` | Main CLI entry point (`--studio`, `--plan`, `--topic`, `--longform`, `--benchmark-backends`, handwritten scene runner) |
| `config.py` & `paths.py` | Video formats (`FORMATS`), design themes (`THEMES`), typography env defaults, and centralized `STUDIO_*` path discovery |
| `longform.py` & `longform_engine/` | Multi-chapter autonomous documentary orchestration + derived 9:16 Short composition |
| `scene.py` | Beat-synchronized ManimGX base classes (`StoryScene`, `Story3DScene`) |
| `timeline.py` | Unified `MasterTimeline` clock and `.srt` / `.vtt` / transcript exports |
| `repair.py` | Deterministic post-validation layout and keyframe repair (`repair_scene_deterministically`) |
| `provenance.py` | Cryptographic `ProductionManifest` creation, FFprobe/MP4 stream probing, SHA-256 verification |
| `preview.py` & `geometry4d.py` | Offline HTML scene preview helper and 4D regular polytope projections |
| `education/` | Reviewed K–12 lesson engine, loopback studio server, and release gate — see [education/README.md](education/README.md) |
| `ai/` | Declarative scene schemas, validators, AST sandbox, math verification, simulation, and AI director — see [ai/README.md](ai/README.md) |
| `renderers/` | `RenderBackend` implementations (`hyperframes/`, `manimgx_backend.py`, `hybrid.py`) — see [renderers/README.md](renderers/README.md) |
| `audio/` | Kokoro/Edge TTS synthesis, math pronunciation, procedural SFX/BGM, and FFmpeg mastering — see [audio/README.md](audio/README.md) |
| `qa/` | 11-category pre/post-render quality audit (`audit_educational_quality`) and decoded frame checks — see [qa/README.md](qa/README.md) |
| `captions/`, `layout/`, `design/` | `CaptionIR` data model & ASS export, adaptive pixel-box solver, pinned SIL OFL fonts |
| `providers/`, `creative/`, `registry/`, `storage/`, `storyboard/` | Free-only LLM clients, `ScriptIR` & publication copy, verified component contracts, SQLite job cache, storyboard/review models |

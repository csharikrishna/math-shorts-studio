# `studio/creative/` — Creative Strategy, Script IR & Publication Copy

Separates pedagogical structure, narration dialogue modes, and publication copy from visual rendering code.

| File | Role |
|---|---|
| `__init__.py` | Public creative package exports (`CreativeDirector`, `CreativeBrief`, `ScriptIR`, `StoryboardPlan`, etc.) |
| `models.py` | Typed Pydantic models (`ExplanationStrategyKind`, `NarrationMode`, `SpeakerRole`, `VisualStrategy`, `CreativeBrief`) |
| `script_ir.py` | `ScriptIR` canonical spoken-script schema, bookmark/narration validation (`validate_script_ir`), and beat derivation |
| `dialogue.py` | Multi-speaker and pedagogical dialogue orchestration (`single_educator`, `conversational_explainer`, `socratic`, `discussion`, etc.) |
| `director.py` | `CreativeDirector` generating `CreativeBrief` and locked `ScriptIR` before visual scene planning |
| `publication.py` | Bounded publication metadata (`PublicationText`: title, hook, caption, hashtags) with deterministic K–12 fallback and optional free-provider polish |

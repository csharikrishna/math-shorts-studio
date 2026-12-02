# `studio/storyboard/` — Storyboard & Educational QA Models

Defines the structured shot-by-shot storyboard and 11-category review report models exported alongside rendered videos.

| File | Role |
|---|---|
| `__init__.py` | Exports storyboard and review models/exporters (`Storyboard`, `VideoReviewReport`, `storyboard_from_scene_plan`, `export_storyboard_md`, `export_review_md`) |
| `model.py` | Pydantic definitions (`Storyboard`, `StoryboardShot`, `VisualReviewNote`, `ProductionState`, `VerificationCoverageSummary`, `VideoReviewReport`) and Markdown serializers |

## Must Not Do
- Never bypass QA category validation or synthesize passing metrics without measured checks.

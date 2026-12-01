# `studio/education/workspace_ui/` — Loopback K–12 Studio Frontend

Static HTML/CSS/JS workspace served exclusively on `127.0.0.1` by `studio/education/studio_app.py` with strict CSP enforcement (`default-src 'self'`, `form-action 'none'`, zero inline `<script>`/`<style>`). Automatically packaged inside wheel distributions.

| File | Role |
|---|---|
| `index.html` | Workspace shell: Class 1–12 & topic controls, exact teacher input panel, lesson preview pane, output library, and production job queue |
| `studio.css` | Responsive three-column desktop, tablet, and mobile layout styles with high-contrast accessible form controls |
| `studio.js` | Client controller: loads `/api/capabilities`, dynamically renders `worked_inputs` and `objective_variants` controls, triggers `/api/preview` and `/api/render`, polls `/api/jobs`, and renders storyboard/QA/publication views |

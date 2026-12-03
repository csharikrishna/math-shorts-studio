"""Centralized, environment-configurable path resolution for Math Shorts Studio.

All project directories (build, output, assets, plans, scenes, docs, acceptance,
job stores, and shared caches) and OS browser search roots resolve from one
module without hardcoded drive letters, brittle ``parents[N]`` offsets, or
current-working-directory assumptions.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path


def discover_project_root(start: Path | None = None) -> Path:
    """Resolve the repository root via ``STUDIO_ROOT`` or marker discovery."""
    override = os.environ.get("STUDIO_ROOT", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    here = (start or Path(__file__)).resolve()
    search_roots = [here] if here.is_dir() else list(here.parents)
    for candidate in search_roots:
        if (candidate / "pyproject.toml").is_file():
            return candidate
    for candidate in search_roots:
        if (candidate / ".git").exists():
            return candidate
    return Path(__file__).resolve().parent.parent


PROJECT_ROOT: Path = discover_project_root()


def _path_override(env_var: str, fallback: Path) -> Path:
    raw = os.environ.get(env_var, "").strip()
    if not raw:
        return fallback
    p = Path(raw).expanduser()
    return p if p.is_absolute() else (project_root() / p)


def project_root() -> Path:
    """Return the active project root (honoring ``STUDIO_ROOT`` if set at runtime)."""
    if os.environ.get("STUDIO_ROOT", "").strip():
        return discover_project_root()
    return PROJECT_ROOT


def build_dir() -> Path:
    """Return the build working directory (``STUDIO_BUILD_DIR`` or ``<root>/build``)."""
    return _path_override("STUDIO_BUILD_DIR", project_root() / "build")


def output_dir() -> Path:
    """Return the rendered MP4 output directory (``STUDIO_OUTPUT_DIR`` or ``<root>/output``)."""
    return _path_override("STUDIO_OUTPUT_DIR", project_root() / "output")


def assets_dir() -> Path:
    """Return the static assets directory (``STUDIO_ASSETS_DIR`` or ``<root>/assets``)."""
    return _path_override("STUDIO_ASSETS_DIR", project_root() / "assets")


def fonts_dir() -> Path:
    """Return the bundled offline fonts directory."""
    return _path_override("STUDIO_FONTS_DIR", assets_dir() / "fonts")


def katex_dir() -> Path:
    """Return the vendored offline KaTeX directory."""
    return _path_override("STUDIO_KATEX_DIR", assets_dir() / "vendor" / "katex")


def plans_dir() -> Path:
    """Return the fixture plans directory."""
    return _path_override("STUDIO_PLANS_DIR", project_root() / "plans")


def scenes_dir() -> Path:
    """Return the ManimGX scenes directory."""
    return project_root() / "scenes"


def docs_dir() -> Path:
    """Return the documentation directory."""
    return project_root() / "docs"


def acceptance_dir() -> Path:
    """Return the V6 acceptance output directory."""
    return _path_override("STUDIO_ACCEPTANCE_DIR", project_root() / "acceptance" / "v6")


def jobs_db_path() -> Path:
    """Return the SQLite pipeline job store path."""
    return _path_override("STUDIO_JOBS_DB", build_dir() / "studio_jobs.db")


def studio_jobs_json_path() -> Path:
    """Return the K-12 Studio HTTP job queue store path."""
    return _path_override("STUDIO_JOBS_JSON", build_dir() / "studio_jobs.json")


def shared_cache_dir(kind: str | None = None) -> Path:
    """Return the cross-format shared audio/SFX cache directory."""
    base = _path_override("STUDIO_SHARED_CACHE_DIR", build_dir() / "shared_cache")
    return (base / kind) if kind else base


def curriculum_coverage_md_path() -> Path:
    """Return the generated curriculum coverage markdown report path."""
    return docs_dir() / "curriculum-coverage.md"


def scene_script_path(filename: str) -> Path:
    """Resolve a scene script filename inside ``scenes_dir()``."""
    return scenes_dir() / filename


def plan_path(filename: str) -> Path:
    """Resolve a fixture plan filename inside ``plans_dir()``."""
    return plans_dir() / filename


def default_chrome_candidates() -> list[str]:
    """Return OS-aware local Chrome/Chromium/Edge binary candidates without hardcoded paths."""
    candidates: list[str] = []
    for env_key in ("STUDIO_CHROME_BIN", "CHROME_PATH", "PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH"):
        val = os.environ.get(env_key, "").strip()
        if val:
            candidates.append(val)

    for cmd in ("google-chrome", "chromium", "chromium-browser", "chrome", "msedge"):
        found = shutil.which(cmd)
        if found:
            candidates.append(found)

    if os.name == "nt":
        win_roots = [
            os.environ.get("PROGRAMFILES", ""),
            os.environ.get("PROGRAMFILES(X86)", ""),
            os.environ.get("ProgramW6432", ""),
            os.environ.get("LOCALAPPDATA", ""),
        ]
        win_suffixes = (
            ("Google", "Chrome", "Application", "chrome.exe"),
            ("Microsoft", "Edge", "Application", "msedge.exe"),
            ("Chromium", "Application", "chrome.exe"),
        )
        for root_env in win_roots:
            if not root_env:
                continue
            base = Path(root_env)
            for parts in win_suffixes:
                candidates.append(str(base.joinpath(*parts)))
    elif sys.platform == "darwin":
        mac_apps = (
            Path("/Applications") / "Google Chrome.app" / "Contents" / "MacOS" / "Google Chrome",
            Path("/Applications") / "Microsoft Edge.app" / "Contents" / "MacOS" / "Microsoft Edge",
            Path("/Applications") / "Chromium.app" / "Contents" / "MacOS" / "Chromium",
        )
        candidates.extend(str(p) for p in mac_apps)

    seen: set[str] = set()
    unique: list[str] = []
    for item in candidates:
        if item and item not in seen:
            seen.add(item)
            unique.append(item)
    return unique

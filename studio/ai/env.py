"""Local project configuration and API credentials; values are never logged."""

from __future__ import annotations

import os
import re
from pathlib import Path

from studio.paths import PROJECT_ROOT

KEY_NAMES = ("GEMINI_API_KEY", "GOOGLE_API_KEY", "gemini_api", "GEMINI_API")
NVIDIA_KEY_NAMES = ("NVIDIA_API_KEY", "NVAPI_KEY", "nvidia_api_key")


def _read_dotenv(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :]
        key, _, val = line.partition("=")
        val = val.strip()
        if val.startswith(("'", '"')):
            end = val.find(val[0], 1)
            if end < 0 or (val[end + 1:].strip() and not val[end + 1:].strip().startswith("#")):
                continue
            val = val[1:end]
        else:
            val = re.split(r"\s+#", val, maxsplit=1)[0].strip()
        values[key.strip()] = val
    return values


# Only application configuration is loaded. Never import arbitrary PATH, PYTHONPATH,
# interpreter or shell variables from a project file.
_CONFIG_KEYS = frozenset((
    *KEY_NAMES, *NVIDIA_KEY_NAMES, "GEMINI_MODEL", "NVIDIA_MODEL",
    "NVIDIA_BASE_URL", "OPENROUTER_API_KEY", "OLLAMA_BASE_URL", "LLAMACPP_BASE_URL",
    "CHROME_PATH", "STUDIO_KOKORO_VOICE", "STUDIO_KOKORO_DEVICE",
    "STUDIO_EDGE_CONCURRENCY", "STUDIO_ENCODER", "STUDIO_NVENC_PRESET",
    "STUDIO_HF_NVENC_CQ", "STUDIO_BACKEND", "STUDIO_CHROME_BIN",
    "STUDIO_CHROME_GPU", "STUDIO_CHROME_WARM", "STUDIO_CAPTION_FONT",
    "STUDIO_HEADER_FONT", "STUDIO_MATH_SERIF_FONT", "STUDIO_CAPTION_STYLE",
    "STUDIO_UI", "STUDIO_LOOK_DEFAULT", "STUDIO_LLM_WORKERS", "STUDIO_HF_WORKERS",
    "STUDIO_HYB_WORKERS", "STUDIO_SHARED_CACHE", "STUDIO_RUN_BROWSER_TESTS",
    "STUDIO_SCENE_LLM_REPAIR", "STUDIO_SCENE_PREVIEW_REPAIR",
    "STUDIO_ROOT", "STUDIO_BUILD_DIR", "STUDIO_OUTPUT_DIR", "STUDIO_ASSETS_DIR",
    "STUDIO_FONTS_DIR", "STUDIO_KATEX_DIR", "STUDIO_PLANS_DIR",
    "STUDIO_ACCEPTANCE_DIR", "STUDIO_JOBS_DB", "STUDIO_JOBS_JSON",
    "STUDIO_SHARED_CACHE_DIR", "PROGRAMFILES", "PROGRAMFILES(X86)", "ProgramW6432", "LOCALAPPDATA",
))


def load_project_env(path: Path | None = None) -> None:
    """Read supported settings once at startup; explicit process settings win."""
    for key, value in _read_dotenv(path if path is not None else PROJECT_ROOT / ".env").items():
        if key in _CONFIG_KEYS and value:
            os.environ.setdefault(key, value)


def _resolve_env_key(names: tuple[str, ...], error_msg: str) -> str:
    """Resolve an API key from process env first, then the project's .env file."""
    for name in names:
        if os.environ.get(name):
            return os.environ[name]
    dot = _read_dotenv(PROJECT_ROOT / ".env")
    for name in names:
        if dot.get(name):
            return dot[name]
    raise RuntimeError(error_msg)


def gemini_api_key() -> str:
    """Resolve the Gemini key from the process env, then the project's .env file."""
    return _resolve_env_key(
        KEY_NAMES,
        "No Gemini API key found. Set GEMINI_API_KEY (or gemini_api) in the environment or in .env.",
    )


def nvidia_api_key() -> str:
    """Resolve the NVIDIA NIM API key from the process env, then the project's .env file."""
    return _resolve_env_key(
        NVIDIA_KEY_NAMES,
        "No NVIDIA API key found. Set NVIDIA_API_KEY in the environment or in .env.",
    )

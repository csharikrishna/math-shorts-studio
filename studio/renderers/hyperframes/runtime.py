"""Deterministic JavaScript timeline & vector/DOM runtime assembler for HyperFrames."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from studio.renderers.hyperframes.audit import AUDIT_JS_SNIPPET

_JS_PARTS = ("core.js", "plots.js", "widgets.js", "overlay_and_api.js")
_RUNTIME_JS_DIR = Path(__file__).resolve().parent / "runtime_js"


@lru_cache(maxsize=1)
def _load_runtime_body() -> str:
    return "\n".join((_RUNTIME_JS_DIR / name).read_text(encoding="utf-8") for name in _JS_PARTS)


_STEP_API_JS = """
  window.__HF_STEP = (t, doAudit) => {
    const ts = Number(t) || 0;
    const sig = computeRenderSig(ts);
    const changed = sig !== prevSig;
    if (changed) {
      prevSig = sig;
      renderAtTime(ts);
    }
    const issues = doAudit ? window.__HF_AUDIT_LAYOUT() : [];
    return { changed, issues };
  };
  window.__HF_STEP_BATCH = (startIdx, maxRun, fps, nextAuditIdx) => {
    const s0 = startIdx | 0;
    const ts = s0 / fps;
    const sig0 = computeRenderSig(ts);
    const changed = sig0 !== prevSig;
    if (changed) {
      prevSig = sig0;
      renderAtTime(ts);
    }
    const issues = (s0 === nextAuditIdx) ? window.__HF_AUDIT_LAYOUT() : [];
    let runLen = 1;
    const lim = Math.max(1, maxRun | 0);
    while (s0 !== nextAuditIdx && runLen < lim) {
      const fi = s0 + runLen;
      if (fi === nextAuditIdx) break;
      if (computeRenderSig(fi / fps) !== prevSig) break;
      runLen += 1;
    }
    return { changed, runLen, issues };
  };

  renderAtTime(0);
"""


def build_runtime_js(payload_json: str) -> str:
    """Return deterministic offline SVG/HTML Motion runtime script block."""
    body = _load_runtime_body()
    return (
        "\n(() => {\n"
        f"  const DATA = {payload_json};\n"
        '  const SVG_NS = "http://www.w3.org/2000/svg";\n'
        '  const layers = document.getElementById("svg-layers");\n'
        '  const overlay = document.getElementById("html-overlay");\n'
        '  const spBadge = document.getElementById("speaker-badge");\n'
        '  const capText = document.getElementById("caption-text");\n'
        f"{body}\n"
        f"{AUDIT_JS_SNIPPET}\n"
        f"{_STEP_API_JS}"
        "})();\n"
    )

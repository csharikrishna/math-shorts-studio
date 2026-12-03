"""Registry-wide verification harness and the V6 coverage reports it produces.

For every registered capability: every example must pass its oracle deterministically,
every invalid example must be rejected, lessons must build and re-verify in three
audience/format/duration configurations, and the HyperFrames compiler must accept the
plan (HTML/SVG compilation only - no frame capture, which is media verification).
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import time
from typing import Any

from studio.advanced.curriculum import CURRICULUM, coverage, load_media_reviews, validate_topic_names
from studio.advanced.registry import all_capabilities
from studio.paths import curriculum_coverage_md_path

CONFIGS = (("widescreen_hd", "undergraduate_beginner", 150.0), ("shorts_hd", "exam_preparation", 60.0),
           ("widescreen_hd", "postgraduate", 400.0))


def check_capability(cap: Any, *, compile_renderer: bool = True) -> dict[str, Any]:
    from studio.advanced.planner import build_lesson, verify_plan
    from studio.advanced.verification import verify_run

    out: dict[str, Any] = {"id": cap.id, "errors": [], "examples": 0, "oracle_checks": 0}
    t0 = time.perf_counter()
    oracle_ok = True
    for ex in cap.examples:
        try:
            rep = verify_run(cap, ex)
            out["examples"] += 1
            out["oracle_checks"] += len(rep["checks"])
            if not rep["passed"]:
                oracle_ok = False
                out["errors"].append(f"oracle/determinism failed for {ex}: "
                                     f"{[c['name'] for c in rep['checks'] if not c['passed']]}")
        except Exception as exc:  # noqa: BLE001 - harness records every failure
            oracle_ok = False
            out["errors"].append(f"example {ex} raised {type(exc).__name__}: {exc}")
    for bad in cap.invalid_examples:
        try:
            cap.compute(cap.validate_inputs(bad))
            out["errors"].append(f"invalid input accepted: {bad}")
        except Exception:  # noqa: BLE001 - rejection is the expected outcome
            pass
    plans_ok, compiled = True, False
    for fmt_, aud, dur in CONFIGS:
        try:
            plan = build_lesson(cap.id, cap.examples[0], format_name=fmt_, audience=aud, duration_s=dur)
            verify_plan(plan)
            if compile_renderer and not compiled:
                from studio.design.spec import default_design_spec
                from studio.renderers.hyperframes.compiler import compile_plan_to_html

                html, _ = compile_plan_to_html(plan, default_design_spec(format_name=fmt_))
                compiled = bool(html)
        except Exception as exc:  # noqa: BLE001
            plans_ok = False
            out["errors"].append(f"lesson {fmt_}/{aud}/{dur}: {type(exc).__name__}: {str(exc)[:300]}")
    out.update(oracle_passed=oracle_ok and out["examples"] == len(cap.examples),
               plan_verified=plans_ok and oracle_ok, renderer_compiled=compiled and plans_ok,
               seconds=round(time.perf_counter() - t0, 2))
    return out


def run_harness(*, compile_renderer: bool = True) -> dict[str, dict[str, Any]]:
    return {cap.id: check_capability(cap, compile_renderer=compile_renderer) for cap in all_capabilities()}


def _md_table(rows: list[dict[str, Any]]) -> str:
    lines = ["| Domain | Category | Topic | Capability | Status | Media | Limitations |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        caps = "<br>".join(f"`{c}`" for c in r["capability_ids"]) or "—"
        lines.append(f"| {r['domain']} | {r['category']} | {r['topic']} | {caps} | {r['status']} | {r['media']} | "
                     f"{r['limitations'].replace('|', '/')[:140]} |")
    return "\n".join(lines)


def write_reports(out_dir: Path, *, coverage_md: Path | None = None) -> list[Path]:
    coverage_md = Path(coverage_md) if coverage_md is not None else curriculum_coverage_md_path()
    caps = all_capabilities()
    topic_errors = validate_topic_names(caps)
    harness = run_harness()
    media = load_media_reviews(Path(out_dir) / "media_reviews.json")
    rows = coverage(caps, harness, media)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    registry_path = out_dir / "capability_registry.json"
    registry_path.write_text(json.dumps({"capabilities": [c.describe() | {"harness": harness[c.id]} for c in caps]},
                                        indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    cov_path = out_dir / "curriculum_coverage.json"
    cov_path.write_text(json.dumps({"topics": rows, "topic_name_errors": topic_errors}, indent=1, ensure_ascii=False) + "\n",
                        encoding="utf-8")

    per_domain = {d: Counter() for d in CURRICULUM}
    for c in caps:
        h = harness[c.id]
        per_domain[c.domain]["capabilities"] += 1
        per_domain[c.domain]["plan_verified"] += int(h["plan_verified"])
        per_domain[c.domain]["renderer_compiled"] += int(h["renderer_compiled"])
        per_domain[c.domain]["media_verified"] += int(media.get(c.id, {}).get("verdict") == "pass")
    topic_counts = {d: Counter(r["status"] for r in rows if r["domain"] == d) for d in CURRICULUM}
    failing = {cid: h["errors"] for cid, h in harness.items() if h["errors"]}
    summary = ["# V6.0 Curriculum Coverage", "",
               "Generated by `python -m studio.advanced coverage` from the live registry and harness; do not edit by hand.", "",
               "## Capabilities per domain", "",
               "| Domain | Capabilities | Plan verified | Renderer compiled | Media verified |", "|---|---|---|---|---|"]
    for d, cnt in per_domain.items():
        summary.append(f"| {d} | {cnt['capabilities']} | {cnt['plan_verified']} | {cnt['renderer_compiled']} | {cnt['media_verified']} |")
    summary += ["", "## Curriculum topics by status", "", "| Domain | " + " | ".join(
        ("Not started", "Computation implemented", "Plan verified", "Renderer integrated", "Media verified")) + " | Total |",
                "|---|---|---|---|---|---|---|"]
    for d, cnt in topic_counts.items():
        summary.append(f"| {d} | " + " | ".join(str(cnt.get(s, 0)) for s in (
            "Not started", "Computation implemented", "Plan verified", "Renderer integrated", "Media verified"))
                       + f" | {sum(cnt.values())} |")
    summary += ["", "Status meanings: *Plan verified* = oracle agreement on every example, invalid inputs rejected, lessons "
                "built and reproduced for three audience/format/duration configurations with all scene claims recomputed. "
                "*Renderer integrated* = additionally compiled by the HyperFrames compiler. *Media verified* = an actual "
                "render was reviewed frame by frame (see `acceptance/v6/media_reviews.json`).", ""]
    if topic_errors:
        summary += ["## Topic-name errors", "", *[f"- {e}" for e in topic_errors], ""]
    if failing:
        summary += ["## Harness failures", "", *[f"- `{cid}`: {errs[0]}" for cid, errs in failing.items()], ""]
    summary += ["## Topic matrix", "", _md_table(rows), ""]
    coverage_md.write_text("\n".join(summary), encoding="utf-8")
    return [registry_path, cov_path, coverage_md]

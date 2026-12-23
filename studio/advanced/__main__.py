"""Advanced lessons CLI (engineering mathematics and AI/ML).

    python -m studio.advanced list [--domain ai_ml]
    python -m studio.advanced describe ml.transformers.scaled_attention
    python -m studio.advanced plan <capability> --output plan.json [--inputs in.json] [--audience ...] [--duration 150] [--style ...] [--llm] [--force]
    python -m studio.advanced shot <shot_id> --output plan.json [--format shorts_hd] [--theme dark] [--force]
    python -m studio.advanced shots --month 1 --out-dir build/month1 [--format shorts_hd] [--theme dark] [--workers 4]
    python -m studio.advanced verify plan.json
    python -m studio.advanced coverage [--out-dir acceptance/v6]

Note: `plan` and `shot` refuse to overwrite an existing --output file unless --force is passed.
`shots` writes summary.json and exits 1 if any shot build fails.

Related `studio.pipeline` workflows:
    python -m studio.pipeline --plan plan.json --backend hyperframes --format <same format>
    python -m studio.pipeline --longform --topic "..." [--duration 300] [--derive-short]
    python -m studio.pipeline --studio
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

from studio.advanced.capability import DOMAINS
from studio.advanced.director import AUDIENCES, STRATEGIES
from studio.config import FORMATS
from studio.paths import acceptance_dir

MAX_INPUT_BYTES = 65536


def _write_output_json(path: Path, text: str, *, force: bool = False) -> None:
    """Write JSON output, refusing to overwrite an existing file unless --force is set."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if force:
        path.write_text(text, encoding="utf-8")
    else:
        with path.open("x", encoding="utf-8") as fh:
            fh.write(text)


def _cmd_list(args) -> None:
    from studio.advanced.registry import all_capabilities

    for cap in all_capabilities(args.domain):
        print(f"{cap.id:60s} {cap.difficulty:12s} {cap.title}")


def _cmd_describe(args) -> None:
    from studio.advanced.registry import resolve

    print(json.dumps(resolve(args.capability).describe(), indent=2, ensure_ascii=False))


def _cmd_plan(args) -> None:
    from studio.advanced.planner import build_lesson

    inputs = None
    if args.inputs:
        if args.inputs.stat().st_size > MAX_INPUT_BYTES:
            raise ValueError("parameter file exceeds 64 KiB")
        inputs = json.loads(args.inputs.read_text(encoding="utf-8"))
    provider = None
    if args.llm:
        from studio.providers.gemini import GeminiProvider

        provider = GeminiProvider(free_only=True)
    plan = build_lesson(args.capability, inputs, format_name=args.format, theme=args.theme, audience=args.audience,
                        duration_s=args.duration, style=args.style, provider=provider)
    _write_output_json(args.output, plan.model_dump_json(indent=2) + "\n", force=args.force)
    tp = plan.instructional_provenance[0]["teaching_plan"]
    print(f"{args.output}  ({len(plan.scenes)} scenes, {tp['strategy']}, {tp['tier']}, director={tp['source']})")


def _cmd_verify(args) -> None:
    from studio.advanced.planner import verify_plan
    from studio.ai.scene_schema import VideoPlanV3

    print(json.dumps(verify_plan(VideoPlanV3.model_validate_json(args.plan.read_text(encoding="utf-8")))))
    print("Reproduced from provenance (math + plan); this is not rendered-media acceptance.")


def _cmd_coverage(args) -> None:
    from studio.advanced.report import write_reports

    paths = write_reports(args.out_dir)
    print("\n".join(str(p) for p in paths))


def _cmd_shot(args) -> None:
    from studio.advanced.planner import build_shot

    plan = build_shot(args.shot_id, format_name=args.format, theme=args.theme)
    _write_output_json(args.output, plan.model_dump_json(indent=2) + "\n", force=args.force)
    shot_meta = plan.instructional_provenance[0]["shot"]
    print(f"{args.output}  ({shot_meta['angle']}, {len(plan.scenes)} scenes, {plan.target_duration_s:.1f}s)")


def _build_one_shot_to_disk(task: tuple[str, str, str, str]) -> tuple[str, float | None, str, str]:
    sid, out_dir_str, fmt, theme = task
    from studio.advanced.planner import build_shot

    try:
        plan = build_shot(sid, format_name=fmt, theme=theme)
        p_out = Path(out_dir_str) / f"{sid}.json"
        p_out.write_text(plan.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return sid, plan.target_duration_s, str(p_out), ""
    except Exception as exc:  # noqa: BLE001
        return sid, None, "", str(exc)


def _cmd_shots(args) -> None:
    from studio.advanced.shots import load_roadmap

    rm = load_roadmap()
    arcs = {a["arc_id"]: a for a in rm.get("arcs", [])}
    months = {int(m["month"]): m for m in rm.get("months", [])}
    if args.month not in months:
        raise ValueError(f"month {args.month} not found in roadmap (available: {sorted(months)})")
    shot_ids: list[str] = []
    for arc_id in months[args.month].get("videos", []):
        shot_ids.extend(arcs.get(arc_id, {}).get("shot_ids", []))
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    built: list[dict[str, object]] = []
    failed: list[dict[str, str]] = []
    tasks = [(sid, str(out_dir), args.format, args.theme) for sid in shot_ids]
    workers = max(1, int(getattr(args, "workers", 1)))
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_build_one_shot_to_disk, tasks))
    else:
        results = [_build_one_shot_to_disk(t) for t in tasks]
    for sid, dur, path_str, err in results:
        if err:
            failed.append({"shot_id": sid, "reason": err})
        else:
            built.append({"shot_id": sid, "duration_s": dur, "path": path_str})
    summary = {"month": args.month, "total": len(shot_ids), "built": len(built), "failed": len(failed), "plans": built, "failures": failed}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"month": args.month, "total": len(shot_ids), "built": len(built), "failed": len(failed), "summary": str(out_dir / "summary.json")}, indent=2))
    if failed:
        for f in failed[:10]:
            print(f"  FAILED {f['shot_id']}: {f['reason']}", file=sys.stderr)
        raise SystemExit(1)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m studio.advanced", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("list", help="List implemented capabilities")
    p.add_argument("--domain", choices=DOMAINS)
    p = sub.add_parser("describe", help="Show a capability's parameters, assumptions and oracle")
    p.add_argument("capability")
    p = sub.add_parser("plan", help="Build a verified VideoPlanV3 lesson")
    p.add_argument("capability", help="Capability id or exact topic name")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--force", action="store_true", help="Overwrite --output if it already exists")
    p.add_argument("--inputs", type=Path, help="JSON parameters (defaults used when omitted)")
    p.add_argument("--format", default="widescreen_hd", choices=list(FORMATS))
    p.add_argument("--theme", default="dark")
    p.add_argument("--audience", default="undergraduate_beginner", choices=AUDIENCES)
    p.add_argument("--duration", type=float, default=150.0, help="30-1200 s: short, explainer, tutorial or deep dive")
    p.add_argument("--style", choices=STRATEGIES, default=None)
    p.add_argument("--llm", action="store_true", help="Let free-tier Gemini choose pedagogy wording (numbers stay computed)")
    p = sub.add_parser("shot", help="Build a single verified Short plan from docs/content/shot_catalog.json")
    p.add_argument("shot_id", help="Shot identifier (e.g. gaussian_elimination.regime.1)")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--force", action="store_true", help="Overwrite --output if it already exists")
    p.add_argument("--format", default="shorts_hd", choices=list(FORMATS))
    p.add_argument("--theme", default="dark")
    p = sub.add_parser("shots", help="Build every shot scheduled for a roadmap month")
    p.add_argument("--month", type=int, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--format", default="shorts_hd", choices=list(FORMATS))
    p.add_argument("--theme", default="dark")
    p.add_argument("--workers", type=int, default=1, help="Parallel worker processes (default: 1)")
    p = sub.add_parser("verify", help="Recompute a saved plan and detect edits")
    p.add_argument("plan", type=Path)
    p = sub.add_parser("coverage", help="Run the registry harness and write coverage reports")
    p.add_argument("--out-dir", type=Path, default=acceptance_dir())
    args = parser.parse_args(argv)
    try:
        {"list": _cmd_list, "describe": _cmd_describe, "plan": _cmd_plan, "shot": _cmd_shot,
         "shots": _cmd_shots, "verify": _cmd_verify, "coverage": _cmd_coverage}[args.action](args)
    except (ValueError, LookupError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()

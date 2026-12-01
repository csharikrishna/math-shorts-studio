"""Offline advanced lesson CLI; render exported plans with the existing pipeline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from studio.advanced.planner import CAPABILITIES, build_plan, verify_reproducible
from studio.ai.scene_schema import VideoPlanV3


def main() -> None:
    parser=argparse.ArgumentParser(description="Engineering mathematics and AI/ML lesson planner")
    sub=parser.add_subparsers(dest="action",required=True)
    sub.add_parser("list",help="List implemented, bounded capabilities")
    plan=sub.add_parser("plan",help="Build a deterministic VideoPlanV3 JSON")
    plan.add_argument("track",choices=sorted(CAPABILITIES))
    plan.add_argument("topic")
    plan.add_argument("--inputs",required=True,type=Path,help="JSON parameter file")
    plan.add_argument("--output",required=True,type=Path,help="New output JSON file")
    plan.add_argument("--format",default="widescreen_hd")
    plan.add_argument("--theme",default="dark")
    plan.add_argument("--duration",type=float,default=150)
    verify=sub.add_parser("verify",help="Recompute and verify an exported plan")
    verify.add_argument("plan",type=Path)
    args=parser.parse_args()
    try:
        if args.action=="list":
            print(json.dumps({track:sorted(topics) for track,topics in CAPABILITIES.items()},indent=2))
        elif args.action=="verify":
            verify_reproducible(VideoPlanV3.model_validate_json(args.plan.read_text(encoding="utf-8")))
            print("Deterministic plan verified (not rendered-media acceptance).")
        else:
            if args.inputs.stat().st_size>65536:
                raise ValueError("Parameter file exceeds 64 KiB")
            inputs=json.loads(args.inputs.read_text(encoding="utf-8"))
            compiled=build_plan(args.track,args.topic,inputs,format_name=args.format,theme=args.theme,
                                duration_s=args.duration)
            args.output.parent.mkdir(parents=True,exist_ok=True)
            with args.output.open("x",encoding="utf-8") as fh:
                fh.write(compiled.model_dump_json(indent=2)+"\n")
            print(args.output)
    except (ValueError,OSError) as exc:
        parser.error(str(exc))


if __name__=="__main__":
    main()

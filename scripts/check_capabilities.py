"""Per-capability harness: python scripts/check_capabilities.py [domain] [id-substring]. Prints only problems."""
import sys
import time

from studio.advanced.planner import build_lesson, verify_plan
from studio.advanced.registry import all_capabilities
from studio.advanced.verification import verify_run

domain = sys.argv[1] if len(sys.argv) > 1 else None
only = sys.argv[2] if len(sys.argv) > 2 else ""
caps = [c for c in all_capabilities(domain) if only in c.id]
print(len(caps), "caps", flush=True)
for cap in caps:
    t0 = time.time()
    for i, ex in enumerate(cap.examples):
        try:
            r = verify_run(cap, ex)
            bad = [c for c in r["checks"] if not c["passed"]]
            if bad:
                print("ORACLE FAIL", cap.id, i, bad, flush=True)
        except Exception as exc:
            print("RUN ERR", cap.id, i, type(exc).__name__, str(exc)[:300], flush=True)
    for bad in cap.invalid_examples:
        try:
            cap.compute(cap.validate_inputs(bad))
            print("INVALID ACCEPTED", cap.id, bad, flush=True)
        except Exception:
            pass
    for fmt_, aud, dur in (("widescreen_hd", "undergraduate_beginner", 150), ("shorts_hd", "exam_preparation", 60),
                           ("widescreen_hd", "postgraduate", 400)):
        try:
            plan = build_lesson(cap.id, cap.examples[0], format_name=fmt_, audience=aud, duration_s=dur)
            verify_plan(plan)
        except Exception as exc:
            print("BUILD ERR", cap.id, fmt_, aud, dur, type(exc).__name__, str(exc)[:500], flush=True)
    print(f"  {cap.id} {time.time() - t0:.1f}s", flush=True)
print("done")

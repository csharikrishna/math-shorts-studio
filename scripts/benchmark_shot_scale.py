"""Synthetic & real-plan scalability benchmark for 3,000-5,000+ shot catalogs.

Usage:
    uv run --frozen python scripts/benchmark_shot_scale.py [--scale 5000] [--sample-builds 60]
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import tracemalloc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from studio.advanced.shot_planner import build_shot  # noqa: E402
from studio.advanced.shots import ShotSpec, load_catalog_shots, load_shot  # noqa: E402


def run_benchmark(scale: int = 5000, sample_builds: int = 60) -> dict[str, object]:
    base_shots = load_catalog_shots()
    if not base_shots:
        raise RuntimeError("shot_catalog.json is empty")

    # Synthesize `scale` unique non-reskin records by varying shot_id, example/middle/payoff
    synth: list[dict[str, object]] = []
    for i in range(scale):
        src = base_shots[i % len(base_shots)].to_dict()
        src["shot_id"] = f"{src['shot_id']}.v{i // len(base_shots) + 1}.{i}"
        src["middle"] = f"{src['middle']} [variant {i}]"
        src["payoff"] = f"{src['payoff']} [case {i}]"
        synth.append(src)

    tracemalloc.start()
    with TemporaryDirectory() as tmp:
        cat_path = Path(tmp) / "shot_catalog_5k.json"
        t0 = time.perf_counter()
        payload = json.dumps({"summary": {"supply_shots": scale}, "shots": synth}, indent=1, ensure_ascii=False)
        cat_path.write_text(payload, encoding="utf-8")
        write_s = time.perf_counter() - t0
        size_mb = cat_path.stat().st_size / (1024 * 1024)

        t1 = time.perf_counter()
        loaded = load_catalog_shots(cat_path)
        cold_load_s = time.perf_counter() - t1

        # Deduplication & uniqueness check at 5,000 scale
        t2 = time.perf_counter()
        ids = [s.shot_id for s in loaded]
        assert len(ids) == len(set(ids)), "duplicate shot_ids"
        bodies = Counter((s.capability_id, s.middle, s.payoff) for s in loaded)
        assert not [k for k, n in bodies.items() if n > 1], "reskin detected"
        dedup_s = time.perf_counter() - t2

        # O(1) mtime-cached lookup throughput across 1,000 random/strided lookups
        t3 = time.perf_counter()
        for k in range(0, scale, max(1, scale // 1000)):
            got = load_shot(loaded[k].shot_id, catalog_path=cat_path)
            assert got.shot_id == loaded[k].shot_id
        lookup_1k_s = time.perf_counter() - t3

    # Real build_shot throughput on `sample_builds` diverse real catalog shots
    sample = base_shots[:sample_builds]
    t4 = time.perf_counter()
    for sp in sample:
        build_shot(sp, format_name="shorts_hd", theme="dark")
    sample_build_s = time.perf_counter() - t4

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "scale_records": scale,
        "catalog_json_mb": round(size_mb, 2),
        "serialize_write_s": round(write_s, 3),
        "cold_load_parse_s": round(cold_load_s, 3),
        "dedup_uniqueness_s": round(dedup_s, 4),
        "cached_lookup_1k_s": round(lookup_1k_s, 4),
        "real_build_sample_count": len(sample),
        "real_build_sample_s": round(sample_build_s, 3),
        "real_build_shots_per_sec": round(len(sample) / max(1e-6, sample_build_s), 2),
        "peak_traced_mb": round(peak_bytes / (1024 * 1024), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scale", type=int, default=5000)
    ap.add_argument("--sample-builds", type=int, default=60)
    args = ap.parse_args()
    print(json.dumps(run_benchmark(scale=args.scale, sample_builds=args.sample_builds), indent=2))


if __name__ == "__main__":
    main()

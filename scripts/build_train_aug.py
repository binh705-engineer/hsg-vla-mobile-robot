#!/usr/bin/env python3
"""Extra TRAINING layouts that mimic the world-proxy shift without touching the held-out north corridor:
all furniture packed into one corridor (east+junction or west+junction), instructions targeting that corridor,
new room numbers. Written to data/bench_aug (split "train_aug"); data/bench_v1 is untouched.

  python3 scripts/build_train_aug.py --workers 4
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_bench as BB  # noqa: E402

AUG = [
    ("train_aug", 20, 20, 7000, dict(regions=("east", "west"), room_pool=(301, 340)), dict(target_region="east")),
    ("train_aug", 20, 20, 8000, dict(regions=("west", "junction"), room_pool=(401, 440)), dict(target_region="west")),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "data/bench_aug"))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs, k0 = [], 0
    for split, nl, per, seed0, lcfg, gcfg in AUG:
        for i in range(nl):
            jobs.append((split, k0 + i, seed0 + i, lcfg, gcfg, per))
        k0 += nl
    t0 = time.time()
    layouts, insts = [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for k, (split, d, ins) in enumerate(ex.map(BB._work, jobs)):
            layouts.append(d)
            for j, x in enumerate(ins):
                x["id"] = f"{d['layout_id']}_{j:03d}"
                x["split"] = split
            insts.extend(ins)
            print(f"[{time.time() - t0:5.0f}s] {k + 1}/{len(jobs)}", flush=True)
    (out / "layouts.jsonl").write_text("\n".join(json.dumps(d) for d in layouts) + "\n")
    (out / "instructions.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in insts) + "\n")
    print(len(layouts), "layouts", len(insts), "instructions")


if __name__ == "__main__":
    main()

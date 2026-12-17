#!/usr/bin/env python3
"""Build the phase-0 offline benchmark: layouts + instructions for every split.

Splits (design doc 5.1): train / val, and four test splits reported separately:
  test_layout   new layouts, same generator settings and phrasing as train
  test_phrasing new layouts, held-out templates and held-out nouns only
  test_world    world proxy: objects in the north corridor (never used for furniture in train), room numbers 2xx,
                and only instructions whose answers lie in the north corridor
  test_combo    only instructions using held-out colour-category pairs (red chair, brown door), never asked in train
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hsgvla.instructions import GenConfig, generate  # noqa: E402
from hsgvla.layouts import LayoutConfig, generate_layout, sample_starts  # noqa: E402
from hsgvla.occupancy import region_of  # noqa: E402
from hsgvla.paths import WORLD, load_maps  # noqa: E402
from hsgvla.scene import base_scene_from_world  # noqa: E402

SPLITS = {
    #  name           layouts  per-layout  seed-base  layout cfg                                           gen cfg
    "train":         (40, 30, 1000, dict(),                                                    dict()),
    "val":           (15, 20, 2000, dict(),                                                    dict()),
    "test_layout":   (20, 15, 3000, dict(),                                                    dict()),
    "test_phrasing": (20, 15, 4000, dict(),                                                    dict(pool="heldout")),
    "test_world":    (20, 20, 5000, dict(regions=("north", "junction"), room_pool=(201, 240)), dict(target_region="north")),
    "test_combo":    (20, 15, 6000, dict(),                                                    dict(combos_mode="require", level_weights={2: 0.3, 3: 0.5, 4: 0.2})),
}

# bench_v1 scope (bunh, 2026-12-11): English only; relations near / far / next to ("next to" = near) + near room
SCOPE = dict(langs=("en",), relations=("near", "far", "near_room"))

_MAPS = None


def _work(args):
    split, idx, seed, lcfg, gcfg, n = args
    global _MAPS
    if _MAPS is None:
        _MAPS = (load_maps()[1], base_scene_from_world(WORLD))
    free, base = _MAPS
    scene = generate_layout(base, free, f"{split}_{idx:03d}", split, seed, LayoutConfig(**lcfg))
    rng = random.Random(seed * 7 + 1)
    starts = sample_starts(free, scene, rng, k=3)
    insts = generate(scene, starts, n, GenConfig(**{**SCOPE, **gcfg}), rng, region_of)
    d = scene.to_json()
    d["starts"] = starts
    return split, d, insts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "data/bench_v1"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--scale", type=float, default=1.0, help="multiply layout counts (quick runs: 0.1)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for split, (nl, per, seed0, lcfg, gcfg) in SPLITS.items():
        for i in range(max(1, round(nl * a.scale))):
            jobs.append((split, i, seed0 + i, lcfg, gcfg, per))
    t0 = time.time()
    layouts, insts = [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for k, (split, d, ins) in enumerate(ex.map(_work, jobs)):
            layouts.append(d)
            for j, x in enumerate(ins):
                x["id"] = f"{d['layout_id']}_{j:03d}"
                x["split"] = split
            insts.extend(ins)
            if k % 10 == 0:
                print(f"[{time.time() - t0:6.0f}s] {k + 1}/{len(jobs)} layouts", flush=True)
    (out / "layouts.jsonl").write_text("\n".join(json.dumps(d) for d in layouts) + "\n")
    (out / "instructions.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in insts) + "\n")
    counts = {}
    for x in insts:
        c = counts.setdefault(x["split"], {"n": 0, "levels": {}, "langs": {}})
        c["n"] += 1
        c["levels"][str(x["level"])] = c["levels"].get(str(x["level"]), 0) + 1
        c["langs"][x["lang"]] = c["langs"].get(x["lang"], 0) + 1
    manifest = dict(
        version="bench_v1", scope=SCOPE, built=time.strftime("%Y-%m-%d %H:%M:%S"), world=str(WORLD),
        splits={k: dict(layouts=max(1, round(v[0] * a.scale)), per_layout=v[1], seed_base=v[2],
                        layout_cfg=v[3], gen_cfg=v[4]) for k, v in SPLITS.items()},
        counts=counts,
        sha256={f: hashlib.sha256((out / f).read_bytes()).hexdigest() for f in ("layouts.jsonl", "instructions.jsonl")},
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()

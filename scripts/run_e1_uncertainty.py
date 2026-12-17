#!/usr/bin/env python3
"""E1 (paper RQ1): does a cheap uncertainty signal predict that the chosen (MAP) answer is wrong?

For each layout: a simulated mapping pass (M camera frames from random reachable poses and headings) builds the
belief scene graph with the per-view sensor model (hsgvla/belief.py). For each instruction: gold program (to isolate
perception), MAP answer, and the answer distribution from sampled scene graphs. Reports success of the MAP answer,
AUROC of each signal for "MAP answer is correct", and risk-coverage points, per split.

  python3 scripts/run_e1_uncertainty.py --splits val,test_layout,test_world --out results/e1
"""
from __future__ import annotations

import argparse
import json
import zlib
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from hsgvla import belief as BL  # noqa: E402
from hsgvla import vlm  # noqa: E402
from hsgvla.closed_loop import Planner  # noqa: E402
from hsgvla.paths import load_maps  # noqa: E402
from hsgvla.scene import Scene  # noqa: E402


def auroc(scores, labels):
    """P(score of a positive > score of a negative), ties count half. labels: 1 = correct."""
    s = np.asarray(scores, float)
    y = np.asarray(labels, int)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    allv = np.concatenate([pos, neg])[order]
    ranks = np.empty(len(allv))
    i = 0
    while i < len(allv):                      # average ranks for ties
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2 + 1
        i = j + 1
    r = np.empty(len(allv))
    r[order] = ranks
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def mapping_pass(scene, planner, sm, M, rng):
    bel = {}
    cells = planner.xy[[i for i in range(len(planner.xy)) if planner.dist[tuple(planner.rc[i])] >= 0.45]]
    for _ in range(M):
        x, y = cells[rng.randrange(len(cells))]
        sm.look(scene, bel, float(x), float(y), rng.uniform(-math.pi, math.pi), rng)
    return bel


def correct(pred, answers):
    return len(pred) == len(answers) and all(p in set(a) for p, a in zip(pred, answers))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default=str(ROOT / "data/bench_v1"))
    ap.add_argument("--splits", default="val,test_layout,test_phrasing,test_world,test_combo")
    ap.add_argument("--mapping-views", type=int, default=80)
    ap.add_argument("--samples", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lang", default="en")
    ap.add_argument("--out", default=str(ROOT / "results/e1"))
    a = ap.parse_args()
    bench = Path(a.bench)
    splits = a.splits.split(",")
    layouts = {d["layout_id"]: Scene.from_json(d) for d in map(json.loads, (bench / "layouts.jsonl").read_text().splitlines())}
    prior = Counter(o.category for s in layouts.values() if s.split == "train" for o in s.objects if o.category != "door")
    tot = sum(prior.values())
    sm = BL.SensorModel(prior={c: (prior[c] + 1) / (tot + len(BL.CATS)) for c in BL.CATS})
    insts = [x for x in map(json.loads, (bench / "instructions.jsonl").read_text().splitlines())
             if x["split"] in splits and x["lang"] == a.lang]
    by_layout = defaultdict(list)
    for x in insts:
        by_layout[x["layout_id"]].append(x)
    _, arch = load_maps()
    rows = []
    cal = Counter()
    for lid, xs in sorted(by_layout.items()):
        scene = layouts[lid]
        rng = random.Random(f"{a.seed}-{lid}")
        planner = Planner(arch, scene)
        bel = mapping_pass(scene, planner, sm, a.mapping_views, rng)
        pos = BL.positions(scene, sm.pos_sigma, rng.randrange(2 ** 31))
        mp = BL.hard_scene(scene, bel, sm, pos, None).by_id()
        for o in scene.objects:
            if o.category == "door":
                continue
            cal["objects"] += 1
            cal["missed"] += o.id not in mp
            cal["wrong"] += o.id in mp and mp[o.id].category != o.category
        for x in xs:
            cnt, mapa = BL.ground_dist(x, scene, bel, sm, pos, vlm.program_to_stages(x["program"]), a.samples,
                                       seed=zlib.crc32(x["id"].encode()) % (2 ** 31))
            u = BL.uncertainty(cnt, mapa)
            rows.append(dict(id=x["id"], split=x["split"], level=x["level"], ok=correct(mapa, x["answers"]), **u))
        print(lid, len(rows), flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    res = dict(calibration=dict(cal, p_miss=round(cal["missed"] / cal["objects"], 3),
                                p_wrong=round(cal["wrong"] / max(1, cal["objects"] - cal["missed"]), 3)),
               mapping_views=a.mapping_views, samples=a.samples, splits={})
    for sp in splits + ["all"]:
        rs = [r for r in rows if sp == "all" or r["split"] == sp]
        if not rs:
            continue
        y = [int(r["ok"]) for r in rs]
        d = dict(n=len(rs), success=round(float(np.mean(y)), 3))
        for k in ("p_map", "p_top1", "margin"):
            d[f"auroc_{k}"] = round(auroc([r[k] for r in rs], y) or float("nan"), 3)
        d["auroc_neg_entropy"] = round(auroc([-r["entropy"] for r in rs], y) or float("nan"), 3)
        # risk-coverage: keep the most confident fraction (by p_map), success among the kept
        srt = sorted(rs, key=lambda r: -r["p_map"])
        d["risk_coverage"] = {f"{c:.1f}": round(float(np.mean([r["ok"] for r in srt[: max(1, int(c * len(srt)))]])), 3)
                              for c in (0.5, 0.7, 0.9, 1.0)}
        d["share_confident_p_map_ge_0.9"] = round(float(np.mean([r["p_map"] >= 0.9 for r in rs])), 3)
        res["splits"][sp] = d
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

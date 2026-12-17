#!/usr/bin/env python3
"""Action-value data for the high-level policy (replaces plain BC, which saw too few look decisions).

At every decision of an episode, every valid action a gets a rollout estimate
    Q(s, a) = P(stage ends at a correct object | a, then the region rule) - lam * seconds spent
(active_env.make_expert with allow_goto2=True, which records last_values). The episode then continues with the best
action (prob 1 - eps) or a random valid one (eps), so states off the oracle's path are covered too.
Episodes mix fresh maps (stale 0) and stale maps (a fraction of furniture moved after mapping).

  python3 scripts/gen_q_data.py --splits train --out results/q/data_r0.npz --workers 6
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
import zlib
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from hsgvla import active_env as AE  # noqa: E402
from hsgvla import baselines as B  # noqa: E402
from hsgvla import vlm  # noqa: E402
from hsgvla.closed_loop import Planner  # noqa: E402
from hsgvla.paths import load_maps  # noqa: E402
from hsgvla.scene import Scene  # noqa: E402
from run_active import make_sm  # noqa: E402

G = {}


def work(job):
    lid, xs, a = job
    layouts, sm, arch = G["layouts"], G["sm"], G["arch"]
    scene = layouts[lid]
    planner = Planner(arch, scene)
    expert = AE.make_expert(rollouts=a["rollouts"], allow_goto2=True, completion=AE.make_pol_region(0.8),
                            seed=zlib.crc32(lid.encode()))
    F, M, Q, ok = [], [], [], []
    for x in xs:
        for rep, stale in enumerate(a["stales"]):
            tag = f"{a['seed']}|{x['id']}|{rep}"
            rng = random.Random(zlib.crc32(("roll|" + tag).encode()))
            stages = vlm.program_to_stages(x["program"])
            true = None
            xx = x
            if stale > 0:
                true = AE.stale_scene(scene, planner, stale, random.Random(zlib.crc32(("stale|" + tag).encode())),
                                      radius=a["radius"])
                xx = dict(x, answers=[[o] for o in B.ground_stages(x, true, stages)])
            env = AE.ActiveEnv(scene, xx, stages, sm, planner, mapping_views=a["mapping_views"], map_verify=True,
                               true_scene=true, seed=zlib.crc32(tag.encode()))
            done = False
            while not done:
                f, m = env.features(), env.mask()
                best = expert(env)
                if m.sum() > 1:
                    F.append(f); M.append(m); Q.append(expert.last_values.copy())
                act = best if rng.random() > a["eps"] else int(rng.choice(np.nonzero(m)[0]))
                done, _ = env.step(act)
            ok.append(env.success())
    return np.array(F), np.array(M), np.array(Q), ok


def work_named(job):
    return (job[0],) + work(job)


def init(bench):
    G["layouts"] = {d["layout_id"]: Scene.from_json(d) for d in map(json.loads, (Path(bench) / "layouts.jsonl").read_text().splitlines())}
    G["sm"] = make_sm(G["layouts"])
    G["arch"] = load_maps()[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default=str(ROOT / "data/bench_v1"))
    ap.add_argument("--splits", default="train")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--stales", default="0.0,0.3")
    ap.add_argument("--mapping-views", type=int, default=150)
    ap.add_argument("--stale-radius", type=float, default=4.0)
    ap.add_argument("--rollouts", type=int, default=3)
    ap.add_argument("--eps", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lang", default="en")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = dict(radius=a.stale_radius, stales=[float(s) for s in a.stales.split(",")], mapping_views=a.mapping_views,
               rollouts=a.rollouts, eps=a.eps, seed=a.seed)
    insts = [x for x in map(json.loads, (Path(a.bench) / "instructions.jsonl").read_text().splitlines())
             if x["split"] in a.splits.split(",") and x["lang"] == a.lang]
    by = defaultdict(list)
    for x in insts:
        by[x["layout_id"]].append(x)
    out = Path(a.out)
    parts = out.with_suffix("").with_name(out.stem + "_parts")     # one file per layout: resumable after a restart
    parts.mkdir(parents=True, exist_ok=True)
    jobs = [(lid, xs, cfg) for lid, xs in sorted(by.items()) if not (parts / f"{lid}.npz").exists()]
    print(f"{len(by) - len(jobs)} layouts already done, {len(jobs)} to go", flush=True)
    t0 = time.time()
    with Pool(a.workers, initializer=init, initargs=(a.bench,)) as pool:
        for i, (lid, f, m, q, ok) in enumerate(pool.imap_unordered(work_named, jobs)):
            np.savez_compressed(parts / f"{lid}.npz", F=f, M=m, Q=q, ok=np.array(ok))
            print(f"{i + 1}/{len(jobs)} layouts, {time.time() - t0:.0f}s", flush=True)
    F, M, Q, OK = [], [], [], []
    for pf in sorted(parts.glob("*.npz")):
        d = np.load(pf)
        if len(d["F"]):
            F.append(d["F"]); M.append(d["M"]); Q.append(d["Q"])
        OK += d["ok"].tolist()
    np.savez_compressed(out, F=np.concatenate(F), M=np.concatenate(M), Q=np.concatenate(Q))
    print("episodes", len(OK), "behaviour success", round(float(np.mean(OK)), 3))


if __name__ == "__main__":
    main()

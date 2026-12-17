#!/usr/bin/env python3
"""Behaviour-cloning data: run the oracle expert (active_env.make_expert, deep completion) on the train split and
record (features, action mask, expert action) at every decision. Parallel over layouts.

DAgger round k: --dagger <model.pt> --beta 0.5 makes the ROLLOUT follow the learner with prob 1-beta while the
LABEL is always the expert's action at the visited state.

  python3 scripts/gen_bc_data.py --splits train --out results/bc/data_r0.npz --workers 6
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
from hsgvla import vlm  # noqa: E402
from hsgvla.closed_loop import Planner  # noqa: E402
from hsgvla.paths import load_maps  # noqa: E402
from hsgvla.scene import Scene  # noqa: E402
from run_active import make_sm  # noqa: E402

G = {}


def work(job):
    lid, xs, seed, dagger, beta = job
    layouts, sm, arch = G["layouts"], G["sm"], G["arch"]
    scene = layouts[lid]
    planner = Planner(arch, scene)
    expert = AE.make_expert(rollouts=3, allow_goto2=False, completion=AE.make_pol_threshold(tau=0.9),
                            seed=zlib.crc32(lid.encode()))
    learner = None
    if dagger:
        from train_bc import load_policy
        learner = load_policy(dagger)
    F, M, A, ok = [], [], [], []
    for x in xs:
        for rep in range(G["reps"]):
            env = AE.ActiveEnv(scene, x, vlm.program_to_stages(x["program"]), sm, planner,
                               seed=zlib.crc32(f"{seed}|{x['id']}|{rep}".encode()))
            rng = random.Random(zlib.crc32(f"roll|{seed}|{x['id']}|{rep}".encode()))
            done = False
            while not done:
                f, m = env.features(), env.mask()
                a = expert(env)
                F.append(f); M.append(m); A.append(a)
                act = a if learner is None or rng.random() < beta else learner(env)
                done, _ = env.step(act)
            ok.append(env.success())
    return np.array(F), np.array(M), np.array(A), ok


def init(bench, reps):
    G["layouts"] = {d["layout_id"]: Scene.from_json(d) for d in map(json.loads, (Path(bench) / "layouts.jsonl").read_text().splitlines())}
    G["sm"] = make_sm(G["layouts"])
    G["arch"] = load_maps()[1]
    G["reps"] = reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default=str(ROOT / "data/bench_v1"))
    ap.add_argument("--splits", default="train")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--reps", type=int, default=1, help="episodes per instruction (different mapping/noise draws)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dagger", default="")
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--lang", default="en")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    insts = [x for x in map(json.loads, (Path(a.bench) / "instructions.jsonl").read_text().splitlines())
             if x["split"] in a.splits.split(",") and x["lang"] == a.lang]
    by = defaultdict(list)
    for x in insts:
        by[x["layout_id"]].append(x)
    jobs = [(lid, xs, a.seed, a.dagger, a.beta) for lid, xs in sorted(by.items())]
    t0 = time.time()
    F, M, A, OK = [], [], [], []
    with Pool(a.workers, initializer=init, initargs=(a.bench, a.reps)) as pool:
        for i, (f, m, act, ok) in enumerate(pool.imap_unordered(work, jobs)):
            F.append(f); M.append(m); A.append(act); OK += ok
            print(f"{i + 1}/{len(jobs)} layouts, {sum(len(x) for x in A)} decisions, {time.time() - t0:.0f}s", flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, F=np.concatenate(F), M=np.concatenate(M), A=np.concatenate(A))
    acts = np.bincount(np.concatenate(A), minlength=AE.N_ACTIONS)
    print("episodes", len(OK), "rollout success", round(float(np.mean(OK)), 3), "actions", acts.tolist())


if __name__ == "__main__":
    main()

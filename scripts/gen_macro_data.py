#!/usr/bin/env python3
"""Option-value data: at each stage start, value(option) = mean over K rollouts of
[stage ends at a correct object] - lam * seconds, for option in active_env.macros(). Then the episode continues with
the best option (eps: a random one). Mixes fresh and stale maps (local moves).

  python3 scripts/gen_macro_data.py --splits train --out results/q/macro_r0.npz --workers 5
"""
from __future__ import annotations

import argparse
import os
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
NAMES = list(AE.macros())


def _claim(parts, lid):
    """Several processes may work on the same output (extra helpers added later): a layout is done by whoever
    creates its lock first; a lock whose process is gone is taken over."""
    if (parts / f"{lid}.npz").exists():
        return False
    lock = parts / f"{lid}.lock"
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode()); os.close(fd)
            return True
        except FileExistsError:
            try:
                pid = int(lock.read_text() or 0)
                os.kill(pid, 0)
                return False                     # owner alive
            except (ProcessLookupError, ValueError):
                lock.unlink(missing_ok=True)     # owner died: take over
            except PermissionError:
                return False
    return False


def work(job):
    lid, xs, a = job
    if a.get("parts") and not _claim(Path(a["parts"]), lid):
        return lid, None, None, None
    scene = G["layouts"][lid]
    planner = Planner(G["arch"], scene)
    opts = AE.macros()
    F, Q, OK = [], [], []
    ctr = zlib.crc32(lid.encode())
    for x in xs:
        for rep, stale in enumerate(a["stales"]):
            try:
                tag = f"{a['seed']}|{x['id']}|{rep}"
                rng = random.Random(zlib.crc32(("roll|" + tag).encode()))
                stages = vlm.program_to_stages(x["program"])
                true, xx = None, x
                sm, mv, radius = G["sm"], a["mapping_views"], a["radius"]
                if a["dr"]:   # domain randomisation: noise level, how furniture moved, how dense the mapping pass was
                    drng = random.Random(zlib.crc32(("dr|" + tag).encode()))
                    sm = AE.BL.SensorModel(vm=AE.BL.jitter_vm(G["sm"].vm, drng), prior=G["sm"].prior)
                    stale = drng.choice([0.0, 0.15, 0.3, 0.3, 0.5])
                    radius = 0.0 if drng.random() < 0.2 else drng.uniform(2.0, 6.0)
                    mv = drng.randint(100, 200)
                if stale > 0:
                    true = AE.stale_scene(scene, planner, stale, random.Random(zlib.crc32(("stale|" + tag).encode())),
                                          radius=radius)
                    xx = dict(x, answers=[[o] for o in B.ground_stages(x, true, stages)])
                env = AE.ActiveEnv(scene, xx, stages, sm, planner, mapping_views=mv, map_verify=True,
                                   true_scene=true, seed=zlib.crc32(tag.encode()))
                left = {}
                while env.k < len(env.stages):
                    k = env.k
                    left.setdefault(k, a["redecide"])
                    f = env.features()
                    q = np.zeros(len(NAMES))
                    ctr += a["k"]
                    for j, n in enumerate(NAMES):
                        for r_ in range(a["k"]):
                            # common random numbers: rollout r_ of every option starts from the same seed, so the
                            # option DIFFERENCES the selector has to learn are much less noisy
                            e = AE.clone(env, ctr + r_)
                            t0 = e.time
                            ok = AE._finish_stage(e, opts[n])
                            if a.get("to_end"):
                                # long commands: value = whole-command success, the rest finished by the region rule,
                                # so a choice that leaves the robot badly placed for the next stage is charged for it
                                while e.k < len(e.stages):
                                    AE._finish_stage(e, G["cont"])
                                ok = e.success() if len(e.stage_ok) == len(e.stages) else ok
                            q[j] += (float(ok) - a["lam"] * (e.time - t0)) / a["k"]
                    F.append(f); Q.append(q)
                    if G.get("learner") is not None and rng.random() >= a["beta"]:
                        # DAgger: the robot follows the LEARNED selector, so the labelled states are the ones the
                        # learned policy actually reaches (its own mistakes included); the label is still q
                        j = int(np.argmax(np.mean([n.q(f) for n in G["learner"]], 0) + G["bias"]))
                    else:
                        j = int(np.argmax(q)) if rng.random() > a["eps"] else rng.randrange(len(NAMES))
                    if AE.run_option(env, opts[NAMES[j]], left[k]):
                        left[k] -= 1
                OK.append(env.success())
            except IndexError as ex:   # rare dead end in the completion rule (no region left): skip this rollout
                print(f"  skipped {x['id']} rep {rep}: {ex!r}", flush=True)
    return lid, np.array(F), np.array(Q), OK


def init(bench, follow=None, delta=0.02):
    if follow:
        from train_q import load_policy
        G["learner"] = [load_policy(p) for p in follow.split("+")]
        G["bias"] = np.array([0.0 if n == "go" else delta for n in NAMES])
    G["layouts"] = {d["layout_id"]: Scene.from_json(d) for d in map(json.loads, (Path(bench) / "layouts.jsonl").read_text().splitlines())}
    v1 = {d["layout_id"]: Scene.from_json(d) for d in map(json.loads, (ROOT / "data/bench_v1/layouts.jsonl").read_text().splitlines())}
    G["sm"] = make_sm(v1)      # category prior always from bench_v1 train, as at evaluation
    G["arch"] = load_maps()[1]
    G["cont"] = AE.make_pol_region(0.8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default=str(ROOT / "data/bench_v1"))
    ap.add_argument("--splits", default="train")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--stales", default="0.0,0.15,0.3,0.5")
    ap.add_argument("--stale-radius", type=float, default=4.0)
    ap.add_argument("--mapping-views", type=int, default=150)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--redecide", type=int, default=2)
    ap.add_argument("--dr", action="store_true", help="domain randomisation (stales then only sets the repeat count)")
    ap.add_argument("--lam", type=float, default=0.002)
    ap.add_argument("--eps", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--to-end", action="store_true", help="option value = success of the whole command (rest by region rule)")
    ap.add_argument("--follow", default="", help="DAgger: nets ('+'-joined) the robot follows; labels stay rollout values")
    ap.add_argument("--follow-delta", type=float, default=0.02)
    ap.add_argument("--beta", type=float, default=0.0, help="DAgger: prob. of following the rollout-best option instead")
    ap.add_argument("--helper", action="store_true", help="extra workers on an output another process is making: no merge")
    ap.add_argument("--reverse", action="store_true", help="take layouts from the end (helpers)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = dict(stales=[float(s) for s in a.stales.split(",")], radius=a.stale_radius, mapping_views=a.mapping_views,
               k=a.k, dr=a.dr, to_end=a.to_end, redecide=a.redecide, lam=a.lam, eps=a.eps, seed=a.seed, beta=a.beta)
    insts = [x for x in map(json.loads, (Path(a.bench) / "instructions.jsonl").read_text().splitlines())
             if x["split"] in a.splits.split(",") and x["lang"] == "en"]
    by = defaultdict(list)
    for x in insts:
        by[x["layout_id"]].append(x)
    out = Path(a.out)
    parts = out.with_name(out.stem + "_parts")
    parts.mkdir(parents=True, exist_ok=True)
    cfg["parts"] = str(parts)
    jobs = [(lid, xs, cfg) for lid, xs in sorted(by.items(), reverse=a.reverse) if not (parts / f"{lid}.npz").exists()]
    print(f"{len(by) - len(jobs)} done, {len(jobs)} to go", flush=True)
    t0 = time.time()
    while True:
        with Pool(a.workers, initializer=init, initargs=(a.bench, a.follow or None, a.follow_delta)) as pool:
            for i, (lid, f, q, ok) in enumerate(pool.imap_unordered(work, jobs)):
                if f is None:
                    continue                         # another process has (or had) this layout
                tmp = parts / f"{lid}.tmp.npz"
                np.savez_compressed(tmp, F=f, Q=q, ok=np.array(ok))
                tmp.rename(parts / f"{lid}.npz")
                (parts / f"{lid}.lock").unlink(missing_ok=True)
                print(f"{i + 1}/{len(jobs)} {time.time() - t0:.0f}s {lid}", flush=True)
        if a.helper:
            return
        # layouts a helper is still doing (or a dead helper left): wait, and take over any whose owner is gone
        jobs = [(lid, xs, cfg) for lid, xs in sorted(by.items()) if not (parts / f"{lid}.npz").exists()]
        if not jobs:
            break
        time.sleep(30)
    D = [np.load(parts / f"{lid}.npz") for lid in sorted(by)]
    F = np.concatenate([d["F"] for d in D]); Q = np.concatenate([d["Q"] for d in D])
    np.savez_compressed(out, F=F, Q=Q, M=np.ones_like(Q, bool), names=np.array(NAMES))
    print("decisions", len(F), "mean Q", Q.mean(0).round(3), "best counts", np.bincount(Q.argmax(1), minlength=len(NAMES)))


if __name__ == "__main__":
    main()

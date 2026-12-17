#!/usr/bin/env python3
"""Run high-level policies in the abstract environment (hsgvla/active_env.py) and compare success / time.

  python3 scripts/run_active.py --splits val --policies no_look,always_scan,thr0.8 --out results/active/val
Policies: no_look, always_scan, thr<tau> (uncertainty-triggered rule), bc:<path to model .pt> (scripts/train_bc.py).
Every policy sees the same mapping pass and position noise per instruction (same env seed).
"""
from __future__ import annotations

import argparse
import json
import zlib
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from hsgvla import active_env as AE  # noqa: E402
from hsgvla import belief as BL  # noqa: E402
from hsgvla import vlm  # noqa: E402
from hsgvla.closed_loop import Planner  # noqa: E402
from hsgvla.paths import load_maps  # noqa: E402
from hsgvla.scene import Scene  # noqa: E402


def make_sm(layouts):
    from collections import Counter
    prior = Counter(o.category for s in layouts.values() if s.split == "train" for o in s.objects if o.category != "door")
    tot = sum(prior.values())
    return BL.SensorModel(prior={c: (prior[c] + 1) / (tot + len(BL.CATS)) for c in BL.CATS})


def get_policy(name):
    if name == "no_look":
        return AE.pol_no_look
    if name == "always_scan":
        return AE.pol_always_scan
    if name == "scan3":
        return AE.pol_scan3
    if name.startswith("region"):
        return AE.make_pol_region(tau=float(name[6:] or 0.8))
    if name.startswith("thr"):
        return AE.make_pol_threshold(tau=float(name[3:]))
    if name.startswith("expertdeep"):
        return AE.make_expert(rollouts=int(name[10:] or 3), allow_goto2=False,
                              completion=AE.make_pol_threshold(tau=0.9))
    if name.startswith("expertregion"):
        return AE.make_expert(rollouts=int(name[12:] or 3), allow_goto2=False, completion=AE.make_pol_region(0.9))
    if name.startswith("expertlook"):
        return AE.make_expert(rollouts=int(name[10:] or 3), allow_goto2=False)
    if name.startswith("expert"):
        return AE.make_expert(rollouts=int(name[6:] or 3))
    if name.startswith("arrive"):
        return AE.make_pol_arrive(start_scan=not name.endswith("_nostart"))
    if name.startswith("macro:"):
        from train_q import load_policy as lq
        path, _, delta = name[6:].partition("@")
        nets = [lq(pp) for pp in path.split("+")]          # several paths = ensemble (mean Q)
        names = list(AE.macros())
        bias = np.array([0.0 if n == "go" else float(delta or 0) for n in names])   # look-bias, tuned on val
        return AE.make_pol_macro(lambda env: names[int(np.argmax(np.mean([n.q(env.features()) for n in nets], 0) + bias))])
    if name.startswith("gated:"):
        # gated:<paths joined by +>@<k>: the learned selector may deviate from the region rule only when the
        # ensemble agrees: mean advantage over 'region' > k * std across members (ensemble disagreement = the
        # state looks unlike the training data -> fall back to the rule)
        from train_q import load_policy as lq
        path, _, kk = name[6:].partition("@")
        nets = [lq(pp) for pp in path.split("+")]
        names = list(AE.macros())
        ir = names.index("region")
        k = float(kk or 1.0)

        def sel(env):
            qs = np.array([n.q(env.features()) for n in nets])
            adv = qs - qs[:, [ir]]
            m, sd = adv.mean(0), adv.std(0)
            best = int(np.argmax(m))
            return names[best] if best != ir and m[best] > k * sd[best] else "region"
        return AE.make_pol_macro(sel)
    if name.startswith("oraclemacro"):
        return make_oracle_macro()
    if name.startswith("q:"):
        from train_q import load_policy as lq
        return lq(name[2:])
    if name.startswith("bc:"):
        from train_bc import load_policy
        return load_policy(name[3:])
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default=str(ROOT / "data/bench_v1"))
    ap.add_argument("--splits", default="val")
    ap.add_argument("--policies", default="no_look,always_scan,thr0.8")
    ap.add_argument("--max-inst", type=int, default=0)
    ap.add_argument("--lang", default="en")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mapping-views", type=int, default=80)
    ap.add_argument("--stale", type=float, default=0.0, help="fraction of furniture moved after mapping")
    ap.add_argument("--stale-radius", type=float, default=0.0, help="moves within this radius (m); 0 = anywhere")
    ap.add_argument("--map-verify", action="store_true", help="targeted chair/bench VLM check while mapping")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT / "scripts"))
    bench = Path(a.bench)
    layouts = {d["layout_id"]: Scene.from_json(d) for d in map(json.loads, (bench / "layouts.jsonl").read_text().splitlines())}
    # the sensor model's category prior always comes from the bench_v1 training layouts (what the policies saw)
    v1 = ROOT / "data/bench_v1/layouts.jsonl"
    sm = make_sm({d["layout_id"]: Scene.from_json(d) for d in map(json.loads, v1.read_text().splitlines())})
    insts = [x for x in map(json.loads, (bench / "instructions.jsonl").read_text().splitlines())
             if x["split"] in a.splits.split(",") and x["lang"] == a.lang]
    if a.max_inst:
        insts = insts[: a.max_inst]
    _, arch = load_maps()
    planners = {}
    pols = {n: get_policy(n) for n in a.policies.split(",")}
    rows = []
    t0 = time.time()
    for i, x in enumerate(insts):
        lid = x["layout_id"]
        if lid not in planners:
            planners = {lid: Planner(arch, layouts[lid])}
        stages = vlm.program_to_stages(x["program"])
        true = None
        if a.stale > 0:
            import random as _r
            from hsgvla import baselines as B
            true = AE.stale_scene(layouts[lid], planners[lid], a.stale, _r.Random(zlib.crc32(f'stale|{a.seed}|{x["id"]}'.encode())), radius=a.stale_radius)
            x = dict(x, answers=[[o] for o in B.ground_stages(x, true, stages)])
        base = AE.ActiveEnv(layouts[lid], x, stages, sm, planners[lid], map_verify=a.map_verify, mapping_views=a.mapping_views, seed=zlib.crc32(f'{a.seed}|{x["id"]}'.encode()) % (2 ** 31))
        for name, pol in pols.items():
            env = AE.ActiveEnv(layouts[lid], x, stages, sm, planners[lid], bel={k: _copy(v) for k, v in base.bel.items()},
                               pos=base.pos, true_scene=true, seed=zlib.crc32(f'{a.seed}|{x["id"]}|1'.encode()) % (2 ** 31))
            r = AE.run_episode(env, pol)
            rows.append(dict(id=x["id"], split=x["split"], level=x["level"], policy=name, **r))
        if i % 25 == 0:
            print(i, len(insts), f"{time.time() - t0:.0f}s", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    res = defaultdict(dict)
    for name in pols:
        for sp in a.splits.split(",") + ["all"]:
            rs = [r for r in rows if r["policy"] == name and (sp == "all" or r["split"] == sp)]
            if not rs:
                continue
            nact = defaultdict(float)
            for r in rs:
                for k, v in r["actions"].items():
                    nact[int(k)] += v / len(rs)
            res[name][sp] = dict(n=len(rs), success=round(float(np.mean([r["success"] for r in rs])), 3),
                                 time_s=round(float(np.mean([r["time"] for r in rs])), 1),
                                 pans=round(sum(v for k, v in nact.items() if k < 5), 2),
                                 verifies=round(nact.get(AE.A_VERIFY, 0), 2),
                                 gotos=round(nact.get(AE.A_GOTO1, 0) + nact.get(AE.A_GOTO2, 0), 2))
    (out / "results.json").write_text(json.dumps(res, indent=1))
    for name, d in res.items():
        print(name, json.dumps(d.get("all")))


def make_oracle_macro(k: int = 6, lam: float = 0.002):
    """Upper bound for the option selector: picks the option with the best rollout value (sees the truth)."""
    opts, names, ctr = AE.macros(), list(AE.macros()), [0]

    def sel(env):
        best, bv = names[0], -1e9
        for n in names:
            v = 0.0
            for _ in range(k):
                ctr[0] += 1
                e = AE.clone(env, ctr[0]); t0 = e.time
                v += (float(AE._finish_stage(e, opts[n])) - lam * (e.time - t0)) / k
            if v > bv + 1e-9:
                best, bv = n, v
        return best
    return AE.make_pol_macro(sel)


def _copy(b):
    return BL.ObjBelief(list(b.labels), list(b.vlm), list(b.colors), b.views)


if __name__ == "__main__":
    main()

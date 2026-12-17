#!/usr/bin/env python3
"""Closed-loop check of the active policies (no_look / region rule / learned selector) in Gazebo + Nav2, stale map.

Setting: the scene graph and the Nav2 map are built from the layout AS MAPPED; the Gazebo world holds the layout
AS IT IS NOW (a fraction of the furniture pushed up to `radius` m, active_env.stale_scene). Every GOTO / GOTO_REGION of
the policy is driven for real with NavigateToPose; afterwards the policy's pose is the robot's TRUE Gazebo pose and the
episode clock advances by the SIMULATED seconds Nav2 took. Servo pans and VLM checks are not simulated (the sim robot
has no pan servo): they use the abstract sensor model at the true pose and the fixed costs (3.5 s, 1.3 s).
Success = FINISH within 1.0 m of a correct object of the world as it is now (true pose).

  source scripts/sim_env.sh
  python3 scripts/run_closed_loop_active.py --layout test_world_000 --max-inst 4 --policies no_look,region0.8
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import math
import random
import subprocess
import sys
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import rclpy  # noqa: E402
from nav2_msgs.srv import ClearEntireCostmap  # noqa: E402

import run_closed_loop as RCL  # noqa: E402
from hsgvla import active_env as AE  # noqa: E402
from hsgvla import baselines as B  # noqa: E402
from hsgvla import vlm  # noqa: E402
from hsgvla.closed_loop import Planner  # noqa: E402
from hsgvla.paths import load_maps  # noqa: E402
from hsgvla.scene import Scene  # noqa: E402
from run_active import get_policy as make_policy, make_sm  # noqa: E402
from write_world_variant import write_variant  # noqa: E402


def drive(env, sim, planner_map, x, y, yaw, log, kind, timeout_base=60.0):
    """Drive to (x, y, yaw) with Nav2; update env pose/time from the true pose and the sim clock."""
    est = AE.T_GOTO0 + 1.25 * math.hypot(x - env.pose[0], y - env.pose[1]) / AE.V
    t0 = sim.sim_now()
    budget = timeout_base + 4.0 * math.hypot(x - env.pose[0], y - env.pose[1])
    status = sim.goto(x, y, yaw, budget)
    if status == "aborted":
        for c in sim.clear:
            sim.call(c, ClearEntireCostmap.Request(), timeout=3.0)
        sim.spin_for(2.0)
        status = sim.goto(x, y, yaw, budget)
    sim.spin_for(0.5)
    tp = sim.true_pose() or (x, y, yaw)
    dt = sim.sim_now() - t0
    env.time += dt
    env.pose = tp
    log.append(dict(kind=kind, goal=[round(x, 2), round(y, 2)], final=[round(tp[0], 2), round(tp[1], 2)], nav=status, sim_s=round(dt, 1), est_s=round(est, 1),
                    err_m=round(math.hypot(tp[0] - x, tp[1] - y), 2)))
    return status


def patch_env(env, sim, planner_map, log):
    """Replace the abstract moves of ActiveEnv with real Nav2 drives."""
    def _goto(oid):
        o = copy.copy(env.map_objs.get(oid, env.objs[oid]))
        o.x, o.y = env.pos.get(oid, (o.x, o.y))
        g = planner_map.goal_for(o, env.pose[:2])
        if g is None:
            g = (o.x, o.y, 0.0)
        yaw = math.atan2(o.y - g[1], o.x - g[0]) if len(g) < 3 or not env.map_objs.get(oid) or \
            env.map_objs[oid].category != "door" else g[2]
        drive(env, sim, planner_map, g[0], g[1], yaw, log, f"obj:{oid}")
        env.here = oid
        env.here_region = env.obj_place.get(oid)
        env.panned = set()
        env._look(env.pose[0], env.pose[1], env.pose[2])

    def _goto_region(ridx, ranked):
        x, y = env.anchors[ridx]
        tgt = next((o for o in ranked if env.obj_place.get(o) == ridx), None)
        tx, ty = env.pos.get(tgt, env.objs[tgt].xy) if tgt else env.places[ridx].center
        drive(env, sim, planner_map, x, y, math.atan2(ty - y, tx - x), log, f"region:{ridx}")
        env.here, env.here_region = None, ridx
        env.panned = set()
        env._look(env.pose[0], env.pose[1], env.pose[2])

    env._goto, env._goto_region = _goto, _goto_region


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default=str(ROOT / "data/bench_v1"))
    ap.add_argument("--layout", default="test_world_000")
    ap.add_argument("--max-inst", type=int, default=4)
    ap.add_argument("--policies", default="no_look,region0.8")
    ap.add_argument("--stale", type=float, default=0.3)
    ap.add_argument("--stale-radius", type=float, default=4.0)
    ap.add_argument("--mapping-views", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nav-map", choices=["walls", "layout"], default="walls")
    ap.add_argument("--nav-clearance", type=float, default=0.45)
    ap.add_argument("--max-run", type=int, default=0, help="stop after this many drivable instructions (0 = all)")
    ap.add_argument("--out", default=str(ROOT / "results/closed_loop_active/pilot"))
    a = ap.parse_args()
    RCL.TRUTH_LOC = True
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bench = Path(a.bench)
    layouts = {d["layout_id"]: Scene.from_json(d) for d in map(json.loads, (bench / "layouts.jsonl").read_text().splitlines())}
    insts = [x for x in map(json.loads, (bench / "instructions.jsonl").read_text().splitlines())
             if x["layout_id"] == a.layout and x["lang"] == "en"][: a.max_inst or None]
    v1 = ROOT / "data/bench_v1/layouts.jsonl"   # sensor-model prior: the training layouts (as in run_active.py)
    sm = make_sm({d["layout_id"]: Scene.from_json(d) for d in map(json.loads, v1.read_text().splitlines())})
    REAL = os.environ.get("HSG_MAP") == "real"
    _, arch = load_maps()
    map_scene = layouts[a.layout]
    planner_map = Planner(arch, map_scene)
    now_scene = AE.stale_scene(map_scene, planner_map, a.stale, random.Random(zlib.crc32(f"cl|{a.seed}|{a.layout}".encode())),
                               radius=a.stale_radius, passable=True) if a.stale > 0 else map_scene
    moved = [o.id for o, p in zip(map_scene.objects, now_scene.objects) if math.hypot(o.x - p.x, o.y - p.y) > 0.5]
    if REAL:   # real building: walls from the real lidar map, Nav2 on that map (furniture cleared)
        from write_real_world import write_real_world
        world = write_real_world(now_scene, out / f"{a.layout}_now.world")
    else:
        world = write_variant(now_scene, out / f"{a.layout}_now.world")
    # Nav2 map: walls only by default (furniture comes from the lidar, so moved furniture cannot leave phantom
    # obstacles in the static layer); --nav-map layout = furniture as mapped (stale static layer, a stress test)
    map_yaml = RCL.layout_map(arch, map_scene) if a.nav_map == "layout" else None
    if REAL:
        map_yaml = ROOT / "data/bench_real/map.yaml"
    (out / "setup.json").write_text(json.dumps(dict(layout=a.layout, stale=a.stale, radius=a.stale_radius, moved=moved,
                                                    world=str(world), map=str(map_yaml)), indent=1))
    rec_path = out / "episodes.jsonl"
    rclpy.init()
    sim = RCL.Sim()
    proc = None
    try:
        for attempt in range(3):
            proc = RCL.launch_sim(world, insts[0]["start"], out / f"sim_try{attempt}.log", map_yaml)
            if sim.wait_ready(insts[0]["start"], timeout=150):
                # the map must reach Nav2 too (map_server activated): once seen hung in AMCL's configure under load
                logf = out / f"sim_try{attempt}.log"
                t0 = time.time()
                while time.time() - t0 < 60 and "Activating map_server" not in logf.read_text(errors="ignore"):
                    time.sleep(2)
                if "Activating map_server" in logf.read_text(errors="ignore"):
                    break
                print("map_server never activated", flush=True)
            print("Nav2 not active, relaunching", flush=True)
            RCL.stop_sim(proc)
            proc = None
        if proc is None:
            print("Nav2 never became active", flush=True)
            return
        sim.spin_for(5)
        from scipy import ndimage
        from hsgvla.layouts import raster
        wd = arch.wall_distance(raster(arch, now_scene.objects))
        lab, _ = ndimage.label(wd >= a.nav_clearance)
        p_now = Planner(arch, now_scene)

        def drivable(xy0, oid):
            """Nav2 can only be judged on targets it can physically reach: the answer's goal pose must be connected
            to the start with nav_clearance around the robot centre (the benchmark layouts only guarantee 0.37 m)."""
            g = p_now.goal_for(now_scene.by_id()[oid], xy0)
            if g is None:
                return False
            r0, c0 = arch.to_cell(*xy0)
            r1, c1 = arch.to_cell(*g[:2])
            l0 = lab[max(0, r0 - 2):r0 + 3, max(0, c0 - 2):c0 + 3]
            l1 = lab[max(0, r1 - 4):r1 + 5, max(0, c1 - 4):c1 + 5]
            return bool(set(l0[l0 > 0].tolist()) & set(l1[l1 > 0].tolist()))

        n_run = 0
        for x in insts:
            if a.max_run and n_run >= a.max_run:
                break
            stages = vlm.program_to_stages(x["program"])
            xx = dict(x, answers=[[o] for o in B.ground_stages(x, now_scene, stages)])
            if not all(aa and drivable(tuple(x["start"][:2]), aa[0]) for aa in xx["answers"]):
                print(x["id"], "skipped: target not drivable with", a.nav_clearance, "m clearance", flush=True)
                with rec_path.open("a") as f:
                    f.write(json.dumps(dict(id=x["id"], text=x["text"], skipped="not_drivable")) + "\n")
                continue
            n_run += 1
            base = AE.ActiveEnv(map_scene, xx, stages, sm, planner_map, mapping_views=a.mapping_views, map_verify=True,
                                true_scene=now_scene, seed=zlib.crc32(f'{a.seed}|{x["id"]}'.encode()) % (2 ** 31))
            for name in a.policies.split(","):
                if proc.poll() is not None:
                    print("simulator exited", flush=True)
                    return
                pol = make_policy(name)
                env = AE.ActiveEnv(map_scene, xx, stages, sm, planner_map,
                                   bel={k: AE.BL.ObjBelief(list(v.labels), list(v.vlm), list(v.colors), v.views, v.misses)
                                        for k, v in base.bel.items()},
                                   pos=base.pos, true_scene=now_scene, seed=zlib.crc32(f'{a.seed}|{x["id"]}|1'.encode()) % (2 ** 31))
                env.map_objs = map_scene.by_id()
                log = []
                patch_env(env, sim, planner_map, log)
                sim.teleport(*x["start"])
                sim.spin_for(2.0)
                for c in sim.clear:
                    sim.call(c, ClearEntireCostmap.Request(), timeout=3.0)
                env.pose = tuple(x["start"])
                t_wall = time.time()
                r = AE.run_episode(env, pol)
                rec = dict(id=x["id"], text=x["text"], policy=name, success=r["success"], time_s=round(r["time"], 1),
                           actions=r["actions"], drives=log, diag=r["diag"], wall_s=round(time.time() - t_wall, 1),
                           answer_moved=[aa[0] in moved for aa in xx["answers"] if aa])
                with rec_path.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(x["id"], name, "OK " if rec["success"] else "-- ", rec["time_s"], "s",
                      [(d["kind"], d["nav"], d["sim_s"], d["est_s"]) for d in log], flush=True)
    finally:
        if proc is not None:
            RCL.stop_sim(proc)
        sim.destroy_node()
        if rclpy.ok():
            rclpy.try_shutdown()


if __name__ == "__main__":
    main()

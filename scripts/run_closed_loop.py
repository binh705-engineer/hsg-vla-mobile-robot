#!/usr/bin/env python3
"""Closed-loop evaluation in Gazebo + Nav2.

For each layout: launch the world variant headless with Nav2, then for every instruction x method:
teleport the robot to the start pose, let the method ground every stage on the scene graph it is given
(oracle = ground truth, noisy = simulated detector), and drive to a goal pose next to each chosen object with
NavigateToPose. Scoring uses the robot's TRUE Gazebo pose, never AMCL:
  success      every stage ended within 1.0 m of a correct object (and Nav2 reported success)
  wrong_finish Nav2 succeeded on every stage but some stage stopped at a wrong object
  nav_fail     a Nav2 goal aborted / timed out
  SPL          success * L_shortest / max(L_shortest, L_driven), L_shortest on the layout's grid (closed_loop.py)
  min_scan     smallest 2-D lidar range seen in the episode (collision proxy; < 0.25 m flagged)

Run with scripts/sim_env.sh sourced. Laptop-safe: one simulator at a time.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import signal
import subprocess
import sys
import time
import zlib

import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import rclpy  # noqa: E402
import rclpy.parameter  # noqa: E402
from action_msgs.msg import GoalStatus  # noqa: E402
from gazebo_msgs.msg import EntityState  # noqa: E402
from gazebo_msgs.srv import GetEntityState, SetEntityState  # noqa: E402
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist  # noqa: E402
from lifecycle_msgs.srv import GetState  # noqa: E402
from nav2_msgs.action import NavigateToPose  # noqa: E402
from nav2_msgs.srv import ClearEntireCostmap  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from rclpy.action import ActionClient  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import qos_profile_sensor_data  # noqa: E402
from sensor_msgs.msg import LaserScan  # noqa: E402

from hsgvla import baselines as B  # noqa: E402
from hsgvla.closed_loop import Planner, at_object  # noqa: E402
from hsgvla.paths import load_maps  # noqa: E402
from hsgvla.perception_noise import NoiseModel  # noqa: E402
from hsgvla.scene import Scene  # noqa: E402

ROBOT = "my_robot"


def quat(yaw):
    return 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class Sim(Node):
    def __init__(self):
        super().__init__("hsg_closed_loop", parameter_overrides=[rclpy.parameter.Parameter("use_sim_time", value=True)])
        self.nav = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.set_state = self.create_client(SetEntityState, "/gazebo/set_entity_state")
        self.get_state = self.create_client(GetEntityState, "/gazebo/get_entity_state")
        self.bt_state = self.create_client(GetState, "/bt_navigator/get_state")
        self.clear = [self.create_client(ClearEntireCostmap, s) for s in
                      ("/global_costmap/clear_entirely_global_costmap", "/local_costmap/clear_entirely_local_costmap")]
        self.init_pub = self.create_publisher(PoseWithCovarianceStamped, "/initialpose", 1)
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 1)
        self.amcl = None
        self.path = 0.0
        self._last = None
        self.min_scan = math.inf
        self.create_subscription(PoseWithCovarianceStamped, "/amcl_pose", lambda m: setattr(self, "amcl", m.pose.pose), 10)
        self.create_subscription(Odometry, "/odom", self._odom, 20)
        self.create_subscription(LaserScan, "/scan", self._scan, qos_profile_sensor_data)

    # -------------------------------------------------------------- callbacks
    def _odom(self, m):
        p = m.pose.pose.position
        if self._last is not None:
            step = math.hypot(p.x - self._last[0], p.y - self._last[1])
            if step < 0.5:          # ignore teleport jumps
                self.path += step
        self._last = (p.x, p.y)

    def _scan(self, m):
        v = [r for r in m.ranges if m.range_min < r < m.range_max]
        if v:
            self.min_scan = min(self.min_scan, min(v))

    # -------------------------------------------------------------- helpers
    def sim_now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def spin_for(self, s):
        t = time.time()
        while time.time() - t < s:
            rclpy.spin_once(self, timeout_sec=0.05)

    def call(self, client, req, timeout=10.0):
        if not client.wait_for_service(timeout_sec=timeout):
            return None
        f = client.call_async(req)
        rclpy.spin_until_future_complete(self, f, timeout_sec=timeout)
        return f.result()

    def wait_ready(self, start, timeout=240.0):
        """Nav2 costmaps (and so bt_navigator activation) wait for map->odom, which AMCL only publishes after an
        initial pose, so keep publishing it while waiting."""
        t = time.time()
        while time.time() - t < timeout:
            if self.amcl is None:
                self._publish_initial(*start)
            r = self.call(self.bt_state, GetState.Request(), timeout=2.0) if self.bt_state.service_is_ready() or \
                self.bt_state.wait_for_service(timeout_sec=2.0) else None
            if r is not None and r.current_state.label == "active":
                return True
            self.spin_for(1.0)
        return False

    def true_pose(self):
        req = GetEntityState.Request()
        req.name = ROBOT
        r = self.call(self.get_state, req)
        if r is None or not r.success:
            return None
        p = r.state.pose
        return (p.position.x, p.position.y, yaw_of(p.orientation))

    def teleport(self, x, y, yaw):
        self.cmd_pub.publish(Twist())
        st = EntityState()
        st.name = ROBOT
        st.reference_frame = "world"
        st.pose.position.x, st.pose.position.y, st.pose.position.z = x, y, 0.02
        o = st.pose.orientation
        o.x, o.y, o.z, o.w = quat(yaw)
        req = SetEntityState.Request()
        req.state = st
        r = self.call(self.set_state, req)
        self.spin_for(1.0)
        return r is not None and r.success

    def _publish_initial(self, x, y, yaw):
        msg = PoseWithCovarianceStamped()
        msg.header.frame_id = "map"
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.pose.pose.position.x, msg.pose.pose.position.y = x, y
        o = msg.pose.pose.orientation
        o.x, o.y, o.z, o.w = quat(yaw)
        msg.pose.covariance[0] = msg.pose.covariance[7] = 0.02
        msg.pose.covariance[35] = 0.01
        self.init_pub.publish(msg)

    def localise(self, x, y, yaw, tries=4):
        """Reset AMCL at the true start pose and confirm it stuck. Scans stamped before a teleport can arrive late
        and drag AMCL back by the teleport jump, so wait, re-check against the true pose and repeat if needed."""
        for _ in range(tries):
            self.spin_for(2.0)
            self.amcl = None
            for _ in range(3):
                self._publish_initial(x, y, yaw)
                self.spin_for(1.0)
            self.spin_for(3.0)
            tp = self.true_pose()
            if self.amcl is not None and tp is not None and \
                    math.hypot(self.amcl.position.x - tp[0], self.amcl.position.y - tp[1]) < 0.25:
                break
        else:
            return False
        for c in self.clear:
            self.call(c, ClearEntireCostmap.Request(), timeout=3.0)
        self.spin_for(1.0)
        return True

    def goto(self, x, y, yaw, timeout):
        if not self.nav.wait_for_server(timeout_sec=30):
            return "no_server"
        g = NavigateToPose.Goal()
        g.pose = PoseStamped()
        g.pose.header.frame_id = "map"
        g.pose.header.stamp = self.get_clock().now().to_msg()
        g.pose.pose.position.x, g.pose.pose.position.y = x, y
        o = g.pose.pose.orientation
        o.x, o.y, o.z, o.w = quat(yaw)
        f = self.nav.send_goal_async(g)
        rclpy.spin_until_future_complete(self, f, timeout_sec=10)
        h = f.result()
        if h is None or not h.accepted:
            return "rejected"
        res = h.get_result_async()
        t = self.sim_now()   # timeout in SIMULATED seconds: the laptop runs Gazebo at ~0.4x real time
        while not res.done() and self.sim_now() - t < timeout:
            rclpy.spin_once(self, timeout_sec=0.1)
        if not res.done():
            c = h.cancel_goal_async()
            rclpy.spin_until_future_complete(self, c, timeout_sec=5)
            self.cmd_pub.publish(Twist())
            return "timeout"
        return {GoalStatus.STATUS_SUCCEEDED: "succeeded", GoalStatus.STATUS_ABORTED: "aborted",
                GoalStatus.STATUS_CANCELED: "canceled"}.get(res.result().status, str(res.result().status))


# ------------------------------------------------------------------ simulator process
def layout_map(arch, scene: Scene) -> Path:
    """Nav2/AMCL map of one layout "as mapped": walls plus the outline of every object's footprint, like a SLAM map
    built with the furniture in place. Written to maps/layouts/<layout_id>.yaml."""
    from PIL import Image
    from scipy import ndimage
    from hsgvla.layouts import raster
    out = ROOT / "maps" / "layouts"
    out.mkdir(parents=True, exist_ok=True)
    occ = raster(arch, scene.objects)
    free = arch.free & ~occ
    img = np.full(arch.free.shape, 205, np.uint8)
    img[free] = 254
    img[ndimage.binary_dilation(free, iterations=2) & ~free] = 0
    Image.fromarray(img).save(out / f"{scene.layout_id}.pgm")
    (out / f"{scene.layout_id}.yaml").write_text(
        f"image: {scene.layout_id}.pgm\nmode: trinary\nresolution: {arch.res}\norigin: [{arch.ox}, {arch.oy}, 0.0]\n"
        "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n")
    return out / f"{scene.layout_id}.yaml"


TRUTH_LOC = False   # set from --loc in main()


def launch_sim(world: Path, start, log: Path, map_yaml: Path | None = None):
    cmd = ["ros2", "launch", str(ROOT / "launch/sim_eval.launch.py"), f"world:={world}",
           f"x:={start[0]}", f"y:={start[1]}", f"yaw:={start[2]}", "nav2:=true"]
    if map_yaml is not None:
        cmd.append(f"map:={map_yaml}")
    if TRUTH_LOC:
        cmd += ["truth_loc:=true", f"params:={ROOT / 'config/nav2/nav2_eval_truthloc.yaml'}"]
    return subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, start_new_session=True)


def stop_sim(proc):
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGINT)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    # gzserver sometimes ignores SIGINT; kill only the one started for this world file
    subprocess.run(["pkill", "-9", "-f", "^gzserver .*" + str(ROOT / "worlds")], check=False)
    time.sleep(3)


# ------------------------------------------------------------------ episode
def run_episode(sim: Sim, inst, scene_true: Scene, scene_seen: Scene, planner_seen: Planner, planner_true: Planner,
                method, rng, nav_timeout, cache: dict | None = None):
    if method is None:   # oracle grounding: the geodesically nearest correct object at every stage
        pred, xy, objs = [], tuple(inst["start"][:2]), scene_true.by_id()
        for ans in inst["answers"]:
            d = planner_true.geodesic_from(*xy)
            goals = {a: planner_true.goal_for(objs[a], xy, d) for a in ans}
            reach = {a: d[planner_true.node(*g[:2])] for a, g in goals.items() if g is not None}
            best = min(reach, key=reach.get) if reach else sorted(ans)[0]
            pred.append(best)
            xy = goals[best][:2] if goals.get(best) else xy
    else:
        pred = method(inst, scene_seen, rng=rng)
    start = inst["start"]
    rec = dict(id=inst["id"], level=inst["level"], pool=inst["pool"], text=inst["text"], pred=pred,
               answers=inst["answers"], grounding_correct=all(p in set(a) for p, a in zip(pred, inst["answers"]))
               and len(pred) == len(inst["answers"]))
    key = (inst["id"], tuple(pred))
    if cache is not None and key in cache:
        # Another method already drove this exact sequence from this start: the drive is the same experiment, so
        # reuse it instead of spending ~2 simulated minutes on a repeat.
        rec.update({k: v for k, v in cache[key].items() if k not in rec and k not in ("method", "reused_from")})
        rec["reused_from"] = cache[key]["method"]
        return rec
    if not sim.teleport(*start):
        rec["error"] = "teleport_failed"
        return rec
    rec["localised"] = True if TRUTH_LOC else sim.localise(*start)
    if TRUTH_LOC:
        sim.spin_for(2.0)
        for c in sim.clear:
            sim.call(c, ClearEntireCostmap.Request(), timeout=3.0)
    if not rec["localised"]:
        rec.update(error="localisation_failed", success=False, nav_fail=True, wrong_finish=False, spl=0.0)
        return rec
    sim.path, sim._last, sim.min_scan = 0.0, None, math.inf
    seen_by_id, true_by_id = scene_seen.by_id(), scene_true.by_id()
    here = tuple(start[:2])
    stages, nav_ok, at_correct = [], True, True
    t0 = time.time()
    for k, pid in enumerate(pred):
        o = seen_by_id.get(pid)
        goal = planner_seen.goal_for(o, here) if o is not None else None
        if goal is None:
            stages.append(dict(pred=pid, nav="no_goal"))
            nav_ok = False
            break
        budget = nav_timeout + 4.0 * math.hypot(goal[0] - here[0], goal[1] - here[1])
        status = sim.goto(*goal, budget)
        retried = False
        if status == "aborted":   # Nav2 aborts are often transient (stale obstacle marks): clear costmaps, retry once
            for c in sim.clear:
                sim.call(c, ClearEntireCostmap.Request(), timeout=3.0)
            sim.spin_for(2.0)
            status, retried = sim.goto(*goal, budget), True
        sim.spin_for(0.5)
        tp = sim.true_pose()
        here = tp[:2] if tp else goal[:2]
        amcl_err = round(math.hypot(sim.amcl.position.x - here[0], sim.amcl.position.y - here[1]), 3) \
            if sim.amcl is not None and tp else None
        correct_here = any(at_object(here, true_by_id[a]) for a in inst["answers"][k] if a in true_by_id)
        stages.append(dict(pred=pid, goal=[round(v, 3) for v in goal], nav=status, retried=retried, amcl_err=amcl_err,
                           final=[round(v, 3) for v in here], at_correct=correct_here))
        nav_ok &= status == "succeeded"
        at_correct &= correct_here
        if status != "succeeded":
            break
    L = sim.path
    Lstar = planner_true.shortest_sequence(start, inst["answers"])
    success = nav_ok and at_correct and len(stages) == len(inst["answers"])
    rec.update(stages=stages, success=success, wrong_finish=nav_ok and not at_correct,
               nav_fail=not nav_ok, time_s=round(time.time() - t0, 1), path_m=round(L, 2),
               shortest_m=round(Lstar, 2), spl=round(Lstar / max(Lstar, L), 3) if success and Lstar == Lstar else 0.0,
               min_scan=round(sim.min_scan, 3) if math.isfinite(sim.min_scan) else None)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default=str(ROOT / "data/bench_v1"))
    ap.add_argument("--split", default="test_layout")
    ap.add_argument("--layouts", nargs="*", help="layout ids (default: first --n-layouts of the split)")
    ap.add_argument("--n-layouts", type=int, default=1)
    ap.add_argument("--max-inst", type=int, default=0, help="per layout, 0 = all")
    ap.add_argument("--methods", default="oracle_grounding,rule_ordinal_lr,nearest_category")
    ap.add_argument("--track", choices=["oracle", "noisy"], default="oracle")
    ap.add_argument("--nav-timeout", type=float, default=60, help="sim seconds, plus 4 s per metre of straight-line distance")
    ap.add_argument("--out", default=str(ROOT / "results/closed_loop/pilot"))
    ap.add_argument("--loc", choices=["amcl", "truth"], default="amcl",
                    help="truth: identity map->odom from Gazebo (no localisation error); amcl: realistic")
    ap.add_argument("--map-mode", choices=["arch", "layout"], default="layout",
                    help="arch: furniture-free map (furniture only via LiDAR); layout: map with this layout's furniture")
    a = ap.parse_args()
    global TRUTH_LOC
    TRUTH_LOC = a.loc == "truth"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bench = Path(a.bench)
    layouts = {d["layout_id"]: d for d in map(json.loads, (bench / "layouts.jsonl").read_text().splitlines())}
    insts = [json.loads(l) for l in (bench / "instructions.jsonl").read_text().splitlines()]
    ids = a.layouts or sorted(k for k, v in layouts.items() if v["split"] == a.split)[: a.n_layouts]
    uuid = B.UUIDBias([x for x in insts if x["split"] == "train"])
    table = {"oracle_grounding": None, "rule_ordinal_lr": B.b_rule_ordinal, "rule_bearing_2d": B.b_rule_bearing_2d,
             "nearest_category": B.b_nearest_category, "random_category": B.b_random_category,
             "uuid_bias_category": uuid.category, "caption_lexical": B.b_caption_lexical}
    methods = {m: table[m] for m in a.methods.split(",")}
    _, arch = load_maps()
    rec_path = out / "episodes.jsonl"
    done = {(r["layout_id"], r["method"], r["id"]) for r in map(json.loads, rec_path.read_text().splitlines())} \
        if rec_path.exists() else set()
    cache = {}
    if rec_path.exists():
        for r in map(json.loads, rec_path.read_text().splitlines()):
            if "stages" in r and "reused_from" not in r:
                cache[(r["id"], tuple(r["pred"]))] = r
    rclpy.init()
    sim = Sim()
    try:
        for lid in ids:
            mine = [x for x in insts if x["layout_id"] == lid]
            if a.max_inst:
                mine = mine[: a.max_inst]
            todo = [(m, x) for m in methods for x in mine if (lid, m, x["id"]) not in done]
            if not todo:
                continue
            world = ROOT / "worlds" / f"{lid}.world"
            if not world.exists():
                subprocess.run([sys.executable, str(ROOT / "scripts/write_world_variant.py"), str(bench / "layouts.jsonl"), lid],
                               check=True)
            scene_true = Scene.from_json(layouts[lid])
            scene_seen = scene_true if a.track == "oracle" else \
                NoiseModel().perceive(scene_true, seed=int.from_bytes(lid.encode(), "little") % (2 ** 31))
            p_true, p_seen = Planner(arch, scene_true), Planner(arch, scene_seen)
            # Humble + Fast-DDS sometimes drops a lifecycle change_state response under load and the Nav2
            # lifecycle manager then waits forever; relaunching is the reliable fix.
            proc = None
            for attempt in range(3):
                proc = launch_sim(world, mine[0]["start"], out / f"sim_{lid}_try{attempt}.log",
                                  layout_map(arch, scene_true) if a.map_mode == "layout" else None)
                sim.amcl = None
                if sim.wait_ready(mine[0]["start"], timeout=120):
                    break
                print(lid, "Nav2 not active, relaunching", flush=True)
                stop_sim(proc)
                proc = None
            if proc is None:
                print(lid, "Nav2 never became active", flush=True)
                continue
            try:
                sim.spin_for(5)
                for m, x in todo:
                    if proc.poll() is not None:
                        print(lid, "simulator exited", flush=True)
                        break
                    rng = random.Random(zlib.crc32(f"{x['id']}|{m}".encode()))
                    r = run_episode(sim, x, scene_true, scene_seen, p_seen, p_true, methods[m], rng, a.nav_timeout,
                                    cache)
                    r.update(layout_id=lid, method=m, track=a.track, map_mode=a.map_mode, loc=a.loc)
                    if "reused_from" not in r and "stages" in r:
                        cache[(x["id"], tuple(r["pred"]))] = r
                    with rec_path.open("a") as f:
                        f.write(json.dumps(r) + "\n")
                    print(lid, m, x["id"], "L%d" % x["level"], "OK " if r.get("success") else "-- ",
                          [s.get("nav") for s in r.get("stages", [])], r.get("time_s"), flush=True)
            finally:
                stop_sim(proc)
    finally:
        sim.destroy_node()
        if rclpy.ok():
            rclpy.try_shutdown()


if __name__ == "__main__":
    main()

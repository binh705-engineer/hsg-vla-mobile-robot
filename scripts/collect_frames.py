#!/usr/bin/env python3
"""Collect RGB-D frames with exact robot poses in a Gazebo world variant, for detector evaluation and for fitting the
perception-noise model (phase 0b).

The robot is teleported (no Nav2) to viewpoints 1.2-4.5 m from each object, facing it with a random offset of up to
±25°, so objects appear centred and off-centre. Saved per frame: RGB png, depth png (uint16, mm), true robot pose (x, y,
yaw from Gazebo), camera intrinsics and the fixed base->camera transform. Ground-truth boxes are computed offline from
the layout (project_gt.py), with depth used for occlusion.

Run with scripts/sim_env.sh sourced. It launches and stops its own simulator (nav2:=false).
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
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import rclpy  # noqa: E402
from sensor_msgs.msg import CameraInfo, Image as RosImage  # noqa: E402

from capture_frame import to_np  # noqa: E402
from hsgvla.closed_loop import Planner  # noqa: E402
from hsgvla.paths import load_maps  # noqa: E402
from hsgvla.scene import Scene  # noqa: E402
from run_closed_loop import Sim  # noqa: E402

# camera_optical_link in base_footprint, read from TF with the servo at 0 rad (2026-12-12)
CAM_IN_BASE = dict(xyz=[0.440, 0.002, 0.878], rpy_deg=[-90.0, 0.0, -90.0])


def viewpoints(planner: Planner, scene: Scene, rng: random.Random, per_obj: int, focus: dict | None = None):
    """focus: category -> views per object, overriding per_obj (e.g. more views of rare categories)."""
    focus = focus or {}
    out = []
    xy = planner.xy
    for o in scene.objects:
        d = np.linalg.norm(xy - np.array(o.xy), axis=1)
        ok = np.nonzero((d > 1.2) & (d < 4.5))[0]
        ok = [i for i in ok if planner.dist[tuple(planner.rc[i])] >= 0.45]
        for i in rng.sample(ok, min(focus.get(o.category, per_obj), len(ok))):
            x, y = xy[i]
            yaw = math.atan2(o.y - y, o.x - x) + math.radians(rng.uniform(-25, 25))
            out.append((float(x), float(y), yaw, o.id))
    rng.shuffle(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default=str(ROOT / "data/bench_v1"))
    ap.add_argument("--layout", default="test_layout_000")
    ap.add_argument("--per-object", type=int, default=3)
    ap.add_argument("--max-frames", type=int, default=120)
    ap.add_argument("--out", default=str(ROOT / "results/camera"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--focus", default="", help="e.g. trash_bin:9,recycle_bin:6 (views per object for these categories)")
    a = ap.parse_args()
    focus = {k: int(v) for k, v in (t.split(":") for t in a.focus.split(",") if t)}
    layouts = {d["layout_id"]: d for d in map(json.loads, (Path(a.bench) / "layouts.jsonl").read_text().splitlines())}
    scene = Scene.from_json(layouts[a.layout])
    _, arch = load_maps()
    planner = Planner(arch, scene)
    vps = viewpoints(planner, scene, random.Random(a.seed), a.per_object, focus)
    # keep every focus view when capping
    vps = sorted(vps, key=lambda v: scene.by_id()[v[3]].category not in focus)[: a.max_frames]
    out = Path(a.out) / a.layout
    out.mkdir(parents=True, exist_ok=True)
    world = ROOT / "worlds" / f"{a.layout}.world"
    if not world.exists():
        subprocess.run([sys.executable, str(ROOT / "scripts/write_world_variant.py"),
                        str(Path(a.bench) / "layouts.jsonl"), a.layout], check=True)
    log = open(out / "sim.log", "w")
    proc = subprocess.Popen(["ros2", "launch", str(ROOT / "launch/sim_eval.launch.py"), f"world:={world}",
                             f"x:={vps[0][0]}", f"y:={vps[0][1]}", f"yaw:={vps[0][2]}", "nav2:=false"],
                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    rclpy.init()
    sim = Sim()
    latest = {}
    sim.create_subscription(RosImage, "/camera/color/image_raw", lambda m: latest.__setitem__("rgb", m), 2)
    sim.create_subscription(RosImage, "/depth_camera/depth/image_raw", lambda m: latest.__setitem__("depth", m), 2)
    sim.create_subscription(CameraInfo, "/camera/color/camera_info", lambda m: latest.__setitem__("info", m), 2)
    sim.create_subscription(CameraInfo, "/depth_camera/depth/camera_info", lambda m: latest.__setitem__("dinfo", m), 2)
    rec = (out / "frames.jsonl").open("a")
    try:
        t = time.time()
        while time.time() - t < 180 and not all(k in latest for k in ("rgb", "depth", "info")):
            sim.spin_for(1.0)
        if "info" not in latest:
            print("camera never came up", flush=True)
            return
        meta = dict(K=list(latest["info"].k), width=latest["info"].width, height=latest["info"].height,
                    depth_K=list(latest["dinfo"].k) if "dinfo" in latest else None, cam_in_base=CAM_IN_BASE,
                    rgb_topic="/camera/color/image_raw", depth_topic="/depth_camera/depth/image_raw")
        (out / "camera.json").write_text(json.dumps(meta, indent=1))
        for k, (x, y, yaw, target) in enumerate(vps):
            if proc.poll() is not None:
                print("simulator exited", flush=True)
                break
            sim.teleport(x, y, yaw)
            sim.spin_for(1.5)
            stamp = sim.sim_now()
            latest.pop("rgb", None)
            latest.pop("depth", None)
            t = time.time()
            while time.time() - t < 15 and not ("rgb" in latest and "depth" in latest):
                rclpy.spin_once(sim, timeout_sec=0.1)
            if "rgb" not in latest or "depth" not in latest:
                continue
            tp = sim.true_pose()
            name = f"{k:04d}"
            Image.fromarray(np.ascontiguousarray(to_np(latest["rgb"]))).save(out / f"{name}_rgb.png")
            d = to_np(latest["depth"])
            Image.fromarray((np.nan_to_num(d, nan=0, posinf=0) * 1000).clip(0, 65535).astype(np.uint16)).save(
                out / f"{name}_depth.png")
            rec.write(json.dumps(dict(frame=name, layout=a.layout, aimed_at=target, sim_time=round(stamp, 3),
                                      pose=[round(v, 4) for v in tp] if tp else None,
                                      commanded=[round(x, 4), round(y, 4), round(yaw, 4)])) + "\n")
            rec.flush()
            if k % 10 == 0:
                print(k, "/", len(vps), flush=True)
    finally:
        rec.close()
        sim.destroy_node()
        if rclpy.ok():
            rclpy.try_shutdown()
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGINT)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
        subprocess.run(["pkill", "-9", "-f", "^gzserver .*" + str(ROOT / "worlds")], check=False)


if __name__ == "__main__":
    main()

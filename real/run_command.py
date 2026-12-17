#!/usr/bin/env python3
"""Run one English command on the real robot against a real scene graph (build_scene_graph.py output).

  # plan only (default): parse, ground, pick goal poses, draw them on the map. Nothing moves.
  python3 real/run_command.py results/real/hall1/scene_owlv2-base/scene_graph.json "go to the cabinet near room 211"

  # execute: Nav2 goal per stage, then the camera servo turns to the target and a photo is saved
  python3 real/run_command.py <scene_graph.json> "..." --go

Parsing: the keyword rule (hsgvla.baselines.parse) by default, or --program '<json stages>' from the VLM.
Grounding: the same geometry as the offline bench (hsgvla.baselines.ground_stages).
Goal pose: a free cell 0.45-0.75 m from the target's footprint (rooms: the approach pose from rooms_real.yaml),
reachable from the robot, nearest to it, facing the target. Writes results/real/runs/<time>/ (plan.json, plan.png,
look_*.jpg). --go makes the base drive: someone must stand by with the joystick / e-stop.
"""
from __future__ import annotations

import os
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from hsgvla import geometry as G  # noqa: E402
from hsgvla.baselines import ground_stages, parse  # noqa: E402
from hsgvla.layouts import raster  # noqa: E402
from hsgvla.occupancy import OccMap  # noqa: E402
from hsgvla.scene import Obj, Scene  # noqa: E402

# HSG_REAL_MAP = the map Nav2 runs on. The scene graph lives in the hallway map's frame; if Nav2 runs on the older
# A10_t2 map, planning still uses the hallway map and run_policy_real.py converts poses at the Nav2 boundary.
_HALL = next((str(p) for p in (Path(os.environ.get("HSG_HALLWAY_MAP", "/nonexistent")), ROOT / "maps/hallway_map.yaml",
                                Path("/home/binh/Downloads/skid_robot_v2/src/mapping/map/t2_real/hallway_map.yaml"))
              if p.exists()), "/home/binh/Downloads/skid_robot_v2/src/mapping/map/t2_real/hallway_map.yaml")
NAV_MAP = os.environ.get("HSG_REAL_MAP", _HALL)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mapxf import align_for  # noqa: E402
NAV_ALIGN = None if Path(NAV_MAP).resolve() == Path(_HALL).resolve() else align_for(NAV_MAP)
NAV_A10 = NAV_ALIGN is not None      # (name kept) Nav2 runs on another map than the hallway one
MAP_YAML = _HALL if NAV_A10 else NAV_MAP
REACH = (0.45, 0.75)        # goal distance from the target footprint (m)
CLEARANCE = (0.55, 0.45)    # preferred / fallback distance of the goal from walls and furniture (m)


def goal_for(m: OccMap, occ: np.ndarray, dist: np.ndarray, reach_ok: np.ndarray, o: Obj, scene: Scene, from_xy,
             avoid=(), clearance=None):
    """Standing point next to o: a reachable cell 0.45-0.75 m from its footprint and >= clearance from walls and
    furniture, nearest to the robot, facing o. avoid: goals Nav2 already failed on (cells within 0.6 m are skipped,
    so a retry tries another side, e.g. of a table whose chairs moved). clearance: preferred wall clearance (m)."""
    clear = CLEARANCE if clearance is None else (clearance, min(clearance, CLEARANCE[1]))
    for r in scene.rooms:
        if r.door_entity == o.id:
            return tuple(float(v) for v in r.approach)
    corners = o.footprint()
    r0, c0 = m.to_cell(o.x, o.y)
    # a table ringed by chairs has no free cell within 0.75 m: widen the ring before giving up
    for far, clr in [(REACH[1], clear[0]), (REACH[1], clear[1]), (1.0, clear[1]), (1.3, clear[1])]:
        R = int((max(o.length, o.width) / 2 + far + 0.1) / m.res) + 1
        best, best_d = None, math.inf
        for r in range(max(0, r0 - R), min(m.h, r0 + R + 1)):
            for c in range(max(0, c0 - R), min(m.w, c0 + R + 1)):
                if not reach_ok[r, c] or dist[r, c] < clr:
                    continue
                xy = m.to_world(r, c)
                if any(math.hypot(xy[0] - a[0], xy[1] - a[1]) < 0.6 for a in avoid):
                    continue
                g = G.point_rect_dist(xy, corners)
                if not (REACH[0] <= g <= far):
                    continue
                d = math.hypot(xy[0] - from_xy[0], xy[1] - from_xy[1])
                if d < best_d:
                    best, best_d = xy, d
        if best is not None:
            return (best[0], best[1], math.atan2(o.y - best[1], o.x - best[0]))
    return None


def plan(scene: Scene, text: str, start, program=None, map_yaml=MAP_YAML):
    stages = program if program is not None else parse(text)
    if program is None and any(w in text.lower() for w in ("elevator", "lift", "thang máy")):
        # real-only category the sim keyword parser does not know: its stage comes back with category None
        for st in stages:
            if st.get("kind") == "object" and st.get("category") is None:
                st["category"] = "elevator"
    ids = ground_stages({"text": text, "start": list(start)}, scene, stages)
    m = OccMap(map_yaml)
    occ = raster(m, [o for o in scene.objects if o.category != "door"])
    dist = m.wall_distance(occ)
    reach_ok = m.reachable(occ, start[:2])
    if not reach_ok.any():   # robot cell inside an inflated object/wall (e.g. parked close to furniture)
        reach_ok = dist >= 0.37
    objs = scene.by_id()
    steps, here = [], tuple(start[:2])
    for st, oid in zip(stages, ids):
        o = objs[oid]
        g = goal_for(m, occ, dist, reach_ok, o, scene, here)
        steps.append(dict(stage=st, target=oid, category=o.category, target_xy=[o.x, o.y],
                          goal=None if g is None else [round(v, 3) for v in g]))
        if g is not None:
            here = g[:2]
    return stages, steps


def draw(map_yaml, scene, start, steps, path, scale=4):
    from PIL import Image, ImageDraw
    m = OccMap(map_yaml)
    img = np.full((m.h, m.w, 3), 205, np.uint8)
    img[m.free] = 255
    img[m.occ] = 0
    im = Image.fromarray(img).resize((m.w * scale, m.h * scale), Image.NEAREST)
    dr = ImageDraw.Draw(im)
    px = lambda x, y: (m.to_cell(x, y)[1] * scale + scale / 2, m.to_cell(x, y)[0] * scale + scale / 2)
    for o in scene.objects:
        x, y = px(o.x, o.y)
        dr.ellipse([x - 5, y - 5, x + 5, y + 5], outline=(120, 120, 120), width=2)
        dr.text((x + 7, y - 6), o.category, fill=(120, 120, 120))
    prev = px(*start[:2])
    dr.ellipse([prev[0] - 6, prev[1] - 6, prev[0] + 6, prev[1] + 6], fill=(0, 160, 0))
    for k, s in enumerate(steps):
        tx, ty = px(*s["target_xy"])
        dr.ellipse([tx - 8, ty - 8, tx + 8, ty + 8], outline=(220, 0, 0), width=3)
        if s["goal"]:
            gx, gy = px(*s["goal"][:2])
            dr.line([prev, (gx, gy)], fill=(0, 90, 255), width=2)
            dr.ellipse([gx - 5, gy - 5, gx + 5, gy + 5], fill=(0, 90, 255))
            dr.text((gx + 7, gy + 4), f"{k + 1}", fill=(0, 90, 255))
            prev = (gx, gy)
    pts = [px(*start[:2])] + [px(*s["target_xy"]) for s in steps]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    mg = int(5 / m.res * scale)
    im.crop((max(0, min(xs) - mg), max(0, min(ys) - mg), min(im.width, max(xs) + mg), min(im.height, max(ys) + mg))).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene_graph")
    ap.add_argument("text")
    ap.add_argument("--program", help="JSON list of stages (e.g. from the VLM) instead of the keyword rule")
    ap.add_argument("--start", help="x,y,yaw instead of reading map->base_footprint from TF")
    ap.add_argument("--go", action="store_true", help="drive (Nav2) and look; default only plans")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--map", default=MAP_YAML)
    a = ap.parse_args()
    scene = Scene.from_json(json.loads(Path(a.scene_graph).read_text()))
    program = json.loads(a.program) if a.program else None
    out = ROOT / "results/real/runs" / (time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}")
    out.mkdir(parents=True, exist_ok=True)

    r = None
    if a.start:
        start = tuple(float(v) for v in a.start.split(","))
    else:
        import rclpy
        from rosio import Robot, yaw_of
        rclpy.init()
        r = Robot("hsg_run_command")
        r.spin_for(2.0)
        M = r.lookup("map", "base_footprint")
        if M is None:
            raise SystemExit("no map->base_footprint TF: start Nav2/AMCL or pass --start x,y,yaw")
        start = (float(M[0, 3]), float(M[1, 3]), yaw_of(M))
    stages, steps = plan(scene, a.text, start, program, a.map)
    rec = dict(text=a.text, start=start, stages=stages, steps=steps, scene=a.scene_graph, go=a.go)
    (out / "plan.json").write_text(json.dumps(rec, indent=1))
    draw(a.map, scene, start, steps, out / "plan.png")
    print(f"command: {a.text}\nstart: ({start[0]:.2f}, {start[1]:.2f})")
    for k, s in enumerate(steps):
        print(f"  {k + 1}. {s['stage']} -> {s['target']} at ({s['target_xy'][0]:.2f}, {s['target_xy'][1]:.2f}); goal {s['goal']}")
    print("plan:", out / "plan.png")
    if not a.go:
        return
    if any(s["goal"] is None for s in steps):
        raise SystemExit("a stage has no reachable goal pose: not driving")

    from geometry_msgs.msg import PoseStamped
    from nav2_msgs.action import NavigateToPose
    from PIL import Image as PILImage
    from rclpy.action import ActionClient
    import rclpy
    from rosio import img_to_np, yaw_of
    ac = ActionClient(r, NavigateToPose, "navigate_to_pose")
    if not ac.wait_for_server(timeout_sec=10):
        raise SystemExit("navigate_to_pose not available")
    r.look(90.0)
    for k, s in enumerate(steps):
        gx, gy, gyaw = s["goal"]
        goal = NavigateToPose.Goal()
        ps = PoseStamped()
        ps.header.frame_id = "map"
        ps.header.stamp = r.get_clock().now().to_msg()
        ps.pose.position.x, ps.pose.position.y = gx, gy
        ps.pose.orientation.z, ps.pose.orientation.w = math.sin(gyaw / 2), math.cos(gyaw / 2)
        goal.pose = ps
        print(f"stage {k + 1}: driving to ({gx:.2f}, {gy:.2f})")
        fut = ac.send_goal_async(goal)
        rclpy.spin_until_future_complete(r, fut, timeout_sec=10)
        gh = fut.result()
        if gh is None or not gh.accepted:
            s["result"] = "rejected"
            break
        res = gh.get_result_async()
        t0 = time.monotonic()
        while not res.done() and time.monotonic() - t0 < a.timeout:
            r.spin_for(0.2)
        if not res.done():
            gh.cancel_goal_async()
            r.spin_for(1.0)
            s["result"] = "timeout"
            break
        s["result"] = {4: "succeeded", 5: "canceled", 6: "aborted"}.get(res.result().status, str(res.result().status))
        # look at the target with the servo (covers the yaw left by the goal tolerance), save a photo
        M = r.lookup("map", "base_footprint")
        if M is not None:
            bearing = math.degrees(math.remainder(math.atan2(s["target_xy"][1] - M[1, 3], s["target_xy"][0] - M[0, 3])
                                                  - yaw_of(M), math.tau))
            s["final"] = [round(float(M[0, 3]), 3), round(float(M[1, 3]), 3), round(yaw_of(M), 3)]
            s["servo_deg"] = round(min(180.0, max(0.0, 90.0 + bearing)), 1)
            r.look(s["servo_deg"])
            pair = r.fresh_pair()
            if pair:
                PILImage.fromarray(img_to_np(pair[0])).save(out / f"look_{k + 1}.jpg", quality=90)
        print(f"  {s['result']}  servo {s.get('servo_deg')}")
        if s["result"] != "succeeded":
            break
    r.look(90.0)
    (out / "plan.json").write_text(json.dumps(rec, indent=1))
    print("run:", out)


if __name__ == "__main__":
    main()

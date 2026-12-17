#!/usr/bin/env python3
"""Real robot, one English command: VLM parse (on the Vast box) -> grounding on the scene graph -> Nav2 -> on arrival
the camera servo looks at 3 angles and the VLM checks the target is there; if not, the robot tries the next candidate
of the same category (nearest to where the map had it: furniture moved since mapping is usually close by).

Network fallback: if the VLM does not answer within --vlm-timeout, the keyword parser is used and arrival checks are
skipped (the stage counts as done on arrival, like run_command.py).

  # laptop: tunnel first (keep it open):  ssh -N -p 40168 root@82.178.70.112 -L 8080:localhost:8080
  python3 real/run_vla.py <scene_graph.json> "go to the plant near room 210, then move to a bench"          # plan only
  python3 real/run_vla.py <scene_graph.json> "..." --go                                                     # drive

Writes results/real/runs/<time>_vla/ (run.json, plan.png, look_*.jpg). --go needs someone by the e-stop.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from hsgvla.baselines import parse  # noqa: E402
from hsgvla.layouts import raster  # noqa: E402
from hsgvla.occupancy import OccMap  # noqa: E402
from hsgvla.scene import Scene  # noqa: E402
from run_command import MAP_YAML, draw, goal_for, plan  # noqa: E402

LOOK_ANGLES = (90.0, 45.0, 135.0)


def vlm_call(url, path, payload, timeout):
    req = urllib.request.Request(url + path, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def vlm_parse(url, text, timeout):
    try:
        t0 = time.time()
        d = vlm_call(url, "/parse", {"text": text}, timeout)
        if d.get("ok") and d.get("stages"):
            return d["stages"], "vlm", time.time() - t0
    except Exception as e:  # noqa: BLE001
        print(f"VLM parse failed ({e!r}); keyword parser instead")
    return None, "keyword", None


def jpg_b64(rgb: np.ndarray) -> str:
    from PIL import Image
    im = Image.fromarray(rgb)
    im.thumbnail((640, 640))
    b = io.BytesIO()
    im.save(b, format="JPEG", quality=85)
    return base64.b64encode(b.getvalue()).decode()


def candidates(scene: Scene, stage: dict, first_id: str, k: int):
    """The grounded target, then other objects of the same category (and colour), nearest to it first."""
    objs = scene.by_id()
    f = objs[first_id]
    same = [o for o in scene.objects if o.id != first_id and o.category == f.category
            and (stage.get("color") is None or o.color == stage.get("color"))]
    same.sort(key=lambda o: math.hypot(o.x - f.x, o.y - f.y))
    return [f] + same[: k - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene_graph")
    ap.add_argument("text")
    ap.add_argument("--vlm", default="http://localhost:8080")
    ap.add_argument("--vlm-timeout", type=float, default=15.0, help="s; the first parse after a restart is slower")
    ap.add_argument("--tries", type=int, default=3, help="candidates per stage when the VLM does not see the target")
    ap.add_argument("--start", help="x,y,yaw instead of TF")
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--timeout", type=float, default=120.0, help="Nav2 time per goal (s)")
    ap.add_argument("--map", default=MAP_YAML)
    a = ap.parse_args()
    scene = Scene.from_json(json.loads(Path(a.scene_graph).read_text()))
    out = ROOT / "results/real/runs" / (time.strftime("%Y%m%d_%H%M%S") + "_vla")
    out.mkdir(parents=True, exist_ok=True)

    program, parser, psec = vlm_parse(a.vlm, a.text, a.vlm_timeout)
    online = parser == "vlm"
    print(f"parser: {parser}" + (f" ({psec:.1f}s)" if psec else ""))

    r = None
    if a.start:
        start = tuple(float(v) for v in a.start.split(","))
    else:
        import rclpy
        from rosio import Robot, yaw_of
        rclpy.init()
        r = Robot("hsg_run_vla")
        r.spin_for(2.0)
        M = r.lookup("map", "base_footprint")
        if M is None:
            raise SystemExit("no map->base_footprint TF: start Nav2/AMCL or pass --start x,y,yaw")
        start = (float(M[0, 3]), float(M[1, 3]), yaw_of(M))
    stages, steps = plan(scene, a.text, start, program, a.map)
    rec = dict(text=a.text, parser=parser, parse_s=psec, start=start, stages=stages, steps=steps, go=a.go)
    draw(a.map, scene, start, steps, out / "plan.png")
    print(f"command: {a.text}")
    for k, s in enumerate(steps):
        print(f"  {k + 1}. {s['stage']} -> {s['target']} at ({s['target_xy'][0]:.2f}, {s['target_xy'][1]:.2f}); goal {s['goal']}")
    print("plan:", out / "plan.png")
    if not a.go:
        (out / "run.json").write_text(json.dumps(rec, indent=1))
        return

    import rclpy
    from geometry_msgs.msg import PoseStamped
    from nav2_msgs.action import NavigateToPose
    from PIL import Image as PILImage
    from rclpy.action import ActionClient
    from rosio import img_to_np, yaw_of
    ac = ActionClient(r, NavigateToPose, "navigate_to_pose")
    if not ac.wait_for_server(timeout_sec=10):
        raise SystemExit("navigate_to_pose not available")
    m = OccMap(a.map)
    occ = raster(m, [o for o in scene.objects if o.category != "door"])
    dist = m.wall_distance(occ)

    def drive(g):
        goal = NavigateToPose.Goal()
        ps = PoseStamped()
        ps.header.frame_id = "map"
        ps.header.stamp = r.get_clock().now().to_msg()
        ps.pose.position.x, ps.pose.position.y = g[0], g[1]
        ps.pose.orientation.z, ps.pose.orientation.w = math.sin(g[2] / 2), math.cos(g[2] / 2)
        goal.pose = ps
        fut = ac.send_goal_async(goal)
        rclpy.spin_until_future_complete(r, fut, timeout_sec=10)
        gh = fut.result()
        if gh is None or not gh.accepted:
            return "rejected"
        res = gh.get_result_async()
        t0 = time.monotonic()
        while not res.done() and time.monotonic() - t0 < a.timeout:
            r.spin_for(0.2)
        if not res.done():
            gh.cancel_goal_async()
            r.spin_for(1.0)
            return "timeout"
        return {4: "succeeded", 5: "canceled", 6: "aborted"}.get(res.result().status, str(res.result().status))

    def look_for(o, tag):
        """Servo at the target bearing and two side angles; True as soon as the VLM sees the category."""
        nonlocal online
        M = r.lookup("map", "base_footprint")
        bearing = 0.0 if M is None else math.degrees(math.remainder(
            math.atan2(o.y - M[1, 3], o.x - M[0, 3]) - yaw_of(M), math.tau))
        base = min(180.0, max(0.0, 90.0 + bearing))
        tries = []
        for i, d in enumerate([0.0, -45.0, 45.0]):
            ang = min(180.0, max(0.0, base + d))
            r.look(ang)
            pair = r.fresh_pair()
            if not pair:
                continue
            rgb = img_to_np(pair[0])
            PILImage.fromarray(rgb).save(out / f"look_{tag}_{i}.jpg", quality=85)
            if not online:
                return True, tries            # no VLM: trust the map
            try:
                t0 = time.time()
                v = vlm_call(a.vlm, "/verify", {"image_jpg_b64": jpg_b64(rgb), "category": o.category,
                                                "color": None}, a.vlm_timeout)
                tries.append(dict(angle=ang, present=v["present"], raw=v["raw"], rtt_s=round(time.time() - t0, 2)))
                print(f"    look {ang:.0f}: {v['raw']!r} ({time.time() - t0:.1f}s)")
                if v["present"]:
                    return True, tries
            except Exception as e:  # noqa: BLE001
                print(f"    VLM unreachable ({e!r}): arrival checks off for the rest of the run")
                online = False
                return True, tries
        return False, tries

    r.look(90.0)
    here = start[:2]
    for k, (st, s) in enumerate(zip(stages, steps)):
        s["attempts"] = []
        cands = [scene.by_id()[s["target"]]] if st.get("kind") == "room" or s["category"] == "door" else \
            candidates(scene, st, s["target"], a.tries)
        done = False
        for j, o in enumerate(cands):
            reach_ok = m.reachable(occ, here)
            if not reach_ok.any():
                reach_ok = dist >= 0.37
            g = goal_for(m, occ, dist, reach_ok, o, scene, here)
            if g is None:
                s["attempts"].append(dict(target=o.id, result="no goal"))
                continue
            print(f"stage {k + 1}, try {j + 1}: {o.id} ({o.category}) -> goal ({g[0]:.2f}, {g[1]:.2f})")
            res = drive(g)
            M = r.lookup("map", "base_footprint")
            if M is not None:
                here = (float(M[0, 3]), float(M[1, 3]))
            att = dict(target=o.id, goal=[round(v, 3) for v in g], result=res)
            s["attempts"].append(att)
            if res != "succeeded":
                print(f"  nav {res}")
                continue
            if o.category == "door":
                done = True
                break
            seen, tries = look_for(o, f"{k + 1}_{j + 1}")
            att["looks"] = tries
            if seen:
                done = True
                break
            print("  not seen here: next candidate")
        s["result"] = "done" if done else "failed"
        print(f"  stage {k + 1}: {s['result']}")
        if not done:
            break
    r.look(90.0)
    rec["success"] = all(s.get("result") == "done" for s in steps)
    (out / "run.json").write_text(json.dumps(rec, indent=1))
    print("run:", out, "success" if rec["success"] else "FAILED")


if __name__ == "__main__":
    main()

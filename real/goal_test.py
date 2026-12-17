#!/usr/bin/env python3
"""Measure how the real robot stops at Nav2 goals: final error, and how long it dithers near the goal.

THE ROBOT DRIVES. Run only with someone next to it (e-stop / joystick in hand).

  python3 real/goal_test.py --rooms 210,213 --repeat 2        # room approach poses from config/rooms_real.yaml
  python3 real/goal_test.py --goal 3.0,0.5,1.57 --goal 0,0,0   # explicit x,y,yaw in the map

For each goal: result, total time, final xy / yaw error (map->base_footprint TF at the end, so AMCL's own estimate),
"settle" = time between first coming within 0.6 m of the goal and the result, and the number of forward/backward and
left/right switches of /cmd_vel during settle (dithering). Writes results/real/goal_test_<time>.json.
Read: big settle + many switches = tolerance too tight for this base; large final error = tolerance too loose.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, Twist
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
from rosio import Robot, yaw_of  # noqa: E402

STATUS = {GoalStatus.STATUS_SUCCEEDED: "succeeded", GoalStatus.STATUS_ABORTED: "aborted",
          GoalStatus.STATUS_CANCELED: "canceled"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--goal", action="append", default=[], help="x,y,yaw (map frame, yaw in rad)")
    ap.add_argument("--rooms", default="", help="room numbers, e.g. 210,213")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--near", type=float, default=0.6)
    ap.add_argument("--base", default="base_footprint")
    ap.add_argument("--cmd-vel", default="/cmd_vel")
    a = ap.parse_args()
    goals = [tuple(float(v) for v in g.split(",")) + (f"goal {g}",) for g in a.goal]
    if a.rooms:
        from hsgvla.rooms import load_rooms_yaml
        rooms = {r.number: r for r in load_rooms_yaml(ROOT / "config/rooms_real.yaml")}
        goals += [(*rooms[n].approach, f"room {n}") for n in a.rooms.split(",")]
    if not goals:
        raise SystemExit("give --goal or --rooms")
    rclpy.init()
    r = Robot("hsg_goal_test")
    cmd = []
    r.create_subscription(Twist, a.cmd_vel, lambda m: cmd.append((time.monotonic(), m.linear.x, m.angular.z)), 50)
    ac = ActionClient(r, NavigateToPose, "navigate_to_pose")
    if not ac.wait_for_server(timeout_sec=10):
        raise SystemExit("navigate_to_pose not available")
    rows = []
    for rep in range(a.repeat):
        for gx, gy, gyaw, label in goals:
            msg = NavigateToPose.Goal()
            ps = PoseStamped()
            ps.header.frame_id = "map"
            ps.header.stamp = r.get_clock().now().to_msg()
            ps.pose.position.x, ps.pose.position.y = gx, gy
            ps.pose.orientation.z, ps.pose.orientation.w = math.sin(gyaw / 2), math.cos(gyaw / 2)
            msg.pose = ps
            print(f"-> {label} ({gx:.2f}, {gy:.2f}, {math.degrees(gyaw):.0f} deg)")
            cmd.clear()
            t0 = time.monotonic()
            fut = ac.send_goal_async(msg)
            rclpy.spin_until_future_complete(r, fut, timeout_sec=10)
            gh = fut.result()
            if gh is None or not gh.accepted:
                rows.append(dict(label=label, result="rejected"))
                continue
            res_f = gh.get_result_async()
            t_near = None
            while not res_f.done():
                r.spin_for(0.1)
                M = r.lookup("map", a.base)
                if M is not None and t_near is None and math.hypot(M[0, 3] - gx, M[1, 3] - gy) <= a.near:
                    t_near = time.monotonic()
                if time.monotonic() - t0 > a.timeout:
                    gh.cancel_goal_async()
                    r.spin_for(1.0)
                    break
            t_end = time.monotonic()
            status = res_f.result().status if res_f.done() else GoalStatus.STATUS_CANCELED
            r.spin_for(1.0)   # let the base come to rest, then read the pose
            M = r.lookup("map", a.base)
            settle = [c for c in cmd if t_near is not None and c[0] >= t_near]

            def switches(i, eps=0.02):
                s = [math.copysign(1, c[i]) for c in settle if abs(c[i]) > eps]
                return sum(1 for p, q in zip(s, s[1:]) if p != q)

            row = dict(label=label, repeat=rep, result=STATUS.get(status, str(status)), time_s=round(t_end - t0, 1),
                       settle_s=None if t_near is None else round(t_end - t_near, 1),
                       lin_switches=switches(1), ang_switches=switches(2))
            if M is not None:
                row.update(final=[round(M[0, 3], 3), round(M[1, 3], 3), round(yaw_of(M), 3)],
                           err_xy_m=round(math.hypot(M[0, 3] - gx, M[1, 3] - gy), 3),
                           err_yaw_deg=round(abs(math.degrees(math.remainder(yaw_of(M) - gyaw, math.tau))), 1))
            print("  ", row)
            rows.append(row)
            r.spin_for(2.0)
    out = ROOT / "results/real" / time.strftime("goal_test_%Y%m%d_%H%M%S.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    ok = [x for x in rows if x.get("result") == "succeeded" and "err_xy_m" in x]
    if ok:
        print(f"\n{len(ok)}/{len(rows)} succeeded; xy error max {max(x['err_xy_m'] for x in ok):.2f} m, "
              f"yaw error max {max(x['err_yaw_deg'] for x in ok):.0f} deg, "
              f"settle median {sorted(x['settle_s'] or 0 for x in ok)[len(ok) // 2]:.1f} s")
    print("Saved", out)
    r.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()

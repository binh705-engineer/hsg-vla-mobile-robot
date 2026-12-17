#!/usr/bin/env python3
"""Record RGB-D views on the real robot, each with the camera pose in the map, for build_scene_graph.py.

Two ways to use it (system python3, ROS sourced, Nav2/AMCL running so map->base exists):

  # stand still, look around with the servo, save one view per angle; repeat at a few spots along the corridor
  python3 real/record_views.py --session hall1 snap --angles 45,90,135

  # bunh drives (joystick or Nav2); a view is saved whenever the robot moved >= 0.7 m or turned >= 25 deg
  python3 real/record_views.py --session hall1 drive --servo 90

Files go to results/real/<session>/: view_XXXX_rgb.jpg, view_XXXX_depth.png (uint16 mm, depth's own frame),
views.jsonl (intrinsics, T_map_rgb, T_rgb_depth, robot pose, servo angle, stamps). Never commands the base.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from PIL import Image as PILImage
from rclpy.time import Time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from rosio import K_of, Robot, img_to_np, stamp_s, yaw_of  # noqa: E402


class Recorder:
    def __init__(self, r: Robot, out: Path, a):
        self.r, self.out, self.a = r, out, a
        out.mkdir(parents=True, exist_ok=True)
        self.n = len(list(out.glob("view_*_rgb.jpg")))
        self.log = (out / "views.jsonl").open("a")

    def save(self, servo_cmd: float | None) -> dict | None:
        r, a = self.r, self.a
        pair = r.fresh_pair(timeout=3.0)
        ri, di = r.last.get("rgb_info"), r.last.get("depth_info")
        if pair is None or ri is None or di is None:
            print("  no RGB/depth/camera_info: skipped")
            return None
        rgb, dep = pair
        stamp = Time.from_msg(rgb.header.stamp)
        T_map_rgb = r.lookup(a.map_frame, rgb.header.frame_id, stamp)
        T_rgb_depth = r.lookup(rgb.header.frame_id, dep.header.frame_id)
        T_map_base = r.lookup(a.map_frame, a.base, stamp)
        if T_map_rgb is None or T_rgb_depth is None or T_map_base is None:
            print(f"  missing TF ({a.map_frame} <- {rgb.header.frame_id} or <- {a.base}): skipped")
            return None
        im = img_to_np(rgb)
        if a.flip_rgb:
            im = im[:, ::-1].copy()
        d = img_to_np(dep)
        name = f"view_{self.n:04d}"
        PILImage.fromarray(im).save(self.out / f"{name}_rgb.jpg", quality=92)
        PILImage.fromarray((d * 1000).clip(0, 65535).astype(np.uint16)).save(self.out / f"{name}_depth.png")
        K_rgb = K_of(ri)
        if a.flip_rgb:   # the principal point moves with the flip
            K_rgb[2] = rgb.width - 1 - K_rgb[2]
        rec = dict(view=name, servo_cmd_deg=servo_cmd, servo_est_deg=r.servo_deg(),
                   rgb_frame=rgb.header.frame_id, depth_frame=dep.header.frame_id,
                   rgb_size=[rgb.width, rgb.height], depth_size=[dep.width, dep.height],
                   K_rgb=K_rgb, K_depth=K_of(di), flipped=bool(a.flip_rgb),
                   T_map_rgb=np.round(T_map_rgb, 5).tolist(), T_rgb_depth=np.round(T_rgb_depth, 5).tolist(),
                   robot=[round(float(T_map_base[0, 3]), 3), round(float(T_map_base[1, 3]), 3),
                          round(yaw_of(T_map_base), 4)],
                   stamp_rgb=stamp_s(rgb), stamp_depth=stamp_s(dep), wall=time.time())
        self.log.write(json.dumps(rec) + "\n")
        self.log.flush()
        self.n += 1
        print(f"  {name}: robot ({rec['robot'][0]:.2f}, {rec['robot'][1]:.2f}, {math.degrees(rec['robot'][2]):.0f} deg)"
              f" servo {servo_cmd}  rgb-depth dt {abs(rec['stamp_rgb'] - rec['stamp_depth']) * 1000:.0f} ms")
        return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--out", default=str(HERE.parent / "results/real"))
    ap.add_argument("--map-frame", default="map")
    ap.add_argument("--base", default="base_footprint")
    ap.add_argument("--flip-rgb", action="store_true", help="the UVC RGB is mirrored (check_robot.py says so)")
    sub = ap.add_subparsers(dest="mode", required=True)
    s = sub.add_parser("snap")
    s.add_argument("--angles", default="45,90,135")
    s.add_argument("--back-to", type=float, default=90.0)
    d = sub.add_parser("drive")
    d.add_argument("--servo", type=float, default=90.0)
    d.add_argument("--min-move", type=float, default=0.7)
    d.add_argument("--min-turn", type=float, default=25.0)
    d.add_argument("--still", type=float, default=0.4, help="only save when the robot has been still this long (s), "
                                                            "avoids motion blur; 0 = save while moving")
    a = ap.parse_args()
    rclpy.init()
    r = Robot("hsg_record")
    r.spin_for(2.0)
    rec = Recorder(r, Path(a.out) / a.session, a)
    try:
        if a.mode == "snap":
            saved = []
            for ang in [float(x) for x in a.angles.split(",")]:
                r.look(ang)
                v = rec.save(ang)
                if v:
                    saved.append(v)
            # the servo is open-loop: if the images barely differ it did not turn and these poses are wrong
            if len(saved) >= 2 and max(abs(v["servo_cmd_deg"] - saved[0]["servo_cmd_deg"]) for v in saved) >= 30:
                ims = [np.asarray(PILImage.open(rec.out / f"{v['view']}_rgb.jpg"), dtype=np.float32) for v in saved]
                diff = max(float(np.abs(x - ims[0]).mean()) for x in ims[1:])
                if diff < 8:
                    bad = [v["view"] for v in saved if abs(v["servo_cmd_deg"] - 90) > 5]
                    with (rec.out / "exclude.txt").open("a") as f:
                        f.write("\n".join(bad) + "\n")
                    print(f"WARNING: images differ by only {diff:.1f}/255 -> the SERVO DID NOT TURN. "
                          f"Views {bad} were added to exclude.txt; check servo power / signal / GND and retake.")
            if a.back_to is not None:
                r.look(a.back_to)
        else:
            r.look(a.servo)
            last = None
            moving_since, prev = time.monotonic(), None
            print("Recording while you drive. Ctrl-C to stop.")
            while rclpy.ok():
                r.spin_for(0.2)
                M = r.lookup(a.map_frame, a.base)
                if M is None:
                    continue
                pose = (M[0, 3], M[1, 3], yaw_of(M))
                if prev is None or math.hypot(pose[0] - prev[0], pose[1] - prev[1]) > 0.02 or \
                        abs(math.remainder(pose[2] - prev[2], math.tau)) > math.radians(1.5):
                    moving_since = time.monotonic()
                prev = pose
                still = time.monotonic() - moving_since >= a.still
                far = last is None or math.hypot(pose[0] - last[0], pose[1] - last[1]) >= a.min_move or \
                    abs(math.degrees(math.remainder(pose[2] - last[2], math.tau))) >= a.min_turn
                if far and (still or a.still <= 0):
                    if rec.save(a.servo):
                        last = pose
    except KeyboardInterrupt:
        pass
    print(f"{rec.n} views in {rec.out}")
    r.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()

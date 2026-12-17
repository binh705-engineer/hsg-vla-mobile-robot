#!/usr/bin/env python3
"""Pre-demo check of the real robot from any machine on the same ROS_DOMAIN_ID.

  source /opt/ros/humble/setup.bash
  python3 real/check_robot.py                       # read-only: topics, rates, TF, camera frames, mirror test
  python3 real/check_robot.py --sweep 90,45,135,90  # also turns the camera servo and saves one image per angle

Writes results/real/check_<time>/report.json (+ sweep images). Moves nothing but the camera servo, and only with
--sweep. The robot base is never commanded.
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from camgeom import depth_in_rgb, mirror_score  # noqa: E402
from rosio import (DEPTH, DEPTH_INFO, RGB, RGB_INFO, SERVO_CMD, SERVO_HW, K_of, Robot, img_to_np,  # noqa: E402
                   yaw_of)

NEEDED = {
    RGB: "RGB camera", DEPTH: "depth camera", RGB_INFO: "RGB intrinsics", DEPTH_INFO: "depth intrinsics",
    SERVO_CMD: "servo command (camera_servo_state_node)", SERVO_HW: "servo -> ESP32", "/joint_states": "camera_joint",
    "/scan": "2-D laser for AMCL", "/odom": "odometry", "/tf": "TF", "/tf_static": "static TF (URDF + camera)",
}
OPTIONAL = {"/map": "Nav2 map", "/amcl_pose": "AMCL", "/navigate_to_pose/_action/status": "Nav2 NavigateToPose"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default="", help="servo angles in degrees, e.g. 90,45,135,90 (90 = forward)")
    ap.add_argument("--base", default="base_footprint")
    ap.add_argument("--out", default=str(HERE.parent / "results/real"))
    a = ap.parse_args()
    out = Path(a.out) / time.strftime("check_%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    rclpy.init()
    r = Robot("hsg_check")
    rep: dict = {"problems": [], "warnings": []}
    r.spin_for(3.0)

    # 1. topics and publishers/subscribers
    names = dict(r.get_topic_names_and_types())
    topics = {}
    for t, why in {**NEEDED, **OPTIONAL}.items():
        topics[t] = dict(exists=t in names, pubs=r.count_publishers(t), subs=r.count_subscribers(t), why=why)
        if t in NEEDED and not topics[t]["exists"]:
            rep["problems"].append(f"missing topic {t} ({why})")
    if topics[SERVO_HW]["subs"] == 0:
        rep["problems"].append(f"nobody subscribes to {SERVO_HW}: ESP32/micro-ROS agent not connected, the servo will not move")
    if topics[SERVO_CMD]["subs"] == 0:
        rep["problems"].append(f"nobody subscribes to {SERVO_CMD}: camera_servo_state_node not running (bringup_2.py)")
    rep["topics"] = topics

    # 2. image rates over 3 s
    r.count.clear()
    r.spin_for(3.0)
    rep["rates_hz"] = {k: round(v / 3.0, 1) for k, v in r.count.items()}
    for k in ("rgb", "depth"):
        if rep["rates_hz"].get(k, 0) < 5:
            rep["problems"].append(f"{k} images at {rep['rates_hz'].get(k, 0)} Hz (expected ~30; over Wi-Fi >= 5 is usable)")

    # 3. camera frames
    rgb, dep = r.last.get("rgb"), r.last.get("depth")
    ri, di = r.last.get("rgb_info"), r.last.get("depth_info")
    cam = {}
    if rgb is not None:
        cam["rgb"] = dict(frame=rgb.header.frame_id, size=[rgb.width, rgb.height], encoding=rgb.encoding)
    if dep is not None:
        cam["depth"] = dict(frame=dep.header.frame_id, size=[dep.width, dep.height], encoding=dep.encoding)
    if ri is not None:
        cam["rgb_K"] = K_of(ri)
        if ri.k[0] == 0:
            rep["problems"].append("RGB camera_info has K = 0 (uncalibrated UVC camera): positions cannot be computed")
    if di is not None:
        cam["depth_K"] = K_of(di)
    if rgb is not None and dep is not None:
        cam["registered"] = rgb.header.frame_id == dep.header.frame_id and (rgb.width, rgb.height) == (dep.width, dep.height)
    rep["camera"] = cam

    # 4. TF chain
    tfs = {}
    for tgt, src in (("map", a.base), ("odom", a.base), (a.base, "camera_link")):
        M = r.lookup(tgt, src)
        tfs[f"{tgt}<-{src}"] = None if M is None else dict(xyz=np.round(M[:3, 3], 3).tolist(),
                                                           yaw_deg=round(math.degrees(yaw_of(M)), 1))
    for key in ("rgb", "depth"):
        if key in cam:
            M = r.lookup(a.base, cam[key]["frame"])
            tfs[f"{a.base}<-{cam[key]['frame']}"] = None if M is None else dict(xyz=np.round(M[:3, 3], 3).tolist())
            if M is None:
                rep["problems"].append(f"no TF {a.base} <- {cam[key]['frame']}: the camera frame is not attached to the "
                                       "robot (check that the Astra driver's camera_link is the URDF camera_link)")
            else:
                # optical z axis should point forward-ish and horizontal when the servo is at 90
                z = M[:3, 2]
                cam[f"{key}_optical_axis_in_base"] = np.round(z, 3).tolist()
    if tfs.get(f"map<-{a.base}") is None:
        rep["warnings"].append("no map TF yet (Nav2/AMCL not running or no initial pose): fine for camera checks")
    rep["tf"] = tfs
    rep["camera_joint_deg"] = None if r.joint is None else round(math.degrees(r.joint), 1)

    # 5. mirror test (RGB vs depth edges)
    if rgb is not None and dep is not None and ri is not None and di is not None and ri.k[0] > 0:
        T = r.lookup(rgb.header.frame_id, dep.header.frame_id)
        if T is not None:
            im = img_to_np(rgb)
            dm = depth_in_rgb(img_to_np(dep), K_of(di), K_of(ri), T, im.shape[:2])
            ms = mirror_score(im, dm)
            ms["depth_coverage"] = round(float((dm > 0).mean()), 3)
            rep["mirror_test"] = ms
            if ms["flipped"] > ms["as_is"] + 0.03:
                rep["warnings"].append(f"RGB looks mirrored ({ms}): use --flip-rgb when recording")
            PILImage.fromarray(im).save(out / "rgb_now.jpg", quality=90)
            vis = (np.clip(dm / 6.0, 0, 1) * 255).astype(np.uint8)
            PILImage.fromarray(vis).save(out / "depth_in_rgb_now.png")

    # 6. servo sweep
    if a.sweep:
        if topics[SERVO_HW]["subs"] == 0:
            rep["warnings"].append("sweep skipped: ESP32 not subscribed")
        else:
            sweep = []
            for ang in [float(x) for x in a.sweep.split(",")]:
                r.look(ang)
                pair = r.fresh_pair()
                M = r.lookup(a.base, "camera_link")
                row = dict(cmd_deg=ang, joint_deg=None if r.joint is None else round(math.degrees(r.joint), 1),
                           camera_yaw_in_base_deg=None if M is None else round(math.degrees(yaw_of(M)), 1))
                if pair:
                    fn = f"servo_{int(ang):03d}.jpg"
                    PILImage.fromarray(img_to_np(pair[0])).resize((320, 240)).save(out / fn, quality=85)
                    row["image"] = fn
                sweep.append(row)
                print("servo", row)
            rep["servo_sweep"] = sweep
            rep["servo_note"] = ("Expected with direction +1: 90 -> yaw 0 (forward), 45 -> yaw -45 (camera looks to the "
                                 "RIGHT of the robot), 135 -> yaw +45 (LEFT). If the real camera turns the other way, "
                                 "relaunch bringup_2.py with camera_servo_direction:=-1.0.")

    (out / "report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    print("\nPROBLEMS:" if rep["problems"] else "\nNo blocking problems.", *rep["problems"], sep="\n  ")
    print("Report:", out / "report.json")
    r.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()

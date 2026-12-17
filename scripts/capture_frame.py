#!/usr/bin/env python3
"""Save one RGB frame (and the matching depth as a 16-bit PNG in mm) from the simulated camera."""
import argparse
import sys

import numpy as np
import rclpy
from PIL import Image
from sensor_msgs.msg import Image as RosImage


def to_np(msg):
    if msg.encoding in ("rgb8", "bgr8"):
        a = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)
        return a[..., ::-1] if msg.encoding == "bgr8" else a
    if msg.encoding == "32FC1":
        return np.frombuffer(msg.data, np.float32).reshape(msg.height, msg.width)
    if msg.encoding == "16UC1":
        return np.frombuffer(msg.data, np.uint16).reshape(msg.height, msg.width).astype(np.float32) / 1000
    raise ValueError(msg.encoding)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out_prefix")
    ap.add_argument("--rgb", default="/camera/color/image_raw")
    ap.add_argument("--depth", default="/depth_camera/depth/image_raw")
    ap.add_argument("--timeout", type=float, default=20.0)
    a = ap.parse_args()
    rclpy.init()
    node = rclpy.create_node("frame_capture")
    got = {}
    node.create_subscription(RosImage, a.rgb, lambda m: got.setdefault("rgb", m), 2)
    node.create_subscription(RosImage, a.depth, lambda m: got.setdefault("depth", m), 2)
    t0 = node.get_clock().now()
    while rclpy.ok() and len(got) < 2 and (node.get_clock().now() - t0).nanoseconds < a.timeout * 1e9:
        rclpy.spin_once(node, timeout_sec=0.2)
    if "rgb" in got:
        Image.fromarray(to_np(got["rgb"])).save(a.out_prefix + "_rgb.png")
        print("rgb", got["rgb"].width, got["rgb"].height, got["rgb"].encoding)
    if "depth" in got:
        d = to_np(got["depth"])
        valid = np.isfinite(d)
        Image.fromarray((np.nan_to_num(d, nan=0, posinf=0) * 1000).clip(0, 65535).astype(np.uint16)).save(a.out_prefix + "_depth.png")
        print("depth valid fraction", round(float(valid.mean()), 3), "median m", round(float(np.nanmedian(d[valid])), 2) if valid.any() else None)
    node.destroy_node()
    if rclpy.ok():
        rclpy.try_shutdown()
    sys.exit(0 if len(got) == 2 else 1)

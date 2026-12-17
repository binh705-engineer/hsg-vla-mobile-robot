"""Small ROS 2 helpers for the real robot (system python3 with rclpy; no torch here).

Shared by check_robot.py, record_views.py and goal_test.py. Nothing here writes to the robot except Servo.look().
"""
from __future__ import annotations

import math
import time

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import Float32
from tf2_ros import Buffer, TransformListener

# Topics of the real stack (skid_robot_v2: bringup_2.py + astra_pro_camera.launch.py)
RGB = "/camera/color/image_raw"
RGB_INFO = "/camera/color/camera_info"
DEPTH = "/camera/depth/image_raw"
DEPTH_INFO = "/camera/depth/camera_info"
SERVO_CMD = "/camera/servo_angle"          # bringup camera_servo_state_node input (deg, 0..180, 90 = forward)
SERVO_HW = "/camera_servo/angle"           # what the ESP32 subscribes to
JOINT_NAME = "camera_joint"


def img_to_np(msg: Image) -> np.ndarray:
    """RGB as HxWx3 uint8 (RGB order); depth as HxW float32 metres (0 = invalid)."""
    enc = msg.encoding.lower()
    if enc in ("rgb8", "bgr8"):
        a = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step // 1)[:, : msg.width * 3]
        a = a.reshape(msg.height, msg.width, 3)
        return a[..., ::-1].copy() if enc == "bgr8" else a.copy()
    if enc in ("16uc1", "mono16"):
        a = np.frombuffer(msg.data, np.uint16).reshape(msg.height, msg.step // 2)[:, : msg.width]
        return a.astype(np.float32) / 1000.0
    if enc == "32fc1":
        a = np.frombuffer(msg.data, np.float32).reshape(msg.height, msg.step // 4)[:, : msg.width]
        return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0).copy()
    raise ValueError(f"unsupported encoding {msg.encoding}")


def K_of(info: CameraInfo) -> list[float]:
    return [float(v) for v in info.k]


def tf_to_mat(t) -> np.ndarray:
    q, p = t.transform.rotation, t.transform.translation
    x, y, z, w = q.x, q.y, q.z, q.w
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = [p.x, p.y, p.z]
    return M


def yaw_of(M: np.ndarray) -> float:
    return math.atan2(M[1, 0], M[0, 0])


def stamp_s(msg) -> float:
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


class Robot(Node):
    """Latest-message cache + TF buffer. Spin with self.spin_for(seconds)."""

    def __init__(self, name="hsg_real"):
        super().__init__(name)
        self.tf = Buffer(cache_time=Duration(seconds=30))
        self.tfl = TransformListener(self.tf, self)
        self.last: dict[str, object] = {}
        self.count: dict[str, int] = {}
        for key, topic, typ in (("rgb", RGB, Image), ("depth", DEPTH, Image), ("rgb_info", RGB_INFO, CameraInfo),
                                ("depth_info", DEPTH_INFO, CameraInfo)):
            self.create_subscription(typ, topic, self._cb(key), qos_profile_sensor_data)
        self.create_subscription(JointState, "/joint_states", self._joint, 20)
        self.joint: float | None = None
        self.servo_pub = self.create_publisher(Float32, SERVO_CMD, 10)

    def _cb(self, key):
        def f(m):
            self.last[key] = m
            self.count[key] = self.count.get(key, 0) + 1
        return f

    def _joint(self, m: JointState):
        if JOINT_NAME in m.name:
            self.joint = float(m.position[m.name.index(JOINT_NAME)])

    def spin_for(self, sec: float):
        end = time.monotonic() + sec
        while rclpy.ok() and time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def lookup(self, target: str, source: str, at: Time | None = None, timeout=0.5) -> np.ndarray | None:
        """4x4 transform taking points in `source` into `target`; at a stamp if given, else the latest."""
        try:
            t = self.tf.lookup_transform(target, source, at or Time(), timeout=Duration(seconds=timeout))
            return tf_to_mat(t)
        except Exception:  # noqa: BLE001  (tf2 raises several types)
            if at is not None:   # fall back to the latest transform (servo/robot assumed still)
                return self.lookup(target, source, None, timeout)
            return None

    def look(self, angle_deg: float, settle: float | None = None, rate_deg_s: float = 60.0) -> float:
        """Turn the camera servo (90 = straight ahead) and wait until it has physically stopped.

        The servo has no position feedback, so the wait is open loop: travel at a conservative rate_deg_s plus 0.6 s
        for the mount to stop shaking. Returns the monotonic time after which images are usable.
        """
        prev = self.servo_deg()
        self.servo_pub.publish(Float32(data=float(angle_deg)))
        if settle is None:
            travel = abs(angle_deg - prev) if prev is not None else 180.0
            settle = travel / rate_deg_s + 0.6
        self.spin_for(settle)
        return time.monotonic()

    def servo_deg(self) -> float | None:
        """Servo angle estimated from /joint_states (direction +1 assumed: joint = (deg - 90) in radians)."""
        return None if self.joint is None else math.degrees(self.joint) + 90.0

    def fresh_pair(self, timeout=3.0):
        """Wait for an RGB and a depth image that both arrive after this call (i.e. after the servo settled)."""
        self.last.pop("rgb", None)
        self.last.pop("depth", None)
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self.spin_for(0.05)
            if "rgb" in self.last and "depth" in self.last:
                return self.last["rgb"], self.last["depth"]
        return None

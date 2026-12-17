#!/usr/bin/env python3
"""Set AMCL initial pose, send one NavigateToPose goal, report result, time, path length, final error."""
import argparse
import json
import math
import time

import rclpy
import rclpy.parameter
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.node import Node


def quat(yaw):
    return 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)


class NavGoal(Node):
    def __init__(self):
        super().__init__("hsg_nav_goal", parameter_overrides=[rclpy.parameter.Parameter("use_sim_time", value=True)])
        self.init_pub = self.create_publisher(PoseWithCovarianceStamped, "/initialpose", 1)
        self.client = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.amcl = None
        self.odom_path = 0.0
        self._last = None
        self.create_subscription(PoseWithCovarianceStamped, "/amcl_pose", self._amcl, 10)
        self.create_subscription(Odometry, "/odom", self._odom, 20)

    def _amcl(self, m):
        self.amcl = m.pose.pose

    def _odom(self, m):
        p = m.pose.pose.position
        if self._last is not None:
            self.odom_path += math.hypot(p.x - self._last[0], p.y - self._last[1])
        self._last = (p.x, p.y)

    def set_initial(self, x, y, yaw, wait=20.0):
        msg = PoseWithCovarianceStamped()
        msg.header.frame_id = "map"
        msg.pose.pose.position.x, msg.pose.pose.position.y = x, y
        q = quat(yaw)
        o = msg.pose.pose.orientation
        o.x, o.y, o.z, o.w = q
        msg.pose.covariance[0] = msg.pose.covariance[7] = 0.05
        msg.pose.covariance[35] = 0.03
        t0 = time.time()
        while time.time() - t0 < wait:
            msg.header.stamp = self.get_clock().now().to_msg()
            self.init_pub.publish(msg)
            for _ in range(10):
                rclpy.spin_once(self, timeout_sec=0.1)
            if self.amcl is not None and math.hypot(self.amcl.position.x - x, self.amcl.position.y - y) < 0.3:
                return True
        return False

    def go(self, x, y, yaw, timeout):
        if not self.client.wait_for_server(timeout_sec=60):
            return {"result": "no_action_server"}
        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = "map"
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x, goal.pose.pose.position.y = x, y
        o = goal.pose.pose.orientation
        o.x, o.y, o.z, o.w = quat(yaw)
        self.odom_path = 0.0
        t0 = time.time()
        fut = self.client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=10)
        handle = fut.result()
        if handle is None or not handle.accepted:
            return {"result": "rejected"}
        res = handle.get_result_async()
        while not res.done() and time.time() - t0 < timeout:
            rclpy.spin_once(self, timeout_sec=0.2)
        if not res.done():
            handle.cancel_goal_async()
            for _ in range(20):
                rclpy.spin_once(self, timeout_sec=0.1)
            status = "timeout"
        else:
            status = {GoalStatus.STATUS_SUCCEEDED: "succeeded", GoalStatus.STATUS_ABORTED: "aborted",
                      GoalStatus.STATUS_CANCELED: "canceled"}.get(res.result().status, str(res.result().status))
        for _ in range(10):
            rclpy.spin_once(self, timeout_sec=0.1)
        out = {"result": status, "time_s": round(time.time() - t0, 1), "odom_path_m": round(self.odom_path, 2)}
        if self.amcl is not None:
            p = self.amcl.position
            out["final_amcl"] = [round(p.x, 3), round(p.y, 3)]
            out["final_err_m"] = round(math.hypot(p.x - x, p.y - y), 3)
        return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", nargs=3, type=float, required=True, metavar=("X", "Y", "YAW"))
    ap.add_argument("--goal", nargs=3, type=float, required=True, metavar=("X", "Y", "YAW"))
    ap.add_argument("--timeout", type=float, default=180)
    a = ap.parse_args()
    rclpy.init()
    n = NavGoal()
    ok = n.set_initial(*a.init)
    r = n.go(*a.goal, a.timeout)
    r["initialpose_ok"] = ok
    print(json.dumps(r))
    n.destroy_node()
    if rclpy.ok():
        rclpy.try_shutdown()

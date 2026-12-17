#!/usr/bin/env python3
"""Read or change Nav2's goal tolerance on the running controller_server, without editing any params file.

  python3 real/goal_tolerance.py                      # show the goal checker(s) and their tolerances
  python3 real/goal_tolerance.py --xy 0.35 --yaw 0.40 # set (lasts until Nav2 restarts)

SimpleGoalChecker in Humble accepts these as live parameter changes. Once a value is confirmed on the robot, copy it
into the params file the robot's Nav2 launch uses (controller_server.<checker>.xy_goal_tolerance / yaw_goal_tolerance).
"""
from __future__ import annotations

import argparse

import rclpy
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import GetParameters, ListParameters, SetParameters


def call(node, cli, req):
    if not cli.wait_for_service(timeout_sec=5.0):
        raise SystemExit(f"{cli.srv_name} not available: is Nav2 running on this ROS_DOMAIN_ID?")
    fut = cli.call_async(req)
    rclpy.spin_until_future_complete(node, fut, timeout_sec=5.0)
    return fut.result()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="/controller_server")
    ap.add_argument("--xy", type=float)
    ap.add_argument("--yaw", type=float)
    ap.add_argument("--stateful", choices=["true", "false"])
    a = ap.parse_args()
    rclpy.init()
    n = rclpy.create_node("hsg_goal_tolerance")
    lst = call(n, n.create_client(ListParameters, f"{a.server}/list_parameters"), ListParameters.Request())
    names = [p for p in lst.result.names if p.endswith(("xy_goal_tolerance", "yaw_goal_tolerance", ".stateful"))
             and not p.startswith("FollowPath")]
    getc = n.create_client(GetParameters, f"{a.server}/get_parameters")

    def show(title):
        res = call(n, getc, GetParameters.Request(names=names))
        print(title)
        for k, v in zip(names, res.values):
            val = v.double_value if v.type == ParameterType.PARAMETER_DOUBLE else v.bool_value
            print(f"  {k} = {val}")

    show("current:")
    sets = []
    for suffix, val in (("xy_goal_tolerance", a.xy), ("yaw_goal_tolerance", a.yaw)):
        if val is not None:
            sets += [Parameter(name=k, value=ParameterValue(type=ParameterType.PARAMETER_DOUBLE, double_value=val))
                     for k in names if k.endswith(suffix)]
    if a.stateful:
        sets += [Parameter(name=k, value=ParameterValue(type=ParameterType.PARAMETER_BOOL, bool_value=a.stateful == "true"))
                 for k in names if k.endswith(".stateful")]
    if sets:
        res = call(n, n.create_client(SetParameters, f"{a.server}/set_parameters"), SetParameters.Request(parameters=sets))
        for p, r in zip(sets, res.results):
            print(f"  set {p.name}: {'ok' if r.successful else 'REFUSED ' + r.reason}")
        show("now:")
    n.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()

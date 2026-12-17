#!/usr/bin/env python3
"""Closed-loop evaluation stack for one layout: Gazebo (headless by default) with a layout world, the robot from
the installed `simulation` package spawned at a chosen pose, the camera servo controller, and Nav2 on the
furniture-free map. Reuses installed packages; modifies nothing in skid_robot_v2.

  source /opt/ros/humble/setup.bash && source /home/binh/Downloads/skid_robot_v2/install/setup.bash
  ros2 launch launch/sim_eval.launch.py world:=worlds/test_layout_000.world x:=1.0 y:=-0.5 yaw:=0.0
"""
import os
import re

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, RegisterEventHandler,
                            SetEnvironmentVariable, TimerAction)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.environ.get("HSG_ROBOT_PKG", "/home/binh/Downloads/skid_robot_v2") + "/sim_assets/models"


def _robot_description():
    share = get_package_share_directory("simulation")
    with open(os.path.join(share, "urdf", "robot_servo_cam_sim.urdf"), encoding="utf-8") as f:
        desc = f.read()
    desc = desc.replace("package://simulation/", share.rstrip(os.sep) + os.sep)
    desc = re.sub(r"<!--.*?-->", "", desc, flags=re.DOTALL)
    if os.environ.get("HSG_SIM_LITE") == "1":
        # headless boxes without a usable GPU (Vast 64-thread EPYC: real-time factor 0.03): the 3-D lidar (28800
        # CPU rays at 10 Hz) and the two 640x480 30 Hz cameras rendered by llvmpipe dominate. Nav2 uses the 2-D
        # scan only and the evaluation reads camera frames only when it looks, so thin the 3-D lidar and slow the
        # cameras down.
        desc = re.sub(r'(<sensor type="ray" name="lidar_3d_sensor">.*?<samples>)1800(</samples>)', r"\g<1>180\g<2>",
                      desc, flags=re.DOTALL)
        for cam in ("rgb_camera", "depth_camera"):
            desc = re.sub(r'(<sensor type="(?:camera|depth)" name="%s">.*?<update_rate>)30(</update_rate>)' % cam,
                          r"\g<1>%s\g<2>" % os.environ.get("HSG_SIM_CAM_HZ", "5"), desc, flags=re.DOTALL)
    return desc


def _setup(context):
    lc = lambda n: LaunchConfiguration(n).perform(context)
    world = os.path.abspath(lc("world"))
    gui = lc("gui").lower() == "true"
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(get_package_share_directory("gazebo_ros"), "launch", "gazebo.launch.py")),
        launch_arguments={"world": world, "gui": "true" if gui else "false", "verbose": LaunchConfiguration("verbose").perform(context), "pause": "false",
                          "init": "true", "factory": "true", "server_required": "true"}.items())
    rsp = Node(package="robot_state_publisher", executable="robot_state_publisher", output="log",
               parameters=[{"use_sim_time": True, "robot_description": _robot_description()}])
    spawn = Node(package="gazebo_ros", executable="spawn_entity.py", output="log",
                 arguments=["-topic", "robot_description", "-entity", "my_robot",
                            "-x", lc("x"), "-y", lc("y"), "-z", "0.0", "-Y", lc("yaw")])
    servo_spawner = Node(package="controller_manager", executable="spawner", output="log",
                         arguments=["servo_position_controller", "-c", "/controller_manager"])
    servo_node = Node(package="simulation", executable="camera_servo_sim_node", output="log",
                      parameters=[{"command_topic": "/camera/servo_angle",
                                   "simulation_command_topic": "/servo_position_controller/commands",
                                   "servo_min_deg": 0.0, "servo_max_deg": 180.0,
                                   "joint_min_rad": -1.5707963267948966, "joint_max_rad": 1.5707963267948966,
                                   "direction": 1.0}])
    nav2 = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(get_package_share_directory("nav2_bringup"), "launch", "bringup_launch.py")),
        launch_arguments={"map": lc("map"), "params_file": lc("params"), "use_sim_time": "true",
                          "autostart": "true", "use_composition": "False"}.items())
    actions = [gazebo, rsp, TimerAction(period=8.0, actions=[spawn]),
               RegisterEventHandler(OnProcessExit(target_action=spawn, on_exit=[servo_spawner])),
               RegisterEventHandler(OnProcessExit(target_action=servo_spawner, on_exit=[servo_node]))]
    if lc("truth_loc").lower() == "true":
        # The diff-drive plugin reports odometry in the Gazebo world frame, which is the map frame, so an identity
        # map->odom gives perfect localisation. Used to separate grounding/navigation from AMCL errors.
        actions.append(Node(package="tf2_ros", executable="static_transform_publisher", output="log",
                            parameters=[{"use_sim_time": True}],
                            arguments=["--frame-id", "map", "--child-frame-id", "odom"]))
    if lc("nav2").lower() == "true":
        actions.append(TimerAction(period=15.0, actions=[nav2]))
    return actions


def generate_launch_description():
    model_path = os.pathsep.join(p for p in (ASSETS, os.environ.get("GAZEBO_MODEL_PATH", "")) if p)
    return LaunchDescription([
        SetEnvironmentVariable("GAZEBO_MODEL_PATH", model_path),
        DeclareLaunchArgument("world", default_value=os.path.join(HERE, "worlds", "test_layout_000.world")),
        DeclareLaunchArgument("x", default_value="0.0"),
        DeclareLaunchArgument("y", default_value="0.0"),
        DeclareLaunchArgument("yaw", default_value="0.0"),
        DeclareLaunchArgument("gui", default_value="false"),
        DeclareLaunchArgument("verbose", default_value="false"),
        DeclareLaunchArgument("nav2", default_value="true"),
        DeclareLaunchArgument("truth_loc", default_value="false",
                              description="true: identity map->odom (pass params:=config/nav2/nav2_eval_truthloc.yaml)"),
        DeclareLaunchArgument("map", default_value=os.path.join(HERE, "maps", "hallway_arch.yaml")),
        DeclareLaunchArgument("params", default_value=os.path.join(HERE, "config", "nav2", "nav2_eval.yaml")),
        OpaqueFunction(function=_setup),
    ])

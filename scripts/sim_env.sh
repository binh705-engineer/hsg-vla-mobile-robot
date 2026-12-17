# Source before running the closed-loop stack. Isolated ROS domain and Gazebo port so it never clashes with
# a map_server / RViz / Gazebo the user has open.
source /usr/share/gazebo/setup.sh   # GAZEBO_RESOURCE_PATH: without it camera sensors fail to create a scene
source /opt/ros/humble/setup.bash
source /home/binh/Downloads/skid_robot_v2/install/setup.bash
export ROS_DOMAIN_ID=42
export GAZEBO_MASTER_URI=http://localhost:11399

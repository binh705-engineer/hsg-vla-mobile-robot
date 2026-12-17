# sim_env.sh for the Vast box: robot package under /root/Downloads, Python deps from /root/hsg_gazebo/venv
source /usr/share/gazebo/setup.sh
source /opt/ros/humble/setup.bash
source /root/Downloads/skid_robot_v2/install/setup.bash
source /root/hsg_gazebo/venv/bin/activate
export HSG_ROBOT_PKG=/root/Downloads/skid_robot_v2
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-42}
export GAZEBO_MASTER_URI=${GAZEBO_MASTER_URI:-http://localhost:11399}

#!/bin/bash
# Set up a fresh Vast box (vastai/base-image CUDA 12.8, Ubuntu 22.04) like the old one (see README_REINSTALL.md).
# Expects /root/Downloads/skid_robot_v2/{src,sim_assets} and /root/hsg_gazebo already copied from the laptop.
set -e
export DEBIAN_FRONTEND=noninteractive

# 1. ROS 2 Humble + Nav2 + Gazebo Classic 11 (same package set as the old box: inventory/apt_manual.txt)
apt-get update
apt-get install -y software-properties-common curl gnupg lsb-release xvfb mesa-utils rsync tmux
if [ ! -f /etc/apt/sources.list.d/ros2.list ] && ! dpkg -l ros2-apt-source >/dev/null 2>&1; then
  curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o /usr/share/keyrings/ros-archive-keyring.gpg
  echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(lsb_release -cs) main" > /etc/apt/sources.list.d/ros2.list
  apt-get update
fi
apt-get install -y ros-humble-ros-base ros-humble-navigation2 ros-humble-nav2-bringup ros-humble-nav2-mppi-controller \
  ros-humble-gazebo-ros-pkgs ros-humble-gazebo-ros2-control ros-humble-ros2-controllers ros-humble-robot-state-publisher \
  ros-humble-joint-state-publisher ros-humble-tf2-ros ros-humble-cv-bridge ros-humble-web-video-server ros-humble-slam-toolbox \
  gazebo python3-colcon-common-extensions python3-numpy python3-scipy python3-yaml python3-opencv python3-venv python3-pip

# 2. Robot package (its URDF hard-codes /home/binh/Downloads/... for the controller yaml: without it gzserver segfaults)
mkdir -p /home/binh && ln -sfn /root/Downloads /home/binh/Downloads
source /opt/ros/humble/setup.bash
cd /root/Downloads/skid_robot_v2
colcon build --symlink-install --continue-on-error || true   # velodyne/astra/microstrain drivers fail and are not needed in sim

# 3. Python env for the Gazebo closed loop (ROS python + numpy/scipy/pillow)
cd /root/hsg_gazebo
python3 -m venv --system-site-packages venv
venv/bin/pip install -q pillow pyyaml "numpy<1.25"   # the base image ships numpy 2.x in /usr/local; ROS scipy 1.8 / cv_bridge need numpy 1.x

# 4. VLM env (Qwen3-VL-4B-Instruct, bf16) -- versions from inventory/pip_hsg_vlm_env.txt
python3 -m venv /root/hsg_vlm_env
/root/hsg_vlm_env/bin/pip install -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
/root/hsg_vlm_env/bin/pip install -q transformers==4.57.6 accelerate==1.15.0 huggingface_hub==0.36.2 safetensors pillow numpy==1.26.4 scipy
export HF_HOME=/workspace/.hf_home
mkdir -p $HF_HOME
/root/hsg_vlm_env/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-VL-4B-Instruct')"
grep -q HF_HOME /root/.bashrc || echo 'export HF_HOME=/workspace/.hf_home' >> /root/.bashrc
echo "setup done"

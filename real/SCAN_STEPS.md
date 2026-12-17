# Quét hành lang (odom từ rf2o, không dùng encoder)

Mỗi bước = 1 terminal riêng. Dán nguyên khối lệnh của bước đó.

## 1. micro-ROS agent (để servo quay)
```bash
export ROS_DOMAIN_ID=30
source ~/Desktop/skid_robot_v2/install/setup.bash
ros2 run micro_ros_agent micro_ros_agent serial --dev /dev/ttyUSB0 -b 115200
```

## 2. Bringup (lidar + IMU + TF; tắt odom/EKF/micro_ros)
```bash
export ROS_DOMAIN_ID=30
source ~/Downloads/skid_robot_v2/install/setup.bash
ros2 launch bringup bringup_2.py micro_ros:=false kinematic:=false
```

## 3. rf2o (odom từ lidar)
```bash
export ROS_DOMAIN_ID=30
source ~/ws_nav2/install/setup.bash
ros2 launch rf2o_laser_odometry rf2o_laser_odometry.launch.py
```

## 4. Camera Astra (chỉ 1 bản)
```bash
export ROS_DOMAIN_ID=30
source ~/Downloads/skid_robot_v2/install/setup.bash
ros2 launch ~/Downloads/skid_robot_v2/src/hardware/astra_orbbec_pro_cam/scripts/astra_pro_camera.launch.py
```

## 5. AMCL + bản đồ
```bash
export ROS_DOMAIN_ID=30
source ~/Downloads/skid_robot_v2/install/setup.bash
ros2 launch nav2_bringup localization_launch.py map:=/home/binh/Downloads/skid_robot_v2/src/mapping/map/t2_real/hallway_map.yaml params_file:=/home/binh/Downloads/skid_robot_v2/config/nav2_params.yaml use_sim_time:=False
```
Nếu log dừng ở `failed to send response`, mở terminal khác:
```bash
export ROS_DOMAIN_ID=30
ros2 lifecycle set /map_server activate
ros2 lifecycle set /amcl configure
ros2 lifecycle set /amcl activate
```

## 6. RViz
```bash
export ROS_DOMAIN_ID=30
ros2 launch nav2_bringup rviz_launch.py
```
Bấm **2D Pose Estimate**, đặt robot sao cho laser khớp tường.

## 7. Kiểm tra (đẩy robot ~1 m, Translation phải đổi; xong Ctrl+C)
```bash
export ROS_DOMAIN_ID=30
ros2 run tf2_ros tf2_echo map camera_color_optical_frame
```

## 8. Quét: mỗi 1–2 m dừng hẳn rồi chạy (cùng terminal, lặp lại)
```bash
export ROS_DOMAIN_ID=30
cd "/media/binh/New Volume/VLA_Project/08_HSG_VLA"
python3 real/record_views.py --session hall1 snap --angles 30,60,90,120,150
```
Xong báo Claude để dựng scene graph.

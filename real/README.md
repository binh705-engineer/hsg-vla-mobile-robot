# Robot thật: servo camera, scene graph, goal tolerance

Công cụ trong thư mục này không sửa gì trong `skid_robot_v2`. Chúng chạy được từ bất kỳ máy nào cùng mạng và cùng
`ROS_DOMAIN_ID` với robot. Trên laptop thì `ROS_DOMAIN_ID=0` và `rmw_fastrtps_cpp`, máy robot cần đặt giống vậy.
Chỉ `goal_test.py` mới làm robot chạy. `check_robot.py --sweep` và `record_views.py` chỉ xoay servo camera.

| file | chạy bằng | việc |
|---|---|---|
| `check_robot.py` | `python3` (ROS) | kiểm tra topic, tần số ảnh, chuỗi TF tới camera, ảnh RGB có bị lật gương không, xoay thử servo |
| `record_views.py` | `python3` (ROS) | lưu ảnh RGB-D kèm pose camera trên bản đồ (`snap` = đứng yên xoay servo, `drive` = tự chụp khi lái) |
| `build_scene_graph.py` | `.venv_det/bin/python` | OWLv2 trên ảnh đã lưu, ra scene graph (định dạng `Scene`) + `map.png` |
| `goal_tolerance.py` | `python3` (ROS) | xem hoặc đặt `xy/yaw_goal_tolerance` trên Nav2 đang chạy |
| `goal_test.py` | `python3` (ROS) | **robot chạy**: đo sai số lúc dừng và thời gian "lắc" gần đích |
| `run_command.py` | `python3` (ROS) | một lệnh tiếng Anh → parse → grounding trên scene graph → điểm đích; mặc định chỉ vẽ kế hoạch, thêm `--go` thì robot chạy và servo quay về phía vật rồi chụp ảnh |

## Lưu ý chung
Mọi terminal: `export ROS_DOMAIN_ID=30` (ESP32 chạy domain 30). micro-ROS agent phải source workspace Desktop trước khi chạy.

## Các bước ở robot

**Bước 0. Bật robot (bunh làm).** Bật nguồn, cắm ESP32 (micro-ROS, `/dev/ttyUSB0`), Velodyne, IMU, camera Astra Pro.

**Bước 1. Bringup có servo + camera.** `bringup_2.py` có node servo nhưng không có camera, còn `bringup_add_camera.py`
có camera nhưng không có servo. Vì vậy chạy hai lệnh:
```bash
ros2 launch bringup bringup_2.py
```
```bash
ros2 launch <đường dẫn skid_robot_v2>/src/hardware/astra_orbbec_pro_cam/scripts/astra_pro_camera.launch.py
```
**Bước 2. Nav2 + AMCL** dùng bản đồ `t2_real/hallway_map.yaml` như bình thường, rồi đặt initial pose trong RViz.

**Bước 3. Kiểm tra (từ laptop):**
```bash
cd "/media/binh/New Volume/VLA_Project/08_HSG_VLA" && source /opt/ros/humble/setup.bash && python3 real/check_robot.py --sweep 90,45,135,90
```
Nhìn camera khi chạy. Ở 45° camera phải quay sang **phải** robot, ở 135° quay sang **trái**. Nếu ngược thì chạy lại
bringup với `camera_servo_direction:=-1.0`. Xem `results/real/check_*/report.json`: mục `problems` phải trống,
`mirror_test` cho biết có cần `--flip-rgb` không, còn `servo_*.jpg` là ảnh ở từng góc.

**Bước 4. Chụp hành lang.** Đứng ở 4–6 chỗ dọc hành lang, mỗi chỗ chạy:
```bash
python3 real/record_views.py --session hall1 snap --angles 45,90,135
```
(thêm `--flip-rgb` nếu bước 3 báo ảnh bị lật). Cách khác là lái chậm bằng tay cầm trong lúc chạy
`python3 real/record_views.py --session hall1 drive`.

**Bước 5. Dựng scene graph (laptop, GPU):**
```bash
.venv_det/bin/python real/build_scene_graph.py results/real/hall1
```
Xem `results/real/hall1/scene_owlv2-base/map.png` và `det/*.jpg`.

**Bước 6. Goal tolerance.** Đặt giá trị khi Nav2 đang chạy, không sửa file:
```bash
python3 real/goal_tolerance.py --xy 0.30 --yaw 0.35 --stateful true
```
Rồi đo (robot chạy, cần người đứng cạnh):
```bash
python3 real/goal_test.py --rooms 210,213 --repeat 2
```

## Đã kiểm tra trên laptop (chưa có robot)
- Hình học: dùng khung hình sim test_layout_000 với hộp ground truth, 30/30 vật đặt đúng chỗ, sai số tới footprint
  trung vị 0.00 m, p90 0.06 m.
- Robot giả trên domain riêng: chạy `camera_servo_state_node` thật và URDF `robot_servo_cam.urdf` thật, kèm một Astra
  giả. Lệnh servo tới được `/camera_servo/angle`, yaw camera trong TF lần lượt là 0/-45/+45° ứng với lệnh 90/45/135,
  phép thử lật gương nhận ra ảnh bị lật. Camera nằm ở x=0.23, z=0.83 m so với base_footprint.

## Những điều chưa biết (cần robot)
- Driver Astra có thật sự gắn khung `camera_color_optical_frame` vào `camera_link` của URDF không. `check_robot.py` sẽ báo.
- Camera_info của camera UVC có hệ số K thật hay K = 0. Nếu K = 0 thì phải calibrate.
- ESP32 đang chạy firmware nào để nhận `/camera_servo/angle`. Firmware `esp32_s3_nav2_pcnt_x4_filtered.ino` trên
  Desktop chỉ có `cmd_vel`.
- URDF đặt `camera_joint` lệch +4 cm và `camera_optical_joint` lệch thêm +4 cm (tổng 8 cm). Chú thích trong URDF nói
  4 cm. Sai 4 cm không ảnh hưởng tới demo.

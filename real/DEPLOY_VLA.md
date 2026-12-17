# Chạy lệnh tiếng Anh trên robot thật, VLM ở máy vast

Laptop chỉ chạy ROS 2 và điều khiển robot. VLM (Qwen3-VL-4B) chạy trên máy vast: hiểu lệnh, và kiểm tra bằng ảnh camera
xem vật có ở đó không. Laptop nói chuyện với vast qua một đường hầm SSH (cổng 8080).

## Luồng chạy một lệnh (`real/run_vla.py`)

1. **Hiểu lệnh:** gửi câu lệnh lên VLM, nhận về các bước, ví dụ `[cây gần phòng 210] → [băng ghế]`.
   Nếu sau 15 s VLM không trả lời, laptop dùng bộ hiểu lệnh bằng từ khoá có sẵn.
2. **Chọn vật trên scene graph:** dùng đúng cách chọn của `run_command.py` (gần phòng, gần/xa vật mốc...).
3. **Đi tới bằng Nav2.**
4. **Kiểm tra khi tới nơi:** servo xoay về phía vật, rồi lệch trái và phải 45°. Mỗi góc chụp 1 ảnh và hỏi VLM
   "có thấy <vật> không". Thấy thì sang bước tiếp theo.
5. **Không thấy** (vật đã bị dời): đi tới vật cùng loại gần chỗ cũ nhất, tối đa 3 ứng viên.
6. **Mất mạng giữa chừng:** tắt bước kiểm tra, coi như tới nơi là xong, giống `run_command.py`.

Kết quả ghi ở `results/real/runs/<giờ>_vla/`: `run.json` (từng bước, từng lần thử, câu trả lời của VLM, thời gian
khứ hồi), `plan.png`, và các ảnh `look_*.jpg`.

## Trên máy vast (một lần, sau khi bật máy)

```bash
ssh -p 40168 root@82.178.70.112
cd /root/hsg_gazebo
nohup setsid bash scripts/vlm_serve_forever.sh > vlm_server.log 2>&1 < /dev/null &
curl -s localhost:8080/health          # {"ok": true, ...} sau khoảng 35 s
```

`vlm_serve_forever.sh` tự khởi động lại server nếu nó chết, và giữ riêng 6 nhân CPU (0–5 cùng nhân anh em 32–37) cho
VLM, để DAgger hay Gazebo chạy cùng lúc không làm chậm. Server chỉ nghe trên 127.0.0.1 của máy vast, không mở ra
Internet. Server đang chạy sẵn từ 13h ngày 14/12.

## Trên laptop

**Terminal 1: đường hầm (để mở suốt buổi):**
```bash
ssh -N -p 40168 root@82.178.70.112 -L 8080:localhost:8080
```
Nếu cổng 40168 không vào được thì dùng proxy của vast: `ssh -N -p 15310 root@ssh3.vast.ai -L 8080:localhost:8080`.

**Terminal 2: kiểm tra đường truyền:**
```bash
cd "/media/binh/New Volume/VLA_Project/08_HSG_VLA" && python3 real/vlm_ping.py
```
Đo lúc 12h20 ngày 14/12 (laptop ↔ vast Oman):

| Gọi | Khứ hồi (trung vị) | Trong đó GPU |
|---|---|---|
| health | 1.1 s | – |
| hiểu lệnh (parse) | 8.4 s → khoảng 5 s sau khi giữ riêng nhân CPU cho VLM | khoảng 4 s |
| kiểm tra ảnh (verify) | 2.3 s | 0.6 s |

Một lệnh 2 bước tốn khoảng 5 s để hiểu lệnh, cộng 2–7 s kiểm tra ở mỗi điểm đến.

**Terminal 3: robot** (bringup, camera, Nav2 + AMCL như `real/README.md` bước 1–2, đặt initial pose), rồi:
```bash
cd "/media/binh/New Volume/VLA_Project/08_HSG_VLA" && source /opt/ros/humble/setup.bash
# chỉ xem kế hoạch, robot không chạy
python3 real/run_vla.py results/real/iphone1_v/scene_owlv2-base/scene_graph.json "Go to the plant near room 210, then move to a bench."
# robot chạy (cần người đứng cạnh nút dừng khẩn)
python3 real/run_vla.py results/real/iphone1_v/scene_owlv2-base/scene_graph.json "Go to the plant near room 210, then move to a bench." --go
```

Tuỳ chọn: `--tries 3` (số ứng viên mỗi bước), `--vlm-timeout 15`, `--timeout 120` (giây Nav2 mỗi đích),
`--start x,y,yaw` (khi chưa có TF, chỉ để xem kế hoạch).

## Bật robot (đã kiểm tra trực tiếp ngày 14/12, mọi terminal `export ROS_DOMAIN_ID=30`)

Khi chạy rf2o thay odom bánh xe: `ros2 launch bringup bringup_2.py imu:=false micro_ros:=false kinematic:=false`.
`kinematic:=false` cũng tắt node đổi `/cmd_vel` → `/wheel_rpm`, mà ESP32 chỉ nghe `/wheel_rpm`, nên phải chạy riêng:
```bash
export ROS_DOMAIN_ID=30 && source ~/Downloads/skid_robot_v2/install/setup.bash && ros2 run low_control differential_kinematics_node --ros-args -p wheel_radius:=0.1 -p wheel_separation:=0.5
```
Cùng với: micro-ROS agent (`/dev/ttyUSB0`), camera Astra, đúng **một** rf2o (`ros2 launch rf2o_laser_odometry rf2o_laser_odometry.launch.py` từ `~/ws_nav2`),
`nav2_bringup localization_launch.py` và `navigation_launch.py` với `skid_robot_v2/config/nav2_params.yaml` (odom `/odom_rf2o`).
Kiểm tra nhanh: `ros2 action info /navigate_to_pose` có 1 server, `ros2 topic info /wheel_rpm` có 1 publisher.

## Chế độ policy học (`real/run_policy_real.py`)

Đây là policy đã train trong mô phỏng (chọn giữa đi thẳng tới vật / đi theo vùng / đứng quét), chạy trên robot thật.
Policy đọc một "bảng trạng thái" (niềm tin về từng vật trên scene graph), được cập nhật từ robot:

| Trong mô phỏng | Trên robot thật |
|---|---|
| Đi tới vật / vùng | Nav2 tới điểm đứng gần vật hoặc giữa vùng; vị trí lấy từ TF, thời gian lấy từ đồng hồ |
| Quay camera (PAN) | servo quay tới 90 + góc (giới hạn 0–180°), chụp 1 ảnh |
| Một khung hình | hỏi VLM "có <vật cần tìm> không". Có: vật cùng loại trên bản đồ gần giữa khung hình được tính là thấy. Không: mỗi vật cùng loại trong tầm nhìn bị cộng 1 lần "tìm không thấy" |
| VERIFY | hỏi VLM về đúng vật đang đứng trước |

**Vật bị dời (thêm tối 14/12).** Mỗi khung hình gọi `/locate` trên vast: VLM trả khung bao mọi vật cùng loại (khoảng 2 s).
Khung bao + ảnh độ sâu Astra + TF (camera trên servo, pose AMCL) cho ra toạ độ trên bản đồ (chỉ vật cách camera dưới 6 m).
Điểm lệch quá 1.2 m so với chỗ tin là vật đó, và dưới 4 m (xa hơn thường là VLM nhầm), thì vị trí trong bảng trạng
thái được dời tới đó; nếu robot đang đứng ở vật đó, robot đi tới chỗ mới.

Hai quy tắc chỉ có trên robot (không có trong lúc train):
- **Tìm khi tới nơi:** tới vật mà ảnh lúc tới không thấy, trước khi chốt robot quay camera thêm 5 góc (thẳng, ±45°, ±90°).
  Tắt bằng `--no-search`.
- **Chốt an toàn:** không kết thúc bước ở vật mà camera đã 2 lần không thấy; sang ứng viên **cùng loại** kế tiếp, không
  còn ứng viên thì ghi "not found". Tắt bằng `--no-guard`.

Mỗi khung bao còn được kiểm tra lần hai bằng `/classify` (VLM chọn 1 trong: table, cabinet, shelf, chair, bench…
trên ảnh cắt); khung mà VLM gọi là loại khác thì bỏ (VLM hay khoanh kệ sắt, tủ gỗ thành "table"). Ghế và ghế băng được
coi là cùng loại. Server cũ không có `/locate`, `/classify` thì script tự quay về chỉ hỏi có/không.

Đường hầm tự nối lại: `bash tunnel_loop.sh` (vòng lặp `ssh -N ... -L 8080:localhost:8080`, nối lại sau 3 s khi rớt).

```bash
# chạy khô (không cần ROS, robot không chạy): xem policy chọn gì, giả lập vật bị dời
python3 real/run_policy_real.py results/real/iphone1_v/scene_owlv2-base/scene_graph.json "Go to the plant near room 210, then move to a bench." --dry-missing real_plant_11
# robot thật (người đứng cạnh nút dừng khẩn)
python3 real/run_policy_real.py results/real/iphone1_v/scene_owlv2-base/scene_graph.json "Go to the plant near room 210, then move to a bench." --go
```
Policy mặc định là DAgger vòng 1 (3 seed, `results/q_dagger/dagger_s{0,1,2}_i1_net.npz`), nhỉnh hơn 2a 0.5–1 điểm; `--policy 2a` để dùng bản 2a. Đổi khác bằng
`--policy macro:<a.npz>+<b.npz>@0.02`. Kết quả ghi ở `results/real/runs/<giờ>_policy/run.json`: từng lựa chọn của
policy (kèm điểm Q), từng lần di chuyển, từng khung hình và câu trả lời của VLM. Mất mạng giữa chừng: các khung hình
không còn cho bằng chứng, robot đi theo bản đồ.

Nên chạy `run_vla.py` (chế độ dự phòng) trước để chắc Nav2, servo và VLM đều ổn, rồi mới chạy `run_policy_real.py`.

## Giới hạn

- `run_vla.py` không dùng policy học: luôn "đi thẳng tới vật, không thấy thì sang ứng viên kế bên".
- `run_policy_real.py` đã chạy thật 14/12 (băng ghế gần 212: đúng; bàn bị dời ~0.9 m: chốt cạnh bàn). Toạ độ từ khung bao
  lệch 0.2–1.6 m; VLM hay nhầm loại (kệ → bàn, ghế băng → ghế), nên chỉ tin "bị dời" trong bán kính 4 m.
- VLM chỉ trả lời có/không theo loại vật, chưa kiểm tra màu.
- Ảnh gửi lên được thu nhỏ còn tối đa 640 px để đỡ tốn đường truyền.

## Cập nhật 14/12 tối: camera chỉ quay 45° / 90° / 135°

- Mọi lần nhìn (quét ban đầu, nhìn khi tới nơi, tìm khi tới nơi, VERIFY) đều làm tròn về góc servo gần nhất trong
  45 / 90 / 135. Lựa chọn "scan" của policy (học trong mô phỏng với 5 góc) nay chỉ chụp 3 góc; 2 góc ±90 rơi vào
  góc đã chụp nên bỏ qua.
- Tìm khi tới nơi: 3 góc servo; chưa thấy thì **xoay thân tại chỗ +90°, rồi −90°** (goal Nav2 cùng vị trí), mỗi lần
  chụp 3 góc. Tắt xoay thân bằng `--no-turn`.
- Không thấy sau khi tìm → chuyển sang ứng viên cùng loại; hết ứng viên → "not found".

**Bản 1 (dự phòng, deploy 15/12):** lệnh như cũ (không thêm cờ). Bản đóng băng: `deploy_backup_20261214/`.

**Bản 2 (`--policy v2`, nếu train kịp):** cùng 3 lựa chọn, nhưng "scan" = quét 3 góc servo **tại chỗ đang đứng**,
policy được hỏi lại khi tới nơi và có thể chọn scan ngay đó nếu không thấy vật, rồi tiến tới chỗ vừa thấy (khung bao +
độ sâu). Train lại qua đêm trên vast (`scripts/servo3_pipeline.sh`, warm start từ DAgger vòng 1, 2 vòng DAgger).
Mạng ở `results/q_servo3/servo3_s{0,1,2}_i2_net.npz` (kéo về từ vast sáng 15/12). Kỹ năng tìm khi tới nơi (3 góc + xoay
thân) vẫn bật làm lưới an toàn: chạy khô cho thấy với bàn dời sang ngang, policy v2 thường chọn region (chốt luôn)
thay vì scan. Đo trên vast (real_test+ms, 1/2/3 bước/chung): 15% 92.9/81.9/73.6/85.8 vs dự phòng 84.7; 30% 79.1 vs
77.7; 50% 74.2 vs 70.5; sim 79.6 vs 77.1; nhanh hơn ~5 s/lệnh.
```bash
python3 real/run_policy_real.py results/real/iphone1_v/scene_owlv2-base/scene_graph.json "Go to the table." --policy v2 --go
```

## GUI (không cần gõ lệnh chạy)
```bash
cd 08_HSG_VLA && python3 real/gui.py      # mở trình duyệt: http://localhost:7860
```
Ảnh camera Astra trực tiếp, nút servo 45/90/135, "Parse" và "Locate" bằng VLM trên ảnh hiện tại (khung xanh = giữ,
đỏ = /classify loại), nút Chạy (chọn bản dự phòng / v2, tick --go để robot chạy thật, bỏ tick = chạy khô), Dừng,
log và khung bao VLM mới nhất của lần chạy. Tự bật đường hầm VLM nếu chưa có. Nav2 + robot vẫn bật như cũ.
Terminal chạy GUI cần ROS_DOMAIN_ID=30.

## Nav2 chạy trên bản đồ A10_t2 (bản đồ cũ, khác hệ toạ độ)
Scene graph vẫn ở hệ toạ độ hallway_map; khi Nav2 chạy bản đồ A10_t2, run_policy_real.py tự đổi toạ độ ở chỗ nói
chuyện với Nav2 (vị trí robot, đích, điểm vật thấy được) qua real/mapxf.py + results/real/a10/align.json.
Chọn bằng biến môi trường (hoặc ô "Bản đồ Nav2" trong GUI):
```bash
export HSG_REAL_MAP=$PWD/maps/map_A10_t2.yaml     # bản A10; bỏ đi / trỏ về hallway_map.yaml là bản cũ
ros2 launch nav2_bringup localization_launch.py map:=$HSG_REAL_MAP ...   # Nav2 phải chạy đúng bản đồ này
```
Ảnh kiểm tra: results/real/a10/align_overlay.png, a10_scene.png. Bản scene graph đã đổi sang A10 (để tham khảo):
results/real/a10/scene_graph_a10.json, places_topo_a10.json. A10 KHÔNG phủ khu cửa 213 và cuối nhánh phòng 211.
Chỉ run_policy_real.py / GUI hỗ trợ A10 (run_command.py, run_vla.py vẫn hệ hallway).

## Khi có bản đồ SLAM mới: căn lại scene graph (1 lệnh, ~3 phút)
```bash
cd 08_HSG_VLA && python3 real/align_new_map.py /đường/dẫn/ban_do_moi.yaml
export HSG_REAL_MAP=/đường/dẫn/ban_do_moi.yaml      # rồi bật Nav2 với map:= bản đồ này
```
Script tự tìm phép biến đổi (thử cả bản đồ bị lật), căn riêng nhánh phòng 211 nếu lệch, in sai số tường, liệt kê vật/vùng
nằm ngoài phần bản đồ đã quét, và ghi results/real/maps/<tên bản đồ>/ (align.json, align_overlay.png, scene.png,
scene_graph.json, places_topo.json). run_policy_real.py và GUI tự nhận bản đồ đó (GUI: ô "Bản đồ Nav2", chạy lại gui.py).
Nếu ảnh chồng lớp sai: chạy lại với --hint x,y,yaw_độ (gốc hallway_map trong bản đồ mới) hoặc --single.

## Bản đồ mới A10_t2_15_12 (quét lại 15/12) — MẶC ĐỊNH từ nay
Đã làm sạch đốm vụn (người đi qua) trên bản sao: maps/A10_t2_15_12_clean.{yaml,pgm} (bản gốc giữ nguyên + .pgm.bak).
Nav2 chạy bản đã làm sạch, và scripts dùng cùng bản đó:
```bash
export HSG_REAL_MAP=<thư mục>/maps/A10_t2_15_12_clean.yaml
ros2 launch nav2_bringup localization_launch.py map:=$HSG_REAL_MAP params_file:=<nav2_params.yaml> use_sim_time:=false
```
GUI tự chọn sẵn "A10_t2_15_12_clean" khi chưa đặt HSG_REAL_MAP. Làm sạch lại: python3 real/clean_map.py map.yaml --out-png x.png

## Khớp vật theo bản đồ mới (16/12)
Sau align_new_map.py, chạy thêm: `python3 real/snap_to_map.py <bản đồ mới>.yaml` → kéo mỗi vật lên ô đen gần nhất
(≤ 0.5 m) của bản đồ mới; bàn/ghế/cửa và các vật bunh đã "keep_position" giữ nguyên. Ra
results/real/maps/<bản đồ>/scene_graph_snapped.json; run_policy_real.py (và GUI) tự dùng file này khi HSG_REAL_MAP trỏ
vào bản đồ đó. 16/12: đã bỏ 3 vật thừa ngoài mép hallway_map (cabinet_19, plant_26, trash_bin_37) → 39 vật.

# Cài lại môi trường trên máy vast mới

Ghi lại từ máy vast cũ (instance 64333261, host 391327) ngày 2026-12-13, trước khi hủy máy.
Toàn bộ danh sách gói đã chụp nằm trong `inventory/`. Script cài tự động: `setup_new_vast.sh`.

## 1. Máy cũ gồm những gì

| Phần | Máy cũ | Ghi chú |
|---|---|---|
| Image | `vastai/base-image:cuda-12.8.1-cudnn-devel-ubuntu22.04-py310` | Ubuntu 22.04.5, Python 3.10.12 |
| GPU, driver | RTX 3060 12 GB, driver 580.173, CUDA 12.8 (driver hỗ trợ tới 13.0) | |
| CPU, RAM | Xeon E5-2686 v4, 36 luồng, RAM 62 GB | |
| Ổ | 23 GB, chỉ còn 1.5 GB trống | **Máy mới nên thuê ổ ≥ 60 GB** |
| ROS | ROS 2 Humble `ros-base` + navigation2, nav2-bringup, nav2-mppi-controller, gazebo-ros-pkgs, gazebo-ros2-control, ros2-controllers, robot-state-publisher, joint-state-publisher, tf2-ros, cv-bridge, web-video-server, slam-toolbox | Danh sách đủ: `inventory/apt_ros_gazebo.tsv` |
| Gazebo | Gazebo Classic 11.10.2 (`gazebo`, `libgazebo11`) | Chạy không màn hình bằng `xvfb-run` (đã có `xvfb`, `virtualgl`) |
| Package robot | `/root/Downloads/skid_robot_v2` (src: description, mapping, simulation; đã build `install/`) | Không phải git repo. Bản gốc ở laptop `~/Downloads/skid_robot_v2` |
| Môi trường VLM | venv `/root/hsg_vlm_env` (kế thừa torch 2.7.1+cu128 của `/root/VLA_Cloud/ml_env` qua file .pth; thêm transformers 4.57.6, accelerate 1.15.0) | `inventory/pip_hsg_vlm_env.txt` |
| Model VLM | `Qwen/Qwen3-VL-4B-Instruct` (bf16, 8.3 GB) trong `HF_HOME=/workspace/.hf_home` | Tải lại từ Hugging Face, không cần chép |
| Model khác | CLIP `ViT-B-32.pt` (338 MB, `/root/.cache/clip`), `yolov8l-world.pt` (`/root/DualMap/model`) | Đều tải lại được (open_clip / ultralytics). Chỉ dùng cho dự án cũ |
| Code dự án mới | `/root/hsg_vla` (chạy VLM: parse lệnh, crop, seat), `/root/hsg_gazebo` (Gazebo vòng kín) | Đều là bản chép từ laptop `08_HSG_VLA`, không cần chép về |
| Dịch vụ có sẵn của vast | caddy (cổng 1111, 6006, 8384), jupyter, tensorboard (16006), syncthing, cloudflared tunnel, instance portal | Do image vast tự dựng, không phải của mình. Cấu hình: `inventory/*.conf` |
| Biến môi trường | `HF_HOME=/workspace/.hf_home`, `CUDA_HOME=/usr/local/cuda` | Bản đã lọc khóa/token: `inventory/env_vars_redacted.txt` |

Không có server VLM nào chạy thường trực. VLM được gọi theo lô bằng script (xem mục 4).

## 2. Thứ chỉ có trên máy vast cũ (bạn quyết định có giữ không)

- **Kết quả VLM của dự án mới** (`/root/hsg_vla/results`, trừ ảnh camera): **đã chép về** `vast_env/from_vast_hsg_vla_results/`.
- **Dự án cũ (U59/R2, PPO, BC...)**: `/root/VLA_Cloud` (8.4 GB, chủ yếu là môi trường `ml_env`), `/root/VLA_Cloud_Restore_Work` (394 MB), `/root/DualMap` (132 MB), `/root/VLA_RL_Cloud_Delta_20261205` (64 MB), `/root/VLA_BC_Inference43_20261204` (57 MB), khoảng 20 thư mục `VLA_PPO_*` / `VLA_Grounded_*` (mỗi thư mục 0.1–7 MB), và khoảng 80 script `vla_r1_*.py` / `vla_r2_*.py` trong `/root`. **Chưa chép về.** `/root/VLA_Research` đã được backup về laptop từ trước (`07_Archive/Vast_Final_20261211`, khớp SHA 51.321 file).
  Nếu bạn muốn giữ: chép các thư mục nhỏ (trừ `ml_env`) mất khoảng 1 GB.

## 3. Cài lại trên máy mới

1. Thuê máy vast: image `vastai/base-image` CUDA 12.8 + Ubuntu 22.04, GPU ≥ 12 GB VRAM, **ổ ≥ 60 GB**, CPU ≥ 16 nhân nếu muốn chạy nhiều world Gazebo song song.
2. Thêm SSH key của laptop (`~/.ssh/id_ed25519.pub`) vào tài khoản vast.
3. Từ laptop, chép package robot và code lên:
   ```bash
   rsync -az -e "ssh -p <PORT>" ~/Downloads/skid_robot_v2/src ~/Downloads/skid_robot_v2/sim_assets root@<IP>:/root/Downloads/skid_robot_v2/
   cd "/media/binh/New Volume/VLA_Project/08_HSG_VLA"
   rsync -az -e "ssh -p <PORT>" --relative hsgvla launch config scripts real/topo_places.py data/bench_real data/bench_v1 data/base_scene_v7.json results/q vast_env root@<IP>:/root/hsg_gazebo/ --exclude __pycache__
   ```
4. Trên máy mới: `bash /root/hsg_gazebo/vast_env/setup_new_vast.sh`. Script cài ROS 2 Humble, Nav2, Gazebo 11, Xvfb, build package robot, tạo venv cho Gazebo và venv cho VLM, rồi tải Qwen3-VL-4B. Mất khoảng 30–45 phút.
5. Kiểm tra nhanh (chạy 1 lệnh Gazebo trên 1 world):
   ```bash
   cd /root/hsg_gazebo && bash scripts/run_vast_gazebo.sh 1 real_test_000
   tail results/closed_loop_active/real_real_test_000.log
   ```

## 4. Cách chạy

- **Gazebo vòng kín, nhiều world song song** (mỗi world có ROS_DOMAIN_ID, cổng Gazebo và màn hình ảo riêng):
  `bash scripts/run_vast_gazebo.sh <số lệnh mỗi world> real_orig_000 real_test_000 real_test_001 real_test_002`
- **VLM** (Qwen3-VL-4B, chạy theo lô):
  `HF_HOME=/workspace/.hf_home /root/hsg_vlm_env/bin/python scripts/run_vlm_parse.py --model Qwen/Qwen3-VL-4B-Instruct --out results/vlm_parse/qwen3vl4b`
  (tương tự `run_vlm_crops.py`, `run_vlm_seat.py`). Các script này nằm trong `08_HSG_VLA/scripts` trên laptop.

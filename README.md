# HSG-VLA: điều hướng robot di động theo câu lệnh, dùng scene graph phân cấp

Robot skid-steer nhận một câu lệnh tiếng Anh như *"Go to the bench near room 212"*, tự tìm đúng vật trong hành lang
rồi chạy tới đó bằng Nav2. Điểm khó là **bản đồ cũ**: bàn ghế có thể đã bị dời sau lúc quét bản đồ, nên robot phải
biết lúc nào cần quay camera nhìn lại để xác nhận, thay vì tin hoàn toàn vào bản đồ.

Repo này chứa toàn bộ code: benchmark, baseline, policy học được, mô phỏng Gazebo và công cụ chạy trên robot thật.

---

## 1. Kiến trúc trong một hình

```
 Câu lệnh tiếng Anh
        │
        ▼
 ┌──────────────┐   "bench near room 212"  →  [{category: bench, relation: near, landmark: room 212}]
 │ 1. Parser    │   Qwen3-VL-4B (server VLM) hoặc parser từ khoá (không cần GPU)
 └──────┬───────┘
        ▼
 ┌──────────────┐   Tầng: Tầng 2 → Vùng (đoạn hành lang, cửa phòng, ngã ba) → Vật (bàn, ghế, ghế dài...)
 │ 2. Scene     │   Mỗi vật có loại, màu, toạ độ trên bản đồ Nav2. Dựng từ ảnh (OWLv2) + bản đồ SLAM.
 │    graph     │
 └──────┬───────┘
        ▼
 ┌──────────────┐   Mỗi bước, policy chọn 1 trong 3 "option":
 │ 3. Policy    │     go     : tin bản đồ, đi thẳng tới vật
 │   (học được) │     region : đi tới vùng chứa vật rồi nhìn
 │              │     scan   : quay camera 45° / 90° / 135° để tìm
 └──────┬───────┘   Policy là MLP nhỏ (Q-network, ensemble 3 mạng) học bằng rollout + DAgger trong mô phỏng.
        ▼
 ┌──────────────┐   Nav2 chạy tới điểm đứng gần vật; camera Astra + VLM (/locate, /verify) xác nhận vật
 │ 4. Thực thi  │   còn ở đó. Vật bị dời → cập nhật niềm tin (belief) → policy chọn lại.
 └──────────────┘
```

**Ví dụ cụ thể.** Lệnh *"Go to the bench near room 212"*:
1. Parser ra: loại = `bench`, quan hệ = `near`, mốc = cửa phòng 212.
2. Scene graph có 3 ghế dài; ghế gần cửa 212 nhất là `real_bench_08` ở (−16.84, 2.53).
3. Policy thấy độ chắc chắn thấp (bản đồ có thể cũ), chọn `region`: đi tới vùng `door_212` rồi nhìn.
4. Camera thấy ghế dài đúng chỗ → policy chọn kết thúc tại `real_bench_08`.

---

## 2. Cấu trúc thư mục

| Đường dẫn | Nội dung |
|---|---|
| `hsgvla/` | Thư viện lõi: ontology (loại vật, màu), scene graph, quan hệ hình học, sinh layout và câu lệnh, belief, môi trường trừu tượng `active_env.py` cho policy, client VLM |
| `scripts/` | Sinh benchmark, chạy baseline, sinh dữ liệu và train policy (`gen_macro_data.py`, `train_q.py`, DAgger), chạy Gazebo closed-loop, server VLM |
| `real/` | Robot thật: kiểm tra robot, dựng scene graph, căn bản đồ mới, chạy lệnh (`run_policy_real.py`), GUI web |
| `config/` | Vị trí cửa phòng (sim và thật), tham số Nav2 |
| `data/` | Benchmark: `bench_v1` (world sim), `bench_real` (mô phỏng toà nhà thật) |
| `maps/` | Bản đồ Nav2: `A10_t2_18_08_clean` (mặc định, robot thật), `hallway_map` (hệ toạ độ gốc của scene graph) |
| `worlds/`, `launch/` | World Gazebo và launch file đánh giá |
| `tests/` | Kiểm thử nhanh (`pytest`) |
| `vast_env/` | Hướng dẫn dựng lại máy GPU thuê (Vast.ai) |

Trọng số và scene graph thật **không** nằm trong git. Tải bằng script ở bước 3.2.

---

## 3. Cài đặt

### 3.1 Yêu cầu
- Ubuntu 22.04, Python 3.10.
- Để chạy khô và benchmark offline: chỉ cần thư viện Python, không cần ROS hay GPU.
- Để chạy robot thật hoặc Gazebo: ROS 2 Humble + Nav2 + workspace robot `skid_robot_v2`.
- Để chạy server VLM: GPU ≥ 16 GB (đã dùng RTX 3090 trên Vast.ai).

### 3.2 Các bước
```bash
git clone git@github.com:binh705-engineer/hsg-vla-mobile-robot.git
cd hsg-vla-mobile-robot
pip install -r requirements.txt
bash scripts/download_weights.sh      # trọng số policy + scene graph thật + file căn bản đồ (~3 MB)
python3 -m pytest -p no:anyio tests -q
```

Gói tải về (GitHub Release `weights-v1`) gồm:
- `results/q_dagger/dagger_s{0,1,2}_i1_net.npz`: policy mặc định (ensemble DAgger vòng 1)
- `results/q_servo3/servo3_s{0,1,2}_i2_net.npz`: policy cho camera chỉ quay 45/90/135° (`--policy v2`)
- `results/q/macro_r*_net.npz`, `vast_results/results/q/macro_longadv_s*.npz`: các bản cũ (`--policy 2a`)
- `results/real/iphone1_v/...`: scene graph thật của hành lang
- `results/real/maps/<bản đồ>/`: phép căn scene graph lên từng bản đồ SLAM, scene graph đã khớp (`scene_graph_snapped.json`), các chỉnh tay (`manual.yaml`)

### 3.3 Biến môi trường
| Biến | Ý nghĩa | Mặc định |
|---|---|---|
| `HSG_ROBOT_PKG` | Workspace robot `skid_robot_v2` (world, mesh, bản đồ sim) | `/home/binh/Downloads/skid_robot_v2` |
| `HSG_REAL_MAP` | Bản đồ Nav2 đang chạy trên robot | `maps/hallway_map.yaml` |
| `HSG_MAP=real` | Dùng benchmark toà nhà thật thay vì world sim | không đặt |
| `ROS_DOMAIN_ID` | Robot thật dùng **30** (ESP32 micro-ROS) | |

---

## 4. Chạy thử nhanh (không cần robot)

Chạy khô: không ROS, robot "dịch chuyển tức thời", ảnh camera được trả lời từ scene graph.
```bash
export HSG_REAL_MAP=$PWD/maps/A10_t2_18_08_clean.yaml
python3 real/run_policy_real.py results/real/iphone1_v/scene_owlv2-base/scene_graph.json \
    "Go to the bench near room 212." --vlm "" --start=-4.4,9.46,-1.57
```
Kết quả mong đợi: dòng cuối `chosen per stage: ['real_bench_08']`. Log và hình kế hoạch nằm ở `results/real/runs/<giờ>_policy_dry/`.

Giả lập bản đồ cũ (vật bị dời hoặc mất):
```bash
python3 real/run_policy_real.py results/real/iphone1_v/scene_owlv2-base/scene_graph.json \
    "Go to the bench near room 212." --vlm "" --start=-4.4,9.46,-1.57 \
    --dry-moved real_bench_08:-15.0:3.5 --dry-missing real_chair_06
```
`--vlm ""` dùng parser từ khoá. Có server VLM thì bỏ cờ này (xem mục 6).

---

## 5. Benchmark và train policy (offline)

```bash
# baseline trên benchmark world sim (cần HSG_ROBOT_PKG)
python3 scripts/run_baselines.py --bench data/bench_v1 --track oracle
python3 scripts/run_baselines.py --bench data/bench_v1 --track noisy --noise measured

# so sánh policy trong môi trường trừu tượng
python3 scripts/run_active.py --splits val --policies no_look,always_scan,thr0.8 --out results/active/val

# sinh dữ liệu option-value rồi train Q-network (benchmark toà nhà thật)
HSG_MAP=real python3 scripts/gen_macro_data.py --splits train --out results/q/macro_r0.npz --workers 5
python3 scripts/train_q.py results/q/macro_r0.npz --out results/q/macro_r0_net.npz
```
- **Split**: `train`, `val`, và các split test giữ kín: `test_layout` (layout mới), `test_phrasing` (cách nói mới),
  `test_world` (vùng hành lang chưa từng thấy), `test_combo` (tổ hợp loại + màu mới); `real_test` cho toà nhà thật.
- **Hai track**: `oracle` dùng scene graph đúng; `noisy` dùng scene graph có nhiễu đo từ detector OWLv2 trong Gazebo.
- Việc nặng (DAgger, Gazebo song song) chạy trên máy GPU thuê: `scripts/run_dagger_vast.sh`, `scripts/run_vast_gazebo.sh`.

---

## 6. Server VLM (Qwen3-VL-4B)

Chạy trên máy GPU (cài theo `vast_env/README_REINSTALL.md`):
```bash
python scripts/vlm_server.py --port 8080      # hoặc: bash scripts/vlm_serve_forever.sh (tự khởi động lại)
```
Các endpoint: `/parse` (câu lệnh → chương trình), `/locate` (khung bao vật trong ảnh), `/verify` (có/không),
`/classify` (loại vật trong ảnh crop), `/health`.

Laptop nối tới server qua đường hầm SSH, rồi kiểm tra:
```bash
ssh -N -p <cổng> root@<IP máy GPU> -L 8080:localhost:8080
```
```bash
curl localhost:8080/health
```
`real/tunnel_loop.sh` giữ đường hầm luôn mở (sửa cổng/IP trong file cho đúng máy của bạn).

---

## 7. Chạy trên robot thật

Mọi terminal: `export ROS_DOMAIN_ID=30`. Cần có người đứng cạnh nút dừng khẩn khi dùng `--go`.

1. **Bật robot**: micro-ROS agent (ESP32 qua `/dev/ttyUSB0`), bringup, camera Astra, rf2o, `differential_kinematics_node`.
   Lệnh chi tiết ở `real/DEPLOY_VLA.md`, mục "Bật robot".
2. **Nav2** trên bản đồ mặc định:
   ```bash
   export HSG_REAL_MAP=$PWD/maps/A10_t2_18_08_clean.yaml
   ros2 launch nav2_bringup localization_launch.py map:=$HSG_REAL_MAP params_file:=<nav2_params.yaml> use_sim_time:=false
   ```
   Đặt initial pose trong RViz.
3. **Kiểm tra robot**: `python3 real/check_robot.py --sweep 90,45,135,90` (topic, TF camera, servo).
4. **Chạy lệnh**:
   ```bash
   python3 real/run_policy_real.py results/real/iphone1_v/scene_owlv2-base/scene_graph.json "Go to the table." --go
   ```
   Hoặc dùng giao diện web: `python3 real/gui.py`, rồi mở http://localhost:7860.

**Khi có bản đồ SLAM mới**, căn lại scene graph:
```bash
python3 real/align_new_map.py /đường/dẫn/ban_do_moi.yaml
python3 real/snap_to_map.py /đường/dẫn/ban_do_moi.yaml   # đặt vật lên ô bị chiếm của bản đồ, xem snap.png
```
Các bước khác (dựng scene graph từ video iPhone, vẽ vùng, cây scene graph) có trong `real/README.md` và `real/SCAN_STEPS.md`.

---

## 8. Mô phỏng Gazebo (closed loop)

Cần ROS 2 Humble, Gazebo classic và `skid_robot_v2` (đặt `HSG_ROBOT_PKG`).
```bash
source scripts/sim_env.sh                         # bắt buộc: đặt GAZEBO_RESOURCE_PATH
python3 scripts/write_real_world.py data/bench_real/layouts.jsonl <layout_id>   # sinh world Gazebo
python3 scripts/run_closed_loop_active.py --bench data/bench_real --layout <layout> --stale 0.3
```
Gazebo nặng (~4 GB RAM mỗi world): nên chạy trên máy GPU thuê bằng `scripts/run_vast_gazebo.sh`.
Thêm `HSG_SIM_LITE=1` để giảm cảm biến, chạy nhanh hơn khoảng 10 lần.

---

## 9. Nhật ký và tài liệu thêm
- `PROGRESS_LOG.md`: nhật ký phát triển theo ngày, gồm các quyết định và kết quả.
- `real/DEPLOY_VLA.md`: chi tiết cơ chế chạy trên robot, ngưỡng và cờ dòng lệnh.
- `real/README.md`: các công cụ robot thật.

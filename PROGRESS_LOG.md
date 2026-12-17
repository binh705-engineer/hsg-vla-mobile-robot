# HSG-VLA progress log

Times are Vietnam time (UTC+7). Newest entries at the bottom.

## 2026-12-11 (evening) → 2026-12-12 (night)

### Done before this log
- Phase 0 bench v1 (English commands; near / far / next to / near room) and offline baselines: see `results/PHASE0_REPORT.md`.
- `config/rooms_real.yaml` from bunh's 4 door clicks on the real map (210, 211, 212, 213); render in `results/rooms_real.png`.
  Waiting for bunh to confirm the numbers sit on the right doors.

### Gazebo headless + Nav2 (closed loop)
- `launch/sim_eval.launch.py`: world variant + robot + Nav2 (AMCL on the furniture-free map `maps/hallway_arch.yaml`).
- Fixed: headless gzserver crashed when the robot's camera was created (`Assertion px != 0`). Cause: GAZEBO_RESOURCE_PATH
  not set. `scripts/sim_env.sh` now sources `/usr/share/gazebo/setup.sh`.
- Smoke test: Nav2 drove from the start pose to the room-106 door approach in test_layout_000. Succeeded, 3.8 m, 34 s,
  final error 0.18 m (`scripts/nav_goal.py`).
- Measured: Gazebo runs at **0.41× real time** on this laptop; gzserver uses ~3.7 GB RAM.

### Closed-loop runner `scripts/run_closed_loop.py` (+ `hsgvla/closed_loop.py`)
Per layout: launch the world, then for each instruction × method: teleport the robot to the start pose, re-localise AMCL,
ground every stage with the method, drive to a goal next to each chosen object with NavigateToPose. Scored on the TRUE
Gazebo pose: success (every stage ends within 1.0 m of a correct object), wrong FINISH, Nav2 failure, SPL (shortest path
on the layout grid), smallest lidar range (collision proxy).

Problems hit and fixes:
1. Nav2 lifecycle manager sometimes hangs at "Configuring controller_server" (Fast-DDS drops the change_state response,
   `failed to send response ... (timeout)`). Fix: runner relaunches the simulator if Nav2 is not active within 120 s (3 tries).
2. Nav2 never activates until AMCL has an initial pose (costmaps wait for map→odom). Fix: runner publishes it while waiting.
3. AMCL jumped back after a teleport (late scans stamped before the teleport). Fix: re-localise, wait, compare AMCL to the
   true pose, repeat until within 0.25 m.
4. Timeouts were in wall time while sim runs at 0.4×. Fix: timeouts in sim seconds (60 s + 4 s per metre).
5. Some goals next to furniture were unplannable for Nav2 (costmap footprint 0.84×0.64 m, inflation 0.6). Fix: goal cells
   ≥0.65 m from walls/furniture (fallback 0.5 m). Evaluation Nav2 params `config/nav2/nav2_eval.yaml` = U59 config with a
   looser goal checker (xy 0.25 m, yaw 0.30 rad); success is judged at 1.0 m anyway.
6. Oracle grounding now picks the geodesically nearest correct object (it used to pick the alphabetically first one, which
   could be across the building).

### Vast backup (read-only)
- First rsync died at ~620 MB ("connection unexpectedly closed"). Restarted with `scripts/pull_vast_research.sh`
  (auto-resume, up to 40 attempts, keepalives). Nothing is written on Vast. Log: `07_Archive/Vast_Final_20261211/rsync_research.log`.
- SHA check against `research.manifest.json.partial` runs once the pull completes.

## 2026-12-12 01:25: Vast backup stopped
- bunh said they will download it themselves, so the pull (`scripts/pull_vast_research.sh` and its rsync) was stopped at
  ~27% (~2.4 GB). Partial files are kept in `07_Archive/Vast_Final_20261211/rsync_research/`; nothing was deleted and
  nothing was written on Vast. If wanted later: re-running the script resumes, and `scripts/verify_vast_backup.py`
  checks every file's size and sha256 against `research.manifest.json.partial`.

## 2026-12-12 ~01:00: Pilot v1 result (test_layout_000, first 6 instructions, oracle scene graph)
| method | success | grounding correct | nav fail | stopped too far |
|---|---|---|---|---|
| oracle_grounding | 3/6 | 6/6 | 2 | 1 |
| rule (keyword + geometry) | 3/6 | 6/6 | 2 | 1 |
| nearest_category | 3/6 | 6/6 | 1 | 2 |
SPL of successful episodes ≈ 0.93-0.95. All failures were navigation, not grounding.
Root causes found:
- Goals up to 0.9 m from an object plus 0.25 m goal tolerance could end >1.0 m away → goals now ≤0.75 m from the object.
- One route (west wing → north door) squeezes between a potted plant (collision box 1.3×1.25 m) and a bench: 1.14 m gap.
  The layout generator only guarantees passage for a 0.37 m robot radius, but Nav2's footprint is 0.84×0.64 m with 0.6 m
  inflation. MPPI cuts the corner, the robot ends inside the inscribed zone, and the planner then fails from there.
  **Proposed for bench v1.1:** raise the passability clearance in `hsgvla/layouts.py` to ~0.55 m. Not done yet, because
  it regenerates the test sets.

## 2026-12-12 ~02:30: Pilot v2 (goals ≤0.75 m, one retry after an abort; furniture-free map)
| method | success | grounding correct | nav fail | stopped too far | SPL |
|---|---|---|---|---|---|
| oracle_grounding | 4/6 | 6/6 | 1 | 1 | 0.63 |
| rule (keyword + geometry) | 3/6 | 6/6 | 2 | 1 | 0.46 |
| nearest_category | 4/6 | 6/6 | 1 | 1 | 0.61 |
Remaining failures, all navigation:
- West wing → north door (instruction 001, every method): the plant/bench squeeze described above.
- "Move to a waiting bench" (004): Nav2 reported success but the TRUE pose was 1.1 m from the goal, so AMCL had drifted.
  The west wing is full of furniture that is not on the furniture-free map, so the scan match slides.
  The runner now logs AMCL-vs-true error at every stage (`amcl_err`).
- Pilot v3 tests `--map-mode layout`: the Nav2/AMCL map includes this layout's furniture outlines, like a SLAM map made
  with the furniture in place (`maps/layouts/<id>.yaml`). This is the more realistic setting for a robot mapped in its
  building. The furniture-free map stays available as `--map-mode arch` (furniture-moved stress test).

## 2026-12-12 ~03:00: Pilots v3 and v4, localisation is the bottleneck
Same 6 instructions, oracle grounding only (all baselines ground these 6 correctly, so their drives are the same):
| run | map | localisation | success | SPL |
|---|---|---|---|---|
| v2 | furniture-free | AMCL | 4/6 | 0.63 |
| v3 | with layout furniture | AMCL | 4/6 | — (AMCL off by 2.4 m at the end of a 17 m corridor run) |
| v4 | with layout furniture | ground truth (identity map→odom) | **6/6** | 0.92 |
Conclusion: with perfect localisation, Nav2 reaches every goal (no collisions, lidar never < 0.25 m). The remaining
failures came from AMCL with the U59 parameters in this sim, not from goal choice or the planner.
Decision for the main runs: **ground-truth localisation**, so the closed-loop numbers measure grounding + navigation.
AMCL runs stay available (`--loc amcl`) as a separate realism check. Tuning AMCL for the sim is a later, separate task.
- `launch/sim_eval.launch.py` gained `truth_loc:=true` (static identity map→odom; valid because the diff-drive plugin
  publishes odometry in the Gazebo world frame); `config/nav2/nav2_eval_truthloc.yaml` = eval params with AMCL TF off.
- Runner now reuses a drive when another method chose the exact same sequence from the same start (`reused_from`).

## 2026-12-12 ~03:40: Camera frames with ground truth (phase 0b data)
- `scripts/collect_frames.py`: teleports the robot (no Nav2) to 90 viewpoints 1.2-4.5 m from objects in
  test_layout_000 and saves RGB (640×480, fx≈381), depth and the true pose → `results/camera/test_layout_000/`.
- `scripts/project_gt.py`: ground-truth 2-D boxes from the layout + true pose + base→camera TF (camera 0.44 m forward,
  0.88 m high), with depth-based occlusion and true heights read from the world file (wall-mounted notice boards sit at
  1.3-2.1 m). Result: 286 visible boxes in 90 frames; overlays `*_gt.png` checked by eye (doors, benches, shelves,
  cabinets, plants, notice boards line up).
- Not done: running a detector on these frames. That needs model weights downloaded (e.g. YOLO-World / Grounding-DINO /
  OWL-ViT), which needs bunh's OK. With a detector, `perception_noise.py` (miss 15%, wrong category 5%, wrong colour 10%,
  0.15 m position noise; all assumed) can be refitted from real numbers.

## Main closed-loop run started (~03:45)
`--split test_layout` layouts 000-003 (14 instructions each), methods oracle / keyword rule / nearest_category /
uuid_bias_category / caption_lexical, layout map, ground-truth localisation → `results/closed_loop/main_truthloc_v1/`.

## 2026-12-12 ~07:40: Main closed-loop run finished (`results/closed_loop/main_truthloc_v1/`)
test_layout split, layouts 000-003, 14 instructions each (56 per method), oracle scene graph, layout map, ground-truth
localisation. 147 distinct drives (identical drives are shared between methods). 95% intervals: cluster bootstrap over
the 4 layouts (wide, as there are only 4 layouts).
| method | success | grounding correct | nav fail | wrong FINISH | SPL | offline accuracy (same split, 20 layouts) |
|---|---|---|---|---|---|---|
| oracle grounding | **53/56 (95%, 89-100)** | 56/56 | 3 | 0 | 0.86 | 100 |
| keyword rule + geometry | 52/56 (93%, 88-98) | 56/56 | 4 | 0 | 0.79 | 100 |
| uuid_bias_category | 36/56 (64%, 59-70) | 38/56 | 2 | 18 | 0.50 | 73.6 |
| nearest_category | 33/56 (59%, 46-73) | 34/56 | 1 | 22 | 0.52 | 66.8 |
| caption_lexical | 26/56 (46%, 43-50) | 29/56 | 8 | 22 | 0.38 | 47.5 |
Per level (success): every method is near-perfect on L1/L2/L5 (category, colour, room). The baselines fall on
**L3 relations** (nearest 4/24, uuid 5/24, caption 7/24 vs rule 22/24, oracle 23/24) and caption_lexical also fails
L4 sequences (0/8).
What this says:
- Navigation is not the bottleneck once localisation is right: 200/213 (94%) of correctly grounded episodes succeed.
- The closed-loop ranking matches the offline ranking, so the offline bench is a faithful, much cheaper proxy.
- As offline, the keyword rule matches oracle with a perfect scene graph. The new system has to win on **unseen phrasing**
  and on **imperfect perception**, which are the next experiments.
- The rule's SPL (0.79) is below oracle's (0.86): it picks the straight-line nearest object, not the one with the shortest
  path.
- "close lidar" counts episodes with a lidar range < 0.25 m. This is a proxy, not a collision count, because walls in
  narrow spots also trigger it.

## Next steps (proposed)
1. **Detector on the camera frames** (needs bunh's OK to download weights; candidate: an open-vocabulary detector small
   enough for the GTX 1650). Then refit `perception_noise.py` from measured misses and errors, and run the noisy track
   closed loop.
2. Closed loop on **test_phrasing** with the noisy scene graph, the setting where the new system should beat the rule.
3. Bench v1.1: layout passability clearance 0.37 → ~0.55 m to match Nav2's footprint (regenerates the test sets; offline
   baselines rerun in minutes).
4. AMCL tuning for the sim (separate; the real robot has its own tuned AMCL).
5. Still waiting: bunh to confirm the room numbers in `results/rooms_real.png`.

## 2026-12-12 morning: Vast backup completed and verified
- bunh asked to resume the download now that the connection is fast. `scripts/pull_vast_research.sh` finished
  (09:34 local time).
- `scripts/verify_vast_backup.py`: **51,321 / 51,321 files match the manifest** in size and sha256 (0 missing, 0 changed,
  0 extra). Copy: `07_Archive/Vast_Final_20261211/rsync_research/VLA_Research/`; report `verify_report.json`.
  The manifest excludes `VLA_Cloud/ml_env` (the Python environment).
- Vast disk, read-only listing: 23 GB overlay, 98% full (559 MB free). Largest items: `/root/VLA_Research` 8.4 GB (now
  verified locally), `/root/VLA_Cloud/ml_env` 8.4 GB (the working Python env), `/root/.cache` 1.7 GB
  (huggingface 1.4 GB, clip 0.3 GB). GPU: RTX 3060 12 GB. **Nothing has been deleted; waiting for bunh.**
  Note for the VLM step: Qwen3-VL-8B in bf16 (~17 GB) does not fit 12 GB of VRAM, so it needs a 4-bit build (~6-7 GB).

## 2026-12-12 morning: Detector measured on Gazebo frames (bunh approved the weights download)
- Detector env: `08_HSG_VLA/.venv_det` (PyTorch 2.5.1 + CUDA 12.1, transformers 4.57); the system Python is untouched.
- `scripts/eval_detector.py`: runs the detector, scores boxes against `project_gt.py` (objects hidden, beyond 8 m or
  < 150 px are ignored either way), and fuses views per object (score-weighted label vote = what the scene graph keeps).
- Layout 000, 90 frames, map level:
| detector (threshold) | s/frame (GTX 1650) | box recall@0.5 | box precision | objects missed | wrong category |
|---|---|---|---|---|---|
| Grounding-DINO tiny (0.3) | 1.1 | 0.61 | 0.47 | 3% | 21% |
| Grounding-DINO base (0.25) | 1.6 | 0.41 | 0.39 | 27% | 31% |
| **OWLv2 base (0.2)** | 1.5 | 0.56 | 0.57 | 3% | 10% |
- OWLv2 (0.2) was chosen and run on two more layouts (001: 81 frames, 002: 78 frames). Pooled over 71 non-door objects:
  missed 2 (both trash bins), wrong category 7: **bench→chair 4/18**, cabinet→trash bin 1/8, cabinet→chair 1/8,
  trash bin→chair 1/3. Position error p90 ≈ 0.3 m → σ ≈ 0.14 m.
- Versus the old assumptions (miss 15%, uniform confusion 5%, σ 0.15 m): misses are much rarer, but the confusions are
  structured and concentrated (benches read as chairs). Colour is not measured yet (detector gives no colour; the VLM
  step will measure it).
- Fit: `scripts/fit_noise.py` → `hsgvla/measured_noise.py` (shrunk toward priors, 4 pseudo-objects);
  `perception_noise.measured_owlv2()`; `run_baselines.py --track noisy --noise measured`.

Offline baselines with **measured** noise (`results/baselines_v1_noisy_measured/`), accuracy %:
| baseline | test_layout | test_phrasing | test_world | test_combo |
|---|---|---|---|---|
| keyword rule + geometry | 90.0 | 50.7 | 62.8 | 90.5 |
| rule_bearing_2d | 84.3 | 50.7 | 59.4 | 86.3 |
| uuid_bias_category | 66.1 | 56.8 | 51.1 | 69.8 |
| nearest_category | 63.2 | 48.9 | 39.5 | 60.7 |
| caption_lexical | 46.4 | 28.2 | 38.1 | 49.6 |
(assumed noise gave the rule 89.6 / 54.6 / 78.4 / 92.4.) Why the rule drops on test_world (62.8), from the
per-stage breakdown: "trash bin" stages fail 27/28, because the detector missed 2 of the 3 trash bins it saw, so the
fitted trash-bin miss rate is high (only 3 trash bins, so this estimate is shaky). Relation stages also fail more
(bench far 14/25, plant near 13/18), because benches read as chairs disappear as landmarks. Both are things a VLM
verify / re-look step should fix. More frames with trash bins are needed before trusting that one rate.

## 2026-12-12 (sáng): VLM đọc lệnh và kiểm tra crop (Qwen3-VL-4B trên Vast)

**Vast (bunh duyệt từng bước):** đã xoá `/root/VLA_Research` (đã backup, khớp SHA 51.321 file) và `/root/.cache/huggingface`. Tạo venv riêng `/root/hsg_vlm_env` (kế thừa torch 2.7.1 của `ml_env` qua file .pth, chỉ cài transformers 4.57.6 + accelerate); `ml_env` vẫn transformers 4.49, không đổi. Qwen3-VL-4B-Instruct bf16 tải về `/workspace/.hf_home` (HF_HOME của máy). Code + bench ở `/root/hsg_vla`. Ổ còn ~1.8 GB trống.

**Pipeline** (`hsgvla/vlm.py`, `scripts/run_vlm_parse.py`): VLM đọc lệnh → chương trình JSON (cùng định dạng với parser luật) → grounding hình học giống hệt luật. Prompt chỉ cho mỗi loại một danh từ "seen" và few-shot chỉ dùng mẫu câu seen, nên VLM không biết từ vựng nhiều hơn luật. Kiểm tra: chương trình gold + grounding = 1174/1174 (100%), nên mọi chênh lệch là do khâu đọc lệnh.

**SmolVLM-500M (laptop):** 30 lệnh đổi cách nói, đúng chương trình 3%, JSON hợp lệ 68%. Loại.

**Qwen3-VL-4B bf16 (Vast, RTX 3060, 8.9 GB VRAM, 2.5 s/lệnh), 900 lệnh test** (`results/vlm_parse/qwen3vl4b/`):

| | test_layout | test_phrasing | test_world | test_combo |
|---|---|---|---|---|
| luật: chương trình đúng | 100 | 36.1 | 100 | 100 |
| Qwen3-VL-4B: chương trình đúng | 98.2 | 98.9 | 98.9 | 97.7 |
| luật, scene graph hoàn hảo | 100 | 56.8 | 100 | 100 |
| Qwen + hình học, scene graph hoàn hảo | 99.6 | 99.3 | 99.7 | 100 |
| luật, nhiễu detector đo thật | 90.0 | 50.7 | 62.8 | 90.5 |
| Qwen + hình học, nhiễu đo thật | 89.6 | **82.1** | 62.8 | 90.5 |
| chương trình gold, nhiễu đo thật (trần) | 90.0 | 82.9 | 62.8 | 90.5 |

Kết luận: với 4B, khâu đọc lệnh gần như đã chạm trần (82.1 vs 82.9). Phần còn thiếu nằm ở perception (thùng rác bị bỏ sót, ghế băng thành ghế), không phải ở model ngôn ngữ, nên chưa cần 8B cho việc đọc lệnh. Lỗi đọc còn lại (17 câu): thêm "near_room" thừa cho "the brown room door" sau khi vừa vào phòng (5), bịa màu "red" cho "round table" (4), quên landmark khi gặp từ held-out "rack"/"cupboard" (3).

**Kiểm tra crop** (`scripts/run_vlm_crops.py`, 550 crop OWLv2 khớp vật thật, 3 layout, 1.3 s/crop):
- Loại trên từng crop: detector 83.8%, Qwen 86.9%. Qwen sửa được 44/89 lỗi của detector nhưng làm hỏng 27/461 crop detector đúng.
- Sau khi gộp nhiều góc nhìn cho mỗi vật (81 vật): detector 90.1%, Qwen 88.9%. Ngang nhau, chưa có lợi rõ.
- Qwen cũng nhầm ghế băng → ghế (36 crop) và thùng tái chế → thùng rác (14). Đây là ngoại hình mô hình Gazebo gần giống nhau, không chỉ là lỗi detector.
- **Màu:** đúng 82% trên crop, 26/29 vật (90%) sau khi gộp. Lỗi chủ yếu là "gray" (lẫn tường/sàn trong crop).
- Lỗi đọc nhãn đầu tiên ("potted plant" thay vì id "plant", 104 crop) là lỗi script của mình, đã sửa bằng cách đọc khoan dung và chấm lại từ câu trả lời đã lưu (`--rescore`).

**Việc tiếp theo hợp lý:** đưa nhiễu màu đo được vào `measured_noise`; thử kết hợp detector + VLM (chỉ hỏi VLM khi detector phân vân giữa ghế/ghế băng); thu thêm ảnh thùng rác; rồi AMCL.

## 2026-12-12 (chiều): Công cụ cho robot thật (thread robot thật, không đụng phần sim)
- Thư mục mới `real/` (README tiếng Việt có các bước ở robot): `check_robot.py`, `record_views.py`, `build_scene_graph.py`,
  `goal_tolerance.py`, `goal_test.py`, `camgeom.py`, `rosio.py`. Không sửa gì trong skid_robot_v2.
- Có sẵn trong skid_robot_v2: `bringup_2.py` (URDF robot_servo_cam + camera_servo_state_node: /camera/servo_angle ->
  /camera_servo/angle, joint_states camera_joint, 90° = nhìn thẳng) nhưng không có camera; Astra chạy riêng bằng
  astra_pro_camera.launch.py (publish_tf, khung gắn vào camera_link).
- Kiểm tra offline: hình học scene graph 30/30 vật, sai số p90 0.06 m (hộp GT trên khung sim); robot giả domain 77 với
  node servo + URDF thật: TF camera 0/-45/+45° đúng, phát hiện ảnh lật gương đúng.
- Nav2: mọi file params tìm thấy trên laptop đều để SimpleGoalChecker 0.25 m / 0.25 rad. Đề xuất cho demo:
  xy 0.30, yaw 0.35, stateful true, đặt lúc chạy bằng `real/goal_tolerance.py`, rồi đo bằng `real/goal_test.py`.
- Còn chờ bunh: máy nào chạy bringup/Nav2, firmware servo trên ESP32, chạy check_robot trên robot.

## 2026-12-12 (trưa): nhiễu màu, VLM-verify, độ bất định (E1), môi trường trừu tượng, oracle

Hạn nộp bài: khoảng 11/01/2027 (bunh). AMCL trên robot thật không lệch (bunh), bỏ việc chỉnh AMCL; trong sim vẫn dùng định vị chuẩn.

**Nhiễu màu đo thật** (`fit_noise.py --color-crops`): gộp theo vật, sai 3/29 (hoà phiếu tính đúng nếu có màu thật) → p_color 0.042 sau shrinkage, trắng → xám 0.2. Baseline luật chạy lại (`results/baselines_v1_noisy_measured`, bản cũ đổi tên `_nocolor`): 88.9 / 50.7 / 61.9 / 91.6. Gần như không đổi.

**Hỏi VLM chỉ khi detector nói ghế/ghế băng** (273/508 crop): đúng loại 76/81 vật so với detector 73/81 (ghế băng → ghế từ 5 xuống 2). Đưa vào mô hình nhiễu (`measured_owlv2_verify`): Qwen + hình học test_phrasing 82.1 → 85.4, test_world 61.9 → 68.8. Lưu ý: fit và chấm trên cùng 3 layout, nên lạc quan; đang thu ảnh 6 layout test_world mới để kiểm tra độc lập.

**Mô hình cảm biến theo từng khung hình** (`scripts/fit_view_model.py` → `hsgvla/view_model.json`, 688 lượt nhìn vật trong 249 ảnh): P(phát hiện) ≈ 0.72–0.79, không phụ thuộc rõ vào khoảng cách đến 8 m; thùng rác ×0.35, bảng tin ×0.5. Trên một khung, ghế băng bị gọi là ghế 41%, tủ là thùng rác 37%, thùng rác là ghế 83% (ít mẫu). Gộp nhiều khung mới ra con số 10% ở tầng bản đồ.

**Scene graph xác suất** (`hsgvla/belief.py`): posterior loại vật theo Bayes trên các khung, lấy mẫu scene graph rồi chạy đúng hình học của luật để ra phân bố đáp án. Lượt dò bản đồ mô phỏng = 80 khung từ vị trí/hướng ngẫu nhiên (khớp gần với số đo: sót 6.8–11%, sai loại 8%).

**E1** (`scripts/run_e1_uncertainty.py`, `results/e1/M80`, chương trình gold để tách riêng perception): AUROC của P(đáp án MAP) dự đoán đúng/sai: val 0.91, test_layout 0.86, test_phrasing 0.89, test_world 0.71, test_combo 0.88, toàn bộ 0.86 (entropy: 0.87). Giữ 70% lệnh tự tin nhất thì đúng 95% (so với 84% khi giữ hết). Mốc M1 (≥ 0.75 trên val) đạt. test_world yếu hơn vì lỗi chính là thùng rác bị sót hẳn, mà vật không có trong đồ thị thì không tạo ra bất định.

**Môi trường trừu tượng** (`hsgvla/active_env.py`, `scripts/run_active.py`): hành động PAN×5 (−90…90°), GOTO1, GOTO2, VERIFY, FINISH; chi phí PAN 3.5 s, VERIFY 1.3 s, GOTO 3 s + 1.25×khoảng cách/0.3 m/s. 37 đặc trưng, không ID, không toạ độ tuyệt đối. Oracle = nhìn trước 1 bước có biết đáp án, rollout tiếp bằng luật ngưỡng (không cho GOTO2 để không "ăn gian").

test_world, 80 lệnh đầu:

| policy | thành công | thời gian/lệnh | số lần quay |
|---|---|---|---|
| không quay (phase 0) | 48.7% | 60.2 s | 0 |
| quét hết 5 góc | 55.0% | 79.3 s | 5.5 |
| luật ngưỡng τ=0.9 | 51.2% | 63.3 s | 0.6 |
| oracle (thầy cho BC) | 57.5% | 62.8 s | 0.6 |

val 60 lệnh: không quay 86.7%, luật 90%, oracle chỉ nhìn 91.7%. Khoảng trống nhỏ trên val vì lỗi còn lại chủ yếu là vật bị gán nhãn sai ở xa, không nhìn lại được từ chỗ đứng.

Lỗi gỡ được trong lúc làm: dùng `hash()` của Python làm seed khiến mỗi lần chạy ra episode khác (PYTHONHASHSEED); đã đổi sang crc32.

## 2026-12-12 (chiều): sửa lỗi thùng rác, câu hỏi VLM mới, tầng vùng, kết quả policy

**Lỗi ground truth thùng rác (quan trọng):** layout ghi trash_bin 0.45×0.45×0.75 m, mesh thật (outer.dae, scale 0.0254×0.6) chỉ 0.24×0.24×0.30 m. Box GT cao ~2.5 lần nên mọi box đúng của detector có IoU < 0.3 và thùng rác bị chấm "bỏ sót". Sửa trong `project_gt.py` (MESH_DIMS), chạy lại 9 layout: OWLv2 tìm được 9/9 thùng rác, nhãn đúng 95% trên từng khung. Mọi số "thùng rác bị sót" trước đây là sai. Detector (6 layout fit): sót 3% (chủ yếu bảng tin nhìn xiên), sai loại ~9%, ghế băng → ghế 31% ở tầng bản đồ, 50% trên từng khung (OWLv2 đóng box lên từng ghế ngồi của ghế băng).

Số mới với nhiễu đo: luật test_world 66.8%; Qwen + hình học: 86.1 / 81.1 / 66.8 / 90.5.

**Đổi prompt OWLv2** ("row of connected waiting room seats"…): không cải thiện.
**Đổi câu hỏi VLM** (`scripts/run_vlm_seat.py`, crop cả vật, "single chair or bench?"): ghế 86/86, ghế băng 123/138 (89%), 0.2 s/crop. Đưa vào `view_model.json` (`--seat`), dùng lúc dựng bản đồ (`--map-verify`).

**Tầng vùng** (`hsgvla/hallway_graph.py`): vùng trước cửa (2.5 m) + đoạn hành lang ~9 m + đầu hành lang; ảnh ví dụ `results/figures/`. Môi trường có thêm GOTO_R1/R2 (đi tới vùng rồi xác nhận cục bộ), luật `region`.

**Kết quả môi trường trừu tượng** (`results/active/full_v3_M150`, chương trình gold, lượt dò bản đồ 150 khung để khớp tỷ lệ sót đo thật, có câu hỏi ghế/ghế băng lúc dựng bản đồ), thành công / thời gian mỗi lệnh:

| policy | val | test_layout | test_phrasing | test_world | test_combo | tất cả |
|---|---|---|---|---|---|---|
| không quay | 97.0 / 68 s | 96.4 | 96.8 | 86.6 | 98.5 | 94.6 / 69 s |
| quét hết | 97.7 | 97.1 | 96.8 | 87.2 | 98.5 | 95.0 / 90 s |
| luật ngưỡng 0.9 | 97.3 | 96.4 | 97.1 | 88.4 | 98.5 | 95.2 / 70 s |
| vùng rồi xác nhận | 97.3 | 96.4 | 97.1 | 88.4 | 98.1 | 95.1 / 78 s |

Khi bản đồ đủ dày và nhãn đã sửa, nhìn thêm chỉ còn +0.6 điểm tổng (+1.8 test_world): trần đã gần. BC phẳng trước đó cũng chỉ ngang "không quay".

**Bản đồ cũ (30% đồ đạc bị dời sau khi dựng bản đồ),** test_world 80 lệnh: không quay 50.0%, quét hết 58.8%, luật ngưỡng 51.2%, vùng rồi xác nhận 53.7%. Ở đây nhìn thêm có lợi rõ, và độ bất định hiện tại không biết bản đồ đã cũ, nên đây là chỗ policy học có khoảng trống.
- 07:20Z: bringup_2 sửa xong phía laptop: build lại velodyne/microstrain/astra (bản cũ build trên máy chienle, thiếu libdiagnostic_updater.so); micro-ROS agent phải source ws Desktop (không thì segfault ở GraphManager); ESP32 (bánh + servo) ở ROS_DOMAIN_ID=30 nên toàn bộ stack robot chạy domain 30.

## 2026-12-12 07:50: trọng tâm bài báo mới, đang sinh dữ liệu (chạy tiếp được sau khi khởi động lại)

bunh chọn trọng tâm: **truy xuất theo vùng rồi xác nhận cục bộ, cho hành lang có bản đồ cũ** (đồ đạc bị dời sau khi dựng bản đồ). Policy học giá trị hành động (không bắt buộc BC/PPO).

Đang chạy: `python3 scripts/gen_q_data.py --splits train --workers 5 --out results/q/data_r0.npz` (log `results/q/gen_r0.log`). Mỗi layout xong được lưu vào `results/q/data_r0_parts/<layout>.npz`; nếu laptop khởi động lại, chạy lại đúng lệnh trên, nó bỏ qua layout đã xong. Sau đó: `.venv_det/bin/python scripts/train_q.py results/q/data_r0.npz --out results/q/q_r0.npz`, rồi `python3 scripts/run_active.py --splits test_world --map-verify --mapping-views 150 --stale 0.3 --policies no_look,always_scan,region0.8,q:results/q/q_r0.npz --out results/active/...`.
- 08:40Z: servo + camera + TF xác nhận trên robot thật (135° trái, 45° phải, ảnh khác rõ). Lỗi servo/ESP32 mất kết nối trước đó do pin yếu. OWLv2 trên ảnh thật ở cửa 211: cửa/tủ/bảng tin đúng; thêm drop_parts (bỏ khung ngăn kéo); cửa kính không đặt theo depth (mặc định bỏ door, phòng lấy từ rooms_real.yaml). Quét hành lang để dựng scene graph: bunh hẹn 2026-12-13.
- run_command.py: lệnh → parse luật (hoặc --program từ VLM) → ground_stages → điểm đích cách vật 0.45–0.75 m (phòng: approach pose) → Nav2 + servo nhìn vật + chụp ảnh. Đã thử dry-run trên scene giả trên bản đồ thật (4 lệnh, kế hoạch hợp lý). build_scene_graph thêm vật cửa phòng từ rooms_real.yaml.
- 10:25Z: ESP32 không gửi /zlac_encoder → odom đứng yên. Thêm real/carto_odom.lua (Cartographer chỉ lidar, carto_map→odom→base_footprint, bringup kinematic:=false), record_views --map-frame carto_map, real/align_maps.py (khớp bản đồ carto vào hallway_map, thử tổng hợp sai 1.5 cm/0°), build_scene_graph --align.

## 2026-12-12 17:40: tạm dừng để bunh chạy robot thật

Đã dừng (chạy lại được):
- Sinh dữ liệu v1 (đã xong một phần, lưu trong `results/q/data_r1_parts/`). Chạy lại: `python3 scripts/gen_q_data.py --splits train --workers 5 --stales 0.0,0.3 --out results/q/data_r1.npz >> results/q/gen_r1.log 2>&1 && .venv_det/bin/python scripts/train_q.py results/q/data_r1.npz --out results/q/q_r1.npz > results/q/train_r1.log 2>&1`
- Baseline dời cục bộ 4 m: xong mức 0 và 0.15 (`results/active/full_r4_stale0.0`, `..._stale0.15`); còn 0.3 và 0.5: `python3 scripts/run_active.py --splits val,test_layout,test_phrasing,test_world,test_combo --map-verify --mapping-views 150 --stale <S> --stale-radius 4 --policies no_look,always_scan,thr0.9,region0.8 --out results/active/full_r4_stale<S>`
- Mặc định mới: bằng chứng âm P_MOVED_PRIOR 0.10, P_DET_NEAR 0.60, bán kính kỳ vọng 4 m (test_world 30% dời cục bộ: vùng 76.2%, quét hết 72.5%, không quay 67.5%).
- 11:05Z: servo lại không quay (lệnh tới ESP32, /zlac_encoder có dữ liệu → lỗi nguồn/dây servo). hall1 view_0000..0004 tại (-4.45, 11.55): chỉ view_0002 (90°) đúng, 4 view còn lại ghi vào exclude.txt; build_scene_graph đọc exclude.txt; record_views tự cảnh báo + ghi exclude khi ảnh các góc gần giống nhau. Phát hiện 2 node rf2o chạy trùng.
- Ghi chú 18:40: sau khi mount lại ổ bằng ntfs-3g, symlink python trong `.venv_det/bin` bị hỏng ("unsupported reparse tag"). Gói bên trong vẫn dùng được: thay `.venv_det/bin/python` bằng `PYTHONPATH=.venv_det/lib/python3.10/site-packages /usr/bin/python3.10` (torch 2.5.1, CUDA ok). Chưa sửa venv.
- 11:42Z: scene graph thật hall1: 118 view (loại 18), 43 vật (16 plant, 13 chair, 8 notice_board, 3 cabinet, 1 shelf, 1 trash_bin, 1 bench) + 4 cửa phòng → results/real/hall1/scene_owlv2-base/. Dry-run run_command 4 lệnh đúng vật. Chạy bằng PYTHONPATH=.venv_det/lib/python3.10/site-packages /usr/bin/python3 (symlink venv hỏng sau ntfs-3g).
- 11:58Z: build_scene_graph v2: gộp theo từng loại rồi mới gộp khác loại <0.35 m (bàn tròn không bị nuốt vào ghế), thêm loại elevator (chỉ robot thật), cache raw_boxes.json. hall1: 52 vật (2 table, 1 elevator ở (-10.44,-5.15)). run_command: nhận 'elevator/lift/thang máy'; mở rộng vòng tìm điểm đích tới 1.3 m cho bàn bị ghế vây.
- 12:30Z: real/from_iphone.py (Stray Scanner → views.jsonl trong hệ map): chọn keyframe nét, cắt lát tường từ depth, tự chọn quy ước trục ARKit/OpenCV, khớp vào hallway_map bằng align_maps.align_points. Thử trên dữ liệu tổng hợp (raycast hallway_map, lệch world 35°): yaw đúng 35.1°, lệch ~10 cm dọc hành lang; điểm tường chiếu về map trung vị 0.00 m. Chưa thử dữ liệu Stray thật.

## 2026-12-12 21:35: policy chọn chiến lược (offline RL), tạm dừng vì tắt máy

- v2 (chọn 1 trong 3 chiến lược go/region/scan ở đầu mỗi bước, `scripts/gen_macro_data.py` + `train_q.py`, `results/q/macro_r0_net.npz`): val+test_world 30% dời cục bộ: 76.8% / 79 s; luật vùng 77.6% / 84 s; quét hết 74.8% / 92 s; không quay 72.2% / 71 s; chọn hoàn hảo 81.7% / 75 s (`results/active/macro_r0_stale0.3`).
- v3 (chọn lại khi tới nơi, tối đa 2 lần/bước): dữ liệu xong (11,081 quyết định, `results/q/macro_r1.npz`), đã train (`results/q/macro_r1_net.npz`, val regret 0.011). Đánh giá bị dừng ở 25/652. Chạy lại:
  `python3 scripts/run_active.py --splits val,test_world --map-verify --mapping-views 150 --stale 0.3 --stale-radius 4 --policies no_look,region0.8,macro:results/q/macro_r0_net.npz,macro:results/q/macro_r1_net.npz --out results/active/macro_r1_stale0.3`
- Train dùng `env PYTHONPATH=.venv_det/lib/python3.10/site-packages CUDA_VISIBLE_DEVICES= /usr/bin/python3.10` (venv symlink hỏng sau khi mount lại ổ).
- 14:35Z TRẠNG THÁI CUỐI NGÀY (robot thật):
  Xong: servo/camera/TF xác nhận; run_command.py (dry-run OK); quét hall1 (136 view, exclude 18) → scene graph nháp 52 vật (có elevator, 2 table) — chỉ là bản nháp, có thể lệch; from_iphone.py + align_maps.align_points (thử tổng hợp OK).
  Còn dở: (1) ESP32 không gửi /zlac_encoder → odom bánh xe chết; tạm dùng rf2o (~/ws_nav2, bringup kinematic:=false), xem real/SCAN_STEPS.md. (2) Servo không quay (lệnh tới ESP32) → kiểm tra nguồn/dây/GND servo. (3) Scene graph deploy: chờ bunh quay iPhone 12 Pro Max bằng Stray Scanner, chép zip sang laptop, kèm chỗ bắt đầu → chạy real/from_iphone.py rồi build_scene_graph.py. (4) Goal tolerance (goal_tolerance.py --xy 0.30 --yaw 0.35 --stateful true) + goal_test.py, rồi 15–20 lệnh run_command.py --go.
  Lưu ý môi trường: sau reboot ổ New Volume có thể không tự mount; venv .venv_det symlink hỏng dưới ntfs-3g → dùng PYTHONPATH=.venv_det/lib/python3.10/site-packages /usr/bin/python3.

## 2026-12-12 23:00: kết quả policy học v3 (chọn chiến lược, chọn lại khi tới nơi)

val + test_world, 30% đồ dời trong 4 m (`results/active/macro_r1_stale0.3`, `..._bias_stale0.3`):

| cách | val | test_world | tất cả | thời gian |
|---|---|---|---|---|
| không quay | 80.0 | 65.6 | 72.2 | 71 s |
| luật vùng rồi xác nhận | 81.3 | 74.1 | 77.5 | 84 s |
| quét hết | 82.7 | 68.2 | 74.8 | 92 s |
| policy học v3 (bias 0) | 82.3 | 70.5 | 75.9 | 78.5 s |
| policy học v3, bias nhìn 0.02 (chọn trên val) | 83.7 | 72.2 | 77.5 | 81.5 s |
| chọn hoàn hảo (v2, trần) | 86.3 | 77.8 | 81.7 | 75 s |

Kết luận: policy học bằng luật vùng về tỉ lệ đúng tổng, nhanh hơn ~3 s; thắng trên val (+2.4) nhưng thua trên thế giới chưa thấy (−1.9). Cách học từng hành động nhỏ (v0, v1) thua rõ. Trần còn ~4 điểm.

## 2026-12-13 00:40: vòng kín Gazebo + Nav2 (đợt 1), tạm dừng theo yêu cầu bunh

`scripts/run_closed_loop_active.py`: thế giới Gazebo = layout sau khi dời 30% đồ (đẩy sát tường trong 4 m, giữ hướng, không chắn cửa/lối), scene graph = bản cũ, bản đồ Nav2 chỉ có tường (đồ đạc từ lidar), định vị ground truth. Mọi GOTO chạy Nav2 thật, thời gian = giây mô phỏng; servo/VLM vẫn dùng mô hình (robot sim không có servo).
- Bài học: (1) bản đồ Nav2 vẽ đồ ở chỗ cũ + đồ thật ở chỗ mới chặn kín lối → dùng bản đồ chỉ có tường. (2) layout test_world sinh với bán kính robot 0.37 m, Nav2 cần ~0.45 m: test_world_000 chỉ 1/14 lệnh tới được (`--nav-clearance` bỏ qua lệnh không tới được, có ghi lại).
- test_layout_000, 8 lệnh (`results/closed_loop_active/tl000`): không quay 7/8 (70 s), luật vùng 7/8 (59 s), policy v3 7/8 (88 s; một lần Nav2 timeout 70 s và một lần đi vùng mất 178 s). Lệnh thất bại chung (001) do dừng ở cửa sai phía.
- Thời gian Nav2 thật ≈ 0.72 × ước lượng của mô hình trừu tượng (25 lượt đi thành công) → mô hình thời gian hơi bi quan.
- Ảnh: `scripts/plot_closed_loop_active.py <run> --ids ...`.
- Đã viết sẵn (chưa chạy): ngẫu nhiên hóa dữ liệu train `gen_macro_data.py --dr` (`belief.jitter_vm`), ensemble `macro:a.npz+b.npz@bias`.
Bước tiếp khi bunh cho chạy: `python3 scripts/gen_macro_data.py --splits train --workers 4 --stales 0,0,0,0 --dr --out results/q/macro_dr.npz`, train 5 seed, đánh giá val + test_world (dời 30%).

## 2026-12-13 15:50: policy tổng quát hơn: 4 cách thử, vẫn chưa thắng luật vùng trên thế giới lạ

val + test_world, 30% đồ dời cục bộ 4 m (thành công %; luật vùng cùng lượt: val ~81.7, test_world ~74):
| cách | val | test_world |
|---|---|---|
| v3 (dữ liệu thường) @0.02 | 83.7 | 71.6 |
| + ngẫu nhiên hóa nhiễu/dời đồ/độ dày bản đồ (`--dr`, `belief.jitter_vm`), ensemble 5 | 82.7 | 69.9 |
| + 40 layout train dồn một hành lang (`scripts/build_train_aug.py`, `data/bench_aug`, không đụng hành lang bắc) | 83.7 | 71.6 |
| + common random numbers (cùng seed cho mọi chiến lược) + học advantage (`train_q.py --advantage`) | 84.3 | 71.0 |
| + cổng ensemble: chỉ lệch khỏi luật khi lợi thế trung bình > 2 × độ lệch giữa 5 mạng (`gated:`) | 82.7 | 73.0 |
Kết luận: policy học thắng luật 1–3 điểm ở thế giới đã thấy nhưng thua 1–3 điểm ở thế giới lạ (hành lang bắc, hình học khác). Mọi cách tăng tổng quát hóa đều không đảo được. Đề xuất: luật vùng (dựa trên độ bất định) là phương pháp chính; policy học là phân tích/ablation.
- 09:25Z (13/12): đổi nhãn phòng 212↔213 (backup config/rooms_real.yaml.bak_20261213). Bản quay iPhone Stray aaee361790 (9898 khung, giải nén vào data_iphone/; /home gần đầy nên KHÔNG giải nén vào ~/Downloads). from_iphone: K lấy từ cột fx,fy,cx,cy trong odometry.csv; quy ước trục = opencv; khớp toàn cục lệch cánh bắc ~4 m → khớp từng đoạn 10 m (--seg-m 10 --span-m 4 --span-deg 15) → results/real/iphone1_b (393 view), khung đầu (-5.92,13.02,-2°) = trước cửa 211 nhìn ra, đúng với bunh. Đang chạy build_scene_graph.
- 09:40Z: from_iphone: stretch có overlap < 0.6×trung vị dùng khớp của stretch bên cạnh → hết vệt chéo cánh bắc; bản dùng chính: results/real/iphone1_c (iphone1_b giữ để lấy cache OWLv2). Sửa hallway_map.pgm ở hốc phòng 213 theo tường iPhone (bỏ nét khép y≈2.8, mở hốc tới y≈5.9, viền vùng chưa biết thành tường); backup t2_real/hallway_map.pgm.bak_20261213. Chờ bunh: vị trí cửa thật 213 để dời door/approach trong rooms_real.yaml.
- 09:32Z: scene graph iPhone xong: results/real/iphone1_c/scene_owlv2-base (108 vật, --corridor-only, dùng cache OWLv2 từ iphone1_b). Plan-only OK cho room 213, trash bin near 211, elevator. Thang máy iPhone (-2.88,-1.63) khác hall1 (-10.44,-5.15): chờ bunh xác nhận; chờ vị trí cửa thật phòng 213.
- 09:45Z: build_scene_graph thêm --dedup-extra, --snap-clear, fixes.yaml (drop_categories/relabel/drop). iphone1_c chạy: --corridor-only --dedup-extra 0.6 --snap-clear 0.25 → 78 vật; 2 thang máy (-10.50,-6.30),(-10.47,-4.83); bỏ notice_board. rooms_real.yaml: cửa 213 → (-15.6,5.9), approach (-15.6,5.1,1.571) theo bunh (góc trong cùng hốc).
- 09:50Z: bunh: vật đúng phải nằm trên ô đen (SLAM đã đánh dấu vật cản); bàn/ghế có thể xê dịch. Bỏ --snap-clear; thêm --attach-occ R (kéo vật về ô đen gần nhất, bỏ nếu không có trong R; --movable table chair giữ nguyên). Lệnh hiện tại: --corridor-only --dedup-extra 0.6 --attach-occ 0.5 → 68 vật (13 bị bỏ).
- 09:58Z: thêm --keep-unattached (giữ vật không có ô đen gần, gắn cờ no_map_obstacle) theo bunh; objects.json có best_view/best_box; ảnh 13 vật: results/real/iphone1_c/unattached_13.jpg. fixes.yaml bỏ máy lạnh (-2.24,2.68) và cây ngoài cửa sổ (-7.11,12.07). Hiện 79 vật. Đầu cánh bắc y>16.4 nằm ngoài mép hallway_map. Chờ bunh quay lại bằng iPhone: đầu cánh bắc, cuối cánh nam (-16,-12), ngã ba (-5,-1.5).
- 10:00Z: theo bunh xoá 4 vật đầu cánh bắc vượt mép bản đồ (fixes.yaml) → 75 vật. Quét lại chỉ còn: cuối cánh nam, ngã ba (-5,-1.5).
- 10:02Z: bunh đổi ý: khôi phục 4 vật đầu cánh bắc (bỏ khỏi fixes.yaml) → 79 vật. bunh sẽ quét thêm 2 bản iPhone.
- 10:55Z: nhận băng ghế bằng kích thước: w_m = bề rộng khung × depth / fx; chair detection có w_m > --bench-width 0.65 → bench (trước khi cụm). Ghế inox 1 chỗ đo 0.7-0.95 m, ghế đơn thật 0.45-0.55. fixes.yaml: bench (-16.33,-6.93) quanh bàn tròn → chair. Hiện 75 vật: 10 bench, 8 chair. bunh sẽ gửi bản quét mới: dựng scene graph RIÊNG, chưa ghép.
- 11:20Z: bản quét 2 (data_iphone/302083d8e3/302083d8e3, 10112 khung, 193 keyframe). from_iphone thêm --start x,y,yaw (điểm đứng đầu → hint) và --hint-span-deg. Khớp chưa đúng: chặng thẳng 18 m bị đặt xuyên qua ngã ba xuống vùng không có trên bản đồ, chặng 14 m sang sảnh tây (bunh nói đi tới 210). Đang hỏi bunh lộ trình.
- 11:35Z: bản quét 2 → results/real/iphone2m (ghép 125 view từ iphone2 [khớp chung, hint 3.23,1.21,21] + 68 view từ iphone2_b [--range-m 75,200, --start -5,-1,0]). Lộ trình thật: gần 210 → tây tới sảnh → ngã ba → lên cánh bắc tới 211. fixes: bỏ notice_board + elevator. Lọc ngoài hành lang giờ áp dụng cả vật không gắn ô đen, trừ vật ngoài mép bản đồ. 42 vật; iphone1_c thành 74 vật. Hỏi bunh: tủ/ghế giữa cánh bắc có thật không.
- 12:05Z: bunh bỏ bản quét 2, chỉ sửa bản 1. fixes.yaml bỏ chair_37(-16.53,6.47) sau song, chair_39(-16.36,4.14), chair_40(-5.43,-1.98), bench_09(1.83,-2.18). merge_large: chair (w_m median >= 0.6) cạnh bench trong 1.4 m → gộp vào bench. iphone1_c: 65 vật; 18 không trên ô đen (9 bàn ghế + 9 khác); 6 cặp khác nhãn < 0.45 m. Đề xuất: gộp khác nhãn < 0.35 m giữ nhãn nhiều khung; chờ bunh.
- 12:12Z: duyệt bằng mắt 65 vật (ảnh crop best view). Bản gốc giữ: results/real/iphone1_c (65 vật). Bản duyệt: results/real/iphone1_v (46 vật) với fixes.yaml có ghi chú từng dòng: 19 xoá (5 nhân đôi, 8 xuyên song/cửa sổ, 6 nhận nhầm) + 1 đổi nhãn. Lệnh build: --corridor-only --dedup-extra 0.6 --attach-occ 0.5 --keep-unattached.
- 12:22Z: bỏ 5 chậu cây nhỏ (trên quầy/bậu/gờ) khỏi iphone1_v theo bunh → 41 vật (12 cây). Chiều cao từ depth (height_m) không tin được vì khung chỉ trùm lá/chậu; phân loại bằng mắt. Backup fixes.yaml.bak_before_small_plants.
- 12:55Z: build_scene_graph: objects.json lưu dets (view, cat, score, box) của mỗi vật; fixes.yaml có drop_detections {view, category[, x, y]}. iphone1_v: bỏ view_0343 (cột) khỏi bench_10 → 8 khung. Vẫn 41 vật.
- 13:00Z: fixes.yaml có keep_position (không gắn ô đen). bench_10 bị kéo 0.4 m vào cột → giữ vị trí iPhone (0.625,-1.469). 41 vật.
- 13:03Z: xoá cabinet (7.08,0.58) = tấm ốp cửa kính phòng 210 (bunh hỏi). iphone1_v: 40 vật.
- 13:03Z: bunh: 7 vật bị kéo vào tường (plant_27, bench_09/00/07, shelf_36/35, trash_bin_37) → keep_position (vị trí iPhone). Backup fixes.yaml.bak_before_keep7. 40 vật.
- 13:10Z: bunh: bỏ plant(2) (-15.2,1.0), trùng plant(16). 39 vật.
- 13:11Z: bunh: bỏ trash_bin_39 (-6.4,12.2). 38 vật.
- 13:18Z: fixes.yaml có move {near,radius,category,to}; dets lưu xy/depth/w_m. 2 bench trước 211: (-2.6,11.45),(-2.75,13.35) (depth qua khung ghế mảnh đẩy bench thứ 2 ra y=15). 38 vật.
- 13:22Z: shelf(-17.2,-6.4) → cabinet (bunh). 38 vật.
- 13:30Z: hallway_map.pgm hốc 213 vẽ lại kiểu lidar (điểm iPhone 0.15-0.5 m, ray-cast, tường 1 ô, top y=5.9). Backup hallway_map.pgm.bak_before_lidar213. Script real/map_lidar_patch_*.py. 38 vật.
- 13:40Z: build_scene_graph: yaw vật cố định = hướng tường gần nhất (PCA ô đen 1 m). Places trên map thật: 28 (4 door + 24 seg), door_213 có lại. results/real/iphone1_v/places_map.png, places.json.
- 13:55Z: real/topo_places.py: places theo hình dạng hành lang (skeleton Zhang-Suen, prune nhánh <3 m, junction r 2.5 m, door r 2.5 m, đoạn <4 m2 gộp). 12 place: 4 door, 2 junction, 4 segment, 2 end. results/real/iphone1_v/places_topo.png/json. hsgvla/hallway_graph.py (sim) không đổi.
- 13:46Z: hallway_map: xoá vết người cuối cánh đông (unknown 11 ô @12.0,-0.9 + 3 ô @13.3,-0.2 → free). Backup .bak_before_eastperson. Ảnh place bỏ chữ (end).
- 13:49Z: xoá 1 ô unknown @ (7.88,-0.92) trong door_210 (backup .bak_before_210speck). build_places.py vẽ vật có nhãn; places_topo.png (có đường trục) + places_topo_noline.png (--no-line).

## 2026-12-14 04:50: đêm trên vast
- Gazebo + Nav2 trên bản đồ thật, 4 world (cảnh gốc + real_test_000..002), 10 lệnh/world, 30% đồ dời: policy v3 23/40 (88 s), luật vùng 21/40 (89 s). Thấp hơn mô phỏng rút gọn nhiều: cần xem log Nav2.
- Lệnh nhiều bước: thêm 900 lệnh 2–3 bước (`scripts/build_real_longcmds.py`, split real_*_ms). Mục tiêu "thành công cả lệnh" (`gen_macro_data.py --to-end`) + đầu vào n_left/next_kind_object → `results/q/macro_long_s{0,1,2}.npz` (trên vast; kết quả ở `vast_results/active/long_*`).
  real_test+ms, 30%: region 84.3/62.8/52.8 (1/2/3 bước), v3 86.8/72.9/55.6, long_s0 87.9/72.2/56.9. 15%: v3 90.7/81.6/69.4, long ens@0.02 90.7/82.6/73.6. 50%: v3 85.0/62.5/48.6, long_s0 84.3/63.5/54.2.
  → v3 đã hơn luật vùng ~10 điểm ở lệnh 2 bước; bản "long" chỉ nhích thêm 0–5 điểm ở 3 bước (n=72, trong nhiễu), không tụt 1 bước. Sim val/test_world 30%: long ens@0.02 84.0/71.3 ≈ v3 83.7/71.9.
- 06:20 lượt 2 (vast): r2a = dữ liệu "cả lệnh" + học phần chênh lệch, 5 seed (`vast_results/results/q/macro_longadv_s*.npz`); r2bx = thêm 1 lượt dữ liệu real (k6, seed1), 5 seed (`macro_long2x_s*.npz`). real_test+ms 30%: r2a@0.02 86.4/75.0/56.9 (1/2/3 bước) so với v3 86.6/72.4/56.2, luật vùng 84.5/63.0/54.2; 15%: r2a@0.02 90.4/83.0/65.3, v3 90.7/81.4/68.1; 50%: 85.7/64.9/51.4 vs v3 84.8/62.8/48.6. Sim 30%: r2a@0.02 val 83.7, test_world 73.6 (v3 72.2, luật 73.9). Kết luận: mọi biến thể ≈ v3 ±3 điểm (trong nhiễu); tốt nhất về tổng thể là r2a@0.02 (nhỉnh 1–2 điểm ở lệnh 2 bước, ngang luật vùng ở test_world). Vast đã Stop 06:20 sau khi chép về `vast_results/`.
- 2026-12-14 13:00 máy vast mới (Oman, instance 65757855): cài theo vast_env/setup_new_vast.sh (thêm: numpy<1.25 trong venv, symlink /home/binh/Downloads cho URDF, bỏ virtualgl apt). Bug Gazebo: write_real_world đặt băng ghế xoay 90° và chậu cây 1.3 m → fit_footprint(). Gazebo trên máy mới: đồng hồ mô phỏng gần như đứng (đang gỡ lỗi).
  Bản sửa "re-approach" (vật thấy ở chỗ khác → đi tới chỗ mới): r2a 1/2/3 bước 15%: 90.4/83.0/69.4 (trước 90.5/82.5/67.4), 30%: 86.8/75.7/56.9 (86.2/74.1/56.2), 50%: 86.1/66.0/52.8 (85.0/63.9/51.4).
  Deploy robot thật: scripts/vlm_server.py + vlm_serve_forever.sh (vast, cổng 8080 qua ssh -L), real/run_vla.py (dự phòng), real/run_policy_real.py (policy học trên robot, RealEnv), real/DEPLOY_VLA.md. RTT parse ~5 s, verify 2.3 s. VLM Qwen3-VL-4B 3090Ti: verify 0.14 s, parse 2.5 s khi máy rảnh.
  DAgger (gen_macro_data --follow, lock/helper) đang chạy: 3 chuỗi × 2 vòng.
- 2026-12-14 17:10 Chạy thử robot thật (domain 30; bringup kinematic:=false + rf2o + chạy riêng differential_kinematics_node vì ESP32 chỉ nghe /wheel_rpm):
  dự phòng run_vla "Go to the table, then move to a chair." từ phòng 211: thành công, ~70 s, bàn đã bị dời nên góc nhìn đầu trượt, góc 34° thấy (runs/20261214_165253_vla).
  policy học run_policy_real "Go to the bench near room 212." từ 211: thành công 80 s, region→region→scan, real_bench_08 (runs/20261214_170839_policy). Q quyết định đầu trùng khít chạy khô → bảng trạng thái khớp sim. Chênh Q 0.01–0.03 là bình thường (train: trung vị chênh top-2 = 0).
  DAgger vòng 1 (đo sớm 30%): 87.9/75.3/59.7, chung 79.1 (2a 78.4).
- 2026-12-14 17:50 Vật bị dời trên robot: scripts/vlm_server.py thêm /locate (khung bao Qwen3-VL, toạ độ 0–1000) và /classify (trắc nghiệm trên ảnh cắt); real/run_policy_real.py: khung bao + độ sâu Astra + TF → điểm bản đồ (≤6 m), lệch >1.2 m và <4 m → dời vị trí trong bảng trạng thái, đứng ở vật đó thì đi tới chỗ mới; tìm khi tới nơi (5 góc); chốt an toàn chỉ sang ứng viên cùng loại, không có thì "not found". Lần chạy 17h33 chốt sai ở tủ gỗ đặt cây (VLM gọi là table) → lý do thêm /classify (loại được tủ gỗ, kệ sắt; giữ bàn thật). Đo trên hall1: toạ độ vật không dời lệch 0.2–1.6 m; VLM khoanh nhầm nhiều.
  DAgger s1 vòng 2 chết 16h55 (IndexError trong completion rule) → gen_macro_data bỏ qua lượt lỗi; scripts/dagger_s1_fix.sh chạy nốt + train + đo vòng 2 (touch DAGGER_I2_DONE).
- 2026-12-14 19:20 DAgger xong 2 vòng (real_test+ms, chung 15/30/50 %; sim 30 %): 2a 84.7/78.4/73.3, 77.8 · vòng 1 85.3/79.2/73.0, 79.0 · vòng 2 84.7/78.6/73.8, 77.9. Chênh < 1 điểm (mức nhiễu). Mặc định deploy = DAgger vòng 1 (results/q_dagger/dagger_s{0,1,2}_i1_net.npz), `--policy 2a` vẫn dùng được.
- 2026-12-14 21:00 Servo camera chỉ tới 45/90/135° (bunh). Bản dự phòng (real/run_policy_real.py mặc định, đóng băng deploy_backup_20261214/): mọi lần nhìn làm tròn về 3 góc; tìm khi tới nơi = 3 góc + xoay thân ±90° (Nav2, `--no-turn` để tắt); chốt an toàn không quay lại ứng viên đã loại. `--region-scan` (dừng ở điểm đứng của vùng rồi quét) có trong code nhưng bị thay bằng hướng học.
  v2 (bunh): giữ 3 lựa chọn, HSG_SERVO3=1 → pan ±90 bị che, "scan" = pol_scan3 (quét 3 góc tại chỗ, cả khi tới nơi không thấy, rồi GOTO1). Quy tắc luôn-scan3 81% vs luật vùng 78% (real_test+ms 80 lệnh, 30%). scripts/servo3_pipeline.sh trên vast (warm start DAgger vòng 1 qua train_q --init, 2 vòng DAgger 3 seed + sim, đo vs dagger_i1 cùng luật 3 góc, rồi tự `vastai stop`). Kết quả: results/active/servo3_i{1,2}_*, mạng results/q/servo3_s*_i2_net.npz → kéo về results/q_servo3/. Robot: `--policy v2`. VLM tự bật qua /etc/supervisor/conf.d/hsg_vlm.conf.
- 2026-12-15 05:50 servo3 (v2) xong, vast tự Stop 05:17 (bunh Start lại 05:44, cùng IP/cổng, VLM tự bật qua supervisor OK). real_test+ms, luật 3 góc, chung (1/2/3 bước): 15% v2_i2 85.8 vs dự phòng (DAgger vòng 1) 84.7, luật vùng 77.2; 30% 79.1 vs 77.7 vs 72.5; 50% 74.2 vs 70.5 vs 66.4; sim 30% 79.6 vs 77.1 vs 76.2; v2 nhanh hơn 4–6 s/lệnh. i1 ≈ i2. Robot `--policy v2` dùng results/q_servo3/servo3_s*_i2_net.npz; kỹ năng tìm khi tới nơi giữ bật (chạy khô: v2 chọn region rồi chốt khi bàn dời sang ngang).

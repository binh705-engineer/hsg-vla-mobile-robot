# 08_HSG_VLA: hierarchical scene-graph VLA

Bản cài đặt kiến trúc mới theo tài liệu thiết kế ("Tổng quan kiến trúc VLA cho robot skid-steer"). Hiện ở **giai đoạn 0**: benchmark và baseline, chưa train gì.

Thư mục này chỉ *đọc* từ `/home/binh/Downloads/skid_robot_v2` (world, map, mesh) và không sửa code cũ U59/R2.

## Cấu trúc

| Đường dẫn | Nội dung |
|---|---|
| `hsgvla/ontology.py` | Loại vật, màu, từ EN/VI cho từng loại |
| `hsgvla/scene.py` | Đọc vật từ world (pose lấy từ khối `<state>`), kiểu dữ liệu Scene/Obj/Room |
| `hsgvla/occupancy.py` | Map Nav2, map không nội thất dựng từ mesh tường, vùng hành lang (east/junction/north/west) |
| `hsgvla/relations.py` | Quan hệ hình học: near, far, left_of, right_of, near_room; có vùng mơ hồ bị loại |
| `hsgvla/layouts.py` | Sinh biến thể layout từ world hành lang duy nhất |
| `hsgvla/instructions.py` | Sinh câu lệnh EN/VI theo 5 level, đáp án tính từ hình học |
| `hsgvla/baselines.py` | Parser từ khoá và các baseline |
| `hsgvla/perception_noise.py` | Mô hình nhiễu nhận thức cho track "noisy" (tham số là giả định) |
| `config/rooms_sim.yaml` | Landmark phòng của world sim (101, 102) |
| `config/rooms_real.yaml` | Chưa có: cần bunh chọn map thật và đánh dấu cửa |
| `scripts/` | build_bench, run_baselines, make_rooms_sim, annotate_rooms, render_layout, write_world_variant |
| `data/bench_v0/` | layouts.jsonl, instructions.jsonl, manifest.json (có SHA256) |
| `results/` | Kết quả baseline |

## Chạy lại

```bash
python3 scripts/make_rooms_sim.py
python3 scripts/build_bench.py --workers 4          # khoảng 5 phút trên laptop
python3 scripts/run_baselines.py --track oracle
python3 scripts/run_baselines.py --track noisy --out results/baselines_v0_noisy
python3 -m pytest -p no:anyio tests -q
```

## Benchmark v0

- **Layout**: đổi vị trí và hướng nội thất (sát tường, hoặc ghế quây quanh bàn), bỏ ngẫu nhiên một số vật, đổi màu ghế (đỏ/vàng/trắng có sẵn asset), thêm 2–4 cửa phòng trên tường thẳng, đánh số phòng lại. Mỗi layout được kiểm tra robot (bán kính 0,37 m) đi được tới mọi vùng và tới gần mọi vật.
- **Câu lệnh**: L1 loại vật, L2 màu, L3 quan hệ (vật mốc hoặc phòng), L4 chuỗi 2–3 bước, L5 đi tới phòng. Câu mơ hồ (một ứng viên nằm trong vùng ngưỡng) bị loại. Màu và quan hệ phải thu hẹp tập ứng viên.
- **Split**: train, val, và 4 split test báo riêng: `test_layout` (layout mới), `test_phrasing` (mẫu câu và danh từ giữ kín), `test_world` (hành lang phía bắc không bao giờ có nội thất ở train, số phòng 2xx; proxy cho world mới), `test_combo` (ghế đỏ, cửa nâu chưa từng được hỏi ở train).
- **Hai track**: `oracle` dùng scene graph đúng; `noisy` dùng scene graph có nhiễu mô phỏng (bỏ sót 15%, nhầm loại 5%, nhầm màu 10%, lệch vị trí σ 0,15 m).

## Giới hạn đã biết

- Chỉ có một world. `test_world` là vùng giữ kín trong cùng world, không phải toà nhà khác. Phép thử world mới thật là hành lang trường.
- Kích thước thùng rác và thùng tái chế là ước lượng (mesh collision, world không có box).
- Track noisy dùng tham số giả định; cần chạy detector trong Gazebo để hiệu chỉnh (giai đoạn 0b).
- Chưa đo: MobileCLIP cosine thật, U59 frozen, R2 D1 frozen (cần ảnh render), và closed-loop Nav2. `scripts/write_world_variant.py` đã sinh được file world cho từng layout để chạy closed-loop.

#!/usr/bin/env python3
"""Snap the scene graph's objects onto a new SLAM map's obstacles (bunh's rule: a real object sits on black cells),
after real/align_new_map.py has aligned that map.

  python3 real/snap_to_map.py /path/new_map.yaml [--reach 0.5]

Each object is mapped into the new map, pulled onto the nearest occupied cell within --reach, and mapped back to the
hallway frame (the planner's frame). Left as they are: doors, movable things (table, chair), the fixes.yaml
keep_position objects (bunh kept their iPhone position), and objects with no obstacle within reach (reported).
Writes results/real/maps/<map>/scene_graph_snapped.json (hallway frame, what run_policy_real.py / the GUI use with
that map), scene_graph_snapped_newframe.json (new-map frame, reference) and snap.png (grey = before, colour = after).
"""
import argparse, json, math, sys
from pathlib import Path
import numpy as np, yaml
from scipy import ndimage
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
from hsgvla.occupancy import OccMap  # noqa: E402
from mapxf import MapXF  # noqa: E402
SD = ROOT / "results/real/iphone1_v"
MOVABLE = {"table", "chair", "door"}

ap = argparse.ArgumentParser()
ap.add_argument("new_yaml"); ap.add_argument("--reach", type=float, default=0.5)
a = ap.parse_args()
new = Path(a.new_yaml).resolve(); out = ROOT / "results/real/maps" / new.stem
X = MapXF(out / "align.json"); m = OccMap(str(new))
_, near = ndimage.distance_transform_edt(~m.occ, return_indices=True)
fixes = yaml.safe_load((SD / "fixes.yaml").read_text()) or {}
keep = fixes.get("keep_position", []) + [{"near": f["to"], "radius": 0.05} for f in fixes.get("move", [])]
sg = json.loads((SD / "scene_owlv2-base/scene_graph.json").read_text())
nf = json.loads(json.dumps(sg))  # rooms in nf stay in hallway frame (reference only)
rep, moved = [], []
for o, o2 in zip(sg["objects"], nf["objects"]):
    x, y, yaw = X.h2a(o["x"], o["y"], o["yaw"])
    why = None
    if o["category"] in MOVABLE:
        why = "movable/door"
    elif any(math.hypot(o["x"] - f["near"][0], o["y"] - f["near"][1]) <= max(f.get("radius", 0.5), 0.05) for f in keep):
        why = "keep_position (bunh)"
    else:
        r, c = m.to_cell(x, y)
        if not (0 <= r < m.h and 0 <= c < m.w):
            why = "outside map"
        else:
            r2, c2 = near[:, r, c]
            d = math.hypot(r2 - r, c2 - c) * m.res
            if d > a.reach:
                why = f"no obstacle within {a.reach} m (nearest {d:.2f} m)"
            elif d > 0:
                x2, y2 = m.to_world(int(r2), int(c2))
                moved.append((o["id"], round(d, 2)))
                hx, hy, _ = X.a2h(x2, y2)
                o["x"], o["y"] = round(hx, 3), round(hy, 3)
                x, y = x2, y2
    o2["x"], o2["y"], o2["yaw"] = round(x, 3), round(y, 3), round(math.remainder(yaw, math.tau), 4)
    if why:
        rep.append((o["id"], why))
# hand fixes (results/real/maps/<map>/manual.yaml), new-map frame
man = yaml.safe_load((out / "manual.yaml").read_text()) if (out / "manual.yaml").exists() else {}
byid = {o["id"]: (o, o2) for o, o2 in zip(sg["objects"], nf["objects"])}
def _set(i, x, y):
    o, o2 = byid[i]
    o2["x"], o2["y"] = round(x, 3), round(y, 3)
    hx, hy, _ = X.a2h(x, y)
    o["x"], o["y"] = round(hx, 3), round(hy, 3)
drop = set(man.get("drop") or [])
if drop:
    sg["objects"] = [o for o in sg["objects"] if o["id"] not in drop]
    nf["objects"] = [o for o in nf["objects"] if o["id"] not in drop]
    for i in drop:
        byid.pop(i, None)
    print(f"  dropped by hand: {sorted(drop)}")
for i, (x, y) in (man.get("place") or {}).items():
    _set(i, x, y); print(f"  hand placed: {i}")
for sh in man.get("shift") or []:
    dx, dy = sh["d"]
    for i in [i for i in sh.get("ids", []) if i in byid]:
        _set(i, byid[i][1]["x"] + dx, byid[i][1]["y"] + dy)
    for r, r2 in zip(sg["rooms"], nf["rooms"]):
        if r["number"] in sh.get("rooms", []):
            ax, ay, ayaw = X.h2a(*r["approach"]); dxa, dya, _ = X.h2a(*r["door_xy"])
            r["approach"] = [round(v, 3) for v in X.a2h(ax + dx, ay + dy, ayaw)]
            r["door_xy"] = [round(v, 3) for v in X.a2h(dxa + dx, dya + dy)[:2]]
    print(f"  hand shifted by {dx:+.2f},{dy:+.2f} m: {len(sh.get('ids', []))} objects, rooms {sh.get('rooms', [])}")
sg["meta"]["snapped_to"] = f"{new.name} (real/snap_to_map.py, reach {a.reach} m)"
nf["meta"]["frame"] = f"{new.name} frame"
(out / "scene_graph_snapped.json").write_text(json.dumps(sg, indent=1))
(out / "scene_graph_snapped_newframe.json").write_text(json.dumps(nf, indent=1))
print(f"moved {len(moved)} objects onto obstacles (median {np.median([d for _, d in moved]) if moved else 0:.2f} m, max {max([d for _, d in moved], default=0):.2f} m)")
for i, w in rep:
    print(f"  not moved: {i}: {w}")
# picture
from PIL import Image, ImageDraw
raw = np.asarray(Image.open(new.parent / yaml.safe_load(new.read_text())["image"]))
im = Image.fromarray(raw).convert("RGB").resize((m.w * 2, m.h * 2), Image.NEAREST); dr = ImageDraw.Draw(im)
old = {o["id"]: X.h2a(o["x"], o["y"]) for o in json.loads((SD / "scene_owlv2-base/scene_graph.json").read_text())["objects"]}
COL = dict(bench=(230, 140, 0), plant=(0, 160, 0), cabinet=(140, 80, 20), trash_bin=(80, 80, 80), shelf=(150, 50, 200),
           chair=(220, 30, 30), table=(30, 90, 230), elevator=(255, 110, 0), door=(0, 0, 255))
for o in nf["objects"]:
    r0, c0 = m.to_cell(*old[o["id"]][:2]); r1, c1 = m.to_cell(o["x"], o["y"])
    dr.line((c0 * 2, r0 * 2, c1 * 2, r1 * 2), fill=(160, 160, 160), width=2)
    dr.ellipse((c0 * 2 - 3, r0 * 2 - 3, c0 * 2 + 3, r0 * 2 + 3), outline=(150, 150, 150))
    col = COL.get(o["category"], (0, 0, 0))
    dr.ellipse((c1 * 2 - 5, r1 * 2 - 5, c1 * 2 + 5, r1 * 2 + 5), fill=col)
    dr.text((c1 * 2 + 7, r1 * 2 - 6), o["id"].replace("real_", "").replace("room_", ""), fill=col)
im.save(out / "snap.png"); print(out / "snap.png")
# final picture: objects only (no old positions / grey lines), doors' stand points as triangles
im = Image.fromarray(raw).convert("RGB").resize((m.w * 2, m.h * 2), Image.NEAREST); dr = ImageDraw.Draw(im)
for o in nf["objects"]:
    r1, c1 = m.to_cell(o["x"], o["y"]); col = COL.get(o["category"], (0, 0, 0))
    dr.ellipse((c1 * 2 - 5, r1 * 2 - 5, c1 * 2 + 5, r1 * 2 + 5), fill=col)
    dr.text((c1 * 2 + 7, r1 * 2 - 6), o["id"].replace("real_", "").replace("room_", ""), fill=col)
for r in sg["rooms"]:
    ax, ay, _ = X.h2a(*r["approach"]); r1, c1 = m.to_cell(ax, ay)
    dr.polygon([(c1 * 2, r1 * 2 - 7), (c1 * 2 - 6, r1 * 2 + 5), (c1 * 2 + 6, r1 * 2 + 5)], fill=(0, 0, 255))
im.save(out / "scene_final.png"); print(out / "scene_final.png")

#!/usr/bin/env python3
"""Pose of the hallway map (t2_real, scene-graph frame) in the older A10_t2 map, piecewise (bunh 2026-12-15).

The two SLAM maps do not agree rigidly: one transform puts the main corridor and the east lobby on A10's walls but
leaves the north branch several metres off. So the hallway map is split into the branch (box BRANCH) and the rest,
each aligned on its own (search seeded by the whole-map result). Prints both poses, the wall residuals, writes an
overlay and results/real/a10/align.json for scripts/... (real/to_a10.py).
"""
import json, math, sys
from pathlib import Path
import numpy as np
from scipy import ndimage
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
from hsgvla.occupancy import OccMap
from align_maps import align_points, occ_points
M = "/home/binh/Downloads/skid_robot_v2/src/mapping/map/"
BRANCH = (-7.5, -2.5, 2.0, 99.0)       # x0, x1, y0, y1 in the hallway map: the north branch (rooms 211-213 side)
HINT = (7.509, -0.226, -177.3)

def resid(ref, pts, tx, ty, yaw):
    d = ndimage.distance_transform_edt(~ref.occ) * ref.res
    R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    q = pts @ R.T + (tx, ty)
    out = []
    for x, y in q:
        r, c = ref.to_cell(x, y)
        out.append(d[r, c] if 0 <= r < ref.h and 0 <= c < ref.w else np.nan)
    out = np.array(out)
    return float(np.nanmedian(out)), float(np.nanmean(out < 0.15)), q

ref = OccMap(M + "A10_t2/map_A10_t2.yaml")
pts = occ_points(OccMap(M + "t2_real/hallway_map.yaml"))
inb = (pts[:, 0] > BRANCH[0]) & (pts[:, 0] < BRANCH[1]) & (pts[:, 1] > BRANCH[2]) & (pts[:, 1] < BRANCH[3])
res = {}
for name, P, span_m, span_deg in [("main", pts[~inb], 2.0, 5.0), ("branch", pts[inb], 8.0, 10.0)]:
    tx, ty, yaw, s = align_points(ref, P, HINT, span_m, span_deg)
    med, frac, q = resid(ref, P, tx, ty, yaw)
    res[name] = dict(tx=tx, ty=ty, yaw=yaw, score=s, median_m=med, within_15cm=frac, q=q)
    print(f"{name}: x {tx:.3f} y {ty:.3f} yaw {math.degrees(yaw):.2f} deg  score {s:.2f}  wall residual median {med:.3f} m, {100*frac:.0f}% within 0.15 m  (n={len(P)})")
from PIL import Image
img = np.full((ref.h, ref.w, 3), 255, np.uint8); img[ref.occ] = (0, 0, 0)
for name, col in [("main", (230, 0, 0)), ("branch", (0, 120, 255))]:
    for x, y in res[name]["q"]:
        r, c = ref.to_cell(x, y)
        if 0 <= r < ref.h and 0 <= c < ref.w: img[r, c] = col
out = HERE.parent / "results/real/a10"; out.mkdir(parents=True, exist_ok=True)
Image.fromarray(img).resize((ref.w * 2, ref.h * 2), Image.NEAREST).save(out / "align_overlay.png")
json.dump(dict(branch_box=BRANCH, **{k: {kk: v[kk] for kk in ("tx", "ty", "yaw", "score", "median_m", "within_15cm")} for k, v in res.items()}),
          open(out / "align.json", "w"), indent=1)
print(out / "align_overlay.png")

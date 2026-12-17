#!/usr/bin/env python3
"""Remove small isolated obstacle specks (people walking by during SLAM) from a Nav2 map, on a copy.

  python3 real/clean_map.py map.yaml [--max-cells 40] [--margin 2]

A connected group of occupied cells (8-neighbour) is removed (set free) when it has <= max-cells cells AND every cell
within `margin` cells around it is known free (so nothing attached to walls or unknown space is touched).
Writes <name>_clean.{pgm,yaml} next to the map, keeps <name>.pgm.bak, and a before/after picture (removed = red).
"""
import argparse, shutil
from pathlib import Path
import numpy as np, yaml
from PIL import Image
from scipy import ndimage

ap = argparse.ArgumentParser()
ap.add_argument("yaml_path"); ap.add_argument("--max-cells", type=int, default=40); ap.add_argument("--margin", type=int, default=2)
ap.add_argument("--min-free", type=float, default=1.0, help="share of the ring around a speck that must be free")
ap.add_argument("--max-hole", type=int, default=400, help="unknown pockets up to this many cells, enclosed by free, -> free")
ap.add_argument("--keep-dist", type=float, default=8, help="cells: specks closer than this to a wall or unknown stay")
ap.add_argument("--group-r", type=int, default=12, help="cells: a speck with >= 2 other obstacles this close is kept")
ap.add_argument("--out-png")
a = ap.parse_args()
y = Path(a.yaml_path).resolve(); meta = yaml.safe_load(y.read_text()); pgm = y.parent / meta["image"]
bak = pgm.with_suffix(pgm.suffix + ".bak")
if not bak.exists():
    shutil.copy2(pgm, bak)
raw = np.array(Image.open(pgm))
occ = raw < 50
lab, n = ndimage.label(occ, structure=np.ones((3, 3)))
sizes = ndimage.sum(occ, lab, range(1, n + 1))
small = np.isin(lab, 1 + np.nonzero(sizes <= a.max_cells)[0])
out = raw.copy()
# 1) unknown pockets (lidar shadows of people) enclosed by free space or by small specks -> free
unk = raw == 205
lu, nu = ndimage.label(unk)
holes = np.zeros_like(unk)
for i, sl in enumerate(ndimage.find_objects(lu), 1):
    if sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == raw.shape[0] or sl[1].stop == raw.shape[1]:
        continue
    r0, r1, c0, c1 = sl[0].start - 1, sl[0].stop + 1, sl[1].start - 1, sl[1].stop + 1
    b2 = lu[r0:r1, c0:c1] == i
    if b2.sum() > a.max_hole:
        continue
    ring = ndimage.binary_dilation(b2) & ~b2
    if ((raw[r0:r1, c0:c1] > 250) | small[r0:r1, c0:c1])[ring].all():
        holes[r0:r1, c0:c1] |= b2
out[holes] = 254
free = out > 250
# keep anything close to walls / big obstacles or to unknown space (railings, glass, edges of the scan)
keep_near = (occ & ~small) | (out == 205)
far = ndimage.distance_transform_edt(~keep_near) > a.keep_dist
# 2) small obstacle specks with only free space around them (nothing touching walls, unknown or other obstacles)
removed = np.zeros_like(occ)
k = np.ones((2 * a.margin + 1, 2 * a.margin + 1), bool)
for i, sl in enumerate(ndimage.find_objects(lab), 1):
    if sizes[i - 1] > a.max_cells:
        continue
    r0, r1 = max(0, sl[0].start - a.margin), min(raw.shape[0], sl[0].stop + a.margin)
    c0, c1 = max(0, sl[1].start - a.margin), min(raw.shape[1], sl[1].stop + a.margin)
    blob = lab[r0:r1, c0:c1] == i
    ring = ndimage.binary_dilation(blob, k) & ~blob
    # specks in a row / cluster (railing posts, glass frames, a round bench) are structure: keep them
    R0, R1 = max(0, sl[0].start - a.group_r), min(raw.shape[0], sl[0].stop + a.group_r)
    C0, C1 = max(0, sl[1].start - a.group_r), min(raw.shape[1], sl[1].stop + a.group_r)
    others = len(set(np.unique(lab[R0:R1, C0:C1])) - {0, i})
    if others < 2 and free[r0:r1, c0:c1][ring].mean() >= a.min_free and far[r0:r1, c0:c1][blob].all():
        out[r0:r1, c0:c1][blob] = 254
        removed[r0:r1, c0:c1] |= blob
print(f"filled {int(ndimage.label(holes)[1])} enclosed unknown pockets ({int(holes.sum())} cells)")
stem = y.stem + "_clean"
Image.fromarray(out).save(y.parent / f"{stem}.pgm")
meta["image"] = f"{stem}.pgm"
(y.parent / f"{stem}.yaml").write_text(yaml.safe_dump(meta, sort_keys=False))
print(f"{n} obstacle groups, removed {int(ndimage.label(removed, np.ones((3,3)))[1])} specks ({int(removed.sum())} cells)")
print("clean map:", y.parent / f"{stem}.yaml", " original kept:", bak)
if a.out_png:
    before = np.stack([raw] * 3, -1); before[removed] = (230, 0, 0); before[holes] = (255, 200, 0)
    for r, c in zip(*np.nonzero(ndimage.binary_dilation(removed, np.ones((9, 9))) & ~removed & (raw > 250))):
        before[r, c] = (255, 170, 170)
    after = np.stack([out] * 3, -1)
    gap = np.full((raw.shape[0], 20, 3), 255, np.uint8)
    Image.fromarray(np.concatenate([before, gap, after], 1)).save(a.out_png)
    print("before/after:", a.out_png)

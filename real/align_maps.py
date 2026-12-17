#!/usr/bin/env python3
"""Find where a Cartographer map (carto_map frame) sits in the hallway map, for build_scene_graph.py --align.

  python3 real/align_maps.py results/real/hall1/carto_map.yaml [--hint x,y,yaw_deg] [--out results/real/hall1/align.png]

Brute force over yaw (1 deg) x translation (one cell), scoring how many occupied cells of the Cartographer map land
on (a blurred copy of) the hallway map's walls, then a fine pass at 0.2 deg / 1 cell. Prints x,y,yaw(rad): the pose of
carto_map in the hallway "map" frame. --hint narrows the search (e.g. the robot's AMCL pose where Cartographer started).
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage, signal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from hsgvla.occupancy import OccMap  # noqa: E402

MAP_YAML = "/home/binh/Downloads/skid_robot_v2/src/mapping/map/t2_real/hallway_map.yaml"


def occ_points(m: OccMap):
    r, c = np.nonzero(m.occ)
    return np.stack([m.ox + (c + 0.5) * m.res, m.oy + (m.h - 1 - r + 0.5) * m.res], 1)


def score_grid(ref: OccMap, pts: np.ndarray, yaw: float, field: np.ndarray):
    """Correlation of rotated points (rasterised in ref's grid, before translation) with field over all shifts."""
    R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    q = pts @ R.T
    cols = np.floor((q[:, 0] - q[:, 0].min()) / ref.res).astype(int)
    rows = np.floor((q[:, 1].max() - q[:, 1]) / ref.res).astype(int)
    k = np.zeros((rows.max() + 1, cols.max() + 1), np.float32)
    k[rows, cols] = 1.0
    kh, kw = k.shape
    # pad so a scan larger than the map (or hanging over its edge) still has every shift
    fp = np.pad(field, ((kh, kh), (kw, kw)))
    corr = signal.fftconvolve(fp, k[::-1, ::-1], mode="valid")
    return corr, q[:, 0].min() + kw * ref.res, q[:, 1].max() - kh * ref.res


def align_points(ref: OccMap, pts: np.ndarray, hint=None, span_m: float = 3.0, span_deg: float = 30.0):
    """Pose (tx, ty, yaw) that puts wall points `pts` (N x 2, own frame) on ref's walls, and the overlap score.
    hint = (x, y, yaw_deg) restricts the search to +-30 deg / +-3 m."""
    field = ndimage.gaussian_filter(ref.occ.astype(np.float32), 1.5)
    if hint is not None:
        hx, hy, hdeg = hint
        yaws = np.radians(np.arange(hdeg - span_deg, hdeg + span_deg + 0.01, 1.0))
    else:
        hx = hy = None
        yaws = np.radians(np.arange(-180, 180, 1.0))

    def best_at(yaw):
        corr, qx0, qy1 = score_grid(ref, pts, yaw, field)
        if hx is not None:   # restrict translation to +-3 m around the hint
            r_idx, c_idx = np.mgrid[0:corr.shape[0], 0:corr.shape[1]]
            tx = ref.ox + c_idx * ref.res - qx0
            ty = ref.oy + (ref.h - 1 - r_idx) * ref.res + ref.res - qy1
            corr = np.where((np.abs(tx - hx) < span_m) & (np.abs(ty - hy) < span_m), corr, -1)
        r, c = np.unravel_index(np.argmax(corr), corr.shape)
        tx = ref.ox + c * ref.res - qx0
        ty = ref.oy + (ref.h - 1 - r) * ref.res + ref.res - qy1
        return float(corr[r, c]), tx, ty

    res = [(best_at(y), y) for y in yaws]
    (s, tx, ty), yaw = max(res, key=lambda t: t[0][0])
    fine = [(best_at(y), y) for y in np.radians(np.arange(math.degrees(yaw) - 1.5, math.degrees(yaw) + 1.51, 0.2))]
    (s, tx, ty), yaw = max(fine, key=lambda t: t[0][0])
    return tx, ty, float(yaw), s / len(pts)


def overlay(ref: OccMap, pts: np.ndarray, tx, ty, yaw, path):
    from PIL import Image
    img = np.full((ref.h, ref.w, 3), 255, np.uint8)
    img[ref.occ] = (0, 0, 0)
    R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    for x, y in pts @ R.T + (tx, ty):
        rr, cc = ref.to_cell(x, y)
        if 0 <= rr < ref.h and 0 <= cc < ref.w:
            img[rr, cc] = (230, 0, 0)
    Image.fromarray(img).resize((ref.w * 2, ref.h * 2), Image.NEAREST).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("carto_yaml")
    ap.add_argument("--map", default=MAP_YAML)
    ap.add_argument("--hint", help="x,y,yaw_deg of carto_map origin in the hallway map; search +-30 deg / +-3 m")
    ap.add_argument("--out")
    a = ap.parse_args()
    ref = OccMap(a.map)
    pts = occ_points(OccMap(a.carto_yaml))
    hint = tuple(float(v) for v in a.hint.split(",")) if a.hint else None
    tx, ty, yaw, frac = align_points(ref, pts, hint)
    print(f"align: {tx:.3f},{ty:.3f},{yaw:.4f}   (yaw {math.degrees(yaw):.1f} deg, wall overlap score {frac:.2f})")
    if frac < 0.3:
        print("warning: low overlap; check the overlay or pass --hint")
    if a.out:
        overlay(ref, pts, tx, ty, yaw, a.out)
        print("overlay:", a.out)


if __name__ == "__main__":
    main()

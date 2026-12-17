#!/usr/bin/env python3
"""Ground-truth 2-D boxes for frames saved by collect_frames.py.

Each object is a box (footprint from the layout, 0..height). Its 8 corners go through the true robot pose and the fixed
base->camera transform into the image. Occlusion: the fraction of pixels inside the projected box whose depth falls in
the object's own depth range (±0.2 m). An object counts as visible when that fraction is >= --min-visible and the box
is at least --min-area pixels. Writes gt.jsonl next to the frames and, with --draw, overlay images for checking.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from hsgvla.scene import Scene  # noqa: E402


def rpy_matrix(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def world_to_cam(pose, cam_in_base):
    """4x4 transform taking world points into the optical camera frame (z forward, x right, y down)."""
    x, y, yaw = pose
    T_wb = np.eye(4)
    T_wb[:3, :3] = rpy_matrix(0, 0, yaw)
    T_wb[:3, 3] = [x, y, 0]
    T_bc = np.eye(4)
    T_bc[:3, :3] = rpy_matrix(*np.radians(cam_in_base["rpy_deg"]))
    T_bc[:3, 3] = cam_in_base["xyz"]
    return np.linalg.inv(T_wb @ T_bc)


def z_ranges(world: Path) -> dict[str, tuple[float, float]]:
    """Vertical extent of each model's box collisions in the world file (state pose z + collision pose z ± size/2).
    Needed for wall-mounted objects such as notice boards; models without box collisions fall back to 0..height."""
    import xml.etree.ElementTree as ET
    root = ET.parse(world).getroot().find("world")
    state_z = {m.get("name"): float(m.find("pose").text.split()[2])
               for st in root.findall("state") for m in st.findall("model") if m.find("pose") is not None}
    out = {}
    for m in root.findall("model"):
        lo, hi = [], []
        for c in m.iter("collision"):
            box = c.find("geometry/box/size")
            if box is None:
                continue
            cz = float(c.find("pose").text.split()[2]) if c.find("pose") is not None else 0.0
            sz = float(box.text.split()[2])
            lo.append(cz - sz / 2)
            hi.append(cz + sz / 2)
        if lo:
            z0 = state_z.get(m.get("name"), 0.0)
            out[m.get("name")] = (max(0.0, z0 + min(lo)), z0 + max(hi))
    return out


# Mesh-measured size (length, width, height) for models whose layout dims are wrong. trash_bin: outer.dae is
# 15.7 x 15.7 x 19.7 in (node scale 0.0254) x model scale 0.6 = 0.24 x 0.24 x 0.30 m; the layout says 0.45 x 0.45 x
# 0.75, which made every GT box ~2.5x too tall and the detector look like it missed trash bins (found 2026-12-12).
MESH_DIMS = {"trash_bin": (0.24, 0.24, 0.30)}


def boxes(scene: Scene, pose, cam, depth, min_visible, min_area, zr=None):
    K = np.array(cam["K"]).reshape(3, 3)
    W, H = cam["width"], cam["height"]
    T = world_to_cam(pose, cam["cam_in_base"])
    out = []
    for o in scene.objects:
        if o.model in MESH_DIMS:
            import copy
            o = copy.copy(o)
            o.length, o.width, o.height = MESH_DIMS[o.model]
        fp = o.footprint()
        z0, z1 = (zr or {}).get(o.model, (0.02, max(o.height, 0.1)))
        pts = np.array([[cx, cy, z, 1.0] for cx, cy in fp for z in (z0, z1)])
        pc = (T @ pts.T).T[:, :3]
        if (pc[:, 2] <= 0.1).all():
            continue
        pc = pc[pc[:, 2] > 0.1]
        uv = (K @ pc.T).T
        uv = uv[:, :2] / uv[:, 2:3]
        x0, y0 = np.clip(uv.min(0), 0, [W - 1, H - 1])
        x1, y1 = np.clip(uv.max(0), 0, [W - 1, H - 1])
        area = (x1 - x0) * (y1 - y0)
        if area < min_area:
            continue
        zmin, zmax = pc[:, 2].min(), pc[:, 2].max()
        patch = depth[int(y0):int(y1) + 1, int(x0):int(x1) + 1]
        valid = patch > 0
        if not valid.any():
            continue
        frac = float(((patch >= zmin - 0.2) & (patch <= zmax + 0.2) & valid).mean())
        out.append(dict(id=o.id, category=o.category, color=o.color, box=[round(float(v), 1) for v in (x0, y0, x1, y1)],
                        visible_frac=round(frac, 3), dist=round(float(zmin), 2), visible=frac >= min_visible))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames_dir")
    ap.add_argument("--bench", default=str(ROOT / "data/bench_v1"))
    ap.add_argument("--min-visible", type=float, default=0.15)
    ap.add_argument("--min-area", type=float, default=150)
    ap.add_argument("--max-dist", type=float, default=8.0)
    ap.add_argument("--draw", type=int, default=0, help="draw overlays for the first N frames")
    a = ap.parse_args()
    d = Path(a.frames_dir)
    cam = json.loads((d / "camera.json").read_text())
    frames = [json.loads(l) for l in (d / "frames.jsonl").read_text().splitlines()]
    layouts = {x["layout_id"]: x for x in map(json.loads, (Path(a.bench) / "layouts.jsonl").read_text().splitlines())}
    scene = Scene.from_json(layouts[frames[0]["layout"]])
    zr = z_ranges(ROOT / "worlds" / f"{frames[0]['layout']}.world")
    n_vis = 0
    with (d / "gt.jsonl").open("w") as f:
        for k, fr in enumerate(frames):
            depth = np.array(Image.open(d / f"{fr['frame']}_depth.png")).astype(np.float32) / 1000
            if depth.shape != (cam["height"], cam["width"]):   # depth camera at another resolution
                depth = np.array(Image.fromarray(depth).resize((cam["width"], cam["height"]), Image.NEAREST))
            bx = [b for b in boxes(scene, fr["pose"], cam, depth, a.min_visible, a.min_area, zr) if b["dist"] <= a.max_dist]
            n_vis += sum(b["visible"] for b in bx)
            f.write(json.dumps(dict(frame=fr["frame"], boxes=bx)) + "\n")
            if k < a.draw:
                im = Image.open(d / f"{fr['frame']}_rgb.png").convert("RGB")
                dr = ImageDraw.Draw(im)
                for b in bx:
                    dr.rectangle(b["box"], outline=(0, 255, 0) if b["visible"] else (255, 0, 0), width=2)
                    dr.text((b["box"][0] + 2, b["box"][1] + 2), f"{b['category']} {b['visible_frac']:.2f}",
                            fill=(255, 255, 0))
                im.save(d / f"{fr['frame']}_gt.png")
    print(f"{len(frames)} frames, {n_vis} visible object boxes")


if __name__ == "__main__":
    main()

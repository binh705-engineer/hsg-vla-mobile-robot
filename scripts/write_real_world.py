#!/usr/bin/env python3
"""Gazebo world for a REAL-building layout (data/bench_real): walls extruded from the real lidar map
(data/bench_real/map.pgm, furniture cleared) and each object as the sim model of its category, at its pose.
Starts from the sim base world (read-only) for physics/lights/floor; the sim architecture, furniture, elevators and
boxes are removed. Doors are not added (they sit in the walls; only obstacles matter to Nav2 and the lidar).

  HSG_MAP=real python3 scripts/write_real_world.py data/bench_real/layouts.jsonl real_orig_000
"""
from __future__ import annotations

import argparse
import copy
import math
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from hsgvla.occupancy import OccMap  # noqa: E402
from hsgvla.ontology import category_of  # noqa: E402
from hsgvla.paths import WORLD  # noqa: E402
from hsgvla.scene import Scene  # noqa: E402

TEMPLATE = {"bench": "waiting_bench_steel_original", "plant": "tall_potted_house_plant", "cabinet": "kolva_cabinet",
            "chair": "eames_chair_white", "table": "eiffel_32_round_dining_table", "trash_bin": "trash_bin",
            "recycle_bin": "recycle_bin_green", "shelf": "display_shelf_01"}
DROP_PREFIX = ("hallway_g0a_architecture", "g0b_navigation_guard", "aws_robomaker_hospital_elevator", "unit_box")
WALL_H = 1.2


def wall_rects(m: OccMap, band: int = 2):
    blocked = ~m.free
    edge = blocked & ndimage.binary_dilation(m.free, iterations=band)
    E = edge.copy()
    H, W = E.shape
    rects = []
    for r in range(H):
        c = 0
        while c < W:
            if E[r, c]:
                c1 = c
                while c1 < W and E[r, c1]:
                    c1 += 1
                r1 = r + 1
                while r1 < H and E[r1, c:c1].all():
                    r1 += 1
                E[r:r1, c:c1] = False
                rects.append((r, r1, c, c1))
                c = c1
            else:
                c += 1
    return rects


def walls_model(m: OccMap) -> ET.Element:
    model = ET.Element("model", name="real_walls")
    ET.SubElement(model, "static").text = "true"
    ET.SubElement(model, "pose").text = "0 0 0 0 0 0"
    link = ET.SubElement(model, "link", name="walls")
    for i, (r0, r1, c0, c1) in enumerate(wall_rects(m)):
        x0, y1 = m.ox + c0 * m.res, m.oy + (m.h - r0) * m.res
        x1, y0 = m.ox + c1 * m.res, m.oy + (m.h - r1) * m.res
        cx, cy, sx, sy = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
        for tag in ("collision", "visual"):
            e = ET.SubElement(link, tag, name=f"{tag[0]}{i}")
            ET.SubElement(e, "pose").text = f"{cx:.3f} {cy:.3f} {WALL_H / 2} 0 0 0"
            g = ET.SubElement(ET.SubElement(e, "geometry"), "box")
            ET.SubElement(g, "size").text = f"{sx:.3f} {sy:.3f} {WALL_H}"
    return model


def fit_footprint(mm: ET.Element, o) -> float:
    """Make the Gazebo model take the scene graph's footprint: the templates differ from the real objects
    (the plant's collision box is 1.30 x 1.25 m, the real plants are 0.5 x 0.5 m; the bench template is long along
    its y axis while the scene graph's length runs along x). Box collisions are resized to length x width and the
    visual meshes scaled by the same factors. Returns the yaw offset (pi/2 when the template's long axis is y)."""
    box = next((c.find("geometry/box/size") for c in mm.iter("collision") if c.find("geometry/box/size") is not None), None)
    if box is None:
        return 0.0                                     # mesh collisions (bins): already about the right size
    tx, ty, tz = map(float, box.text.split())
    off = 0.0
    gx, gy = o.length, o.width                         # target along the model's x and y
    if (tx < ty) != (gx < gy) and abs(tx - ty) > 0.05 and abs(gx - gy) > 0.05:
        off, gx, gy = math.pi / 2, o.width, o.length   # rotate the template instead of stretching it
    fx, fy = gx / tx, gy / ty
    for c in mm.iter("collision"):
        b = c.find("geometry/box/size")
        if b is not None:
            bx, by, bz = map(float, b.text.split())
            b.text = f"{bx * fx:.4f} {by * fy:.4f} {bz:.4f}"
    for v in mm.iter("visual"):
        for g in v.iter("mesh"):
            sc = g.find("scale")
            sx, sy, sz = map(float, sc.text.split()) if sc is not None else (1.0, 1.0, 1.0)
            if sc is None:
                sc = ET.SubElement(g, "scale")
            sc.text = f"{sx * fx:.4f} {sy * fy:.4f} {sz:.4f}"
        for b in v.iter("box"):
            sz_ = b.find("size")
            bx, by, bz = map(float, sz_.text.split())
            sz_.text = f"{bx * fx:.4f} {by * fy:.4f} {bz:.4f}"
    for pose in list(mm.iter("pose"))[1:]:             # link/visual offsets inside the model scale too
        if pose.text:
            v_ = pose.text.split()
            if len(v_) == 6:
                v_[0] = f"{float(v_[0]) * fx:.4f}"; v_[1] = f"{float(v_[1]) * fy:.4f}"
                pose.text = " ".join(v_)
    return off


def write_real_world(scene: Scene, out: Path, map_yaml: Path = ROOT / "data/bench_real/map.yaml") -> Path:
    tree = ET.parse(str(WORLD))
    w = tree.getroot().find("world")
    state = w.find("state")
    models = {mm.get("name"): mm for mm in w.findall("model")}
    smodels = {mm.get("name"): mm for mm in state.findall("model")}
    templates = {c: copy.deepcopy(models[n]) for c, n in TEMPLATE.items()}
    zs = {c: float(smodels[n].findtext("pose").split()[2]) if n in smodels else 0.0 for c, n in TEMPLATE.items()}
    for name, mm in models.items():
        if category_of(name) or name.startswith(DROP_PREFIX):
            w.remove(mm)
            if name in smodels:
                state.remove(smodels[name])
    w.append(walls_model(OccMap(map_yaml)))
    for o in scene.objects:
        if o.category not in templates:
            continue
        mm = copy.deepcopy(templates[o.category])
        mm.set("name", o.id)
        if mm.find("pose") is None:
            ET.SubElement(mm, "pose")
        yaw = o.yaw + fit_footprint(mm, o)
        mm.find("pose").text = f"{o.x:.4f} {o.y:.4f} {zs[o.category]:.4f} 0 0 {yaw:.4f}"
        w.append(mm)
    out.parent.mkdir(parents=True, exist_ok=True)
    tree.write(str(out), encoding="utf-8", xml_declaration=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("layouts_jsonl")
    ap.add_argument("layout_ids", nargs="+")
    ap.add_argument("--outdir", default=str(ROOT / "worlds"))
    a = ap.parse_args()
    found = {d["layout_id"]: Scene.from_json(d) for d in map(json.loads, Path(a.layouts_jsonl).read_text().splitlines())}
    for lid in a.layout_ids:
        print(write_real_world(found[lid], Path(a.outdir) / f"{lid}.world"))

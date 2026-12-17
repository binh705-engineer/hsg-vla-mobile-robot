#!/usr/bin/env python3
"""Write a Gazebo world file for one benchmark layout (for closed-loop runs, phase 0b).

Starts from the base world (read-only), then for each layout object: moves it (model pose and <state> pose),
swaps the chair mesh to match its colour, removes absent instances, and clones door slabs for extra doors.
Output goes to 08_HSG_VLA/worlds/<layout_id>.world. Launch it by passing the path to Gazebo; nothing in the
robot package is modified.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hsgvla.paths import WORLD  # noqa: E402
from hsgvla.scene import Scene  # noqa: E402


def _pose_text(x, y, z, yaw):
    return f"{x:.5f} {y:.5f} {z:.5f} 0 0 {yaw:.5f}"


def write_variant(scene: Scene, out: Path, base_world: Path = WORLD) -> Path:
    tree = ET.parse(str(base_world))
    w = tree.getroot().find("world")
    state = w.find("state")
    models = {m.get("name"): m for m in w.findall("model")}
    smodels = {m.get("name"): m for m in state.findall("model")}
    wanted = {o.id: o for o in scene.objects}
    from hsgvla.ontology import category_of
    # remove instances absent from this layout
    for name in list(models):
        if category_of(name) and name not in wanted and not name.startswith("room_door") and not name.startswith("notice_board"):
            w.remove(models[name])
            if name in smodels:
                state.remove(smodels[name])
    for o in scene.objects:
        if o.id not in models:
            if o.category != "door":
                raise ValueError(f"{o.id} not in base world and not a door")
            src = "room_door_101" if o.model == "room_door_101" else "room_door_102"
            m = copy.deepcopy(models[src])
            m.set("name", o.id)
            w.append(m)
            models[o.id] = m
            sm = copy.deepcopy(smodels[src])
            sm.set("name", o.id)
            state.append(sm)
            smodels[o.id] = sm
        m, sm = models[o.id], smodels[o.id]
        z = float(sm.findtext("pose").split()[2])
        pt = _pose_text(o.x, o.y, z, o.yaw)
        if m.find("pose") is None:
            ET.SubElement(m, "pose")
        m.find("pose").text = pt
        sm.find("pose").text = pt
        for link in sm.findall("link"):
            link.find("pose").text = pt
        if o.category == "chair":
            for u in m.iter("uri"):
                if u.text and u.text.startswith("model://eames_chair_"):
                    rest = u.text.split("/", 3)[3]
                    u.text = f"model://{o.model}/{rest}"
    out.parent.mkdir(parents=True, exist_ok=True)
    tree.write(str(out), encoding="utf-8", xml_declaration=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("layouts_jsonl")
    ap.add_argument("layout_ids", nargs="+")
    ap.add_argument("--outdir", default=str(Path(__file__).resolve().parent.parent / "worlds"))
    a = ap.parse_args()
    found = {}
    for line in Path(a.layouts_jsonl).read_text().splitlines():
        d = json.loads(line)
        if d["layout_id"] in a.layout_ids:
            found[d["layout_id"]] = Scene.from_json(d)
    for lid in a.layout_ids:
        if lid not in found:
            sys.exit(f"layout {lid} not found")
        print(write_variant(found[lid], Path(a.outdir) / f"{lid}.world"))

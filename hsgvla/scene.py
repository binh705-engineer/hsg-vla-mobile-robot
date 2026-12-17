"""Scene = the ground-truth object list of one layout (evaluator-side; never given to a policy as IDs)."""
from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import geometry as G
from .ontology import category_of, color_of


@dataclass
class Obj:
    id: str            # Gazebo entity name; kept stable across layouts on purpose (lets the UUID-bias baseline exist)
    model: str         # asset name (eames_chair_red, ...), decides the mesh and the colour
    category: str
    color: str | None
    x: float
    y: float
    yaw: float
    length: float      # footprint along local x
    width: float       # footprint along local y
    height: float
    fixed: bool = False

    def footprint(self) -> np.ndarray:
        return G.rect_corners(self.x, self.y, self.yaw, self.length, self.width)

    @property
    def xy(self) -> tuple[float, float]:
        return (self.x, self.y)


@dataclass
class Room:
    number: str
    door_entity: str | None
    door_xy: tuple[float, float]
    approach: tuple[float, float, float]   # (x, y, yaw) in front of the door, facing it


@dataclass
class Scene:
    layout_id: str
    split: str
    objects: list[Obj]
    rooms: list[Room] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def by_id(self) -> dict[str, Obj]:
        return {o.id: o for o in self.objects}

    def of_category(self, cat: str) -> list[Obj]:
        return [o for o in self.objects if o.category == cat]

    def room(self, number: str) -> Room | None:
        return next((r for r in self.rooms if r.number == number), None)

    def to_json(self) -> dict:
        return dict(layout_id=self.layout_id, split=self.split,
                    objects=[asdict(o) for o in self.objects],
                    rooms=[asdict(r) for r in self.rooms], meta=self.meta)

    @staticmethod
    def from_json(d: dict) -> "Scene":
        rooms = [Room(r["number"], r["door_entity"], tuple(r["door_xy"]), tuple(r["approach"])) for r in d["rooms"]]
        return Scene(d["layout_id"], d["split"], [Obj(**o) for o in d["objects"]], rooms, d.get("meta", {}))


# Mesh-collision assets have no <box> in the world; sizes measured from their meshes are not available
# offline, so these are approximations, marked as such in the scene meta.
APPROX_SIZE = {"trash_bin": (0.45, 0.45, 0.75), "recycle_bin_green": (0.50, 0.50, 0.85)}
APPROX_NOTE = "trash_bin and recycle_bin_green footprints are approximate (mesh collision, no box in world)"


def _quat_yaw(pose_text: str) -> tuple[float, float, float]:
    v = [float(t) for t in pose_text.split()]
    return v[0], v[1], v[5]


def base_scene_from_world(world_path: str | Path) -> Scene:
    """Read object poses from the <state> block (authoritative at load) and footprints from collision boxes."""
    root = ET.parse(str(world_path)).getroot()
    w = root.find("world")
    state = {m.get("name"): m.findtext("pose") for m in w.find("state").findall("model")}
    objs: list[Obj] = []
    for m in w.findall("model"):
        name = m.get("name")
        cat = category_of(name)
        if cat is None or name not in state:
            continue
        x, y, yaw = _quat_yaw(state[name])
        model = _asset_of(m, name)
        size = None
        for coll in m.iter("collision"):
            b = coll.find("geometry/box/size")
            if b is not None:
                size = tuple(float(t) for t in b.text.split())
                break
        if size is None:
            size = APPROX_SIZE.get(model)
        if size is None:
            continue
        objs.append(Obj(id=name, model=model, category=cat, color=color_of(model if cat != "door" else name),
                        x=x, y=y, yaw=yaw, length=size[0], width=size[1], height=size[2],
                        fixed=cat in ("door", "notice_board")))
    return Scene("base_v7", "base", objs, meta={"world": str(world_path), "approx": APPROX_NOTE})


def _asset_of(model_el: ET.Element, name: str) -> str:
    for u in model_el.iter("uri"):
        if u.text and u.text.startswith("model://"):
            asset = u.text[len("model://"):].split("/")[0]
            if asset not in ("hallway_g0a_architecture",):
                return asset
    return name

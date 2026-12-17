"""Room landmarks: a hand-made YAML that maps room number -> door pose on the Nav2 map (design doc 4.7)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import yaml

from .occupancy import OccMap, region_of
from .scene import Obj, Room

APPROACH_DIST = 0.8   # metres in front of the door face


def door_approach(door: Obj, free_map: OccMap) -> tuple[float, float, float]:
    """Pose in front of a door slab, on its free side, facing the door. The slab's normal is its local y axis."""
    nx, ny = -math.sin(door.yaw), math.cos(door.yaw)
    dist = free_map.wall_distance()
    best = None
    for sgn in (1, -1):
        x = door.x + sgn * APPROACH_DIST * nx
        y = door.y + sgn * APPROACH_DIST * ny
        r, c = free_map.to_cell(x, y)
        clearance = float(dist[r, c]) if free_map.inside(r, c) and free_map.free[r, c] else -1.0
        if best is None or clearance > best[0]:
            best = (clearance, x, y, math.atan2(-sgn * ny, -sgn * nx))
    if best[0] <= 0:
        raise ValueError(f"no free side in front of {door.id}")
    return (round(best[1], 3), round(best[2], 3), round(best[3], 4))


def rooms_from_doors(doors: list[Obj], numbers: list[str], free_map: OccMap) -> list[Room]:
    out = []
    for d, n in zip(doors, numbers):
        out.append(Room(number=n, door_entity=d.id, door_xy=(round(d.x, 3), round(d.y, 3)),
                        approach=door_approach(d, free_map)))
    return out


def save_rooms_yaml(path: str | Path, rooms: list[Room], map_yaml: str, header: dict) -> None:
    doc = dict(header)
    doc.update(map=map_yaml, frame="map", rooms=[
        dict(number=r.number, door_entity=r.door_entity,
             door=dict(x=float(r.door_xy[0]), y=float(r.door_xy[1])),
             approach=dict(x=float(r.approach[0]), y=float(r.approach[1]), yaw=float(r.approach[2])),
             region=region_of(*r.door_xy))
        for r in rooms])
    Path(path).write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True))


def load_rooms_yaml(path: str | Path) -> list[Room]:
    doc = yaml.safe_load(Path(path).read_text())
    out = []
    for r in doc.get("rooms") or []:
        if r.get("door") is None or r["door"].get("x") is None:
            continue   # template rows not filled in yet
        a = r.get("approach") or {}
        out.append(Room(number=str(r["number"]), door_entity=r.get("door_entity"),
                        door_xy=(float(r["door"]["x"]), float(r["door"]["y"])),
                        approach=(float(a.get("x", r["door"]["x"])), float(a.get("y", r["door"]["y"])),
                                  float(a.get("yaw", 0.0)))))
    return out

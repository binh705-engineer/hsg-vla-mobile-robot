#!/usr/bin/env python3
"""Make the room landmark YAML for a real Nav2 map (design doc 4.7): room number -> door pose + approach pose.

Two ways to give door positions:
  RViz:  python3 annotate_rooms.py --map <map.yaml> --out ../config/rooms_real.yaml --rviz
         Run with the map loaded in RViz (map_server or Nav2 up). Use the "Publish Point" tool and click the
         middle of each door on the map, then type the room number in this terminal. Ctrl-C saves.
  CSV:   python3 annotate_rooms.py --map <map.yaml> --out ../config/rooms_real.yaml --csv doors.csv
         doors.csv lines: room_number,x,y   (map frame, metres)

For each door the approach pose (0.8 m in front of the door, facing it) is computed from the map: the wall
direction comes from occupied cells around the click, and the free side is the one with more clearance.
Only reads the map; writes only --out.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hsgvla.occupancy import OccMap, region_of  # noqa: E402
from hsgvla.rooms import save_rooms_yaml  # noqa: E402
from hsgvla.scene import Room  # noqa: E402


def approach_from_map(m: OccMap, x: float, y: float, dist: float = 0.8):
    r0, c0 = m.to_cell(x, y)
    k = int(0.6 / m.res)
    rr, cc = np.nonzero(m.occ[max(r0 - k, 0):r0 + k + 1, max(c0 - k, 0):c0 + k + 1])
    if len(rr) < 3:
        raise ValueError(f"no wall cells within 0.6 m of ({x:.2f}, {y:.2f}); click closer to the wall")
    pts = np.array([m.to_world(r + max(r0 - k, 0), c + max(c0 - k, 0)) for r, c in zip(rr, cc)])
    pts -= pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts, full_matrices=False)
    tx, ty = vt[0]
    nx, ny = -ty, tx
    clear = m.wall_distance()
    best = None
    for s in (1, -1):
        px, py = x + s * dist * nx, y + s * dist * ny
        r, c = m.to_cell(px, py)
        val = clear[r, c] if m.inside(r, c) and m.free[r, c] else -1
        if best is None or val > best[0]:
            best = (val, px, py, math.atan2(-s * ny, -s * nx))
    if best[0] <= 0:
        raise ValueError(f"neither side of the door at ({x:.2f}, {y:.2f}) is free at {dist} m")
    return round(best[1], 3), round(best[2], 3), round(best[3], 4)


def build(m: OccMap, entries) -> list[Room]:
    rooms = []
    for number, x, y in entries:
        try:
            ap = approach_from_map(m, x, y)
        except ValueError as e:
            print(f"room {number}: {e}; approach left equal to the door point", file=sys.stderr)
            ap = (x, y, 0.0)
        rooms.append(Room(str(number), None, (round(x, 3), round(y, 3)), ap))
        print(f"room {number}: door ({x:.2f}, {y:.2f}) approach {ap} region-tag {region_of(x, y)}")
    return rooms


def from_rviz():
    import rclpy
    from geometry_msgs.msg import PointStamped
    rclpy.init()
    node = rclpy.create_node("room_annotator")
    clicks = []
    node.create_subscription(PointStamped, "/clicked_point", lambda msg: clicks.append(msg), 10)
    entries = []
    print("Click a door with RViz 'Publish Point', then type its room number here. Ctrl-C to finish.")
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.2)
            while clicks:
                p = clicks.pop(0)
                if p.header.frame_id not in ("map", "/map"):
                    print(f"ignored click in frame {p.header.frame_id}; set RViz fixed frame to map")
                    continue
                num = input(f"door at ({p.point.x:.2f}, {p.point.y:.2f}) -> room number (empty = skip): ").strip()
                if num:
                    entries.append((num, p.point.x, p.point.y))
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():          # Ctrl-C already shuts rclpy down in Humble; a second shutdown raises RCLError
        rclpy.try_shutdown()
    return entries


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--out", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--rviz", action="store_true")
    g.add_argument("--csv")
    a = ap.parse_args()
    m = OccMap(a.map)
    if a.rviz:
        entries = from_rviz()
    else:
        entries = [(r[0].strip(), float(r[1]), float(r[2])) for r in csv.reader(open(a.csv)) if r and not r[0].startswith("#")]
    rooms = build(m, entries)
    save_rooms_yaml(a.out, rooms, a.map, header=dict(description="Room landmarks on the real map, from annotate_rooms.py."))
    print(f"wrote {len(rooms)} rooms to {a.out}")

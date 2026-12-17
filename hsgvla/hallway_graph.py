"""Hallway layer of the scene graph: corridor segments and door zones instead of rooms.

Indoor scene graphs (Hydra, HOV-SG, ConceptGraphs) group objects by room. A hallway has no rooms to group by, so the
middle layer here is made of places along the corridor:
  door zone   free cells within DOOR_R of a room door's approach pose ("near room 211", "outside room 211")
  segment     the rest of the corridor, cut into pieces of about SEG_LEN metres of path length by farthest-point
              sampling on geodesic distance; a segment with one neighbour is a hallway end ("end of the hallway")
Every object hangs off the place that holds the free cell nearest to it. Places are linked when their cells touch.

Layers: building -> places (segments, door zones) -> objects (category belief, colour, position).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse.csgraph import dijkstra

DOOR_R = 2.5
SEG_LEN = 6.0


@dataclass
class Place:
    pid: str
    kind: str                      # "door" | "segment" | "end"
    room: str | None
    center: tuple
    cells: np.ndarray              # indices into planner.xy
    neighbours: set = field(default_factory=set)
    objects: list = field(default_factory=list)


def build(planner, scene, door_r: float = DOOR_R, seg_len: float = SEG_LEN):
    xy = planner.xy
    n = len(xy)
    label = -np.ones(n, dtype=int)
    places: list[Place] = []
    for r in scene.rooms:
        ax, ay = r.approach[:2]
        cells = np.nonzero((np.linalg.norm(xy - (ax, ay), axis=1) < door_r) & (label < 0))[0]
        if len(cells) == 0:
            continue
        label[cells] = len(places)
        places.append(Place(f"door_{r.number}", "door", r.number, (ax, ay), cells))
    rest = np.nonzero(label < 0)[0]
    # farthest-point seeds on geodesic distance over the remaining corridor cells
    seeds = []
    d_min = np.full(n, np.inf)
    start = rest[np.argmin(xy[rest, 0])]
    cur = start
    while True:
        d = dijkstra(planner.graph, directed=False, indices=int(cur))
        seeds.append(cur)
        d_min = np.minimum(d_min, d)
        cand = rest[np.isfinite(d_min[rest])]
        far = cand[np.argmax(d_min[cand])]
        if d_min[far] < seg_len / 2:
            break
        cur = far
    D = np.stack([dijkstra(planner.graph, directed=False, indices=int(s)) for s in seeds])
    owner = np.argmin(D[:, rest], axis=0)
    base = len(places)
    for k, s in enumerate(seeds):
        cells = rest[owner == k]
        if len(cells) == 0:
            continue
        label[cells] = len(places)
        places.append(Place(f"seg_{len(places) - base + 1}", "segment", None, tuple(xy[cells].mean(0)), cells))
    # adjacency from graph edges between cells of different places
    g = planner.graph.tocoo()
    a, b = label[g.row], label[g.col]
    for i, j in set(zip(a[a != b].tolist(), b[a != b].tolist())):
        if i >= 0 and j >= 0:
            places[i].neighbours.add(j)
            places[j].neighbours.add(i)
    for p in places:
        if p.kind == "segment" and len([q for q in p.neighbours if places[q].kind == "segment"]) <= 1 \
                and not any(places[q].kind == "door" for q in p.neighbours) and len(p.neighbours) <= 1:
            p.kind = "end"
    return places, label


def attach(places, label, planner, objects):
    """object id -> place index (place of the nearest free cell)."""
    out = {}
    for o in objects:
        i = int(np.argmin(np.linalg.norm(planner.xy - (o.x, o.y), axis=1)))
        out[o.id] = int(label[i])
        if label[i] >= 0:
            places[label[i]].objects.append(o.id)
    return out

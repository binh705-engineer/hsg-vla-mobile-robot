"""Geometry for closed-loop episodes: geodesic distances, goal poses next to objects, shortest-path lengths for SPL.

Pure numpy/scipy (no ROS) so it can be tested offline. All coordinates are map frame = Gazebo world frame.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra

from . import geometry as G
from .layouts import CHECKPOINTS, raster
from .occupancy import OccMap
from .scene import Obj, Scene

GOAL_CLEARANCE = (0.65, 0.5)   # preferred / fallback distance of a goal cell from walls and furniture; Nav2's
                               # costmap footprint is 0.84x0.64 m, so goals nearer than ~0.55 m are often unplannable
STOP_REACH = 1.0        # a stage counts as "at the object" when the robot centre is within this of its footprint
GOAL_REACH = 0.75       # goal poses are chosen within this of the footprint (leaves 0.25 m for the goal checker)


class Planner:
    """Grid graph over cells the robot centre can occupy in one layout."""

    def __init__(self, free: OccMap, scene: Scene):
        self.free, self.scene = free, scene
        occ = raster(free, scene.objects)
        self.dist = free.wall_distance(occ)
        self.ok = free.reachable(occ, CHECKPOINTS["junction"])
        rr, cc = np.nonzero(self.ok)
        self.idx = -np.ones(self.ok.shape, dtype=np.int64)
        self.idx[rr, cc] = np.arange(len(rr))
        self.rc = np.stack([rr, cc], 1)
        self.xy = np.stack([free.ox + (cc + 0.5) * free.res, free.oy + (free.h - 1 - rr + 0.5) * free.res], 1)
        rows, cols, w = [], [], []
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            r2, c2 = rr + dr, cc + dc
            m = (r2 >= 0) & (r2 < self.ok.shape[0]) & (c2 >= 0) & (c2 < self.ok.shape[1])
            a, b = np.nonzero(m)[0], None
            b = self.idx[r2[m], c2[m]]
            keep = b >= 0
            rows.append(a[keep]); cols.append(b[keep]); w.append(np.full(keep.sum(), math.hypot(dr, dc) * free.res))
        rows, cols, w = map(np.concatenate, (rows, cols, w))
        n = len(rr)
        self.graph = sparse.coo_matrix((w, (rows, cols)), shape=(n, n)).tocsr()

    def node(self, x: float, y: float) -> int:
        r, c = self.free.to_cell(x, y)
        if 0 <= r < self.ok.shape[0] and 0 <= c < self.ok.shape[1] and self.idx[r, c] >= 0:
            return int(self.idx[r, c])
        return int(np.argmin(np.linalg.norm(self.xy - (x, y), axis=1)))  # snap to nearest traversable cell

    def geodesic_from(self, x: float, y: float) -> np.ndarray:
        return dijkstra(self.graph, directed=False, indices=self.node(x, y))

    def goal_for(self, o: Obj, from_xy, dists: np.ndarray | None = None):
        """Reachable pose within GOAL_REACH of the object's footprint, geodesically closest to from_xy, facing the object.

        Doors use the room approach pose when there is one, as the real robot would."""
        for r in self.scene.rooms:
            if r.door_entity == o.id:
                return tuple(r.approach)
        if dists is None:
            dists = self.geodesic_from(*from_xy)
        near = np.nonzero(np.linalg.norm(self.xy - np.array(o.xy), axis=1) < max(o.length, o.width) / 2 + GOAL_REACH + 0.1)[0]
        corners = o.footprint()
        best = None
        for clearance in GOAL_CLEARANCE:
            best_d = math.inf
            for i in near:
                r, c = self.rc[i]
                if self.dist[r, c] < clearance or not math.isfinite(dists[i]):
                    continue
                if G.point_rect_dist(self.xy[i], corners) > GOAL_REACH:
                    continue
                if dists[i] < best_d:
                    best, best_d = i, dists[i]
            if best is not None:
                break
        if best is None:
            return None
        x, y = self.xy[best]
        return (float(x), float(y), math.atan2(o.y - y, o.x - x))

    def shortest_sequence(self, start, answers: list[list[str]]) -> float:
        """Shortest geodesic length that visits one correct object per stage, in order (DP over answer sets)."""
        frontier = {None: (0.0, start[:2])}
        for ans in answers:
            nxt = {}
            for _, (L, xy) in frontier.items():
                d = self.geodesic_from(*xy)
                for oid in ans:
                    g = self.goal_for(self.scene.by_id()[oid], xy, d)
                    if g is None:
                        continue
                    tot = L + float(d[self.node(g[0], g[1])])
                    if oid not in nxt or tot < nxt[oid][0]:
                        nxt[oid] = (tot, g[:2])
            frontier = nxt
            if not frontier:
                return math.nan
        return min(v[0] for v in frontier.values())


def at_object(xy, o: Obj) -> bool:
    return G.point_rect_dist(xy, o.footprint()) <= STOP_REACH


def nearest_object(xy, scene: Scene, category: str | None = None) -> Obj | None:
    c = [o for o in scene.objects if category is None or o.category == category]
    return min(c, key=lambda o: G.point_rect_dist(xy, o.footprint())) if c else None

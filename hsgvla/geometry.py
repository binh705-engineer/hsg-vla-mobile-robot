"""2D geometry on object footprints (oriented rectangles in the map frame, metres)."""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def rect_corners(x: float, y: float, yaw: float, length: float, width: float) -> np.ndarray:
    """Corners of an oriented rectangle. length runs along the local x axis."""
    c, s = math.cos(yaw), math.sin(yaw)
    hl, hw = length / 2, width / 2
    local = np.array([[hl, hw], [-hl, hw], [-hl, -hw], [hl, -hw]])
    rot = np.array([[c, -s], [s, c]])
    return local @ rot.T + np.array([x, y])


def _axes(p: np.ndarray) -> list[np.ndarray]:
    out = []
    for i in range(4):
        e = p[(i + 1) % 4] - p[i]
        n = np.array([-e[1], e[0]])
        out.append(n / (np.linalg.norm(n) + 1e-12))
    return out


def rects_overlap(a: np.ndarray, b: np.ndarray) -> bool:
    for ax in _axes(a) + _axes(b):
        pa, pb = a @ ax, b @ ax
        if pa.max() < pb.min() or pb.max() < pa.min():
            return False
    return True


def point_segment_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    t = float(np.clip(np.dot(p - a, ab) / (np.dot(ab, ab) + 1e-12), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def rect_gap(a: np.ndarray, b: np.ndarray) -> float:
    """Smallest distance between two oriented rectangles (0 if they touch or overlap)."""
    if rects_overlap(a, b):
        return 0.0
    d = math.inf
    for p, q in ((a, b), (b, a)):
        for i in range(4):
            for j in range(4):
                d = min(d, point_segment_dist(p[i], q[j], q[(j + 1) % 4]))
    return d


def point_rect_dist(pt: Sequence[float], r: np.ndarray) -> float:
    p = np.asarray(pt, dtype=float)
    inside = all(np.dot(p - r[i], ax) <= 0 for i, ax in enumerate(_outward_normals(r)))
    if inside:
        return 0.0
    return min(point_segment_dist(p, r[i], r[(i + 1) % 4]) for i in range(4))


def _outward_normals(r: np.ndarray) -> list[np.ndarray]:
    c = r.mean(axis=0)
    out = []
    for i in range(4):
        e = r[(i + 1) % 4] - r[i]
        n = np.array([e[1], -e[0]])
        n = n / (np.linalg.norm(n) + 1e-12)
        if np.dot(r[i] - c, n) < 0:
            n = -n
        out.append(n)
    return out


def to_viewer(pt: Sequence[float], pose: Sequence[float]) -> tuple[float, float]:
    """Map-frame point -> viewer frame (x forward, y left) for pose (x, y, yaw)."""
    dx, dy = pt[0] - pose[0], pt[1] - pose[1]
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return (c * dx + s * dy, -s * dx + c * dy)


def bearing(pt: Sequence[float], pose: Sequence[float]) -> float:
    """Angle of pt seen from pose, radians, positive to the left."""
    fx, fy = to_viewer(pt, pose)
    return math.atan2(fy, fx)


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi

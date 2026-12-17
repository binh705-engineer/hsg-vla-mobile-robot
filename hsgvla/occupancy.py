"""Nav2 occupancy map (pgm + yaml) helpers: free space, wall distance, regions, reachability."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from scipy import ndimage

from . import geometry as G

ROBOT_RADIUS = 0.37   # circumscribed radius of the 0.584 x 0.457 m footprint in nav2_params.yaml


class OccMap:
    def __init__(self, yaml_path: str | Path):
        yaml_path = Path(yaml_path)
        cfg = yaml.safe_load(yaml_path.read_text())
        img = np.array(Image.open(yaml_path.parent / cfg["image"]))
        self.res = float(cfg["resolution"])
        self.ox, self.oy = float(cfg["origin"][0]), float(cfg["origin"][1])
        self.h, self.w = img.shape
        # trinary: 254 free, 0 occupied, 205 unknown
        self.free = img > 250
        self.occ = img < 100
        self.path = str(yaml_path)

    # --- frames -----------------------------------------------------------------
    def to_cell(self, x: float, y: float) -> tuple[int, int]:
        return int(self.h - 1 - math.floor((y - self.oy) / self.res)), int(math.floor((x - self.ox) / self.res))

    def to_world(self, r: int, c: int) -> tuple[float, float]:
        return self.ox + (c + 0.5) * self.res, self.oy + (self.h - 1 - r + 0.5) * self.res

    def inside(self, r: int, c: int) -> bool:
        return 0 <= r < self.h and 0 <= c < self.w

    # --- derived maps -------------------------------------------------------------
    def cleaned(self, objects) -> "OccMap":
        """Copy with the footprints of movable base-world objects marked free.

        The sim map was built with the furniture present; moving furniture must not leave phantom walls.
        Only cells strictly inside each footprint (+3 cm) are cleared, so walls behind objects stay.
        """
        m = object.__new__(OccMap)
        m.__dict__.update(self.__dict__)
        free = self.free.copy()
        occ = self.occ.copy()
        for o in objects:
            if o.fixed:
                continue
            fp = G.rect_corners(o.x, o.y, o.yaw, o.length + 0.06, o.width + 0.06)
            mask = self.polygon_mask(fp)
            # do not clear cells that also belong to the long straight wall lines: keep occupied cells
            # that have >= 6 occupied neighbours along a row or column outside the footprint
            free |= mask & ~self._wall_like(mask)
            occ &= ~(mask & ~self._wall_like(mask))
        m.free, m.occ = free, occ
        return m

    def _wall_like(self, mask: np.ndarray) -> np.ndarray:
        outside_occ = self.occ & ~mask
        row = ndimage.convolve(outside_occ.astype(np.int16), np.ones((1, 13), np.int16), mode="constant")
        col = ndimage.convolve(outside_occ.astype(np.int16), np.ones((13, 1), np.int16), mode="constant")
        return self.occ & ((row >= 6) | (col >= 6))

    def polygon_mask(self, poly: np.ndarray) -> np.ndarray:
        rs, cs = zip(*(self.to_cell(x, y) for x, y in poly))
        r0, r1 = max(min(rs) - 1, 0), min(max(rs) + 2, self.h)
        c0, c1 = max(min(cs) - 1, 0), min(max(cs) + 2, self.w)
        mask = np.zeros((self.h, self.w), bool)
        if r0 >= r1 or c0 >= c1:
            return mask
        rr, cc = np.mgrid[r0:r1, c0:c1]
        xs = self.ox + (cc + 0.5) * self.res
        ys = self.oy + (self.h - 1 - rr + 0.5) * self.res
        inside = np.ones(rr.shape, bool)
        n = len(poly)
        # convex polygon test with consistent orientation
        sign = np.sign(np.cross(poly[1] - poly[0], poly[2] - poly[1]))
        for i in range(n):
            a, b = poly[i], poly[(i + 1) % n]
            cross = (b[0] - a[0]) * (ys - a[1]) - (b[1] - a[1]) * (xs - a[0])
            inside &= (cross * sign) >= 0
        mask[r0:r1, c0:c1] = inside
        return mask

    def wall_distance(self, extra_occ: np.ndarray | None = None) -> np.ndarray:
        """Metres from each cell to the nearest non-free cell (unknown counts as blocked)."""
        blocked = ~self.free
        if extra_occ is not None:
            blocked = blocked | extra_occ
        return ndimage.distance_transform_edt(~blocked) * self.res

    def reachable(self, extra_occ: np.ndarray | None, start_xy: tuple[float, float]) -> np.ndarray:
        """Cells the robot centre can reach from start without coming closer than ROBOT_RADIUS to an obstacle."""
        d = self.wall_distance(extra_occ)
        ok = d >= ROBOT_RADIUS
        lab, _ = ndimage.label(ok)
        r, c = self.to_cell(*start_xy)
        if not self.inside(r, c) or lab[r, c] == 0:
            return np.zeros_like(ok)
        return lab == lab[r, c]


# Named regions of the T-shaped hallway (map frame, metres). "north" is held out for the world-proxy split.
REGIONS = {
    "east":     lambda x, y: x > -3.4 and y < 1.6,
    "junction": lambda x, y: -9.8 <= x <= -3.4 and y < 1.6,
    "north":    lambda x, y: y >= 1.6 and -7.5 <= x <= -2.0,
    "west":     lambda x, y: x < -9.8,
}


def region_of(x: float, y: float) -> str:
    for name, f in REGIONS.items():
        if f(x, y):
            return name
    return "other"


def _obj_faces(path: str | Path, zmin: float = 0.05, zmax: float = 1.2):
    verts, faces = [], []
    for line in Path(path).read_text().splitlines():
        if line.startswith("v "):
            verts.append([float(t) for t in line.split()[1:4]])
        elif line.startswith("f "):
            faces.append([int(t.split("/")[0]) - 1 for t in line.split()[1:]])
    V = np.array(verts)
    out = []
    for f in faces:
        p = V[f]
        if p[:, 2].max() < zmin or p[:, 2].min() > zmax:
            continue
        out.append(p[:, :2])
    return out


def architecture_map(template: OccMap, mesh_paths) -> OccMap:
    """Occupancy from the wall/guard collision meshes only (no furniture), on the template map's grid.

    free = inside the template's known area (free or occupied) and not covered by a mesh face.
    The furniture-free free space is what layouts are sampled from.
    """
    from PIL import ImageDraw
    img = Image.new("L", (template.w, template.h), 0)
    d = ImageDraw.Draw(img)
    for path in mesh_paths:
        for poly in _obj_faces(path):
            pts = [tuple(reversed(template.to_cell(x, y))) for x, y in poly]
            if len(set(pts)) >= 3:
                d.polygon(pts, fill=255, outline=255)
            else:
                d.line(pts + pts[:1], fill=255, width=1)
    walls = np.array(img) > 0
    m = object.__new__(OccMap)
    m.__dict__.update(template.__dict__)
    # free = the connected wall-free region containing the hallway junction (mesh covers the outside)
    open_ = ~ndimage.binary_dilation(walls, iterations=1)
    lab, _ = ndimage.label(open_)
    r, c = template.to_cell(-5.0, 0.0)
    m.occ = walls
    m.free = lab == lab[r, c]
    m.path = template.path + " [architecture-only]"
    return m

"""Layout variants of the single hallway world.

What changes between layouts: furniture positions and headings, which instances are present, chair colours
(by swapping between the existing red/yellow/white chair assets), extra door slabs on straight walls, and room
numbers. Walls, the navigation guard and the two original doors stay. Entity names stay stable on purpose,
so that a policy which memorises names (the U59 failure) can be measured by the UUID-bias baseline.
"""
from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass, field

import numpy as np

from . import geometry as G
from .occupancy import REGIONS, ROBOT_RADIUS, OccMap, region_of
from .ontology import CHAIR_COLORS
from .rooms import rooms_from_doors
from .scene import Obj, Scene

DOOR_SIZE = (0.9, 0.12, 2.1)
CHECKPOINTS = {"east": (10.5, -0.5), "junction": (-5.0, -0.5), "north": (-5.0, 13.0), "west": (-14.0, -8.0)}


@dataclass
class LayoutConfig:
    regions: tuple[str, ...] = ("east", "junction", "west")   # where movable objects may go
    drop_prob: float = 0.2            # chance each movable instance is absent
    group_prob: float = 0.7           # chance chairs gather around the table
    extra_doors: tuple[int, int] = (2, 4)
    room_pool: tuple[int, int] = (101, 140)
    min_gap: float = 0.25             # between unrelated objects
    approach_reach: float = 0.9       # robot centre must reach within this of every footprint
    max_tries: int = 400


@dataclass
class Placer:
    free: OccMap
    rng: random.Random
    cfg: LayoutConfig
    placed: list[Obj] = field(default_factory=list)

    def __post_init__(self):
        self.dist = getattr(self.free, "_dist_cache", None)
        if self.dist is None:
            self.dist = self.free._dist_cache = self.free.wall_distance()
        gy, gx = np.gradient(self.dist)
        self.grad = (gx, -gy)   # +col is +x, +row is -y
        ok = self.free.free & np.isin(self._region_grid(), self.cfg.regions)
        self.cells = {}
        for lo, hi, key in ((0.03, 0.40, "wall"), (1.2, 9.0, "open")):
            rr, cc = np.nonzero(ok & (self.dist >= lo) & (self.dist <= hi))
            self.cells[key] = list(zip(rr.tolist(), cc.tolist()))

    def _region_grid(self):
        cache = getattr(self.free, "_region_cache", None)
        if cache is None:
            h, w = self.free.free.shape
            cache = np.full((h, w), "other", dtype=object)
            rr, cc = np.nonzero(self.free.free)
            for r, c in zip(rr, cc):
                cache[r, c] = region_of(*self.free.to_world(r, c))
            self.free._region_cache = cache
        return cache

    def fits(self, o: Obj, ignore: set[str] = frozenset(), gap: float | None = None) -> bool:
        fp = o.footprint()
        for x, y in np.vstack([fp, fp.mean(axis=0, keepdims=True)]):
            r, c = self.free.to_cell(x, y)
            if not self.free.inside(r, c) or not self.free.free[r, c]:
                return False
        mask = self.free.polygon_mask(fp)
        if not self.free.free[mask].all():
            return False
        g = self.cfg.min_gap if gap is None else gap
        return all(p.id in ignore or G.rect_gap(fp, p.footprint()) >= g for p in self.placed)

    def against_wall(self, o: Obj, door: bool = False) -> bool:
        """Put o flush against a wall, long side parallel to it."""
        depth = min(o.length, o.width)
        for _ in range(self.cfg.max_tries):
            r, c = self.rng.choice(self.cells["wall"])
            gx, gy = self.grad[0][r, c], self.grad[1][r, c]
            n = math.hypot(gx, gy)
            if n < 1e-6:
                continue
            nx, ny = gx / n, gy / n
            wx, wy = self.free.to_world(r, c)
            back = float(self.dist[r, c])
            off = depth / 2 + (0.0 if door else self.rng.uniform(0.04, 0.15))
            x, y = wx + (off - back) * nx, wy + (off - back) * ny
            along = math.atan2(nx, -ny)   # tangent to the wall
            snap = round(along / (math.pi / 2)) * (math.pi / 2)
            if abs(G.wrap(along - snap)) < math.radians(20):   # walls here are axis-aligned
                along = snap
                # normal of the snapped tangent, on the same side as the distance gradient
                cx, cy = -math.sin(along), math.cos(along)
                nx, ny = (cx, cy) if (cx * gx + cy * gy) >= 0 else (-cx, -cy)
                x, y = wx + (off - back) * nx, wy + (off - back) * ny
            o.yaw = along if o.length >= o.width else along + math.pi / 2
            if not door and self.rng.random() < 0.5:
                o.yaw += math.pi
            o.x, o.y = x, y
            if door and not self._straight_wall_behind(o):
                continue
            if self.fits(o):
                return True
        return False

    def _straight_wall_behind(self, door: Obj) -> bool:
        # the 0.9 m slab must have wall within 0.12 m behind both of its ends
        nx, ny = -math.sin(door.yaw), math.cos(door.yaw)
        tx, ty = math.cos(door.yaw), math.sin(door.yaw)
        for s in (-0.4, 0.0, 0.4):
            hit = False
            for sgn in (1, -1):
                px = door.x + s * tx + sgn * 0.14 * nx
                py = door.y + s * ty + sgn * 0.14 * ny
                r, c = self.free.to_cell(px, py)
                if self.free.inside(r, c) and not self.free.free[r, c]:
                    hit = True
            if not hit:
                return False
        return True

    def free_standing(self, o: Obj) -> bool:
        for _ in range(self.cfg.max_tries):
            if not self.cells["open"]:
                return False
            r, c = self.rng.choice(self.cells["open"])
            o.x, o.y = self.free.to_world(r, c)
            o.yaw = self.rng.uniform(-math.pi, math.pi)
            if self.fits(o, gap=0.6):
                return True
        return False

    def around(self, o: Obj, centre: Obj) -> bool:
        for _ in range(60):
            a = self.rng.uniform(-math.pi, math.pi)
            rad = max(centre.length, centre.width) / 2 + self.rng.uniform(0.35, 0.55)
            o.x, o.y = centre.x + rad * math.cos(a), centre.y + rad * math.sin(a)
            o.yaw = a + math.pi + self.rng.uniform(-0.3, 0.3)   # facing the table
            if self.fits(o, gap=0.08):
                return True
        return False


def generate_layout(base: Scene, free: OccMap, layout_id: str, split: str, seed: int,
                    cfg: LayoutConfig, room_numbers: list[str] | None = None) -> Scene:
    rng = random.Random(seed)
    for attempt in range(50):
        scene = _attempt(base, free, layout_id, split, rng, cfg, room_numbers)
        if scene is not None:
            scene.meta.update(seed=seed, attempt=attempt, regions=list(cfg.regions))
            return scene
    raise RuntimeError(f"layout {layout_id}: no valid placement after 50 attempts")


def _attempt(base, free, layout_id, split, rng, cfg, room_numbers):
    fixed = [copy.deepcopy(o) for o in base.objects if o.fixed]
    movable = [copy.deepcopy(o) for o in base.objects if not o.fixed]
    keep = []
    by_cat: dict[str, list[Obj]] = {}
    for o in movable:
        by_cat.setdefault(o.category, []).append(o)
    for cat, objs in by_cat.items():
        kept = [o for o in objs if rng.random() > cfg.drop_prob]
        if not kept:
            kept = [rng.choice(objs)]
        keep.extend(kept)
    # recolour chairs; guarantee at least two colours so attribute instructions exist
    chairs = [o for o in keep if o.category == "chair"]
    for ch in chairs:
        ch.color = rng.choice(CHAIR_COLORS)
        ch.model = f"eames_chair_{ch.color}"
    if len(chairs) >= 2 and len({c.color for c in chairs}) == 1:
        alt = [c for c in CHAIR_COLORS if c != chairs[0].color]
        chairs[-1].color = rng.choice(alt)
        chairs[-1].model = f"eames_chair_{chairs[-1].color}"

    placer = Placer(free, rng, cfg, placed=list(fixed))
    # extra doors on straight walls (any region: they are building features)
    doors = [o for o in fixed if o.category == "door"]
    n_extra = rng.randint(*cfg.extra_doors)
    wall_placer = Placer(free, rng, LayoutConfig(regions=tuple(REGIONS), max_tries=cfg.max_tries), placed=placer.placed)
    for k in range(n_extra):
        d = Obj(id=f"room_door_x{k}", model="room_door_101", category="door", color=rng.choice(("blue", "brown")),
                x=0, y=0, yaw=0, length=DOOR_SIZE[0], width=DOOR_SIZE[1], height=DOOR_SIZE[2], fixed=True)
        if wall_placer.against_wall(d, door=True) and all(G.rect_gap(d.footprint(), e.footprint()) > 2.0 for e in doors):
            d.model = "room_door_101" if d.color == "blue" else "room_door_102"
            placer.placed.append(d)
            doors.append(d)

    table = next((o for o in keep if o.category == "table"), None)
    order = sorted(keep, key=lambda o: -(o.length * o.width))
    grouped = table is not None and rng.random() < cfg.group_prob
    if grouped:
        if not placer.free_standing(table) and not placer.against_wall(table):
            return None
        placer.placed.append(table)
        order = [o for o in order if o is not table]
    for o in order:
        ok = False
        for _ in range(12):
            ok = False
            if grouped and o.category == "chair":
                ok = placer.around(o, table)
            if not ok:
                ok = placer.against_wall(o)
            if not ok:
                return None
            if _checkpoints_ok(free, placer.placed + [o]):
                break
            ok = False
        if not ok:
            return None
        placer.placed.append(o)

    objects = placer.placed
    if not _passable(free, objects, cfg):
        return None
    numbers = room_numbers or [str(n) for n in rng.sample(range(*cfg.room_pool), len(doors))]
    rooms = rooms_from_doors(doors, numbers[:len(doors)], free)
    return Scene(layout_id, split, objects, rooms, meta={})


def raster(free: OccMap, objects) -> np.ndarray:
    occ = np.zeros_like(free.free)
    for o in objects:
        occ |= free.polygon_mask(o.footprint())
    return occ


def _checkpoints_ok(free: OccMap, objects) -> bool:
    reach = free.reachable(raster(free, objects), CHECKPOINTS["junction"])
    return all(reach[free.to_cell(*xy)] for xy in CHECKPOINTS.values())


def _passable(free: OccMap, objects, cfg: LayoutConfig) -> bool:
    occ = raster(free, objects)
    reach = free.reachable(occ, CHECKPOINTS["junction"])
    for name, xy in CHECKPOINTS.items():
        r, c = free.to_cell(*xy)
        if not reach[r, c]:
            return False
    # every object must have a reachable robot-centre cell within approach_reach of its footprint
    rr, cc = np.nonzero(reach)
    pts = np.stack([free.ox + (cc + 0.5) * free.res, free.oy + (free.h - 1 - rr + 0.5) * free.res], axis=1)
    for o in objects:
        near = pts[np.linalg.norm(pts - np.array(o.xy), axis=1) < max(o.length, o.width) / 2 + cfg.approach_reach + 0.1]
        if not any(G.point_rect_dist(p, o.footprint()) <= cfg.approach_reach for p in near[::3]):
            return False
    return True


def sample_starts(free: OccMap, scene: Scene, rng: random.Random, k: int = 3) -> list[tuple[float, float, float]]:
    """Robot start poses: reachable, >= 0.5 m from anything, heading roughly along the corridor."""
    occ = raster(free, scene.objects)
    reach = free.reachable(occ, CHECKPOINTS["junction"])
    d = free.wall_distance(occ)
    rr, cc = np.nonzero(reach & (d >= 0.5))
    out = []
    while len(out) < k:
        i = rng.randrange(len(rr))
        x, y = free.to_world(rr[i], cc[i])
        reg = region_of(x, y)
        axis = {"east": 0.0, "junction": 0.0, "north": math.pi / 2}.get(reg, rng.choice((0.0, math.pi / 2)))
        yaw = G.wrap(axis + rng.choice((0.0, math.pi)) + rng.uniform(-0.3, 0.3))
        out.append((round(x, 3), round(y, 3), round(yaw, 4)))
    return out

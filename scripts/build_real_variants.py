#!/usr/bin/env python3
"""Benchmark worlds shaped like the REAL building: the real hallway map + the real scene graph (iphone1_v) as a
template, and variants of it (same corridors, rooms and furniture mix; objects kept, shuffled inside their place,
dropped or added). Written to data/bench_real; data/bench_v1 is untouched.

  python3 scripts/build_real_variants.py            # real_orig (1) + real_train (40) + real_test (20)

  real_orig   the scanned scene itself (objects whose pose is not on a free part of the map are re-placed in
              their place; the 2 elevators are left out: not a category the sensor model knows)
  real_train  variants, seeds 1000+  (may be used for training)
  real_test   variants, seeds 9000+  (held out: never used for training)
Each variant: every object kept where it is (p 0.4), moved to a free spot against a wall in the same place
(p 0.45) or dropped (p 0.15); table+chairs stay a group (jittered together); 0-4 extra objects of the real
category mix added in random places. A placement is kept only if it does not overlap other furniture or a
doorway and the corridor stays passable (0.55 m clearance) to every room door and corridor end.
The map is snapshotted (data/bench_real/map.pgm, with the scanned furniture cleared) so later map edits do not
change this benchmark. Use it with HSG_MAP=real (hsgvla.paths.load_maps) and --bench data/bench_real.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "real"))
from hsgvla.closed_loop import Planner  # noqa: E402
from hsgvla.instructions import GenConfig, generate  # noqa: E402
from hsgvla.layouts import CHECKPOINTS, raster, region_of, sample_starts  # noqa: E402
from hsgvla.occupancy import OccMap  # noqa: E402
from hsgvla.scene import Scene  # noqa: E402
from hsgvla import hallway_graph as H  # noqa: E402
import topo_places as T  # noqa: E402

SRC_MAP = "/home/binh/Downloads/skid_robot_v2/src/mapping/map/t2_real/hallway_map.yaml"
SRC_SCENE = ROOT / "results/real/iphone1_v/scene_owlv2-base/scene_graph.json"
SCOPE = dict(langs=("en",), relations=("near", "far", "near_room"))
P_KEEP, P_MOVE = 0.40, 0.45
CLEAR = 0.55


def snapshot_map(out: Path, objects) -> OccMap:
    raw = OccMap(SRC_MAP)
    m = raw.cleaned([o for o in objects if o.category != "door"])
    img = np.full((m.h, m.w), 205, np.uint8)
    img[m.free] = 254
    img[m.occ] = 0
    Image.fromarray(img).save(out / "map.pgm")
    cfg = Path(SRC_MAP).read_text().replace("hallway_map.pgm", "map.pgm")
    (out / "map.yaml").write_text(cfg)
    return OccMap(out / "map.yaml")


class Placer:
    def __init__(self, m: OccMap, scene: Scene):
        self.m = m
        self.rooms = scene.rooms
        doors = [o for o in scene.objects if o.category == "door"]
        pl = Planner(m, Scene(scene.layout_id, scene.split, doors, scene.rooms, {}))
        places, label, _ = T.build(pl, Scene(scene.layout_id, scene.split, doors, scene.rooms, {}))
        self.places = places
        self.place_rc = [pl.rc[p.cells] for p in places]
        self.wd = m.wall_distance(np.zeros_like(m.free))
        gy, gx = np.gradient(ndimage.gaussian_filter(self.wd, 2))
        self.wall_yaw = np.arctan2(-gy, gx) + math.pi / 2          # long side along the wall
        self.goals = [CHECKPOINTS[k] for k in CHECKPOINTS] + [tuple(r.approach[:2]) for r in scene.rooms]
        self.base_reach = self.reach([])

    def place_of(self, x, y) -> int:
        d = [np.min(np.linalg.norm(self.m_xy(rc) - (x, y), axis=1)) for rc in self.place_rc]
        return int(np.argmin(d))

    def m_xy(self, rc):
        return np.stack([self.m.ox + (rc[:, 1] + 0.5) * self.m.res, self.m.oy + (self.m.h - 1 - rc[:, 0] + 0.5) * self.m.res], 1)

    def reach(self, objs) -> set:
        d = self.m.wall_distance(raster(self.m, objs))
        lab, _ = ndimage.label(d >= CLEAR)
        r0, c0 = self.m.to_cell(*CHECKPOINTS["junction"])
        out = set()
        for gi, xy in enumerate(self.goals):
            r, c = self.m.to_cell(*xy)
            win = lab[max(0, r - 4):r + 5, max(0, c - 4):c + 5]
            if lab[r0, c0] and (win == lab[r0, c0]).any():
                out.add(gi)
        return out

    def free_spot(self, o, objs, rc_pool, rng, tries=60):
        from hsgvla.geometry import point_rect_dist
        lo, hi = min(o.length, o.width) / 2 + 0.05, min(o.length, o.width) / 2 + 0.35
        wd = self.wd[rc_pool[:, 0], rc_pool[:, 1]]
        cand = rc_pool[(wd >= lo) & (wd <= hi)]
        if not len(cand):
            return None
        occ = raster(self.m, objs)
        occ_d = ndimage.binary_dilation(occ, iterations=5) if occ.any() else occ
        for _ in range(tries):
            r, c = cand[rng.randrange(len(cand))]
            p = copy.copy(o)
            p.x, p.y = self.m.to_world(int(r), int(c))
            p.yaw = float(self.wall_yaw[r, c]) + rng.choice((0.0, math.pi))
            mine = raster(self.m, [p])
            if (mine & occ_d).any() or (mine & ~self.m.free).sum() > 0.2 * mine.sum():
                continue
            fp = p.footprint()
            if any(point_rect_dist(rm.approach[:2], fp) < 1.2 for rm in self.rooms):
                continue
            if not self.base_reach <= self.reach(objs + [p]):
                continue
            return p
        return None

    def valid(self, o, objs) -> bool:
        mine = raster(self.m, [o])
        if not mine.any() or (mine & ~self.m.free).sum() > 0.5 * mine.sum():
            return False
        occ = raster(self.m, objs)
        return not (mine & occ).any()


def make_variant(base: Scene, P: Placer, obj_place: dict, lid: str, split: str, seed: int, orig: bool) -> Scene:
    rng = random.Random(seed)
    doors = [o for o in base.objects if o.category == "door"]
    movable = [o for o in base.objects if o.category not in ("door", "elevator")]
    group = [o for o in movable if o.category in ("table", "chair") and P.place_of(o.x, o.y) == P.place_of(
        *next(t for t in movable if t.category == "table").xy)]
    gids = {o.id for o in group}
    objs = []
    # table + chairs: kept as one group, shifted together (or all kept)
    if not orig and rng.random() >= 0.15:
        dx, dy = (rng.uniform(-0.4, 0.4), rng.uniform(-0.4, 0.4)) if rng.random() < 0.6 else (0.0, 0.0)
        for o in group:
            p = copy.copy(o)
            p.x, p.y = o.x + dx, o.y + dy
            if P.valid(p, objs) or P.valid(o, objs):
                objs.append(p if P.valid(p, objs) else copy.copy(o))
    elif orig:
        objs += [copy.copy(o) for o in group if P.valid(o, objs)]
    for o in rng.sample(movable, len(movable)) if not orig else movable:
        if o.id in gids:
            continue
        ip = obj_place.get(o.id, P.place_of(o.x, o.y))
        u = rng.random() if not orig else 0.0
        if u < P_KEEP and P.valid(o, objs) and P.base_reach <= P.reach(objs + [o]):
            objs.append(copy.copy(o))
            continue
        if u >= P_KEEP + P_MOVE:
            continue          # dropped
        p = P.free_spot(o, objs, P.place_rc[ip], rng)
        if p is not None:
            objs.append(p)
    if not orig:
        cats = Counter(o.category for o in movable if o.category not in ("table", "chair"))
        pool = [c for c, k in cats.items() for _ in range(k)]
        tmpl = {o.category: o for o in movable}
        for k in range(rng.randrange(5)):
            c = rng.choice(pool)
            p = copy.copy(tmpl[c])
            p.id = f"real_extra_{c}_{k}"
            q = P.free_spot(p, objs, P.place_rc[rng.randrange(len(P.places))], rng)
            if q is not None:
                objs.append(q)
    return Scene(lid, split, doors + objs, base.rooms, dict(base.meta, template="iphone1_v", seed=seed))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data/bench_real"))
    ap.add_argument("--n-train", type=int, default=40)
    ap.add_argument("--n-test", type=int, default=20)
    ap.add_argument("--per", type=int, default=20, help="instructions per layout")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    base = Scene.from_json(json.loads(SRC_SCENE.read_text()))
    shutil.copy(SRC_SCENE, out / "template_scene_graph.json")
    m = snapshot_map(out, base.objects)
    P = Placer(m, base)
    topo = json.loads((SRC_SCENE.parent.parent / "places_topo.json").read_text())
    pid_idx = {p.pid: i for i, p in enumerate(P.places)}
    obj_place = {oid: pid_idx[pid] for pid, d in topo.items() if pid in pid_idx for oid in d["objects"]}
    print("places", [p.pid for p in P.places], "mapped objects", len(obj_place))
    jobs = [("real_orig", 0, 0, True)] + [("real_train", i, 1000 + i, False) for i in range(a.n_train)] + \
           [("real_test", i, 9000 + i, False) for i in range(a.n_test)]
    layouts, insts = [], []
    for split, i, seed, orig in jobs:
        lid = f"{split}_{i:03d}"
        sc = make_variant(base, P, obj_place, lid, split, seed, orig)
        rng = random.Random(seed * 7 + 1)
        starts = sample_starts(m, sc, rng, k=3)
        ins = generate(sc, starts, a.per * (3 if orig else 1), GenConfig(**SCOPE), rng, region_of)
        d = sc.to_json()
        d["starts"] = starts
        layouts.append(d)
        for j, x in enumerate(ins):
            x["id"] = f"{lid}_{j:03d}"
            x["split"] = split
        insts.extend(ins)
        print(lid, "objects", len(sc.objects), Counter(o.category for o in sc.objects).most_common(4), "inst", len(ins), flush=True)
    (out / "layouts.jsonl").write_text("\n".join(json.dumps(d) for d in layouts) + "\n")
    (out / "instructions.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in insts) + "\n")
    print(len(layouts), "layouts", len(insts), "instructions")


if __name__ == "__main__":
    main()

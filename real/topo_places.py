"""Places for the real hallway cut by corridor shape: junctions, straight stretches, door zones, dead ends.

The corridor's centre line (thinned free space) gives the topology: a skeleton pixel with 3+ branches is a junction,
one with a single neighbour is a dead end. Short side branches (wide spots, notches, objects) are pruned first.
  door_<n>   free cells within DOOR_R of a room door's approach pose (as in hsgvla.hallway_graph)
  junction_k cells within JUNC_R of a junction centre
  seg_k      a stretch of corridor between junctions / door zones; "end" when it leads to a dead end
Every free cell belongs to the stretch whose centre line is nearest along the floor (geodesic).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage
from scipy.sparse.csgraph import dijkstra

from hsgvla.hallway_graph import Place

DOOR_R = 2.5
JUNC_R = 2.5
SPUR_M = 3.0


def thin(img: np.ndarray) -> np.ndarray:
    """Zhang-Suen thinning (numpy)."""
    im = img.astype(np.uint8).copy()
    while True:
        changed = False
        for step in (0, 1):
            p = np.pad(im, 1)
            P2, P3, P4, P5 = p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:], p[2:, 2:]
            P6, P7, P8, P9 = p[2:, 1:-1], p[2:, :-2], p[1:-1, :-2], p[:-2, :-2]
            nb = [P2, P3, P4, P5, P6, P7, P8, P9]
            B = sum(n.astype(int) for n in nb)
            A = sum(((nb[i] == 0) & (nb[(i + 1) % 8] == 1)).astype(int) for i in range(8))
            if step == 0:
                c = (P2 * P4 * P6 == 0) & (P4 * P6 * P8 == 0)
            else:
                c = (P2 * P4 * P8 == 0) & (P2 * P6 * P8 == 0)
            rm = (im == 1) & (B >= 2) & (B <= 6) & (A == 1) & c
            if rm.any():
                im[rm] = 0
                changed = True
        if not changed:
            return im.astype(bool)


def _deg(sk):
    """Branch count of each skeleton pixel: 0->1 transitions around its 8 neighbours (a diagonal staircase is 2, not 3)."""
    p = np.pad(sk.astype(int), 1)
    nb = [p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:], p[2:, 2:], p[2:, 1:-1], p[2:, :-2], p[1:-1, :-2], p[:-2, :-2]]
    A = sum(((nb[i] == 0) & (nb[(i + 1) % 8] == 1)).astype(int) for i in range(8))
    B = sum(nb)
    A = np.where((B > 0) & (A == 0), 8, A)   # fully surrounded
    return np.where(sk, A, 0)


def _nbcount(sk):
    return ndimage.convolve(sk.astype(int), np.ones((3, 3), int), mode="constant") - sk


def prune(sk: np.ndarray, spur: int) -> np.ndarray:
    """Remove side branches shorter than spur pixels that end in a dead end (repeat until none)."""
    sk = sk.copy()
    for _ in range(20):
        br = sk & (_deg(sk) >= 3)
        brd = ndimage.binary_dilation(br, np.ones((3, 3)))
        arms = sk & ~brd
        lab, n = ndimage.label(arms, np.ones((3, 3)))
        if n == 0:
            break
        ends = sk & (_nbcount(sk) == 1)
        sizes = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
        has_end = ndimage.maximum(ends, lab, range(1, n + 1))
        touch = ndimage.maximum(ndimage.binary_dilation(brd, np.ones((3, 3))), lab, range(1, n + 1))
        kill = [k + 1 for k in range(n) if has_end[k] and touch[k] and sizes[k] < spur]
        if not kill:
            break
        sk[np.isin(lab, kill)] = False
        sk = thin(sk)
        # drop the stub left where the arm met the branch
        for _ in range(3):
            e = sk & (_nbcount(sk) <= 1)
            lab2, n2 = ndimage.label(sk, np.ones((3, 3)))
            sk &= ~(e & (ndimage.sum(np.ones_like(lab2), lab2, lab2) > spur))
    return sk


def build(planner, scene, door_r=DOOR_R, junc_r=JUNC_R, spur_m=SPUR_M, min_seg_m2=4.0):
    m, ok = planner.free, planner.ok
    res = m.res
    # smooth the floor so objects and wall notches do not make loops or side branches
    area = ndimage.binary_fill_holes(ndimage.binary_closing(ok, np.ones((7, 7)), iterations=2) | ok)
    sk = prune(thin(area), int(spur_m / res)) & ok
    d = _deg(sk)
    xy, n = planner.xy, len(planner.xy)
    rc = planner.rc
    on_sk = sk[rc[:, 0], rc[:, 1]]
    # junction centres: clusters of branch pixels
    br = sk & (d >= 3)
    lab, nj = ndimage.label(ndimage.binary_dilation(br, np.ones((3, 3)), iterations=int(1.0 / res)))
    jc = [np.argwhere(br & (lab == k)).mean(0) for k in range(1, nj + 1)]
    jxy = [m.to_world(int(r), int(c)) for r, c in jc]
    ends_rc = np.argwhere(sk & ((_nbcount(sk) == 1) | (_deg(sk) == 1)))
    label = -np.ones(n, int)
    places: list[Place] = []
    for r in scene.rooms:
        ax, ay = r.approach[:2]
        cells = np.nonzero((np.linalg.norm(xy - (ax, ay), axis=1) < door_r) & (label < 0))[0]
        if len(cells):
            label[cells] = len(places)
            places.append(Place(f"door_{r.number}", "door", r.number, (ax, ay), cells))
    for k, (x, y) in enumerate(jxy):
        cells = np.nonzero((np.linalg.norm(xy - (x, y), axis=1) < junc_r) & (label < 0))[0]
        if len(cells):
            label[cells] = len(places)
            places.append(Place(f"junction_{k + 1}", "junction", None, (x, y), cells))
    # stretches: centre-line pieces outside doors/junctions; each cell goes to the nearest piece along the floor
    rest_sk = np.nonzero(on_sk & (label < 0))[0]
    skimg = np.zeros_like(sk)
    skimg[rc[rest_sk, 0], rc[rest_sk, 1]] = True
    slab, ns = ndimage.label(skimg, np.ones((3, 3)))
    piece = slab[rc[:, 0], rc[:, 1]]
    srcs = np.nonzero(piece > 0)[0]
    _, _, src = dijkstra(planner.graph, directed=False, indices=srcs, min_only=True, return_predecessors=True)
    free_rest = np.nonzero(label < 0)[0]
    owner = np.where(src[free_rest] >= 0, piece[np.maximum(src[free_rest], 0)], 0)
    end_pieces = {int(slab[r, c]) for r, c in ends_rc if slab[r, c] > 0}
    base = len(places)
    for k in range(1, ns + 1):
        cells = free_rest[owner == k]
        if len(cells) < int(1.0 / res ** 2):   # under ~1 m2: a scrap, joins its neighbour below
            continue
        kind = "end" if k in end_pieces else "segment"
        label[cells] = len(places)
        places.append(Place(f"seg_{len(places) - base + 1}", kind, None, tuple(xy[cells].mean(0)), cells))
    # leftovers (scraps, cells with no centre line) -> neighbouring place
    for _ in range(200):
        left = np.nonzero(label < 0)[0]
        if not len(left):
            break
        g = planner.graph.tocoo()
        a, b = g.row, g.col
        mask = (label[a] < 0) & (label[b] >= 0)
        if not mask.any():
            break
        label[a[mask]] = label[b[mask]]
    def link():
        for p in places:
            p.neighbours = set()
        g = planner.graph.tocoo()
        a, b = label[g.row], label[g.col]
        from collections import Counter
        cnt = Counter(zip(a[a != b].tolist(), b[a != b].tolist()))
        for (i, j), k in cnt.items():
            if i >= 0 and j >= 0 and k >= 20:   # a real opening (~0.5 m of shared border), not a corner touch
                places[i].neighbours.add(j)
                places[j].neighbours.add(i)
    link()
    # a short stretch next to another stretch is part of it (e.g. the bit between a door zone and a dead end)
    small = int(min_seg_m2 / res ** 2)
    for i, p in enumerate(places):
        if p.kind in ("segment", "end") and (label == i).sum() < small:
            nb = [j for j in p.neighbours if places[j].kind in ("segment", "end") and (label == j).sum() >= small]
            if nb:
                label[label == i] = nb[0]
                places[nb[0]].kind = "end" if "end" in (p.kind, places[nb[0]].kind) else "segment"
    keep = sorted(set(label[label >= 0].tolist()))
    remap = {o: k for k, o in enumerate(keep)}
    places = [places[o] for o in keep]
    label = np.array([remap.get(int(v), -1) for v in label])
    k = 0
    for i, p in enumerate(places):
        p.cells = np.nonzero(label == i)[0]
        if p.kind in ("segment", "end"):
            k += 1
            p.pid = f"seg_{k}"
            p.center = tuple(xy[p.cells].mean(0))
    link()
    # kind "end": its centre line runs out in a dead end (set when the stretch was made)
    return places, label, sk
    g = planner.graph.tocoo()
    a, b = label[g.row], label[g.col]
    for i, j in set(zip(a[a != b].tolist(), b[a != b].tolist())):
        if i >= 0 and j >= 0:
            places[i].neighbours.add(j)
            places[j].neighbours.add(i)
    return places, label, sk

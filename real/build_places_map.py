#!/usr/bin/env python3
"""Regions (places) of the scene graph on an aligned Nav2 map, same method as real/build_places.py (13/12):
corridor centre line (Zhang-Suen skeleton, spurs < 3 m pruned) -> junction zones (r 2.5 m), door zones (r 2.5 m
around each room's stand point), stretches between them (seg / end; < 4 m2 merged); objects attach to their place.

  python3 real/build_places_map.py /path/map.yaml
Uses results/real/maps/<map>/scene_graph_snapped.json (hallway frame) + align.json; writes in that folder:
scene_graph_mapframe.json (objects AND rooms in the map frame), places_topo.json, places_topo.png, places_topo_noline.png.
"""
import sys, json, math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
from hsgvla.occupancy import OccMap
from hsgvla.scene import Scene
from hsgvla.closed_loop import Planner
from hsgvla import hallway_graph as H
import topo_places as T
from scipy import ndimage as _nd
def _fill_small(a, *k, **kw):
    # the new maps have a loop corridor round an inner courtyard; filling every hole would fill the courtyard and
    # push the centre line off the floor. Fill only holes < 2 m2 (objects, notches), as on the old hallway map.
    full = _nd.binary_fill_holes(a); holes = full & ~a
    lab, n = _nd.label(holes); sz = _nd.sum(holes, lab, range(1, n + 1))
    small = np.isin(lab, 1 + np.nonzero(sz < 800)[0])
    return a | small
import types
T.ndimage = types.SimpleNamespace(**{k: getattr(_nd, k) for k in dir(_nd) if not k.startswith("_")})
T.ndimage.binary_fill_holes = _fill_small
from mapxf import MapXF
y = Path(sys.argv[1]).resolve(); out = ROOT / "results/real/maps" / y.stem
X = MapXF(out / "align.json")
d = json.loads((out / "scene_graph_snapped.json").read_text())
for o in d["objects"]:
    o["x"], o["y"], o["yaw"] = [round(v, 3) for v in X.h2a(o["x"], o["y"], o["yaw"])]
for r in d["rooms"]:
    r["door_xy"] = [round(v, 3) for v in X.h2a(*r["door_xy"])[:2]]
    ax, ay, ayaw = X.h2a(*r["approach"]); r["approach"] = [round(ax, 3), round(ay, 3), round(math.remainder(ayaw, math.tau), 4)]
d["meta"]["frame"] = y.name
(out / "scene_graph_mapframe.json").write_text(json.dumps(d, indent=1))
import hsgvla.closed_loop as CL
CL.CHECKPOINTS = dict(CL.CHECKPOINTS, junction=tuple(X.h2a(*CL.CHECKPOINTS["junction"][:2])[:2]))   # flood-fill seed in this frame
m = OccMap(str(y)); sc = Scene.from_json(d); pl = Planner(m, sc)
places, label, sk = T.build(pl, sc)
curves = []
# merge places by hand (manual.yaml merge_places: new_pid: [pids]), e.g. a wide room the centre line splits up
import yaml
man = yaml.safe_load((out / "manual.yaml").read_text()) if (out / "manual.yaml").exists() else {}
for new_pid, pids in ((man or {}).get("merge_places") or {}).items():
    idx = [i for i, p in enumerate(places) if p.pid in pids]
    if len(idx) < 2:
        print(f"  merge {new_pid}: only {len(idx)} of {pids} found, skipped"); continue
    keep = idx[0]; P0 = places[keep]
    for i in idx[1:]:
        P0.cells = np.concatenate([P0.cells, places[i].cells]); P0.neighbours |= places[i].neighbours
        label[label == i] = keep
    P0.neighbours = {places[i].pid for i in P0.neighbours} - set(pids)
    w = pl.xy[P0.cells]; P0.center = tuple(w.mean(0)); P0.pid = new_pid; P0.kind = "segment"
    for q in places:
        if q is not P0:
            q.neighbours = {(places[i].pid if isinstance(i, (int, np.integer)) else i) for i in q.neighbours}
            q.neighbours = {new_pid if x in pids else x for x in q.neighbours}
    print(f"  merged {pids} -> {new_pid}")
    # one region: its centre line is one smooth curve between the points where the corridor line leaves it,
    # bending through the region's centre (not the branching skeleton of a wide room)
    rcm = pl.rc[P0.cells]; inside = np.zeros_like(sk); inside[rcm[:, 0], rcm[:, 1]] = True
    sk = sk.copy(); sk[inside] = False
    grown = _nd.binary_dilation(inside, np.ones((3, 3)))
    ends = np.argwhere(sk & grown)
    if len(ends):
        lab_e, ne = _nd.label(sk & grown, np.ones((3, 3)))
        ends = [np.argwhere(lab_e == k).mean(0) for k in range(1, ne + 1)]
        cr = np.array(m.to_cell(*P0.center), float)
        curves.append((ends, cr))
    gone = set(idx[1:]); remap = {}; newp = []
    for i, p in enumerate(places):
        if i not in gone:
            remap[i] = len(newp); newp.append(p)
    lab2 = -np.ones_like(label)
    for i, j in remap.items():
        lab2[label == i] = j
    label = lab2; places = newp
pidx = {p.pid: i for i, p in enumerate(places)}
for p in places:
    p.neighbours = {pidx[x] if isinstance(x, str) else x for x in p.neighbours if not isinstance(x, str) or x in pidx}
# neighbours: the builder's links plus any place the corridor centre line runs straight into (small door zones such
# as door_213 were otherwise left with no link)
G = -np.ones(m.free.shape, int); G[pl.rc[:, 0], pl.rc[:, 1]] = label
S2 = np.where(sk, G, -1)
for a, b in ((S2[:, :-1], S2[:, 1:]), (S2[:-1, :], S2[1:, :]), (S2[:-1, :-1], S2[1:, 1:]), (S2[:-1, 1:], S2[1:, :-1])):
    msk = (a >= 0) & (b >= 0) & (a != b)
    for i, j in set(zip(a[msk].tolist(), b[msk].tolist())):
        places[i].neighbours.add(j); places[j].neighbours.add(i)
H.attach(places, label, pl, sc.objects)
for p in places:
    print(p.pid, p.kind, [round(c, 1) for c in p.center], len(p.cells), p.objects)
pal = [(230,159,0),(86,180,233),(0,158,115),(240,228,66),(0,114,178),(213,94,0),(204,121,167),(255,170,120),(120,200,120),(200,120,120),(120,120,200),(200,200,120)]
COL = {'chair':(230,60,60),'table':(60,120,230),'bench':(240,160,30),'cabinet':(140,90,40),'plant':(40,170,70),'shelf':(150,60,200),'trash_bin':(90,90,90),'elevator':(255,120,0)}
F = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 22)
f3 = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 15)
S = 3
for red in (True, False):
    base = np.full((m.h, m.w, 3), 205, np.uint8); base[m.free] = 255; base[m.occ] = 0
    for i, p in enumerate(places):
        rc = pl.rc[p.cells]; col = np.array(pal[i % len(pal)]); base[rc[:, 0], rc[:, 1]] = (0.55 * col + 0.45 * 255).astype(np.uint8)
    if red:
        base[sk] = (200, 0, 0)
    im = Image.fromarray(base).resize((m.w * S, m.h * S), Image.NEAREST); dr = ImageDraw.Draw(im)
    if red:
        for ends, cr in curves:      # quadratic Bezier end -> (through the centre) -> end, for each pair of exits
            for a in range(len(ends)):
                for b in range(a + 1, len(ends)):
                    A, B = ends[a], ends[b]; K = 2 * cr - (A + B) / 2
                    t = np.linspace(0, 1, 60)[:, None]
                    pts = (1 - t) ** 2 * A + 2 * (1 - t) * t * K + t ** 2 * B
                    dr.line([(c * S + S / 2, r * S + S / 2) for r, c in pts], fill=(200, 0, 0), width=S)
    for o in sc.objects:
        r, c = m.to_cell(o.x, o.y)
        if o.category == 'door':
            dr.rectangle([c*S-7, r*S-7, c*S+7, r*S+7], outline=(0, 0, 255), width=3); continue
        col = COL.get(o.category, (255, 0, 0)); dr.ellipse([c*S-7, r*S-7, c*S+7, r*S+7], fill=col, outline=(0, 0, 0))
        dr.text((c*S+9, r*S-8), o.id.replace('real_', ''), fill=tuple(int(v * 0.7) for v in col), font=f3)
    for p in places:
        r, c = m.to_cell(*p.center); dr.text((c*S-40, r*S-10), p.pid, fill=(0, 0, 0), font=F)
    rr, cc = np.nonzero(m.free | m.occ)
    im = im.crop((cc.min()*S-20, rr.min()*S-20, cc.max()*S+20, rr.max()*S+20))
    im.save(out / ('places_topo.png' if red else 'places_topo_noline.png'))
json.dump({p.pid: dict(kind=p.kind, center=[round(c, 2) for c in p.center], objects=p.objects,
                       neighbours=sorted(places[q].pid for q in p.neighbours)) for p in places},
          open(out / 'places_topo.json', 'w'), indent=1)
print(len(places), 'places ->', out / 'places_topo.png')

# scene tree (building -> places -> objects), as real/scene_tree.py; places without objects are listed but empty
import subprocess
col = {'door': '#cfe3ff', 'junction': '#ffd9b3', 'segment': '#e2f0d9', 'end': '#e2f0d9'}
ocol = {'chair': '#f4b6b6', 'table': '#b9cff5', 'bench': '#fbe0a8', 'cabinet': '#d9c3a8', 'plant': '#b8e3c0',
        'shelf': '#d6c0ef', 'trash_bin': '#d0d0d0', 'elevator': '#ffcf99', 'door': '#9fc3ff'}
O = {o.id: o for o in sc.objects}
L = ['digraph G { rankdir=LR; nodesep=0.18; ranksep=2.2; node [fontname="DejaVu Sans", fontsize=20, style="filled,rounded", shape=box, width=2.6, height=0.75, margin="0.25,0.12", penwidth=1.5]; edge [penwidth=1.6, arrowsize=0.9];',
     'building [label="Floor 2", fillcolor="#444444", fontcolor=white, fontsize=34, width=3.2, height=1.4];']
for p in places:
    if not p.objects:
        continue
    L.append(f'"{p.pid}" [label="{p.pid}", fillcolor="{col[p.kind]}", fontsize=26, width=3.0, height=1.0];')
    L.append(f'building -> "{p.pid}";')
    for oid in p.objects:
        o = O[oid]
        name = f'room {oid[-3:]} door' if o.category == 'door' else f'{o.category} {oid.split("_")[-1]}'
        L.append(f'"{oid}" [label="{name}", fillcolor="{ocol.get(o.category, "#eeeeee")}"];')
        L.append(f'"{p.pid}" -> "{oid}";')
L.append('}')
(out / 'scene_tree.dot').write_text('\n'.join(L))
subprocess.run(['dot', '-Tpng', '-Gdpi=110', str(out / 'scene_tree.dot'), '-o', str(out / 'scene_tree.png')], check=True)
subprocess.run(['dot', '-Tpdf', str(out / 'scene_tree.dot'), '-o', str(out / 'scene_tree.pdf')], check=True)
print(out / 'scene_tree.png')

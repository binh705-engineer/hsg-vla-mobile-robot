#!/usr/bin/env python3
"""Scene graph + places (regions, door stand points) of the hallway map expressed in the A10_t2 map frame, with a
coverage check (is each point on known free space of A10?) and an overlay picture. Reference copies: at run time
run_policy_real.py keeps planning in the hallway frame and converts only at the Nav2 boundary (real/mapxf.py)."""
import json, math, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
from hsgvla.occupancy import OccMap
from mapxf import MapXF
SD = HERE.parent / "results/real/iphone1_v"
OUT = HERE.parent / "results/real/a10"
A10 = "/home/binh/Downloads/skid_robot_v2/src/mapping/map/A10_t2/map_A10_t2.yaml"
X, m = MapXF(), OccMap(A10)
from PIL import Image
raw = np.asarray(Image.open(A10.replace(".yaml", ".pgm")))

def state(x, y):
    r, c = m.to_cell(x, y)
    if not (0 <= r < m.h and 0 <= c < m.w): return "outside"
    v = raw[r, c]
    return "free" if v > 250 else "wall" if v < 50 else "unknown"

sg = json.loads((SD / "scene_owlv2-base/scene_graph.json").read_text())
bad = []
for o in sg["objects"]:
    o["x"], o["y"], o["yaw"] = [round(v, 3) for v in X.h2a(o["x"], o["y"], o["yaw"])]
    s = state(o["x"], o["y"])
    if s in ("outside", "unknown"): bad.append((o["id"], s))
for r in sg["rooms"]:
    x, y, _ = X.h2a(*r["door_xy"]); r["door_xy"] = [round(x, 3), round(y, 3)]
    ax, ay, ayaw = X.h2a(*r["approach"]); r["approach"] = [round(ax, 3), round(ay, 3), round(math.remainder(ayaw, math.tau), 4)]
    if state(ax, ay) != "free": bad.append(("approach " + r["number"], state(ax, ay)))
sg["meta"]["frame"] = "A10_t2 map (converted from hallway_map by real/to_a10.py)"
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "scene_graph_a10.json").write_text(json.dumps(sg, indent=1))
P = json.loads((SD / "places_topo.json").read_text())
for k, v in P.items():
    x, y, _ = X.h2a(*v["center"]); v["center"] = [round(x, 3), round(y, 3)]
    if state(x, y) != "free": bad.append((k, state(x, y)))
(OUT / "places_topo_a10.json").write_text(json.dumps(P, indent=1))
print("not on known free space of A10:", bad or "none")
# overlay
from PIL import ImageDraw
im = Image.fromarray(raw).convert("RGB").resize((m.w * 2, m.h * 2), Image.NEAREST); d = ImageDraw.Draw(im)
def px(x, y):
    r, c = m.to_cell(x, y); return c * 2 + 1, r * 2 + 1
for o in sg["objects"]:
    u, v = px(o["x"], o["y"]); d.ellipse((u - 4, v - 4, u + 4, v + 4), fill=(0, 150, 0))
for k, v in P.items():
    u, w = px(*v["center"]); col = (200, 0, 0) if v["kind"] == "door" else (0, 70, 220)
    d.rectangle((u - 6, w - 6, u + 6, w + 6), outline=col, width=3); d.text((u + 8, w - 6), k, fill=col)
for r in sg["rooms"]:
    u, v = px(*r["approach"][:2]); d.polygon([(u, v - 8), (u - 7, v + 6), (u + 7, v + 6)], fill=(230, 120, 0))
    d.text((u + 8, v + 4), "stand " + r["number"], fill=(230, 120, 0))
im.save(OUT / "a10_scene.png"); print(OUT / "a10_scene.png")

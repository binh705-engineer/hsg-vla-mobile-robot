#!/usr/bin/env python3
"""Build a scene graph of the real corridor from views saved by record_views.py (OWLv2, offline, laptop GPU).

  .venv_det/bin/python real/build_scene_graph.py results/real/hall1 [--thr 0.2] [--max-depth 5]

Per view: OWLv2 boxes -> class-agnostic NMS -> depth (re-projected into the RGB image) -> map (x, y).
Across views: detections within --merge m of each other are one object; its category is the score-weighted vote and
its position the score-weighted median. Objects need >= --min-views views (default 2) to be kept.

Outputs in <session>/scene_<model>/:
  scene_graph.json   hsgvla Scene format (layout_id = session, rooms from config/rooms_real.yaml)
  objects.json       per object: votes, views, score, spread (for checking)
  map.png            the Nav2 map with rooms, robot capture poses and objects
  det/view_XXXX.jpg  boxes on each image
"""
from __future__ import annotations

import argparse
import json
import yaml
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(HERE))
from camgeom import box_depth, box_to_frame, depth_in_rgb  # noqa: E402
from eval_detector import PROMPTS, Detector, nms  # noqa: E402
from hsgvla.occupancy import OccMap  # noqa: E402
from hsgvla.rooms import load_rooms_yaml  # noqa: E402
from hsgvla.scene import Obj, Scene  # noqa: E402

MAP_YAML = "/home/binh/Downloads/skid_robot_v2/src/mapping/map/t2_real/hallway_map.yaml"
DEFAULT_SIZE = {"chair": (0.6, 0.6, 0.9), "table": (0.9, 0.9, 0.75), "bench": (1.6, 0.5, 0.8), "cabinet": (0.8, 0.45, 1.8),
                "plant": (0.5, 0.5, 1.2), "shelf": (1.0, 0.4, 1.8), "notice_board": (1.0, 0.1, 1.2),
                "trash_bin": (0.45, 0.45, 0.75), "recycle_bin": (0.5, 0.5, 0.85), "door": (1.0, 0.1, 2.1),
                "elevator": (1.4, 0.2, 2.2)}
# real-only extra queries (not in the sim ontology): category -> OWLv2 text
EXTRA_QUERIES = {"elevator": "elevator doors"}
COLORS = dict(zip(PROMPTS, [(230, 60, 60), (60, 120, 230), (240, 160, 30), (140, 90, 40), (40, 170, 70), (150, 60, 200),
              (0, 170, 170), (90, 90, 90), (20, 130, 20), (200, 0, 140)]))
COLORS["elevator"] = (255, 120, 0)


def drop_parts(dets: list[dict], inside: float = 0.8) -> list[dict]:
    """Real furniture gets boxes for its parts too (each drawer of a cabinet): drop a box that lies >= 80% inside a
    higher-scoring box of the same category. Class-agnostic NMS (IoU 0.6) does not catch these."""
    from eval_detector import contain
    keep = []
    for d in sorted(dets, key=lambda d: -d["score"]):
        if not any(k["category"] == d["category"] and contain(d["box"], k["box"]) >= inside for k in keep):
            keep.append(d)
    return keep


def cluster(dets: list[dict], merge: float, mislabel: float = 0.35) -> list[list[dict]]:
    """Per category, greedy, highest score first: a detection joins the nearest same-category cluster centre within
    `merge` metres (so a round table among its chairs stays a table). Then clusters of different categories closer
    than `mislabel` are one object with mixed labels (chair/plant votes on one box) and are joined."""
    out = []
    for cat in sorted({d["category"] for d in dets}):
        out += _cluster1([d for d in dets if d["category"] == cat], merge)
    changed = True
    while changed:
        changed = False
        for i in range(len(out)):
            for j in range(i + 1, len(out)):
                if np.linalg.norm(_centre(out[i]) - _centre(out[j])) <= mislabel:
                    out[i] += out.pop(j)
                    changed = True
                    break
            if changed:
                break
    return out


def _cluster1(dets: list[dict], merge: float) -> list[list[dict]]:
    groups: list[list[dict]] = []
    centres: list[np.ndarray] = []
    for d in sorted(dets, key=lambda d: -d["score"]):
        p = np.array(d["xy"])
        if centres:
            dist = [np.linalg.norm(p - c) for c in centres]
            k = int(np.argmin(dist))
            if dist[k] <= merge:
                groups[k].append(d)
                w = np.array([g["score"] for g in groups[k]])
                centres[k] = (np.array([g["xy"] for g in groups[k]]) * w[:, None]).sum(0) / w.sum()
                continue
        groups.append([d])
        centres.append(p)
    return groups


def _major(g):
    v = defaultdict(float)
    for d in g:
        v[d["category"]] += d["score"]
    return max(v, key=v.get)


def _centre(g):
    w = np.array([d["score"] for d in g])
    return (np.array([d["xy"] for d in g]) * w[:, None]).sum(0) / w.sum()


def merge_large(groups: list[list[dict]], extra: float = 0.4) -> list[list[dict]]:
    """Second pass: a long object (bench, shelf) seen from different sides lands as several clusters. Merge clusters
    with the same majority category whose centres are closer than half the category's length + `extra`."""
    changed = True
    while changed:
        changed = False
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                ci, cj = _major(groups[i]), _major(groups[j])
                if {ci, cj} == {"chair", "bench"}:   # a seat OWLv2 kept as "chair" next to the rest of its bench
                    ch = groups[i] if ci == "chair" else groups[j]
                    if np.median([d.get("w_m", 0.0) for d in ch]) < 0.6:   # a real single chair (round table)
                        continue
                    if np.linalg.norm(_centre(groups[i]) - _centre(groups[j])) <= 0.5 * DEFAULT_SIZE["bench"][0] + extra:
                        for d in groups[i] + groups[j]:
                            d["category"] = "bench"
                        groups[i] += groups.pop(j)
                        changed = True
                        break
                    continue
                if ci != cj:
                    continue
                lim = 0.5 * DEFAULT_SIZE.get(ci, (0.5,))[0] + extra
                if np.linalg.norm(_centre(groups[i]) - _centre(groups[j])) <= lim:
                    groups[i] += groups.pop(j)
                    changed = True
                    break
            if changed:
                break
    return groups


def wmedian(vals, w):
    o = np.argsort(vals)
    cw = np.cumsum(np.asarray(w)[o])
    return float(np.asarray(vals)[o][np.searchsorted(cw, cw[-1] / 2)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session_dir")
    ap.add_argument("--model", default="owlv2-base")
    ap.add_argument("--thr", type=float, default=0.2)
    ap.add_argument("--max-depth", type=float, default=5.0, help="Astra depth is poor beyond ~5 m")
    ap.add_argument("--merge", type=float, default=0.7)
    ap.add_argument("--min-views", type=int, default=2)
    ap.add_argument("--keep-doors", action="store_true",
                    help="also place detected doors; off by default: real doors are glass (depth goes through them) "
                         "and rooms are fixed landmarks from rooms_real.yaml")
    ap.add_argument("--rooms", default=str(ROOT / "config/rooms_real.yaml"))
    ap.add_argument("--map", default=MAP_YAML)
    ap.add_argument("--corridor-only", action="store_true",
                    help="drop objects more than --corridor-margin outside the map's free space (capture never left the corridor)")
    ap.add_argument("--corridor-margin", type=float, default=0.5)
    ap.add_argument("--snap-clear", type=float, default=0.0,
                    help="move objects whose centre is closer than this to a wall out to that clearance (0 = off)")
    ap.add_argument("--attach-occ", type=float, default=0.0,
                    help="pull each object onto the nearest occupied map cell within this reach; drop it if none (0 = off)")
    ap.add_argument("--keep-unattached", action="store_true",
                    help="with --attach-occ, keep objects with no obstacle in reach where seen (flagged no_map_obstacle)")
    ap.add_argument("--movable", nargs="*", default=["table", "chair"],
                    help="categories that move between the SLAM scan and now: --attach-occ leaves them where seen")
    ap.add_argument("--bench-width", type=float, default=0.65,
                    help="a 'chair' detection measured wider than this (m) is a bench seat")
    ap.add_argument("--dedup-extra", type=float, default=0.4,
                    help="same-category objects closer than half their length + this are one object")
    ap.add_argument("--redetect", action="store_true", help="ignore raw_boxes.json and run the detector again")
    ap.add_argument("--align", help="x,y,yaw(rad) of the recording frame (e.g. carto_map) in the hallway map, from align_maps.py")
    a = ap.parse_args()
    sd = Path(a.session_dir)
    views = [json.loads(x) for x in (sd / "views.jsonl").read_text().splitlines() if x.strip()]
    if (sd / "exclude.txt").exists():   # views with a known-bad pose (e.g. the servo did not turn)
        bad = {l.strip() for l in (sd / "exclude.txt").read_text().splitlines() if l.strip() and not l.startswith("#")}
        views = [v for v in views if v["view"] not in bad]
        print(f"excluded {len(bad)} views listed in exclude.txt")
    if a.align:   # views recorded in another fixed frame (Cartographer's carto_map): move them into the hallway map
        ax, ay, ath = (float(v) for v in a.align.split(","))
        A = np.array([[np.cos(ath), -np.sin(ath), 0, ax], [np.sin(ath), np.cos(ath), 0, ay], [0, 0, 1, 0], [0, 0, 0, 1]])
        for v in views:
            v["T_map_rgb"] = (A @ np.array(v["T_map_rgb"])).tolist()
            x, y, yaw = v["robot"][:3]
            v["robot"] = [ax + np.cos(ath) * x - np.sin(ath) * y, ay + np.sin(ath) * x + np.cos(ath) * y, yaw + ath]
    out = sd / f"scene_{a.model}"
    (out / "det").mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    det = None
    cache_p = out / "raw_boxes.json"   # detector output per view (before depth): re-fusing does not re-run OWLv2
    cache = json.loads(cache_p.read_text()) if cache_p.exists() and not a.redetect else {}
    all_dets, times, no_depth, n_bench = [], [], 0, 0
    for v in views:
        im = Image.open(sd / f"{v['view']}_rgb.jpg").convert("RGB")
        depth = np.array(Image.open(sd / f"{v['view']}_depth.png")).astype(np.float32) / 1000
        dm = depth_in_rgb(depth, v["K_depth"], v["K_rgb"], np.array(v["T_rgb_depth"]), (im.height, im.width))
        key = f"{v['view']}|{a.thr}|{','.join(EXTRA_QUERIES)}"
        if key in cache:
            boxes = [dict(b) for b in cache[key]]
        else:
            if det is None:
                det = Detector(a.model, device)
                det.q += list(EXTRA_QUERIES.items())
            t0 = time.time()
            boxes = drop_parts(nms(det(im, a.thr)))
            times.append(time.time() - t0)
            cache[key] = [dict(b) for b in boxes]
        T = np.array(v["T_map_rgb"])
        draw = ImageDraw.Draw(im)
        for b in boxes:
            if b["category"] == "door" and not a.keep_doors:
                draw.rectangle(b["box"], outline=COLORS["door"], width=1)
                continue
            z = box_depth(dm, b["box"])
            col = COLORS.get(b["category"], (255, 255, 255))
            if z is None or z > a.max_depth:
                no_depth += 1
                draw.rectangle(b["box"], outline=(160, 160, 160), width=1)
                draw.text((b["box"][0] + 2, b["box"][1] + 2), f"{b['category']} {b['score']:.2f} (no depth)", fill=(160, 160, 160))
                continue
            p = box_to_frame(b["box"], z, v["K_rgb"], T)
            fx = float(np.array(v["K_rgb"]).reshape(-1)[0])
            b.update(view=v["view"], depth=round(z, 2), xy=[float(p[0]), float(p[1])], z_map=float(p[2]),
                     w_m=round((b["box"][2] - b["box"][0]) * z / fx, 3),   # real width from the box and its depth
                     h_m=round((b["box"][3] - b["box"][1]) * z / float(np.array(v["K_rgb"]).reshape(-1)[4]), 3),
                     top_m=None)
            # OWLv2 boxes one seat of a steel multi-seat bench as "chair": measured 0.7-0.95 m wide (armrests and
            # all), the real chairs here are 0.45-0.55 m. Relabel before clustering so adjacent seats merge as one bench
            if b["category"] == "chair" and b["w_m"] > a.bench_width:
                b["category"] = "bench"
                n_bench += 1
            all_dets.append(b)
            draw.rectangle(b["box"], outline=col, width=2)
            draw.text((b["box"][0] + 2, b["box"][1] + 2), f"{b['category']} {b['score']:.2f} {z:.1f}m", fill=col)
        im.save(out / "det" / f"{v['view']}.jpg", quality=85)
        print(f"{v['view']}: {len(boxes)} boxes, {sum(1 for d in all_dets if d['view'] == v['view'])} placed")

    cache_p.write_text(json.dumps(cache))
    out_dist = None
    if a.corridor_only:   # capture stayed in the corridor: anything far outside the mapped free space was seen
        from scipy import ndimage  # through glass / an open door
        mo = OccMap(a.map)
        out_dist = ndimage.distance_transform_edt(~mo.free) * mo.res
    objs, info, dropped = [], [], 0
    snap = None
    if a.snap_clear > 0:
        from scipy import ndimage
        ms = OccMap(a.map)
        clear = ndimage.distance_transform_edt(ms.free) * ms.res
        rr_, cc_ = np.mgrid[0:ms.h, 0:ms.w]

        def snap(x, y, need, reach=0.8):
            r, c = ms.to_cell(x, y)
            if 0 <= r < ms.h and 0 <= c < ms.w and clear[r, c] >= need:
                return x, y
            k = int(reach / ms.res) + 1
            r0, r1, c0, c1 = max(r - k, 0), min(r + k + 1, ms.h), max(c - k, 0), min(c + k + 1, ms.w)
            ok = clear[r0:r1, c0:c1] >= need
            if not ok.any():
                return x, y
            dd = np.where(ok, (rr_[r0:r1, c0:c1] - r) ** 2 + (cc_[r0:r1, c0:c1] - c) ** 2, 1 << 30)
            i = np.unravel_index(int(np.argmin(dd)), dd.shape)
            return ms.to_world(r0 + i[0], c0 + i[1])
    attach, n_unattached, unattached = None, 0, []
    if a.attach_occ > 0:
        from scipy import ndimage
        mo2 = OccMap(a.map)
        _, near_occ = ndimage.distance_transform_edt(~mo2.occ, return_indices=True)

        def attach(x, y, reach):
            r, c = mo2.to_cell(x, y)
            if not (0 <= r < mo2.h and 0 <= c < mo2.w):
                return None
            r2, c2 = near_occ[:, r, c]
            if math.hypot(r2 - r, c2 - c) * mo2.res > reach:
                return None
            return mo2.to_world(int(r2), int(c2))
    fixes = yaml.safe_load((sd / "fixes.yaml").read_text()) if (sd / "fixes.yaml").exists() else {}
    drop_cats = set(fixes.get("drop_categories", []))
    n_fixed = 0
    # single wrong boxes the person pointed out: {view, category[, x, y]} (x, y = a point inside the box, pixels)
    bad = fixes.get("drop_detections", [])
    all_dets = [d for d in all_dets if not any(
        d["view"] == f["view"] and d["category"] == f.get("category", d["category"])
        and ("x" not in f or d["box"][0] <= f["x"] <= d["box"][2] and d["box"][1] <= f["y"] <= d["box"][3])
        for f in bad)]
    for g in merge_large(cluster(all_dets, a.merge), extra=a.dedup_extra):
        vs = {d["view"] for d in g}
        if len(vs) < a.min_views:
            continue
        votes = defaultdict(float)
        for d in g:
            votes[d["category"]] += d["score"]
        cat = max(votes, key=votes.get)
        widths = [d["w_m"] for d in g if "w_m" in d]
        width_m = float(np.median(widths)) if widths else None
        # OWLv2 calls a multi-seat bench "chair": a single chair is ~0.5 m wide, a bench is long
        w = [d["score"] for d in g]
        x, y = wmedian([d["xy"][0] for d in g], w), wmedian([d["xy"][1] for d in g], w)
        # hand fixes checked by the person (fixes.yaml in the session dir): drop whole categories, relabel or drop
        # an object near a given point
        for f in fixes.get("relabel", []):
            if math.hypot(x - f["near"][0], y - f["near"][1]) <= f.get("radius", 0.6) and cat == f.get("from", cat):
                cat, n_fixed = f["to"], n_fixed + 1
        if cat in drop_cats or any(math.hypot(x - f["near"][0], y - f["near"][1]) <= f.get("radius", 0.6)
                                   and cat == f.get("category", cat) for f in fixes.get("drop", [])):
            n_fixed += 1
            continue
        L, W, H = DEFAULT_SIZE.get(cat, (0.5, 0.5, 1.0))
        if snap is not None:   # things stand against walls: depth + map error puts their centre in the wall, so move
            x, y = snap(x, y, min(0.5 * W, a.snap_clear))  # it to the nearest point that clears the wall
        off_map = False
        for f in fixes.get("move", []):   # hand-placed position, e.g. depth through a thin frame put it too far
            if math.hypot(x - f["near"][0], y - f["near"][1]) <= f.get("radius", 0.5) and f.get("category", cat) == cat:
                x, y = f["to"]
                fixes.setdefault("keep_position", []).append({"near": [x, y], "radius": 0.01})
                break
        keep_here = any(math.hypot(x - f["near"][0], y - f["near"][1]) <= f.get("radius", 0.5)
                        for f in fixes.get("keep_position", []))   # the nearest black cell is something else
        if attach is not None and cat not in a.movable and not keep_here:
            # the SLAM map already marks every fixed thing as an obstacle: a real object sits on black cells. Pull it
            # onto the nearest one; with none within reach it is a false detection (tables/chairs move, keep them)
            hit = attach(x, y, a.attach_occ)
            if hit is None:
                n_unattached += 1
                unattached.append(f"{cat} ({x:.2f}, {y:.2f})")
                if not a.keep_unattached:
                    continue
                off_map = True
            else:
                x, y = hit
        if out_dist is not None:
            r_, c_ = mo.to_cell(x, y)
            inside = 0 <= r_ < mo.h and 0 <= c_ < mo.w
            if inside and out_dist[r_, c_] > a.corridor_margin or not inside and not off_map:   # seen through bars/glass
                dropped += 1
                continue
        oid = f"real_{cat}_{len(objs):02d}"
        yaw = 0.0
        if cat not in a.movable:   # long side along the nearest wall (benches/cabinets stand against walls)
            wm = OccMap(a.map) if "wm" not in locals() else wm
            r_, c_ = wm.to_cell(x, y); k = int(round(1.0 / wm.res))
            rr, cc = np.nonzero(wm.occ[max(0, r_ - k):r_ + k + 1, max(0, c_ - k):c_ + k + 1])
            if len(rr) >= 6:
                P = np.stack([cc, -rr], 1).astype(float); P -= P.mean(0)
                ev, evec = np.linalg.eigh(P.T @ P)
                if ev[1] > 3 * ev[0]:   # a clear line, not a corner blob
                    yaw = round(float(math.atan2(evec[1, 1], evec[0, 1])) % math.pi, 3)
        objs.append(Obj(id=oid, model="real", category=cat, color=None, x=round(x, 3), y=round(y, 3), yaw=yaw,
                        length=L, width=W, height=H, fixed=cat in ("door", "notice_board", "elevator")))
        spread = float(np.median([math.hypot(d["xy"][0] - x, d["xy"][1] - y) for d in g]))
        info.append(dict(id=oid, category=cat, x=round(x, 3), y=round(y, 3), views=len(vs), detections=len(g),
                         votes={k: round(v, 2) for k, v in sorted(votes.items(), key=lambda kv: -kv[1])},
                         max_score=round(max(w), 3), spread_m=round(spread, 3), no_map_obstacle=off_map, width_m=None if width_m is None else round(width_m, 2),
                         height_m=round(float(np.median([d["h_m"] for d in g if "h_m" in d])), 2) if any("h_m" in d for d in g) else None,
                         dets=[[d["view"], d["category"], round(d["score"], 3), [round(float(t), 1) for t in d["box"]], [round(d["xy"][0], 2), round(d["xy"][1], 2)], d["depth"], d["w_m"]]
                               for d in sorted(g, key=lambda d: -d["score"])],
                         best_view=max(g, key=lambda d: d["score"])["view"],
                         best_box=[round(float(t), 1) for t in max(g, key=lambda d: d["score"])["box"]]))
    rooms = load_rooms_yaml(a.rooms) if Path(a.rooms).exists() else []
    # each room's door is a fixed object at the clicked door point, so "go to room 211" grounds to it and the goal is
    # the room's approach pose (hsgvla.baselines._cands uses door_entity)
    for r in rooms:
        r.door_entity = f"room_door_{r.number}"
        objs.append(Obj(id=r.door_entity, model="real_room_door", category="door", color=None, x=r.door_xy[0],
                        y=r.door_xy[1], yaw=0.0, length=1.0, width=0.1, height=2.1, fixed=True))
    scene = Scene(layout_id=sd.name, split="real", objects=objs, rooms=rooms,
                  meta=dict(source="record_views.py + build_scene_graph.py", model=a.model, thr=a.thr,
                            views=len(views), note="sizes are category defaults; colour not estimated yet"))
    (out / "scene_graph.json").write_text(json.dumps(scene.to_json(), indent=1))
    (out / "objects.json").write_text(json.dumps(dict(objects=info, detections_placed=len(all_dets),
                                                      boxes_without_depth=no_depth,
                                                      sec_per_view=round(float(np.mean(times[1:] or times)), 2) if times else None), indent=1))
    draw_map(a.map, views, info, rooms, out / "map.png")
    draw_map(a.map, views, info, rooms, out / "map_clean.png", show_views=False)   # objects + doors only
    print(f"\n{len(objs)} objects from {len(views)} views ({len(all_dets)} placed detections, {no_depth} without depth)" + (f", {dropped} dropped outside the corridor" if out_dist is not None else "") + f", {n_fixed} hand fixes, {n_bench} chair detections->bench by width"
          + (f", {n_unattached} {'kept' if a.keep_unattached else 'dropped'} with no map obstacle within {a.attach_occ} m: {unattached}" if attach else ""))
    for o in info:
        print(f"  {o['id']:<22} ({o['x']:6.2f}, {o['y']:6.2f})  views {o['views']}  votes {o['votes']}")
    print("Map:", out / "map.png")


def draw_map(map_yaml, views, info, rooms, path, scale=4, show_views=True):
    m = OccMap(map_yaml)
    img = np.full((m.h, m.w, 3), 205, np.uint8)
    img[m.free] = 255
    img[m.occ] = 0
    im = Image.fromarray(img).resize((m.w * scale, m.h * scale), Image.NEAREST)
    dr = ImageDraw.Draw(im)

    def px(x, y):
        r, c = m.to_cell(x, y)
        return c * scale + scale / 2, r * scale + scale / 2

    for v in (views if show_views else []):
        x, y, yaw = v["robot"]
        T = np.array(v["T_map_rgb"])
        cx, cy = px(T[0, 3], T[1, 3])
        fx, fy = px(T[0, 3] + 0.8 * T[0, 2], T[1, 3] + 0.8 * T[1, 2])   # optical z axis = viewing direction
        dr.line([cx, cy, fx, fy], fill=(255, 140, 0), width=2)
        bx, by = px(x, y)
        dr.ellipse([bx - 4, by - 4, bx + 4, by + 4], outline=(255, 140, 0), width=2)
    for r in rooms:
        x, y = px(*r.door_xy)
        dr.rectangle([x - 6, y - 6, x + 6, y + 6], outline=(0, 0, 255), width=3)
        dr.text((x + 8, y - 8), f"room {r.number}", fill=(0, 0, 255))
    for o in info:
        x, y = px(o["x"], o["y"])
        col = COLORS.get(o["category"], (255, 0, 0))
        dr.ellipse([x - 7, y - 7, x + 7, y + 7], fill=col)
        dr.text((x + 9, y - 6), f"{o['category']} ({o['views']})", fill=col)
    # crop to the visited area + margin
    pts = [px(*v["robot"][:2]) for v in views] + [px(o["x"], o["y"]) for o in info] + [px(*r.door_xy) for r in rooms]
    if pts:
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        mg = int(6 / m.res * scale)   # ~6 m margin
        im = im.crop((max(0, min(xs) - mg), max(0, min(ys) - mg), min(im.width, max(xs) + mg), min(im.height, max(ys) + mg)))
    im.save(path)


if __name__ == "__main__":
    main()

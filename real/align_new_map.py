#!/usr/bin/env python3
"""Re-usable: put the scene graph (hallway_map frame) onto a NEW Nav2 map, e.g. after a fresh SLAM scan.

  python3 real/align_new_map.py /path/new_map.yaml                 # search all yaws, then piecewise refine
  python3 real/align_new_map.py new.yaml --hint 7.5,-0.25,-177     # x,y,yaw_deg of hallway origin in the new map
  python3 real/align_new_map.py new.yaml --single                  # one rigid transform only (no branch piece)

Steps: (1) whole-map search (yaw 1 deg, then 0.2 deg) of hallway walls onto the new map's walls; tries the hallway map
mirrored too and warns if the mirror fits better (a flipped scan); (2) refine the main part and the room-211 branch
separately (the old and new scans may bend there), keep the branch piece only if it differs from the main transform
by > 0.15 m / 1 deg; (3) wall residuals, overlay picture, scene graph + places converted, coverage check.
Writes results/real/maps/<map name>/{align.json, align_overlay.png, scene.png, scene_graph.json, places_topo.json}.
At run time: export HSG_REAL_MAP=/path/new_map.yaml and run_policy_real.py / the GUI convert at the Nav2 boundary.
"""
import argparse, json, math, sys
from pathlib import Path
import numpy as np
from scipy import ndimage
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
from hsgvla.occupancy import OccMap  # noqa: E402
from align_maps import align_points, occ_points  # noqa: E402
from run_command import _HALL  # noqa: E402
BRANCH = (-7.5, -2.5, 2.0, 99.0)   # hallway-map box of the north branch (rooms 211 side)
SD = ROOT / "results/real/iphone1_v"


def resid(ref, pts, tx, ty, yaw):
    d = ndimage.distance_transform_edt(~ref.occ) * ref.res
    c, s = math.cos(yaw), math.sin(yaw)
    q = pts @ np.array([[c, -s], [s, c]]).T + (tx, ty)
    r = np.floor((ref.oy + ref.h * ref.res - q[:, 1]) / ref.res).astype(int)
    cc = np.floor((q[:, 0] - ref.ox) / ref.res).astype(int)
    ok = (r >= 0) & (r < ref.h) & (cc >= 0) & (cc < ref.w)
    dist = np.full(len(q), np.nan); dist[ok] = d[r[ok], cc[ok]]
    return float(np.nanmedian(dist)), float(np.nanmean(dist < 0.15)), q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("new_yaml")
    ap.add_argument("--hint")
    ap.add_argument("--single", action="store_true")
    a = ap.parse_args()
    new = Path(a.new_yaml).resolve()
    out = ROOT / "results/real/maps" / new.stem
    out.mkdir(parents=True, exist_ok=True)
    ref, hall = OccMap(str(new)), OccMap(_HALL)
    pts = occ_points(hall)
    if a.hint:
        hint = tuple(float(v) for v in a.hint.split(","))
    else:
        print("whole-map search over all yaws (1-3 min)...")
        tx, ty, yaw, s = align_points(ref, pts)
        mir = pts * (1, -1)
        _, _, _, sm = align_points(ref, mir)
        print(f"  whole map: x {tx:.3f} y {ty:.3f} yaw {math.degrees(yaw):.1f} deg  score {s:.2f}  (mirrored score {sm:.2f})")
        if sm > s * 1.2:
            print("  WARNING: the mirrored hallway map fits better: the new map may be flipped; check the overlay")
        hint = (tx, ty, math.degrees(yaw))
    inb = (pts[:, 0] > BRANCH[0]) & (pts[:, 0] < BRANCH[1]) & (pts[:, 1] > BRANCH[2]) & (pts[:, 1] < BRANCH[3])
    res = {}
    parts = [("main", pts if a.single else pts[~inb], 2.0, 5.0)] + ([] if a.single else [("branch", pts[inb], 8.0, 10.0)])
    for name, P, sm_, sd_ in parts:
        tx, ty, yaw, s = align_points(ref, P, hint, sm_, sd_)
        med, frac, q = resid(ref, P, tx, ty, yaw)
        res[name] = dict(tx=tx, ty=ty, yaw=yaw, score=s, median_m=med, within_15cm=frac, n=int(len(P)), q=q)
    if "branch" in res:
        m_, b_ = res["main"], res["branch"]
        if math.hypot(m_["tx"] - b_["tx"], m_["ty"] - b_["ty"]) < 0.15 and abs(math.degrees(m_["yaw"] - b_["yaw"])) < 1:
            print("  branch agrees with main: one rigid transform")
            res["branch"] = dict(m_, n=b_["n"], q=b_["q"])
    for k, v in res.items():
        print(f"{k}: x {v['tx']:.3f} y {v['ty']:.3f} yaw {math.degrees(v['yaw']):.2f} deg  wall residual median "
              f"{v['median_m']:.3f} m, {100 * v['within_15cm']:.0f}% within 0.15 m (n={v['n']})")
    if "branch" not in res:
        res["branch"] = res["main"]
    J = dict(map=str(new), hallway=_HALL, branch_box=BRANCH,
             **{k: {kk: v[kk] for kk in ("tx", "ty", "yaw", "score", "median_m", "within_15cm")} for k, v in res.items()})
    (out / "align.json").write_text(json.dumps(J, indent=1))
    from PIL import Image, ImageDraw
    raw = np.asarray(Image.open(new.parent / __import__("yaml").safe_load(new.read_text())["image"]))
    img = np.full((ref.h, ref.w, 3), 255, np.uint8); img[ref.occ] = (0, 0, 0)
    for name, col in [("main", (230, 0, 0)), ("branch", (0, 120, 255))]:
        q = res[name]["q"]
        r = np.floor((ref.oy + ref.h * ref.res - q[:, 1]) / ref.res).astype(int)
        c = np.floor((q[:, 0] - ref.ox) / ref.res).astype(int)
        ok = (r >= 0) & (r < ref.h) & (c >= 0) & (c < ref.w)
        img[r[ok], c[ok]] = col
    Image.fromarray(img).save(out / "align_overlay.png")
    # scene graph + places in the new frame, coverage on the new map
    from mapxf import MapXF
    X = MapXF(out / "align.json")

    def state(x, y):
        r, c = ref.to_cell(x, y)
        if not (0 <= r < ref.h and 0 <= c < ref.w):
            return "outside"
        v = raw[r, c]
        return "free" if v > 250 else "wall" if v < 50 else "unknown"
    sg = json.loads((SD / "scene_owlv2-base/scene_graph.json").read_text())
    bad = []
    for o in sg["objects"]:
        o["x"], o["y"], o["yaw"] = [round(v, 3) for v in X.h2a(o["x"], o["y"], o["yaw"])]
        if state(o["x"], o["y"]) in ("outside", "unknown"):
            bad.append(o["id"])
    for r in sg["rooms"]:
        x, y, _ = X.h2a(*r["door_xy"]); r["door_xy"] = [round(x, 3), round(y, 3)]
        ax, ay, ayaw = X.h2a(*r["approach"]); r["approach"] = [round(ax, 3), round(ay, 3), round(math.remainder(ayaw, math.tau), 4)]
        if state(ax, ay) != "free":
            bad.append("stand point of room " + r["number"])
    sg["meta"]["frame"] = f"{new.name} (converted from hallway_map by real/align_new_map.py)"
    (out / "scene_graph.json").write_text(json.dumps(sg, indent=1))
    P = json.loads((SD / "places_topo.json").read_text())
    for k, v in P.items():
        x, y, _ = X.h2a(*v["center"]); v["center"] = [round(x, 3), round(y, 3)]
        if state(x, y) != "free":
            bad.append("region " + k)
    (out / "places_topo.json").write_text(json.dumps(P, indent=1))
    im = Image.fromarray(raw).convert("RGB"); d = ImageDraw.Draw(im)
    for o in sg["objects"]:
        r_, c_ = ref.to_cell(o["x"], o["y"]); d.ellipse((c_ - 2, r_ - 2, c_ + 2, r_ + 2), fill=(0, 150, 0))
    for k, v in P.items():
        r_, c_ = ref.to_cell(*v["center"]); col = (200, 0, 0) if v["kind"] == "door" else (0, 70, 220)
        d.rectangle((c_ - 4, r_ - 4, c_ + 4, r_ + 4), outline=col, width=2); d.text((c_ + 6, r_ - 5), k, fill=col)
    for r in sg["rooms"]:
        r_, c_ = ref.to_cell(*r["approach"][:2]); d.polygon([(c_, r_ - 5), (c_ - 4, r_ + 4), (c_ + 4, r_ + 4)], fill=(230, 120, 0))
    im.save(out / "scene.png")
    print("not on known free space of the new map:", ", ".join(bad) or "none")
    print("outputs:", out)
    print(f"use it:  export HSG_REAL_MAP={new}")


if __name__ == "__main__":
    main()

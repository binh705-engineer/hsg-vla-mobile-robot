#!/usr/bin/env python3
"""Turn an iPhone LiDAR capture (Stray Scanner export) into a views session that build_scene_graph.py reads.

  python3 real/from_iphone.py <stray_dir> --session iphone1            # system python3 (cv2, scipy)
  PYTHONPATH=.venv_det/lib/python3.10/site-packages /usr/bin/python3 real/build_scene_graph.py results/real/iphone1

Stray Scanner folder: rgb.mp4, depth/NNNNNN.png (uint16 mm, 256x192), confidence/NNNNNN.png (0..2),
camera_matrix.csv (3x3, for the RGB resolution), odometry.csv (timestamp, frame, x, y, z, qx, qy, qz, qw:
camera -> ARKit world, world y = up).

Steps
 1. keyframes: every --step-m metres or --step-deg degrees of camera motion, the sharpest frame nearby.
 2. walls: depth of the keyframes, points 1.1-1.9 m above the floor (above movable tables/chairs), flattened to 2-D.
 3. ARKit world -> hallway map: align_maps.align_points (yaw x translation search on the Nav2 map walls);
    --hint x,y,yaw_deg (where/which way you started in the map) makes it faster and safer.
 4. writes results/real/<session>/view_XXXX_rgb.jpg, _depth.png, views.jsonl in the map frame, align.png overlay.
The camera axis convention of the poses (ARKit: x right, y up, z back; or OpenCV: x right, y down, z forward) is
picked automatically: the one whose keyframes stack into the sharper wall map.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from align_maps import align_points, overlay  # noqa: E402
from hsgvla.occupancy import OccMap  # noqa: E402

MAP_YAML = "/home/binh/Downloads/skid_robot_v2/src/mapping/map/t2_real/hallway_map.yaml"
FLIP = {"arkit": np.diag([1.0, -1.0, -1.0]), "opencv": np.eye(3)}   # optical (OpenCV) axes -> pose's camera axes


def load_odometry(p: Path):
    rows = []
    with p.open() as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            if not row:
                continue
            t, fr, x, y, z, qx, qy, qz, qw = map(float, row[:9])
            # newer Stray exports append per-frame fx, fy, cx, cy (for the RGB resolution)
            Kf = [float(v) for v in row[9:13]] if len(row) >= 13 and row[9].strip() else None
            T = np.eye(4)
            T[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
            T[:3, 3] = (x, y, z)
            rows.append(dict(t=t, frame=int(fr), T=T, K=Kf))
    return rows


def pick_keyframes(odo, step_m, step_deg):
    keep, last = [], None
    for k, o in enumerate(odo):
        if last is None:
            keep.append(k)
            last = o["T"]
            continue
        d = np.linalg.norm(o["T"][:3, 3] - last[:3, 3])
        ang = math.degrees(Rotation.from_matrix(last[:3, :3].T @ o["T"][:3, :3]).magnitude())
        if d >= step_m or ang >= step_deg:
            keep.append(k)
            last = o["T"]
    return keep


def unproject(depth_m, K_d, step=4, conf=None):
    h, w = depth_m.shape
    v, u = np.mgrid[0:h:step, 0:w:step]
    z = depth_m[v, u]
    ok = (z > 0.2) & (z < 5.0)
    if conf is not None:
        ok &= conf[v, u] >= 1
    u, v, z = u[ok], v[ok], z[ok]
    x = (u - K_d[0, 2]) * z / K_d[0, 0]
    y = (v - K_d[1, 2]) * z / K_d[1, 1]
    return np.stack([x, y, z], 1)


def world_points(frames, conv):
    out = []
    for f in frames:
        P = f["pts"] @ FLIP[conv].T            # optical -> pose camera axes
        out.append(P @ f["T"][:3, :3].T + f["T"][:3, 3])
    return np.concatenate(out)


def slice2d(Pw, floor):
    h = Pw[:, 1] - floor
    m = (h > 1.1) & (h < 1.9)   # above tables/chairs (they get moved), below door tops: mostly walls
    return np.stack([Pw[m, 0], -Pw[m, 2]], 1)   # (x, -z): right-handed when seen from above (y up)


def sharpness(cell=0.05):
    def f(pts2):
        return len({(int(a // cell), int(b // cell)) for a, b in pts2})
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stray_dir")
    ap.add_argument("--session", required=True)
    ap.add_argument("--map", default=MAP_YAML)
    ap.add_argument("--range-m", help="a,b: keep keyframes whose walked distance from the start is in [a, b] m")
    ap.add_argument("--start", help="x,y,yaw_deg: where the phone stood and faced at the start, in the map")
    ap.add_argument("--hint-span-deg", type=float, default=30.0, help="yaw search +- around --hint/--start")
    ap.add_argument("--hint", help="x,y,yaw_deg: start position and heading of the phone in the hallway map")
    ap.add_argument("--step-m", type=float, default=0.5)
    ap.add_argument("--step-deg", type=float, default=20.0)
    ap.add_argument("--rgb-scale", type=float, default=0.5, help="saved RGB size relative to the video")
    ap.add_argument("--seg-m", type=float, default=15.0, help="refine the map fit per this many metres walked (0: off)")
    ap.add_argument("--span-m", type=float, default=1.5)
    ap.add_argument("--span-deg", type=float, default=8.0)
    ap.add_argument("--convention", choices=["auto", "arkit", "opencv"], default="auto")
    a = ap.parse_args()
    sd = Path(a.stray_dir)
    out = ROOT / "results/real" / a.session
    out.mkdir(parents=True, exist_ok=True)

    odo = load_odometry(sd / "odometry.csv")
    Ks = [o["K"] for o in odo if o["K"]]
    if Ks:   # per-frame intrinsics (autofocus moves them a little): use the median
        fx, fy, cx, cy = np.median(np.array(Ks), 0)
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    else:
        K = np.loadtxt(sd / "camera_matrix.csv", delimiter=",").reshape(3, 3)
        K = K / K[2, 2]
    print("K_rgb", np.round(K, 1).tolist())
    cap = cv2.VideoCapture(str(sd / "rgb.mp4"))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    keys = pick_keyframes(odo, a.step_m, a.step_deg)
    if a.range_m:   # only part of the walk (path length from the start, metres), e.g. after a turn ARKit drifted on
        lo, hi = (float(v) for v in a.range_m.split(","))
        xy = np.array([[o["T"][0, 3], -o["T"][2, 3]] for o in odo])
        cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        keys = [k for k in keys if lo <= cum[k] <= hi]
    print(f"{len(odo)} frames, video {W}x{H}, {len(keys)} keyframes")

    # sharpest frame within +-3 of each keyframe (motion blur from walking)
    want = {}
    for k in keys:
        for j in range(max(0, k - 3), min(len(odo), k + 4)):
            want.setdefault(odo[j]["frame"], []).append(k)
    best = {}
    fi = 0
    while True:
        ok, im = cap.read()
        if not ok:
            break
        if fi in want:
            g = cv2.cvtColor(cv2.resize(im, (W // 4, H // 4)), cv2.COLOR_BGR2GRAY)
            s = cv2.Laplacian(g, cv2.CV_64F).var()
            small = None
            for k in want[fi]:
                if k not in best or s > best[k][0]:
                    if small is None:   # keep only the downscaled frame in memory
                        small = cv2.resize(im, (int(W * a.rgb_scale), int(H * a.rgb_scale)), interpolation=cv2.INTER_AREA)
                    best[k] = (s, fi, small)
        fi += 1
    frames, used = [], set()
    for k in keys:
        if k not in best or best[k][1] in used:
            continue
        s, fno, im = best[k]
        used.add(fno)
        o = next(o for o in odo if o["frame"] == fno)
        dp = sd / "depth" / f"{fno:06d}.png"
        if not dp.exists():
            continue
        d = cv2.imread(str(dp), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
        cp = sd / "confidence" / f"{fno:06d}.png"
        conf = cv2.imread(str(cp), cv2.IMREAD_UNCHANGED) if cp.exists() else None
        if conf is not None:
            d[conf < 1] = 0
        K_d = K.copy()
        K_d[0] *= d.shape[1] / W
        K_d[1] *= d.shape[0] / H
        frames.append(dict(frame=fno, T=o["T"], img=im, depth=d, K_d=K_d, sharp=s, pts=unproject(d, K_d)))
    print(f"{len(frames)} keyframes with depth")

    convs = ["arkit", "opencv"] if a.convention == "auto" else [a.convention]
    scored = []
    for c in convs:
        Pw = world_points(frames, c)
        floor = float(np.percentile(Pw[:, 1], 2))
        p2 = slice2d(Pw, floor)
        scored.append((sharpness()(p2) / max(len(p2), 1), c, floor, p2))
        print(f"convention {c}: floor y {floor:.2f}, {len(p2)} wall points, occupied-cell ratio {scored[-1][0]:.3f}")
    _, conv, floor, p2 = min(scored, key=lambda t: t[0])
    print("using convention", conv)

    ref = OccMap(a.map)
    hint = tuple(float(v) for v in a.hint.split(",")) if a.hint else None
    if a.start:   # where the person stood and faced at the first keyframe -> a hint for the ARKit->map transform
        sx0, sy0, sdeg = (float(v) for v in a.start.split(","))
        Tc = frames[0]["T"].copy()
        Tc[:3, :3] = Tc[:3, :3] @ FLIP[conv]
        p0 = np.array([Tc[0, 3], -Tc[2, 3]])
        h0 = math.atan2(-Tc[2, 2], Tc[0, 2])          # optical axis in the slice plane
        yaw_h = math.radians(sdeg) - h0
        Rh = np.array([[math.cos(yaw_h), -math.sin(yaw_h)], [math.sin(yaw_h), math.cos(yaw_h)]])
        th = np.array([sx0, sy0]) - Rh @ p0
        hint = (float(th[0]), float(th[1]), math.degrees(yaw_h))
        print(f"start {a.start} -> transform hint {hint[0]:.2f},{hint[1]:.2f},{hint[2]:.1f} deg")
    sub = p2[np.random.default_rng(0).choice(len(p2), min(len(p2), 20000), replace=False)]
    tx, ty, yaw, frac = align_points(ref, sub, hint, span_deg=a.hint_span_deg)
    print(f"ARKit world -> map: {tx:.3f},{ty:.3f},{math.degrees(yaw):.1f} deg  (wall overlap {frac:.2f})")
    if frac < 0.3:
        print("warning: low overlap; check align.png or pass --hint")
    overlay(ref, sub, tx, ty, yaw, out / "align_global.png")

    def A_of(yaw_, tx_, ty_):   # ARKit world -> map
        c_, s_ = math.cos(yaw_), math.sin(yaw_)
        return np.array([[c_, 0, s_, tx_], [s_, 0, -c_, ty_], [0, 1, 0, -floor], [0, 0, 0, 1.0]])

    # ARKit drifts over a long walk (a rigid fit leaves one arm of the T off by a metre or more): refine the fit per
    # stretch of --seg-m metres of walking, around the global fit (+-span), points centred on the stretch
    A_frame = [A_of(yaw, tx, ty)] * len(frames)
    pos = np.array([f["T"][:3, 3] for f in frames])
    walked = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pos, axis=0), axis=1))])
    seg_id = (walked // a.seg_m).astype(int)
    all_pts, fits, Rg = [], [], np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    for sid in range(seg_id.max() + 1) if a.seg_m > 0 else []:
        idx = np.nonzero(seg_id == sid)[0]
        # the stretch's own frames plus a margin of neighbours, so short stretches still see a corner
        lo, hi = max(0, idx[0] - 3), min(len(frames), idx[-1] + 4)
        q = slice2d(world_points(frames[lo:hi], conv), floor)
        if len(q) < 500:
            continue
        q = q[np.random.default_rng(sid).choice(len(q), min(len(q), 8000), replace=False)]
        c = q.mean(0)
        tg = Rg @ c + (tx, ty)
        sx, sy, syaw, sf = align_points(ref, q - c, (tg[0], tg[1], math.degrees(yaw)), span_m=a.span_m,
                                         span_deg=a.span_deg)
        R = np.array([[math.cos(syaw), -math.sin(syaw)], [math.sin(syaw), math.cos(syaw)]])
        t2 = np.array([sx, sy]) - R @ c
        moved = np.hypot(*(np.array([sx, sy]) - tg))
        print(f"  stretch {sid}: {len(idx)} keyframes, shift {moved:.2f} m, turn {math.degrees(syaw - yaw):+.1f} deg, "
              f"overlap {sf:.2f}")
        fits.append(dict(idx=idx, A=A_of(syaw, t2[0], t2[1]), score=sf, pts=(q - c) @ R.T + (sx, sy), raw=q,
                         yaw=syaw, t=t2))
    # a stretch whose walls barely overlap the map (a short tail, a turn on the spot) is a bad fit: give it the
    # fit of the nearest good stretch, ARKit drift between neighbours is small
    if fits:
        good = [k for k, f in enumerate(fits) if f["score"] >= 0.6 * np.median([f["score"] for f in fits])]
        for k, f in enumerate(fits):
            if k not in good and good:
                j = min(good, key=lambda g: abs(g - k))
                print(f"  stretch with overlap {f['score']:.2f} uses the fit of its neighbour ({fits[j]['score']:.2f})")
                f["A"] = fits[j]["A"]
                Rj = np.array([[math.cos(fits[j]["yaw"]), -math.sin(fits[j]["yaw"])],
                               [math.sin(fits[j]["yaw"]), math.cos(fits[j]["yaw"])]])
                f["pts"] = f["raw"] @ Rj.T + fits[j]["t"]
            for i in f["idx"]:
                A_frame[i] = f["A"]
            all_pts.append(f["pts"])
    if all_pts:
        overlay(ref, np.concatenate(all_pts), 0.0, 0.0, 0.0, out / "align.png")
    else:
        overlay(ref, sub, tx, ty, yaw, out / "align.png")

    n0 = len(list(out.glob("view_*_rgb.jpg")))
    with (out / "views.jsonl").open("a") as log:
        for i, f in enumerate(frames):
            name = f"view_{n0 + i:04d}"
            im = f["img"]
            cv2.imwrite(str(out / f"{name}_rgb.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
            cv2.imwrite(str(out / f"{name}_depth.png"), (f["depth"] * 1000).clip(0, 65535).astype(np.uint16))
            K_rgb = K.copy()
            K_rgb[:2] *= a.rgb_scale
            Topt = np.eye(4)
            Topt[:3, :3] = FLIP[conv]
            T_map_rgb = A_frame[i] @ f["T"] @ Topt
            fwd = T_map_rgb[:3, 2]
            rec = dict(view=name, source="iphone_stray", frame=f["frame"], servo_cmd_deg=None,
                       rgb_frame="iphone_optical", depth_frame="iphone_optical",
                       rgb_size=[im.shape[1], im.shape[0]], depth_size=[f["depth"].shape[1], f["depth"].shape[0]],
                       K_rgb=K_rgb.reshape(-1).tolist(), K_depth=f["K_d"].reshape(-1).tolist(), flipped=False,
                       T_map_rgb=np.round(T_map_rgb, 5).tolist(), T_rgb_depth=np.eye(4).tolist(),
                       robot=[round(float(T_map_rgb[0, 3]), 3), round(float(T_map_rgb[1, 3]), 3),
                              round(math.atan2(fwd[1], fwd[0]), 4)],
                       camera_height=round(float(T_map_rgb[2, 3]), 3), sharpness=round(f["sharp"], 1))
            log.write(json.dumps(rec) + "\n")
    print(f"wrote {len(frames)} views to {out}  (overlay: {out / 'align.png'})")


if __name__ == "__main__":
    main()

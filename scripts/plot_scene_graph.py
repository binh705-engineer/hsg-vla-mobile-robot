#!/usr/bin/env python3
"""Figure: the hallway scene graph of one Gazebo layout, built from the real OWLv2 detections on its frames.

Object beliefs: every matched OWLv2 box in results/camera/<layout>/det_owlv2-base gives one label for that object
(data association by the ground-truth match, as in eval_detector.py); the posterior per object is belief.py's.
Places: hallway_graph.py (door zones + corridor segments). Output: <out>/scene_graph_map.png (top view) and
<out>/scene_graph_layers.png (layer diagram).

  python3 scripts/plot_scene_graph.py --layout test_layout_000 --out results/figures
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from hsgvla import belief as BL  # noqa: E402
from hsgvla import hallway_graph as H  # noqa: E402
from hsgvla.closed_loop import Planner  # noqa: E402
from hsgvla.paths import load_maps  # noqa: E402
from hsgvla.scene import Scene  # noqa: E402
from run_active import make_sm  # noqa: E402

CAT_COL = {"chair": "#d62728", "bench": "#8c564b", "table": "#9467bd", "cabinet": "#7f7f7f", "plant": "#2ca02c",
           "shelf": "#bcbd22", "notice_board": "#17becf", "trash_bin": "#000000", "recycle_bin": "#1f77b4",
           "door": "#ff7f0e"}
SHORT = {"notice_board": "board", "trash_bin": "trash", "recycle_bin": "recycle"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", default="test_layout_000")
    ap.add_argument("--bench", default=str(ROOT / "data/bench_v1"))
    ap.add_argument("--seg-len", type=float, default=9.0)
    ap.add_argument("--out", default=str(ROOT / "results/figures"))
    a = ap.parse_args()
    layouts = {d["layout_id"]: Scene.from_json(d) for d in map(json.loads, (Path(a.bench) / "layouts.jsonl").read_text().splitlines())}
    scene = layouts[a.layout]
    sm = make_sm(layouts)
    _, arch = load_maps()
    planner = Planner(arch, scene)
    places, label = H.build(planner, scene, seg_len=a.seg_len)
    H.attach(places, label, planner, scene.objects)
    # beliefs from the real detections
    bel = {}
    fd = ROOT / "results/camera" / a.layout
    for row in map(json.loads, (fd / "det_owlv2-base/detections.jsonl").read_text().splitlines()):
        for d in row["detections"]:
            if d.get("match") and d["category"] != "door":
                bel.setdefault(d["match"], BL.ObjBelief()).labels.append(d["category"])
    objs = scene.by_id()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- top view
    fig, ax = plt.subplots(figsize=(15, 12))
    img = np.ones((arch.h, arch.w, 3))
    img[~arch.free] = 0.25
    cmap = plt.get_cmap("tab20")
    for i, p in enumerate(places):
        rr, cc = planner.rc[p.cells].T
        col = (1.0, 0.85, 0.6) if p.kind == "door" else cmap(i % 20)[:3]
        img[rr, cc] = 0.55 * np.array(col) + 0.45
    ext = [arch.ox, arch.ox + arch.w * arch.res, arch.oy, arch.oy + arch.h * arch.res]
    ax.imshow(img, extent=ext, origin="upper")
    for i, p in enumerate(places):
        cx, cy = p.center
        name = f"room {p.room}\ndoor zone" if p.kind == "door" else ("hallway end" if p.kind == "end" else p.pid.replace("seg_", "segment "))
        ax.text(cx, cy, name, ha="center", va="center", fontsize=8, weight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.5", alpha=0.85))
        for j in p.neighbours:
            if j > i:
                q = places[j]
                ax.plot([cx, q.center[0]], [cy, q.center[1]], color="0.4", lw=1, ls=":", zorder=2)
    for p in places:
        for oid in p.objects:
            o = objs[oid]
            if o.category == "door":
                continue
            b = bel.get(oid)
            ax.plot([o.x, p.center[0]], [o.y, p.center[1]], color="0.6", lw=0.6, zorder=2)
            if b is None:
                ax.scatter(o.x, o.y, s=70, marker="x", color="k", zorder=4)
                ax.annotate(f"not detected\n(true: {SHORT.get(o.category, o.category)})", (o.x, o.y), fontsize=7,
                            xytext=(4, -10), textcoords="offset points", color="0.3")
                continue
            post = sm.posterior(b)
            top = sorted(post.items(), key=lambda kv: -kv[1])[:2]
            c1, p1 = top[0]
            wrong = c1 != o.category
            ax.scatter(o.x, o.y, s=90, color=CAT_COL.get(c1, "k"), edgecolor="red" if wrong else "k",
                       linewidth=2.2 if wrong else 0.6, zorder=5)
            txt = f"{SHORT.get(c1, c1)} {p1:.2f}"
            if top[1][1] > 0.05:
                txt += f" / {SHORT.get(top[1][0], top[1][0])} {top[1][1]:.2f}"
            if o.color:
                txt += f", {o.color}"
            if wrong:
                txt += f"\n(true: {SHORT.get(o.category, o.category)})"
            ax.annotate(txt, (o.x, o.y), fontsize=6.5, xytext=(5, 4), textcoords="offset points",
                        color="darkred" if wrong else "black")
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=k) for k, c in CAT_COL.items() if k != "door"]
    handles += [plt.Line2D([], [], marker="o", ls="", mfc="w", mec="red", mew=2, label="top label wrong"),
                plt.Line2D([], [], marker="x", ls="", color="k", label="never detected")]
    ax.legend(handles=handles, loc="upper right", fontsize=8, framealpha=0.9)
    ax.set_title(f"Hallway scene graph, {a.layout}: places (door zones, corridor segments) and objects\n"
                 f"object labels = posterior from {sum(len(b.labels) for b in bel.values())} real OWLv2 boxes on "
                 f"{len(list(fd.glob('*_rgb.png')))} Gazebo frames", fontsize=11)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    xs = planner.xy[:, 0]
    ys = planner.xy[:, 1]
    ax.set_xlim(xs.min() - 1, xs.max() + 1)
    ax.set_ylim(ys.min() - 1, ys.max() + 1)
    fig.tight_layout()
    fig.savefig(out / f"scene_graph_map_{a.layout}.png", dpi=150)
    plt.close(fig)

    # ---------------------------------------------------------------- layer diagram
    order = sorted(range(len(places)), key=lambda i: (places[i].center[0], places[i].center[1]))
    fig, ax = plt.subplots(figsize=(16, 7))
    ax.axis("off")
    ax.text(0.5, 0.95, "building: hallway, floor 1", ha="center", fontsize=12, weight="bold",
            bbox=dict(boxstyle="round", fc="#eeeeee"), transform=ax.transAxes)
    npl = len(order)
    obj_slots = []
    for k, i in enumerate(order):
        p = places[i]
        x = (k + 0.5) / npl
        name = f"room {p.room}\ndoor zone" if p.kind == "door" else ("hallway\nend" if p.kind == "end" else p.pid.replace("seg_", "seg "))
        ax.plot([0.5, x], [0.92, 0.66], color="0.6", lw=0.8, transform=ax.transAxes)
        ax.text(x, 0.62, name, ha="center", va="center", fontsize=8, transform=ax.transAxes,
                bbox=dict(boxstyle="round", fc="#ffd9a0" if p.kind == "door" else "#cfe3ff"))
        obs = [oid for oid in p.objects if objs[oid].category != "door"]
        for m, oid in enumerate(obs):
            obj_slots.append((x, m, len(obs), oid))
    for x, m, n, oid in obj_slots:
        y = 0.40 - m * 0.085
        o = objs[oid]
        b = bel.get(oid)
        if b is None:
            txt, col, ec = f"(missed)\n{SHORT.get(o.category, o.category)}", "#ffffff", "k"
        else:
            post = sm.posterior(b)
            c1 = max(post, key=post.get)
            txt = f"{SHORT.get(c1, c1)} {post[c1]:.2f}" + (f"\n{o.color}" if o.color else "")
            col, ec = "#ffffff", ("red" if c1 != o.category else "0.3")
        ax.plot([x, x], [0.58, y + 0.03], color="0.75", lw=0.6, transform=ax.transAxes)
        ax.text(x, y, txt, ha="center", va="center", fontsize=6.5, transform=ax.transAxes,
                bbox=dict(boxstyle="round,pad=0.25", fc=col, ec=ec, lw=1.5 if ec == "red" else 0.6))
    ax.text(-0.05, 0.62, "places", fontsize=10, weight="bold", transform=ax.transAxes)
    ax.text(-0.05, 0.40, "objects", fontsize=10, weight="bold", transform=ax.transAxes)
    ax.set_title("Hallway scene graph layers: building -> places (door zones, corridor segments) -> objects "
                 "(top label and its probability; red border = top label wrong)", fontsize=11)
    fig.savefig(out / f"scene_graph_layers_{a.layout}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Top-down figure of a closed-loop stale-map run: walls, furniture as mapped (grey) vs as it is now (red, arrows for
moved pieces), and for chosen episodes the robot's stops per policy (start -> each Nav2 drive's final true pose).

  python3 scripts/plot_closed_loop_active.py results/closed_loop_active/pilot4 [--ids test_world_000_005 ...]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import zlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from hsgvla import active_env as AE  # noqa: E402
from hsgvla.closed_loop import Planner  # noqa: E402
from hsgvla.paths import load_maps  # noqa: E402
from hsgvla.scene import Scene  # noqa: E402

COL = {"no_look": "#888888", "region0.8": "#1f6fd1"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--bench", default=str(ROOT / "data/bench_v1"))
    a = ap.parse_args()
    run = Path(a.run)
    setup = json.loads((run / "setup.json").read_text())
    layouts = {d["layout_id"]: Scene.from_json(d) for d in map(json.loads, (Path(a.bench) / "layouts.jsonl").read_text().splitlines())}
    _, arch = load_maps()
    m = layouts[setup["layout"]]
    pm = Planner(arch, m)
    now = AE.stale_scene(m, pm, setup["stale"], random.Random(zlib.crc32(f"cl|0|{setup['layout']}".encode())),
                         radius=setup["radius"], passable=True)
    eps = [json.loads(l) for l in (run / "episodes.jsonl").read_text().splitlines()]
    insts = {x["id"]: x for x in map(json.loads, (Path(a.bench) / "instructions.jsonl").read_text().splitlines())}
    ids = a.ids or sorted({e["id"] for e in eps})
    for iid in ids:
        fig, ax = plt.subplots(figsize=(9, 7), dpi=140)
        ext = [arch.ox, arch.ox + arch.free.shape[1] * arch.res, arch.oy, arch.oy + arch.free.shape[0] * arch.res]
        ax.imshow(~arch.free, cmap="Greys", alpha=0.35, extent=ext, origin="upper")
        for o, p in zip(m.objects, now.objects):
            fo, fp = o.footprint(), p.footprint()
            ax.fill(*np.vstack([fo, fo[:1]]).T, color="#bbbbbb", alpha=0.8, lw=0)
            moved = np.hypot(o.x - p.x, o.y - p.y) > 0.5
            ax.fill(*np.vstack([fp, fp[:1]]).T, color="#d62728" if moved else "#555555", alpha=0.7 if moved else 0.5, lw=0)
            if moved:
                ax.annotate("", (p.x, p.y), (o.x, o.y), arrowprops=dict(arrowstyle="->", color="#d62728", lw=1))
        x = insts[iid]
        ans = [aa for e in eps if e["id"] == iid for aa in []]
        ax.plot(x["start"][0], x["start"][1], "k^", ms=9, label="start")
        for e in eps:
            if e["id"] != iid:
                continue
            pts = [x["start"][:2]] + [d.get("final", d["goal"]) for d in e["drives"]]
            pts = np.array(pts)
            c = COL.get(e["policy"], "#2ca02c")
            ax.plot(pts[:, 0], pts[:, 1], "-o", color=c, lw=2, ms=5,
                    label=f'{e["policy"]}: {"OK" if e["success"] else "fail"}, {e["time_s"]:.0f} s, pans {sum(v for k, v in e["actions"].items() if int(k) < 5)}')
        ax.set_title(f'{iid}: "{x["text"]}"  (grey = furniture as mapped, red = moved since mapping)', fontsize=9)
        ax.set_aspect("equal")
        ax.legend(loc="lower right", fontsize=8)
        ax.set_xlim(-18, 16)
        ax.set_ylim(-11, 17)
        fig.tight_layout()
        fig.savefig(run / f"fig_{iid}.png")
        plt.close(fig)
        print(run / f"fig_{iid}.png")


if __name__ == "__main__":
    main()

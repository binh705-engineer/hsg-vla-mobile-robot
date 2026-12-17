#!/usr/bin/env python3
"""Per-VIEW observation model for the abstract environment (belief / policy), fitted from Gazebo frames.

The map-level noise (fit_noise.py) says what a fused scene graph looks like; the policy needs what ONE more look
gives. From every frame with ground truth (project_gt.py) and OWLv2 detections (eval_detector.py):
  p_detect[dist bin]           P(a visible object gets a matched box), by distance bin, all categories pooled,
                               plus a per-category multiplier (shrunk), e.g. trash bins are hard
  det_confusion[true][label]   label distribution of a matched box (add-one smoothed over confusable labels)
and from run_vlm_crops.py crops (Qwen3-VL-4B on detector crops):
  vlm_confusion[true][label], color_confusion[true colour][colour]

Writes hsgvla/view_model.json.
  python scripts/fit_view_model.py results/camera/test_layout_00{0,1,2} --crops results/vlm_crops/qwen3vl4b/crops.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from run_vlm_crops import read_answer  # noqa: E402

BINS = [0, 2, 4, 6, 8]          # metres
MIN_AREA = 150.0                # same ignore rule as eval_detector.py
MAX_DIST = 8.0


def norm_rows(m, smooth=0.0, labels=None):
    out = {}
    for t, row in m.items():
        keys = set(row) | ({t} if smooth else set())
        if labels:
            keys |= set(labels.get(t, []))
        z = sum(row.get(k, 0) + smooth for k in keys)
        out[t] = {k: round((row.get(k, 0) + smooth) / z, 4) for k in sorted(keys)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames", nargs="+")
    ap.add_argument("--det", default="det_owlv2-base")
    ap.add_argument("--crops", nargs="*", default=[])
    ap.add_argument("--seat", nargs="*", default=[], help="run_vlm_seat.py crops.jsonl: targeted chair/bench question "
                    "on whole-object crops; replaces the chair and bench rows of vlm_confusion (VERIFY asks it)")
    ap.add_argument("--a", type=float, default=6.0, help="pseudo-views for per-category detect multipliers")
    a = ap.parse_args()
    nb = len(BINS) - 1
    seen, hit = [0] * nb, [0] * nb
    cseen, chit = defaultdict(int), defaultdict(int)
    conf = defaultdict(lambda: defaultdict(int))
    for fd in map(Path, a.frames):
        gt = {r["frame"]: r for r in map(json.loads, (fd / "gt.jsonl").read_text().splitlines())}
        for row in map(json.loads, (fd / a.det / "detections.jsonl").read_text().splitlines()):
            g = gt.get(row["frame"])
            if not g:
                continue
            matched = {}
            for d in row["detections"]:
                if d.get("match"):
                    if d["match"] not in matched or d["score"] > matched[d["match"]]["score"]:
                        matched[d["match"]] = d
            for b in g["boxes"]:
                if b["category"] == "door" or not b["visible"] or b["dist"] > MAX_DIST:
                    continue
                x0, y0, x1, y1 = b["box"]
                if (x1 - x0) * (y1 - y0) < MIN_AREA:
                    continue
                k = min(nb - 1, int(sum(b["dist"] >= e for e in BINS[1:])))
                seen[k] += 1
                cseen[b["category"]] += 1
                if b["id"] in matched:
                    hit[k] += 1
                    chit[b["category"]] += 1
                    conf[b["category"]][matched[b["id"]]["category"]] += 1
    p_bin = [round(h / s, 4) if s else None for h, s in zip(hit, seen)]
    tot = sum(hit) / max(1, sum(seen))
    mult = {c: round(((chit[c] + a.a * tot) / (cseen[c] + a.a)) / tot, 3) for c in cseen}
    vm = dict(fov_half_deg=40.0, max_range=MAX_DIST, dist_bins=BINS, p_detect=p_bin, detect_mult=mult,
              det_confusion=norm_rows(conf, smooth=0.5),
              counts=dict(views=sum(seen), per_bin=seen, per_cat=dict(cseen), hits_per_cat=dict(chit)),
              sources=[str(f) for f in a.frames])
    if a.crops:
        vc, cc = defaultdict(lambda: defaultdict(int)), defaultdict(lambda: defaultdict(int))
        for f in a.crops:
            for r in map(json.loads, open(f)):
                cat, col = read_answer(r["raw"])
                vc[r["gt_cat"]][cat or "none"] += 1
                if r["gt_col"]:
                    cc[r["gt_col"]][col or "none"] += 1
        vm["vlm_confusion"] = norm_rows(vc, smooth=0.5)
        vm["color_confusion"] = norm_rows(cc, smooth=0.5)
        vm["sources"] += a.crops
    if a.seat and "vlm_confusion" in vm:
        sc = defaultdict(lambda: defaultdict(int))
        for f in a.seat:
            for r in map(json.loads, open(f)):
                sc[r["gt"]][r["choice"] or "none"] += 1
        for c, row in norm_rows(sc, smooth=0.5).items():
            vm["vlm_confusion"][c] = row
        vm["counts"]["seat"] = {c: dict(v) for c, v in sc.items()}
        vm["sources"] += a.seat
    (ROOT / "hsgvla" / "view_model.json").write_text(json.dumps(vm, indent=1))
    print(json.dumps({k: v for k, v in vm.items() if k not in ("sources",)}, indent=1)[:3000])


if __name__ == "__main__":
    main()

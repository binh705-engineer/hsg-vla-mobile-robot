#!/usr/bin/env python3
"""Run an open-vocabulary detector on frames from collect_frames.py and score it against project_gt.py boxes.

Run with the detector venv:  .venv_det/bin/python scripts/eval_detector.py results/camera/test_layout_000 --model gdino-tiny

Outputs (in <frames>/det_<model>/): detections.jsonl, metrics.json, a few overlay images.
Metrics:
  box level   per-category recall / precision at IoU>=0.5 (and 0.3), category confusions
  object level fraction of objects detected in at least one frame where they are visible (what the scene graph needs)
  3-D         position error of matched detections lifted with the depth image (median depth inside the box centre)
These numbers refit perception_noise.py (p_miss, p_category, pos_sigma).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from project_gt import rpy_matrix  # noqa: E402

# English phrases sent to the detector for each ontology category
PROMPTS = {
    "chair": "chair", "table": "table", "bench": "bench", "cabinet": "cabinet", "plant": "potted plant",
    "shelf": "shelf", "notice_board": "notice board", "trash_bin": "trash bin", "recycle_bin": "recycling bin",
    "door": "door",
}
# v2 (2026-12-12): several descriptions per category, the box takes the category of its best query. The Gazebo
# "waiting bench" is beam seating (3 joined seats on a metal bar), which plain "bench" confuses with "chair".
PROMPTS_V2 = {
    "chair": ["chair", "single armchair"], "table": ["table", "round dining table"],
    "bench": ["bench", "row of connected waiting room seats", "metal beam seating"],
    "cabinet": ["cabinet", "storage cabinet with doors"], "plant": ["potted plant"], "shelf": ["shelf", "bookshelf"],
    "notice_board": ["notice board", "bulletin board on a wall", "framed board on a wall"],
    "trash_bin": ["trash bin", "small round waste basket"], "recycling_bin_placeholder": [],
    "recycle_bin": ["recycling bin", "green recycling container"], "door": ["door"],
}
PROMPTS_V2.pop("recycling_bin_placeholder")
MODELS = {
    "gdino-tiny": "IDEA-Research/grounding-dino-tiny",
    "gdino-base": "IDEA-Research/grounding-dino-base",
    "owlv2-base": "google/owlv2-base-patch16-ensemble",
    "owlv2-large": "google/owlv2-large-patch14-ensemble",
}


def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


class Detector:
    def __init__(self, name, device, prompts="v1"):
        from transformers import AutoProcessor
        self.name, self.device = name, device
        self.proc = AutoProcessor.from_pretrained(MODELS[name])
        if name.startswith("gdino"):
            from transformers import AutoModelForZeroShotObjectDetection
            self.model = AutoModelForZeroShotObjectDetection.from_pretrained(MODELS[name]).to(device).eval()
        else:
            from transformers import Owlv2ForObjectDetection
            self.model = Owlv2ForObjectDetection.from_pretrained(MODELS[name]).to(device).eval()
        self.cats = list(PROMPTS)
        if prompts == "v2":
            self.q = [(c, t) for c in self.cats for t in PROMPTS_V2[c]]
        else:
            self.q = [(c, PROMPTS[c]) for c in self.cats]

    @torch.no_grad()
    def __call__(self, im: Image.Image, thr: float):
        W, H = im.size
        if self.name.startswith("gdino"):
            text = " ".join(f"{PROMPTS[c]}." for c in self.cats)
            inp = self.proc(images=im, text=text, return_tensors="pt").to(self.device)
            out = self.model(**inp)
            res = self.proc.post_process_grounded_object_detection(
                out, inp.input_ids, threshold=thr, text_threshold=thr, target_sizes=[(H, W)])[0]
            dets = []
            for box, score, lab in zip(res["boxes"], res["scores"], res.get("text_labels", res["labels"])):
                cat = self._match_label(lab)
                if cat:
                    dets.append(dict(category=cat, score=float(score), box=[float(v) for v in box], label=lab))
            return dets
        queries = [[f"a photo of a {t}" for _, t in self.q]]
        inp = self.proc(text=queries, images=im, return_tensors="pt").to(self.device)
        out = self.model(**inp)
        # OWLv2 pads the image to a square: rescale with the padded size
        S = max(W, H)
        res = self.proc.post_process_object_detection(out, threshold=thr, target_sizes=[(S, S)])[0]
        return [dict(category=self.q[int(l)][0], score=float(s), box=[float(v) for v in b])
                for b, s, l in zip(res["boxes"], res["scores"], res["labels"])]

    def _match_label(self, lab: str):
        lab = lab.lower().strip()
        best = None
        for c, p in PROMPTS.items():   # longest prompt contained in the label wins ("recycling bin" before "bin")
            if p in lab or lab in p and lab:
                if best is None or len(p) > len(PROMPTS[best]):
                    best = c
        return best


def contain(a, b):
    """Fraction of box a inside box b."""
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    area = (a[2] - a[0]) * (a[3] - a[1])
    return inter / area if area > 0 else 0.0


def nms(dets, thr=0.6):
    """Class-agnostic NMS: one physical object should get one label."""
    keep = []
    for d in sorted(dets, key=lambda d: -d["score"]):
        if all(iou(d["box"], k["box"]) < thr for k in keep):
            keep.append(d)
    return keep


def lift(box, depth, K, pose, cam):
    """Box -> world (x, y) using the median depth of the central 30% of the box."""
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w, h = (x1 - x0) * 0.15, (y1 - y0) * 0.15
    patch = depth[int(max(0, cy - h)):int(cy + h) + 1, int(max(0, cx - w)):int(cx + w) + 1]
    v = patch[(patch > 0.1) & (patch < 15)]
    if v.size == 0:
        return None
    z = float(np.median(v))
    p_cam = np.array([(cx - K[0, 2]) * z / K[0, 0], (cy - K[1, 2]) * z / K[1, 1], z, 1.0])
    T_bc = np.eye(4)
    T_bc[:3, :3] = rpy_matrix(*np.radians(cam["cam_in_base"]["rpy_deg"]))
    T_bc[:3, 3] = cam["cam_in_base"]["xyz"]
    T_wb = np.eye(4)
    T_wb[:3, :3] = rpy_matrix(0, 0, pose[2])
    T_wb[:3, 3] = [pose[0], pose[1], 0]
    pw = T_wb @ T_bc @ p_cam
    return float(pw[0]), float(pw[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames_dir")
    ap.add_argument("--model", choices=list(MODELS), default="gdino-tiny")
    ap.add_argument("--thr", type=float, default=0.25)
    ap.add_argument("--prompts", choices=["v1", "v2"], default="v1")
    ap.add_argument("--draw", type=int, default=8)
    ap.add_argument("--max-dist", type=float, default=8.0, help="score objects up to this distance (m)")
    ap.add_argument("--bench", default=str(ROOT / "data/bench_v1"))
    a = ap.parse_args()
    d = Path(a.frames_dir)
    out = d / (f"det_{a.model}" + ("" if a.prompts == "v1" else f"_{a.prompts}"))
    out.mkdir(exist_ok=True)
    cam = json.loads((d / "camera.json").read_text())
    K = np.array(cam["K"]).reshape(3, 3)
    frames = {f["frame"]: f for f in map(json.loads, (d / "frames.jsonl").read_text().splitlines())}
    gts = {g["frame"]: g["boxes"] for g in map(json.loads, (d / "gt.jsonl").read_text().splitlines())}
    from hsgvla.scene import Scene
    layouts = {x["layout_id"]: x for x in map(json.loads, (Path(a.bench) / "layouts.jsonl").read_text().splitlines())}
    scene = Scene.from_json(layouts[next(iter(frames.values()))["layout"]])
    objs = scene.by_id()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    det = Detector(a.model, device, a.prompts)
    tp = defaultdict(lambda: defaultdict(int))   # [cat][iou-level]
    n_gt, n_det = defaultdict(int), defaultdict(int)
    confusion = defaultdict(int)                 # (gt cat, det cat) for IoU>=0.5 matches with the wrong label
    seen_vis, seen_det = set(), set()
    pos_err = defaultdict(list)
    votes = defaultdict(lambda: defaultdict(float))   # object id -> detector label -> summed score (IoU>=0.3 matches)
    t0, times = time.time(), []
    with (out / "detections.jsonl").open("w") as f:
        for k, (name, fr) in enumerate(sorted(frames.items())):
            im = Image.open(d / f"{name}_rgb.png").convert("RGB")
            depth = np.array(Image.open(d / f"{name}_depth.png")).astype(np.float32) / 1000
            if depth.shape != (cam["height"], cam["width"]):
                depth = np.array(Image.fromarray(depth).resize((cam["width"], cam["height"]), Image.NEAREST))
            ts = time.time()
            dets = nms(det(im, a.thr))
            times.append(time.time() - ts)
            gt = [g for g in gts.get(name, []) if g["visible"] and g["dist"] <= a.max_dist
                  and (g["box"][2] - g["box"][0]) * (g["box"][3] - g["box"][1]) >= 150]
            # objects that are hidden, too far or too small are not scored either way: a detection on them is
            # neither a hit nor a false positive
            ignore = [g for g in gts.get(name, []) if g not in gt]
            for g in gt:
                n_gt[g["category"]] += 1
                seen_vis.add(g["id"])
            # greedy matching by IoU, any label, so we can separate "missed" from "wrong label"
            pairs = sorted(((iou(x["box"], g["box"]), i, j) for i, x in enumerate(dets) for j, g in enumerate(gt)),
                           reverse=True)
            used_d, used_g = set(), set()
            for v, i, j in pairs:
                if v < 0.3 or i in used_d or j in used_g:
                    continue
                used_d.add(i)
                used_g.add(j)
                x, g = dets[i], gt[j]
                x["match"], x["iou"] = g["id"], round(v, 3)
                votes[g["id"]][x["category"]] += x["score"]
                if x["category"] == g["category"]:
                    tp[g["category"]]["0.3"] += 1
                    if v >= 0.5:
                        tp[g["category"]]["0.5"] += 1
                    seen_det.add(g["id"])
                    xy = lift(x["box"], depth, K, fr["pose"], cam)
                    if xy is not None:
                        from hsgvla import geometry as G
                        o = objs[g["id"]]
                        pos_err[g["category"]].append(G.point_rect_dist(xy, o.footprint()))
                elif v >= 0.5:
                    confusion[(g["category"], x["category"])] += 1
            for i, x in enumerate(dets):
                if i not in used_d and any(iou(x["box"], g["box"]) >= 0.3 or contain(x["box"], g["box"]) >= 0.8
                                           for g in ignore):
                    x["ignored"] = True
                    continue
                n_det[x["category"]] += 1
            f.write(json.dumps(dict(frame=name, detections=dets)) + "\n")
            if k < a.draw:
                dr = ImageDraw.Draw(im)
                for g in gt:
                    dr.rectangle(g["box"], outline=(0, 255, 0), width=1)
                for x in dets:
                    col = (0, 160, 255) if x.get("match") and objs[x["match"]].category == x["category"] else (255, 0, 0)
                    dr.rectangle(x["box"], outline=col, width=2)
                    dr.text((x["box"][0] + 2, x["box"][1] + 2), f"{x['category']} {x['score']:.2f}", fill=col)
                im.save(out / f"{name}_det.png")
    cats = sorted(set(n_gt) | set(n_det))
    per = {}
    for c in cats:
        per[c] = dict(gt=n_gt[c], det=n_det[c],
                      recall50=round(tp[c]["0.5"] / n_gt[c], 3) if n_gt[c] else None,
                      recall30=round(tp[c]["0.3"] / n_gt[c], 3) if n_gt[c] else None,
                      precision30=round(tp[c]["0.3"] / n_det[c], 3) if n_det[c] else None,
                      pos_err_median=round(float(np.median(pos_err[c])), 3) if pos_err[c] else None)
    tot_gt, tot_det = sum(n_gt.values()), sum(n_det.values())
    tot_tp30, tot_tp50 = sum(t["0.3"] for t in tp.values()), sum(t["0.5"] for t in tp.values())
    all_err = [e for v in pos_err.values() for e in v]
    wrong_label = sum(confusion.values())
    # map level: what a scene graph that fuses all views would contain (label = score-weighted vote)
    voted = {oid: max(v, key=v.get) for oid, v in votes.items()}
    map_miss = sorted(seen_vis - set(voted))
    map_wrong = sorted(oid for oid, lab in voted.items() if lab != objs[oid].category)
    map_level = dict(objects_visible=len(seen_vis), missed=len(map_miss), wrong_category=len(map_wrong),
                     p_miss=round(len(map_miss) / len(seen_vis), 3) if seen_vis else None,
                     p_category=round(len(map_wrong) / max(1, len(voted)), 3),
                     missed_ids=map_miss,
                     per_object={oid: [objs[oid].category, voted.get(oid)] for oid in sorted(seen_vis)}, wrong=[f"{o}:{objs[o].category}->{voted[o]}" for o in map_wrong])
    m = dict(model=a.model, map_level=map_level, thr=a.thr, frames=len(frames), device=device,
             sec_per_frame=round(float(np.mean(times[1:] or times)), 3),
             box_recall50=round(tot_tp50 / tot_gt, 3), box_recall30=round(tot_tp30 / tot_gt, 3),
             box_precision30=round(tot_tp30 / tot_det, 3) if tot_det else None,
             wrong_label_rate=round(wrong_label / max(1, wrong_label + tot_tp50), 3),
             object_recall=round(len(seen_det) / len(seen_vis), 3) if seen_vis else None,
             objects_never_detected=sorted(seen_vis - seen_det),
             pos_err_median_m=round(float(np.median(all_err)), 3) if all_err else None,
             pos_err_p90_m=round(float(np.percentile(all_err, 90)), 3) if all_err else None,
             per_category=per, confusions={f"{g}->{p}": n for (g, p), n in sorted(confusion.items())},
             wall_s=round(time.time() - t0, 1))
    (out / "metrics.json").write_text(json.dumps(m, indent=1))
    print(json.dumps({k: v for k, v in m.items() if k not in ("per_category",)}, indent=1))
    for c in cats:
        print(c, per[c])


if __name__ == "__main__":
    main()

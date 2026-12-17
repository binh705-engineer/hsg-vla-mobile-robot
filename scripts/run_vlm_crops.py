#!/usr/bin/env python3
"""VLM as the perception 'verify' step: look at a detector crop and name the category and colour.

Input: frames + OWLv2 detections (eval_detector.py, each matched detection carries the GT object id) + layouts.
For every matched detection (IoU >= 0.3 with a visible object), crop with 15% margin and ask the VLM. Reports:
  category accuracy of the detector label vs the VLM label (overall, and on the crops the detector got wrong)
  colour accuracy on objects that have a colour in the ontology (chairs, doors)
Then fuses per object (majority vote over views) as the scene graph would.

  python scripts/run_vlm_crops.py --frames results/camera/test_layout_000 ... --model Qwen/Qwen3-VL-4B-Instruct
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from hsgvla.ontology import CATEGORIES, COLORS  # noqa: E402
from hsgvla.scene import Scene  # noqa: E402
from hsgvla.vlm import CAT_HINT, _cat  # noqa: E402

PROMPT = ("This is a crop from a robot camera in a building hallway. Which object is it? Choose one id from: "
          + ", ".join(f"{c} ({h})" for c, h in CAT_HINT.items())
          + ". Also give its main colour, one of: " + ", ".join(COLORS)
          + '. Answer as JSON: {"category": <id>, "color": <colour>}')


def ask(model, proc, torch, im):
    msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": PROMPT}]}]
    inp = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                   return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=40, do_sample=False)
    raw = proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    cat, col = read_answer(raw)
    return cat, col, raw


def read_answer(raw):
    """Tolerant reading: the id, or the hint noun ("potted plant"), or "id (hint)"."""
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        d = json.loads(m.group(0))
    except Exception:
        d = {}
    c = str(d.get("category", "")).strip().lower()
    cat = _cat(c) or _cat(c.split("(")[0].strip()) or _cat(c.split("(")[-1].rstrip(")").strip())
    col = str(d.get("color", "")).strip().lower()
    return cat, (col if col in COLORS else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", nargs="+", required=True)
    ap.add_argument("--det", default="det_owlv2-base")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--bench", default=str(ROOT / "data/bench_v1"))
    ap.add_argument("--min-side", type=int, default=24, help="skip crops smaller than this (pixels)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rescore", action="store_true", help="re-read the saved raw answers, no model")
    a = ap.parse_args()
    out = Path(a.out)
    if a.rescore:
        recs = [json.loads(l) for l in (out / "crops.jsonl").read_text().splitlines()]
        for r in recs:
            r["vlm_cat"], r["vlm_col"] = read_answer(r["raw"])
        return score(recs, a.model, out, None)
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(a.model)
    model = AutoModelForImageTextToText.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    layouts = {d["layout_id"]: Scene.from_json(d) for d in map(json.loads, (Path(a.bench) / "layouts.jsonl").read_text().splitlines())}
    out.mkdir(parents=True, exist_ok=True)
    recs = []
    t0 = time.time()
    for fd in map(Path, a.frames):
        frames = {f["frame"]: f for f in map(json.loads, (fd / "frames.jsonl").read_text().splitlines())}
        objs = layouts[next(iter(frames.values()))["layout"]].by_id()
        for row in map(json.loads, (fd / a.det / "detections.jsonl").read_text().splitlines()):
            im = None
            for d in row["detections"]:
                if not d.get("match") or d.get("ignored"):
                    continue
                x0, y0, x1, y1 = d["box"]
                if min(x1 - x0, y1 - y0) < a.min_side:
                    continue
                if im is None:
                    im = Image.open(fd / f"{row['frame']}_rgb.png").convert("RGB")
                mx, my = 0.15 * (x1 - x0), 0.15 * (y1 - y0)
                crop = im.crop((max(0, x0 - mx), max(0, y0 - my), min(im.width, x1 + mx), min(im.height, y1 + my)))
                cat, col, raw = ask(model, proc, torch, crop)
                o = objs[d["match"]]
                recs.append(dict(layout=fd.name, frame=row["frame"], obj=o.id, gt_cat=o.category, gt_col=o.color,
                                 det_cat=d["category"], vlm_cat=cat, vlm_col=col, raw=raw))
        print(fd.name, len(recs), f"{time.time() - t0:.0f}s", flush=True)
    (out / "crops.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    score(recs, a.model, out, (time.time() - t0) / max(1, len(recs)))


def score(recs, model_id, out, sec):
    n = len(recs)
    det_ok = sum(r["det_cat"] == r["gt_cat"] for r in recs)
    vlm_ok = sum(r["vlm_cat"] == r["gt_cat"] for r in recs)
    wrong = [r for r in recs if r["det_cat"] != r["gt_cat"]]
    colr = [r for r in recs if r["gt_col"]]
    # per object fusion (majority over views)
    by = defaultdict(list)
    for r in recs:
        by[(r["layout"], r["obj"])].append(r)
    fused = {}
    for k, rs in by.items():
        vc = Counter(r["vlm_cat"] for r in rs).most_common(1)[0][0]
        dc = Counter(r["det_cat"] for r in rs).most_common(1)[0][0]
        cc = Counter(r["vlm_col"] for r in rs).most_common(1)[0][0]
        fused[k] = (rs[0]["gt_cat"], rs[0]["gt_col"], dc, vc, cc)
    res = dict(model=model_id, crops=n, sec_per_crop=round(sec, 2) if sec else None,
               crop_category_acc_detector=round(det_ok / n, 3), crop_category_acc_vlm=round(vlm_ok / n, 3),
               vlm_fixes_detector_errors=f"{sum(r['vlm_cat'] == r['gt_cat'] for r in wrong)}/{len(wrong)}",
               vlm_breaks_detector_correct=f"{sum(r['vlm_cat'] != r['gt_cat'] for r in recs if r['det_cat'] == r['gt_cat'])}/{det_ok}",
               crop_color_acc=round(sum(r["vlm_col"] == r["gt_col"] for r in colr) / max(1, len(colr)), 3),
               objects=len(fused),
               object_category_acc_detector=round(sum(v[0] == v[2] for v in fused.values()) / len(fused), 3),
               object_category_acc_vlm=round(sum(v[0] == v[3] for v in fused.values()) / len(fused), 3),
               object_color_acc=f"{sum(v[1] == v[4] for v in fused.values() if v[1])}/{sum(1 for v in fused.values() if v[1])}",
               vlm_confusions=dict(Counter(f"{r['gt_cat']}->{r['vlm_cat']}" for r in recs if r["vlm_cat"] != r["gt_cat"]).most_common(10)),
               color_confusions=dict(Counter(f"{r['gt_col']}->{r['vlm_col']}" for r in colr if r["vlm_col"] != r["gt_col"]).most_common(10)))
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

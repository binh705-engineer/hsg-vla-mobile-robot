#!/usr/bin/env python3
"""Targeted VLM question for the bench/chair confusion: crop the WHOLE object (ground-truth box here; on the robot,
the projected extent of the fused 3D cluster) and ask a yes/no-style question that names the visual difference.

For every chair/bench object, up to --per-obj frames where it is well visible (visible_frac >= 0.6, box >= 40 px
tall). Reports accuracy per true category for each prompt.

  python scripts/run_vlm_seat.py --frames results/camera/test_layout_00{0,1,2} ... --out results/vlm_seat/qwen3vl4b
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

from PIL import Image

PROMPTS = {
    "choice": ("This crop is from a robot camera in a hallway. Is the main object a single chair (one seat) or a "
               "bench (several seats joined on one frame, like airport waiting seats)? Answer with one word: chair or bench."),
    "count": ("This crop is from a robot camera in a hallway. How many seats does the main seating object have? "
              "Answer with one number."),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", nargs="+", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--per-obj", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(a.model)
    model = AutoModelForImageTextToText.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="cuda").eval()

    def ask(im, q):
        msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": q}]}]
        inp = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                       return_tensors="pt").to(model.device)
        with torch.no_grad():
            o = model.generate(**inp, max_new_tokens=8, do_sample=False)
        return proc.batch_decode(o[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip().lower()

    recs = []
    t0 = time.time()
    for fd in map(Path, a.frames):
        used = defaultdict(int)
        for g in map(json.loads, (fd / "gt.jsonl").read_text().splitlines()):
            for b in g["boxes"]:
                if b["category"] not in ("chair", "bench") or not b["visible"] or b["visible_frac"] < 0.6:
                    continue
                x0, y0, x1, y1 = b["box"]
                if y1 - y0 < 40 or used[b["id"]] >= a.per_obj or x0 <= 1 or x1 >= 638:
                    continue
                used[b["id"]] += 1
                im = Image.open(fd / f"{g['frame']}_rgb.png").convert("RGB")
                mx, my = 0.1 * (x1 - x0), 0.1 * (y1 - y0)
                crop = im.crop((max(0, x0 - mx), max(0, y0 - my), min(im.width, x1 + mx), min(im.height, y1 + my)))
                r = dict(layout=fd.name, frame=g["frame"], obj=b["id"], gt=b["category"], dist=b["dist"])
                ans = ask(crop, PROMPTS["choice"])
                r["choice_raw"] = ans
                r["choice"] = "bench" if "bench" in ans else ("chair" if "chair" in ans else None)
                ans = ask(crop, PROMPTS["count"])
                m = re.search(r"\d+", ans)
                r["count_raw"] = ans
                r["count"] = ("bench" if int(m.group(0)) >= 2 else "chair") if m else None
                recs.append(r)
        print(fd.name, len(recs), f"{time.time() - t0:.0f}s", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "crops.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    res = {}
    for k in PROMPTS:
        res[k] = {c: f"{sum(r[k] == c for r in recs if r['gt'] == c)}/{sum(r['gt'] == c for r in recs)}"
                  for c in ("chair", "bench")}
    res["n"] = len(recs)
    res["sec_per_crop_both_prompts"] = round((time.time() - t0) / max(1, len(recs)), 2)
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

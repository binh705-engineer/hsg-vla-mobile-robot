#!/usr/bin/env python3
"""Draw a layout (objects, doors with room numbers, start poses) over the furniture-free map."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hsgvla.paths import load_maps  # noqa: E402
from hsgvla.scene import Scene  # noqa: E402

COL = {"chair": (230, 120, 0), "table": (140, 80, 20), "bench": (60, 60, 200), "cabinet": (120, 0, 160),
       "plant": (0, 150, 0), "shelf": (0, 140, 160), "notice_board": (100, 100, 100), "trash_bin": (90, 90, 90),
       "recycle_bin": (0, 200, 90), "door": (200, 0, 0)}


def draw(scene: Scene, free, starts=(), scale: int = 3) -> Image.Image:
    img = np.full(free.free.shape + (3,), 60, np.uint8)
    img[free.free] = 255
    im = Image.fromarray(img).resize((free.w * scale, free.h * scale), Image.NEAREST)
    d = ImageDraw.Draw(im)

    def px(x, y):
        r, c = free.to_cell(x, y)
        return (c * scale, r * scale)

    for o in scene.objects:
        d.polygon([px(*p) for p in o.footprint()], outline=COL.get(o.category, (0, 0, 0)), width=2)
        label = o.category + (f":{o.color}" if o.color and o.category != "door" else "")
        d.text(px(o.x, o.y), label, fill=COL.get(o.category, (0, 0, 0)))
    for r in scene.rooms:
        d.text(px(*r.door_xy), f"  room {r.number}", fill=(200, 0, 0))
        ax, ay, ayaw = r.approach
        d.ellipse([*(np.array(px(ax, ay)) - 3), *(np.array(px(ax, ay)) + 3)], fill=(200, 0, 0))
    for i, (x, y, yaw) in enumerate(starts):
        p = px(x, y)
        q = px(x + 0.7 * math.cos(yaw), y + 0.7 * math.sin(yaw))
        d.line([p, q], fill=(0, 0, 0), width=3)
        d.text(p, f"S{i}", fill=(0, 0, 0))
    return im


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("layouts_jsonl")
    ap.add_argument("layout_id")
    ap.add_argument("out_png")
    a = ap.parse_args()
    _, free = load_maps()
    for line in Path(a.layouts_jsonl).read_text().splitlines():
        d = json.loads(line)
        if d["layout_id"] == a.layout_id:
            draw(Scene.from_json(d), free, d.get("starts", [])).save(a.out_png)
            break
    else:
        sys.exit(f"layout {a.layout_id} not found")

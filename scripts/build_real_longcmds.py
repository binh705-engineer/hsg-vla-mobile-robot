#!/usr/bin/env python3
"""Extra multi-step commands (2-3 stages, level 4) for the real-building benchmark: 15 per layout, appended to
data/bench_real/instructions.jsonl as splits real_train_ms / real_test_ms (same layouts and starts; new seeds)."""
import json, random, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from hsgvla.instructions import GenConfig, generate  # noqa: E402
from hsgvla.layouts import region_of  # noqa: E402
from hsgvla.scene import Scene  # noqa: E402
B = ROOT / "data/bench_real"
lines = (B / "instructions.jsonl").read_text().splitlines()
assert not any('"real_train_ms"' in l for l in lines), "already added"
out = []
for d in map(json.loads, (B / "layouts.jsonl").read_text().splitlines()):
    split = {"real_train": "real_train_ms", "real_test": "real_test_ms"}.get(d["split"])
    if not split:
        continue
    sc = Scene.from_json(d)
    rng = random.Random(hash(("ms", d["layout_id"])) % 2**31)
    ins = generate(sc, [tuple(s) for s in d["starts"]], 15, GenConfig(langs=("en",), relations=("near", "far", "near_room"),
                   level_weights={4: 1.0}), rng, region_of)
    for j, x in enumerate(ins):
        x["id"] = f"{d['layout_id']}_ms{j:03d}"
        x["split"] = split
    out += ins
(B / "instructions.jsonl").write_text("\n".join(lines + [json.dumps(x, ensure_ascii=False) for x in out]) + "\n")
from collections import Counter
print(len(out), Counter((x["split"], len(x["program"])) for x in out))

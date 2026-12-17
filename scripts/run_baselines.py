#!/usr/bin/env python3
"""Score every offline baseline on every split. Accuracy = all stages of an instruction grounded to a correct object.

95% intervals: cluster bootstrap over layouts (instructions from one layout are correlated), 2000 resamples.
Random baselines are averaged over 10 seeds per instruction before bootstrapping.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hsgvla import baselines as B  # noqa: E402
from hsgvla.perception_noise import NoiseModel, measured_owlv2  # noqa: E402
from hsgvla.scene import Scene  # noqa: E402

TEST_SPLITS = ["test_layout", "test_phrasing", "test_world", "test_combo"]


def correct(pred, answers) -> bool:
    return len(pred) == len(answers) and all(p in set(a) for p, a in zip(pred, answers))


def bootstrap(scores: dict[str, list[float]], n_boot: int = 2000, seed: int = 0):
    keys = list(scores)
    sums = np.array([sum(scores[k]) for k in keys])
    cnts = np.array([len(scores[k]) for k in keys])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    boots = sums[idx].sum(1) / cnts[idx].sum(1)
    return float(sums.sum() / cnts.sum()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default=str(Path(__file__).resolve().parent.parent / "data/bench_v1"))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "results/baselines_v1"))
    ap.add_argument("--track", choices=["oracle", "noisy"], default="oracle",
                    help="oracle: ground-truth scene graph; noisy: simulated detector output (perception_noise.py)")
    ap.add_argument("--noise", choices=["assumed", "measured"], default="assumed",
                    help="noisy track only: assumed defaults, or rates measured from OWLv2 on Gazebo frames")
    a = ap.parse_args()
    bench, out = Path(a.bench), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    scenes = {d["layout_id"]: Scene.from_json(d) for d in map(json.loads, (bench / "layouts.jsonl").read_text().splitlines())}
    if a.track == "noisy":
        nm = measured_owlv2() if a.noise == "measured" else NoiseModel()
        scenes = {k: nm.perceive(v, seed=int.from_bytes(k.encode(), "little") % (2 ** 31)) for k, v in scenes.items()}
    insts = [json.loads(l) for l in (bench / "instructions.jsonl").read_text().splitlines()]
    train = [x for x in insts if x["split"] == "train"]
    uuid = B.UUIDBias(train)
    baselines = {
        "random_all": (B.b_random_all, True),
        "random_category": (B.b_random_category, True),
        "nearest_category": (B.b_nearest_category, False),
        "rule_ordinal_lr": (B.b_rule_ordinal, False),
        "rule_bearing_2d": (B.b_rule_bearing_2d, False),
        "uuid_bias_pure": (uuid.pure, False),
        "uuid_bias_category": (uuid.category, False),
        "caption_lexical": (B.b_caption_lexical, False),
        "oracle_grounding": (B.b_oracle, False),
    }
    if a.track == "oracle":
        baselines["reference_solver_check"] = (B.b_reference_solver, False)
    splits = ["train", "val", *TEST_SPLITS]
    rows = {}
    per_inst = defaultdict(dict)
    t0 = time.time()
    for name, (fn, stochastic) in baselines.items():
        rows[name] = {}
        for sp in splits:
            xs = [x for x in insts if x["split"] == sp]
            by_layout, by_level, by_lang = defaultdict(list), defaultdict(list), defaultdict(list)
            hard = defaultdict(list)
            for x in xs:
                sc = scenes[x["layout_id"]]
                if stochastic:
                    s = float(np.mean([correct(fn(x, sc, rng=random.Random(k * 1000 + hash(x["id"]) % 997)), x["answers"])
                                       for k in range(10)]))
                else:
                    s = float(correct(fn(x, sc, rng=random.Random(0)), x["answers"]))
                by_layout[x["layout_id"]].append(s)
                by_level[x["level"]].append(s)
                by_lang[x["lang"]].append(s)
                tg = x.get("tags", {})
                if tg.get("relation_stages"):
                    hard["relation_all"].append(s)
                    if tg["defeats_nearest"]:
                        hard["defeats_nearest"].append(s)
                if tg.get("lr_stages"):
                    hard["left_right_all"].append(s)
                    if tg["defeats_ordinal"]:
                        hard["defeats_ordinal"].append(s)
                per_inst[x["id"]][name] = s
            acc, lo, hi = bootstrap(by_layout)
            rows[name][sp] = dict(n=len(xs), acc=acc, ci95=[lo, hi],
                                  by_level={str(k): float(np.mean(v)) for k, v in sorted(by_level.items())},
                                  by_lang={k: float(np.mean(v)) for k, v in sorted(by_lang.items())},
                                  subsets={k: dict(n=len(v), acc=float(np.mean(v))) for k, v in sorted(hard.items())})
        print(f"[{time.time() - t0:5.0f}s] {name}: " + "  ".join(f"{sp}={rows[name][sp]['acc']:.3f}" for sp in splits), flush=True)
    manifest = json.loads((bench / "manifest.json").read_text())
    (out / "results.json").write_text(json.dumps(dict(bench=str(bench), track=a.track, bench_sha256=manifest["sha256"], results=rows), indent=1))
    (out / "per_instruction.json").write_text(json.dumps(per_inst))
    (out / "results.md").write_text(to_markdown(rows, splits))
    print((out / "results.md").read_text())


def to_markdown(rows, splits) -> str:
    lines = ["| Baseline | " + " | ".join(splits) + " |", "|---|" + "---|" * len(splits)]
    for name, r in rows.items():
        cells = [f"{100 * r[sp]['acc']:.1f} [{100 * r[sp]['ci95'][0]:.0f}–{100 * r[sp]['ci95'][1]:.0f}]" for sp in splits]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("n per split: " + ", ".join(f"{sp}={rows['oracle_grounding'][sp]['n']}" for sp in splits))
    lines.append("")
    lines.append("By level on test_layout (1 category, 2 colour, 3 relation, 4 sequence, 5 room):")
    lines.append("")
    lines.append("| Baseline | L1 | L2 | L3 | L4 | L5 |")
    lines.append("|---|---|---|---|---|---|")
    for name, r in rows.items():
        bl = r["test_layout"]["by_level"]
        lines.append(f"| {name} | " + " | ".join(f"{100 * bl[k]:.0f}" if k in bl else "–" for k in "12345") + " |")
    lines.append("")
    lines.append("Shortcut-defeating subsets, pooled over the four test splits:")
    lines.append("")
    lines.append("| Baseline | relation items | ...closest candidate is wrong | left/right items | ...leftmost/rightmost is wrong |")
    lines.append("|---|---|---|---|---|")
    for name, r in rows.items():
        cells = []
        for key in ("relation_all", "defeats_nearest", "left_right_all", "defeats_ordinal"):
            n = sum(r[sp]["subsets"].get(key, {}).get("n", 0) for sp in TEST_SPLITS)
            c = sum(r[sp]["subsets"].get(key, {}).get("n", 0) * r[sp]["subsets"].get(key, {}).get("acc", 0) for sp in TEST_SPLITS)
            cells.append(f"{100 * c / n:.0f} (n={n})" if n else "–")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()

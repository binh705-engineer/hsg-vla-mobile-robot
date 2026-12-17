#!/usr/bin/env python3
"""VLM instruction parser vs the keyword rule, on the offline bench.

1. parse: every distinct instruction text of the chosen splits -> program (cached in <out>/parses.jsonl, resumable).
2. score: program accuracy (exact match with the gold program) and grounding accuracy when the program is grounded
   with the same geometry as the keyword rule, on the oracle scene graph and on the measured-noise scene graph.

  .venv_det/bin/python scripts/run_vlm_parse.py --model HuggingFaceTB/SmolVLM-500M-Instruct --out results/vlm_parse/smolvlm500m
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from hsgvla import baselines as B  # noqa: E402
from hsgvla import vlm  # noqa: E402
from hsgvla.perception_noise import measured_owlv2, measured_owlv2_verify  # noqa: E402
from hsgvla.scene import Scene  # noqa: E402

SPLITS = ["test_layout", "test_phrasing", "test_world", "test_combo"]


def norm(stages):
    """Comparable form of a program (parse() format)."""
    out = []
    for s in stages:
        if s.get("kind") == "room":
            out.append(("room", s["room"]))
            continue
        r = s.get("relation")
        rk = None
        if r:
            rk = (r["type"], r.get("room")) if r["type"] == "near_room" else \
                (r["type"], (r.get("landmark") or {}).get("category"), (r.get("landmark") or {}).get("color"))
        out.append((s.get("category"), s.get("color"), rk))
    return out


def correct(pred, answers):
    return len(pred) == len(answers) and all(p in set(a) for p, a in zip(pred, answers))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolVLM-500M-Instruct")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--bench", default=str(ROOT / "data/bench_v1"))
    ap.add_argument("--splits", default=",".join(SPLITS))
    ap.add_argument("--limit", type=int, default=0, help="max distinct texts to parse (0 = all)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--noise", choices=["measured", "verify"], default="measured",
                    help="measured: OWLv2 noise; verify: OWLv2 + VLM re-labelling of chair/bench crops")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bench = Path(a.bench)
    splits = a.splits.split(",")
    insts = [x for x in map(json.loads, (bench / "instructions.jsonl").read_text().splitlines()) if x["split"] in splits]
    texts = sorted({x["text"] for x in insts})
    if a.limit:
        texts = texts[: a.limit]
    cache_p = out / "parses.jsonl"
    cache = {r["text"]: r for r in map(json.loads, cache_p.read_text().splitlines())} if cache_p.exists() else {}
    if not a.score_only:
        todo = [t for t in texts if t not in cache]
        if todo:
            parser = vlm.HFParser(a.model, dtype=a.dtype)
            t0 = time.time()
            with cache_p.open("a") as f:
                for i, t in enumerate(todo):
                    ts = time.time()
                    stages, ok, raw = parser.parse(t)
                    r = dict(text=t, stages=stages, json_ok=ok, raw=raw, sec=round(time.time() - ts, 2))
                    cache[t] = r
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    if i % 50 == 0:
                        print(f"{i}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    layouts = {d["layout_id"]: Scene.from_json(d) for d in map(json.loads, (bench / "layouts.jsonl").read_text().splitlines())}
    nm = measured_owlv2() if a.noise == "measured" else measured_owlv2_verify()
    noisy = {k: nm.perceive(v, seed=int.from_bytes(k.encode(), "little") % (2 ** 31)) for k, v in layouts.items()}
    rows = defaultdict(lambda: defaultdict(list))
    for x in insts:
        if x["text"] not in cache:
            continue
        vs = cache[x["text"]]["stages"]
        rs = B.parse(x["text"])
        gold = norm(vlm.program_to_stages(x["program"]))
        sp = x["split"]
        rows[sp]["vlm_program_exact"].append(norm(vs) == gold)
        rows[sp]["rule_program_exact"].append(norm(rs) == gold)
        rows[sp]["vlm_json_ok"].append(cache[x["text"]]["json_ok"])
        for track, sc in (("oracle", layouts), ("measured", noisy)):
            scene = sc[x["layout_id"]]
            rows[sp][f"vlm+geom/{track}"].append(correct(B.ground_stages(x, scene, vs), x["answers"]))
            rows[sp][f"rule/{track}"].append(correct(B.b_rule_ordinal(x, scene), x["answers"]))
            rows[sp][f"goldparse+geom/{track}"].append(correct(B.ground_stages(x, scene, vlm.program_to_stages(x["program"])), x["answers"]))
    keys = ["vlm_json_ok", "rule_program_exact", "vlm_program_exact", "rule/oracle", "vlm+geom/oracle",
            "goldparse+geom/oracle", "rule/measured", "vlm+geom/measured", "goldparse+geom/measured"]
    res = {sp: {k: round(100 * sum(v[k]) / len(v[k]), 1) for k in keys if v[k]} | {"n": len(v["rule/oracle"])}
           for sp, v in rows.items()}
    secs = [r["sec"] for r in cache.values() if "sec" in r]
    meta = dict(model=a.model, texts_parsed=len(cache), sec_per_text=round(sum(secs) / max(1, len(secs)), 2))
    out = out / ("" if a.noise == "measured" else f"noise_{a.noise}")
    out.mkdir(exist_ok=True)
    (out / "results.json").write_text(json.dumps(dict(meta=meta, results=res), indent=1))
    lines = [f"model {a.model}; {meta['texts_parsed']} texts; {meta['sec_per_text']} s/text", "",
             "| metric | " + " | ".join(res) + " |", "|---|" + "---|" * len(res)]
    for k in keys + ["n"]:
        lines.append(f"| {k} | " + " | ".join(str(res[sp].get(k, "–")) for sp in res) + " |")
    (out / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

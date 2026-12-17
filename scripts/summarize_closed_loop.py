#!/usr/bin/env python3
"""Summarise closed-loop episodes.jsonl files: per method success, grounding accuracy, nav failures, wrong FINISH, SPL."""
import argparse
import json
from collections import defaultdict
from pathlib import Path


def ci(xs, key, n_boot=2000, seed=0):
    """95% cluster-bootstrap interval over layouts (episodes from one layout are correlated)."""
    import random
    by = defaultdict(list)
    for x in xs:
        by[x["layout_id"]].append(float(bool(x.get(key))) if key != "spl" else x.get("spl", 0.0))
    ks = list(by)
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        pick = [by[rng.choice(ks)] for _ in ks]
        tot = sum(map(len, pick))
        vals.append(sum(map(sum, pick)) / tot)
    vals.sort()
    return vals[int(0.025 * n_boot)], vals[int(0.975 * n_boot) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run directories (each holding episodes.jsonl)")
    ap.add_argument("--md", help="write a markdown table here")
    a = ap.parse_args()
    eps = []
    for d in a.runs:
        p = Path(d) / "episodes.jsonl"
        eps += [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    by = defaultdict(list)
    for e in eps:
        by[(e.get("track", "oracle"), e["method"])].append(e)
    head = "| track | method | n | success | grounding correct | nav fail | wrong FINISH | SPL | close lidar (<0.25 m) |"
    rows = [head, "|" + "---|" * 9]
    for (track, m), xs in sorted(by.items()):
        n = len(xs)
        f = lambda k: sum(bool(x.get(k)) for x in xs)  # noqa: E731
        close = sum(1 for x in xs if x.get("min_scan") is not None and x["min_scan"] < 0.25)
        spl = sum(x.get("spl", 0.0) for x in xs) / n
        lo, hi = ci(xs, "success")
        rows.append(f"| {track} | {m} | {n} | {f('success')}/{n} ({100*f('success')/n:.0f}%, {100*lo:.0f}-{100*hi:.0f}) "
                    f"| {f('grounding_correct')}/{n} "
                    f"| {f('nav_fail')} | {f('wrong_finish')} | {spl:.2f} | {close} |")
    out = "\n".join(rows)
    print(out)
    if a.md:
        Path(a.md).write_text(out + "\n")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Round-trip time laptop -> Vast VLM (through the ssh tunnel): /health, /parse, /verify on a saved camera image.
  python3 real/vlm_ping.py [--vlm http://localhost:8080] [--image some.jpg]"""
import argparse, base64, json, statistics, time, urllib.request
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--vlm", default="http://localhost:8080")
ap.add_argument("--image", default="")
ap.add_argument("-n", type=int, default=5)
a = ap.parse_args()


def call(path, payload=None, timeout=30):
    req = urllib.request.Request(a.vlm + path, data=None if payload is None else json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    return time.time() - t0, d


img = Path(a.image) if a.image else next(Path(__file__).resolve().parent.parent.glob("results/real/**/*.jpg"), None)
tests = [("health", "/health", None), ("parse", "/parse", {"text": "Go to the plant near room 210, then move to a bench."})]
if img:
    tests.append(("verify", "/verify", {"image_jpg_b64": base64.b64encode(img.read_bytes()).decode(), "category": "bench"}))
for name, path, p in tests:
    ts = []
    for _ in range(a.n):
        dt, d = call(path, p)
        ts.append(dt)
    print(f"{name:7s} median {statistics.median(ts):.2f}s  min {min(ts):.2f}s  max {max(ts):.2f}s   last: {json.dumps(d)[:120]}")

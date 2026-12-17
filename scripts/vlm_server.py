#!/usr/bin/env python3
"""VLM server for the real robot (runs on the Vast GPU box; the laptop reaches it through `ssh -L 8080:localhost:8080`).

  HF_HOME=/workspace/.hf_home /root/hsg_vlm_env/bin/python scripts/vlm_server.py --port 8080

Endpoints (JSON in, JSON out; stdlib HTTP, one request at a time on the GPU):
  GET  /health                                   -> {"ok": true, "model": ...}
  POST /parse  {"text": "..."}                   -> {"stages": [...], "ok": bool, "raw": "...", "sec": t}
       stages in the baselines.parse() format, so real/run_command.py grounds them unchanged
  POST /verify {"image_jpg_b64": "...", "category": "bench", "color": null}
                                                 -> {"present": bool, "raw": "...", "sec": t}
       is an object of that category (and colour) visible in the camera image?
  POST /locate {"image_jpg_b64": "...", "category": "table", "color": null}
                                                 -> {"boxes": [[x1, y1, x2, y2], ...], "raw": "...", "sec": t}
       pixel boxes (in the sent image) of every visible object of that category; [] if none
  POST /classify {"image_jpg_b64": "..."}        -> {"category": "table" | ... | "other", "raw": "...", "sec": t}
       which furniture category the (cropped) image mostly shows: a multiple-choice check of a /locate box,
       stricter than yes/no (Qwen boxes shelves and planter cabinets as "table", and then says yes to them)
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from hsgvla import vlm  # noqa: E402

LOCK = threading.Lock()
P: dict = {}


def verify(img, category: str, color: str | None) -> tuple[bool, str]:
    noun = vlm.CAT_HINT.get(category, category.replace("_", " "))
    what = f"{color} {noun}" if color else noun
    q = (f"This is a robot camera image in a building hallway. Is there a {what} clearly visible in this image? "
         "Answer only yes or no.")
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": q}]}]
    p = P["parser"]
    old = p.max_new_tokens
    p.max_new_tokens = 4
    try:
        raw = p.generate(msgs)
    finally:
        p.max_new_tokens = old
    return raw.strip().lower().startswith("yes"), raw


def locate(img, category: str, color: str | None) -> tuple[list, str]:
    """Qwen3-VL grounding: boxes come back as JSON [{"bbox_2d": [x1, y1, x2, y2], "label": ...}] in a 0-1000
    frame relative to the image (Qwen2.5-VL used absolute pixels: if any coordinate exceeds 1000 we take pixels)."""
    import re
    noun = vlm.CAT_HINT.get(category, category.replace("_", " "))
    what = f"{color} {noun}" if color else noun
    q = (f"Locate every {what} in this image. Output a JSON list of objects of the form "
         '{"bbox_2d": [x1, y1, x2, y2], "label": "...'+'"}. If there is none, output [].')
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": q}]}]
    p = P["parser"]
    old = p.max_new_tokens
    p.max_new_tokens = 160
    try:
        raw = p.generate(msgs)
    finally:
        p.max_new_tokens = old
    boxes = [[float(v) for v in m] for m in re.findall(r"\[\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*\]", raw)]
    W, Hh = img.size
    rel = all(max(b) <= 1000 for b in boxes) and not any(b[2] > W or b[3] > Hh for b in boxes if max(b) > 1000)
    out = []
    for b in boxes:
        if rel:
            b = [b[0] * W / 1000, b[1] * Hh / 1000, b[2] * W / 1000, b[3] * Hh / 1000]
        x1, y1, x2, y2 = (max(0.0, min(W - 1.0, b[0])), max(0.0, min(Hh - 1.0, b[1])),
                          max(0.0, min(W - 1.0, b[2])), max(0.0, min(Hh - 1.0, b[3])))
        if x2 - x1 > 4 and y2 - y1 > 4:
            out.append([round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)])
    return out, raw


CLASSES = ["table", "chair", "bench", "cabinet", "shelf", "potted plant", "trash bin", "door", "elevator",
           "notice board", "window", "wall", "person", "other"]


def classify(img) -> tuple[str, str]:
    q = ("This is a crop from a robot camera in a building hallway. Which ONE of these is the main object in it: "
         + ", ".join(CLASSES) + "? A cabinet or box with closed sides is a cabinet, open metal racks are a shelf, a "
         "table has a flat top on legs. Answer with the option only.")
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": q}]}]
    p = P["parser"]
    old = p.max_new_tokens
    p.max_new_tokens = 6
    try:
        raw = p.generate(msgs)
    finally:
        p.max_new_tokens = old
    t = raw.strip().lower().strip(".")
    hit = next((c for c in CLASSES if t.startswith(c)), "other")
    cat = {"potted plant": "plant", "trash bin": "trash_bin", "notice board": "notice_board"}.get(hit, hit)
    return cat, raw


class H(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def log_message(self, fmt, *args):  # one short line per request
        sys.stderr.write(time.strftime("%H:%M:%S ") + (fmt % args) + "\n")

    def do_GET(self):
        if self.path == "/health":
            return self._send(200, {"ok": True, "model": P["model"]})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        try:
            d = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            t0 = time.time()
            if self.path == "/parse":
                with LOCK:
                    stages, ok, raw = P["parser"].parse(d["text"])
                return self._send(200, {"stages": stages, "ok": ok, "raw": raw, "sec": round(time.time() - t0, 3)})
            if self.path == "/verify":
                from PIL import Image
                img = Image.open(io.BytesIO(base64.b64decode(d["image_jpg_b64"]))).convert("RGB")
                with LOCK:
                    present, raw = verify(img, d["category"], d.get("color"))
                return self._send(200, {"present": present, "raw": raw, "sec": round(time.time() - t0, 3)})
            if self.path == "/locate":
                from PIL import Image
                img = Image.open(io.BytesIO(base64.b64decode(d["image_jpg_b64"]))).convert("RGB")
                with LOCK:
                    boxes, raw = locate(img, d["category"], d.get("color"))
                return self._send(200, {"boxes": boxes, "raw": raw, "sec": round(time.time() - t0, 3)})
            if self.path == "/classify":
                from PIL import Image
                img = Image.open(io.BytesIO(base64.b64decode(d["image_jpg_b64"]))).convert("RGB")
                with LOCK:
                    cat, raw = classify(img)
                return self._send(200, {"category": cat, "raw": raw, "sec": round(time.time() - t0, 3)})
            self._send(404, {"error": "not found"})
        except Exception as e:  # noqa: BLE001
            self._send(500, {"error": repr(e)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--port", type=int, default=8080)
    a = ap.parse_args()
    t0 = time.time()
    P["parser"] = vlm.HFParser(a.model, dtype="bf16")
    P["model"] = a.model
    print(f"model loaded in {time.time() - t0:.0f}s, serving on 127.0.0.1:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Local web GUI for the real-robot VLA (bunh 2026-12-15): no extra Python packages (stdlib HTTP server + rclpy).

  python3 real/gui.py            # then open http://localhost:7860
  python3 real/gui.py --port 7861 --no-ros    # without the robot (no camera, dry runs only)

Live Astra RGB (ROS 2, the shell's ROS_DOMAIN_ID, 30 on the robot), servo buttons 45/90/135, VLM /parse and /locate
on the live frame (boxes drawn), and a button that runs real/run_policy_real.py (backup policy or v2, dry run or
--go) with its log and the newest VLM box frame of the run. Starts real/tunnel_loop.sh itself if localhost:8080
does not answer. Nav2, camera and robot drivers are started by the user as before.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
SCENE = ROOT / "results/real/iphone1_v/scene_owlv2-base/scene_graph.json"
RUNS = ROOT / "results/real/runs"
VLM = "http://localhost:8080"
DEFAULT_MAP = "A10_t2_18_08_clean"      # newest SLAM map (2026-12-16), preselected when HSG_REAL_MAP is not set

S = {"jpg": None, "rgb": None, "t": 0.0, "proc": None, "log": [], "run_dir": None, "tunnel": None, "servo_pub": None,
     "node": None, "locate_jpg": None}
LOCK = threading.Lock()


# ----------------------------------------------------------------------------- helpers
def to_jpg(rgb: np.ndarray, q=80) -> bytes:
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(rgb).save(b, format="JPEG", quality=q)
    return b.getvalue()


def vlm(path, payload=None, timeout=30):
    if payload is None:
        with urllib.request.urlopen(VLM + path, timeout=timeout) as r:
            return json.loads(r.read())
    req = urllib.request.Request(VLM + path, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def vlm_ok():
    try:
        return bool(vlm("/health", timeout=3).get("ok"))
    except Exception:  # noqa: BLE001
        return False


def ensure_tunnel():
    if vlm_ok():
        return "VLM ok"
    if S["tunnel"] is None or S["tunnel"].poll() is not None:
        S["tunnel"] = subprocess.Popen(["bash", str(HERE / "tunnel_loop.sh")], stdout=subprocess.DEVNULL,
                                       stderr=subprocess.DEVNULL, start_new_session=True)
    for _ in range(10):
        time.sleep(1)
        if vlm_ok():
            return "VLM ok (tunnel started)"
    return "VLM not reachable: is the Vast instance started? (tunnel_loop.sh is retrying)"


# ----------------------------------------------------------------------------- ROS camera
def ros_thread():
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image
    from std_msgs.msg import Float32
    sys.path.insert(0, str(HERE))
    from rosio import RGB, SERVO_CMD, img_to_np
    rclpy.init()
    node = rclpy.create_node("hsg_gui")
    S["node"] = node
    S["servo_pub"] = node.create_publisher(Float32, SERVO_CMD, 10)
    last = [0.0]

    def cb(msg):
        if time.time() - last[0] < 0.1:          # ~10 fps is plenty for the page
            return
        last[0] = time.time()
        rgb = img_to_np(msg)
        with LOCK:
            S["rgb"], S["jpg"], S["t"] = rgb, to_jpg(rgb), time.time()
    node.create_subscription(Image, RGB, cb, qos_profile_sensor_data)
    rclpy.spin(node)


def set_servo(deg):
    from std_msgs.msg import Float32
    if S["servo_pub"] is None:
        return "no ROS"
    S["servo_pub"].publish(Float32(data=float(deg)))
    return f"servo -> {deg}"


# ----------------------------------------------------------------------------- VLM on the live frame
def locate(cat):
    from PIL import Image, ImageDraw
    with LOCK:
        rgb = None if S["rgb"] is None else S["rgb"].copy()
    if rgb is None:
        return {"error": "no camera frame (camera node running? ROS_DOMAIN_ID?)"}
    im = Image.fromarray(rgb)
    small = im.copy()
    small.thumbnail((640, 640))
    b = io.BytesIO()
    small.save(b, format="JPEG", quality=85)
    t0 = time.time()
    v = vlm("/locate", {"image_jpg_b64": base64.b64encode(b.getvalue()).decode(), "category": cat})
    sc = im.width / small.width
    boxes = [[c * sc for c in bb] for bb in (v.get("boxes") or [])]
    checks = []
    for bb, b0 in zip(boxes, v.get("boxes") or []):
        w, h = b0[2] - b0[0], b0[3] - b0[1]
        cr = small.crop((int(max(0, b0[0] - .15 * w)), int(max(0, b0[1] - .15 * h)),
                         int(min(small.width, b0[2] + .15 * w)), int(min(small.height, b0[3] + .15 * h))))
        bc = io.BytesIO()
        cr.save(bc, format="JPEG", quality=85)
        try:
            c2 = vlm("/classify", {"image_jpg_b64": base64.b64encode(bc.getvalue()).decode()})["category"]
        except Exception:  # noqa: BLE001
            c2 = "?"
        checks.append(c2)
    dr = ImageDraw.Draw(im)
    for bb, c2 in zip(boxes, checks):
        ok = c2 in (cat, "?") or {c2, cat} <= {"chair", "bench"}
        dr.rectangle(bb, outline=(0, 220, 0) if ok else (230, 0, 0), width=3)
        dr.text((bb[0] + 4, bb[1] + 4), f"{cat}? -> {c2}", fill=(255, 255, 0))
    S["locate_jpg"] = to_jpg(np.asarray(im), 85)
    return {"boxes": [[round(c) for c in bb] for bb in boxes], "classify": checks, "seconds": round(time.time() - t0, 2)}


# ----------------------------------------------------------------------------- pipeline run
def map_choices():
    from run_command import NAV_MAP, _HALL
    ch = {"hallway": _HALL}
    a10 = next((str(p) for p in (ROOT / "maps/map_A10_t2.yaml",
                                 Path("/home/binh/Downloads/skid_robot_v2/src/mapping/map/A10_t2/map_A10_t2.yaml")) if p.exists()), None)
    if a10:
        ch["map_A10_t2"] = a10
    for f in sorted((ROOT / "results/real/maps").glob("*/align.json")):   # maps aligned by real/align_new_map.py
        m = json.loads(f.read_text()).get("map")
        if m and not Path(m).exists():           # other machine: the deploy package keeps maps in 08_HSG_VLA/maps
            m = str(ROOT / "maps" / Path(m).name)
        if m and Path(m).exists():
            ch[f.parent.name] = m
    if "HSG_REAL_MAP" not in os.environ and DEFAULT_MAP in ch:
        return ch, DEFAULT_MAP
    cur = next((k for k, v in ch.items() if Path(v).name == Path(NAV_MAP).name), "hallway")
    return ch, cur


def start_run(text, policy, go, start, nav_map=None):
    if S["proc"] is not None and S["proc"].poll() is None:
        return "a run is already going"
    cmd = [sys.executable, "-u", str(HERE / "run_policy_real.py"), str(SCENE), text]
    if policy == "v2":
        cmd += ["--policy", "v2"]
    if go:
        cmd += ["--go"]
    else:
        cmd += ["--vlm", "", f"--start={start}"]
    before = set(RUNS.glob("*")) if RUNS.exists() else set()
    S["log"] = ["$ " + " ".join(cmd[1:]).replace(str(ROOT) + "/", "")]
    S["run_dir"] = None
    env = dict(os.environ)
    ch, _ = map_choices()
    if nav_map in ch:
        env["HSG_REAL_MAP"] = ch[nav_map]
        S["log"].append(f"(Nav2 map: {nav_map} = {ch[nav_map]})")
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                         start_new_session=True, env=env)
    S["proc"] = p

    def pump():
        for line in p.stdout:
            S["log"].append(line.rstrip())
            if S["run_dir"] is None and RUNS.exists():
                new = sorted(set(RUNS.glob("*")) - before)
                if new:
                    S["run_dir"] = new[-1]
        S["log"].append(f"[exit {p.wait()}]")
    threading.Thread(target=pump, daemon=True).start()
    return "started"


def stop_run():
    p = S["proc"]
    if p is None or p.poll() is not None:
        return "nothing running"
    os.killpg(p.pid, signal.SIGINT)          # run_policy_real stops; Nav2 cancels the goal when the client goes
    return "stop sent (Ctrl+C)"


def last_boxes():
    d = S["run_dir"]
    if d is None:
        return None
    fs = sorted(d.glob("boxes_*.jpg"), key=lambda f: f.stat().st_mtime)
    return fs[-1].read_bytes() if fs else None


# ----------------------------------------------------------------------------- page
PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>HSG-VLA robot</title><style>
body{font-family:sans-serif;margin:12px;background:#f4f4f4} .row{display:flex;gap:12px;flex-wrap:wrap}
.card{background:#fff;border-radius:8px;padding:10px;box-shadow:0 1px 3px #0002} img{width:100%;height:auto;border-radius:4px;min-height:60px;background:#ddd}
#log{font-family:monospace;font-size:12px;white-space:pre-wrap;height:360px;overflow:auto;background:#111;color:#ddd;padding:8px}
input[type=text]{width:420px} button{margin:2px;padding:6px 10px} .s{color:#555;font-size:13px}</style></head><body>
<h3>HSG-VLA robot <span class=s id=st></span></h3>
<div class=card>Instruction: <input type=text id=t value="Go to the table.">
 Policy: <select id=p><option value=backup>dự phòng (DAgger vòng 1)</option><option value=v2>v2 (scan 3 góc)</option></select>
 Bản đồ Nav2 đang chạy: <select id=mp>__MAPOPTS__</select>
 <label><input type=checkbox id=go> --go (robot chạy thật)</label>
 <span class=s>chạy khô từ</span> <input type=text id=start value="-4.4,9.46,-1.57" style="width:130px">
 <br><button onclick="run()">▶ Chạy</button><button onclick="post('/stop')">■ Dừng</button>
 <button onclick="parse()">Parse (VLM)</button> <span class=s id=parse></span></div>
<div class=row style="margin-top:10px">
 <div class=card style="flex:3;min-width:640px"><b>Camera Astra (trực tiếp)</b>
  <button onclick="post('/servo?deg=45')">servo 45</button><button onclick="post('/servo?deg=90')">90</button>
  <button onclick="post('/servo?deg=135')">135</button><br><img id=cam src="/frame.jpg">
  <br>VLM tìm: <input type=text id=cat value="table" style="width:120px"><button onclick="loc()">Locate trên ảnh này</button>
  <span class=s id=locr></span><br><img id=loc></div>
 <div class=card style="flex:2;min-width:480px"><b>Lần chạy</b> <span class=s id=rd></span>
  <div id=log></div><b>Khung bao VLM mới nhất của lần chạy</b> <span class=s>(xanh = giữ, đỏ = /classify loại)</span><br><img id=bx></div>
</div><script>
async function post(u,b){const r=await fetch(u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b||{})});
 const j=await r.json();document.getElementById('st').textContent=j.msg||'';return j}
function run(){const go=document.getElementById('go').checked;
 if(go&&!confirm('Robot sẽ chạy thật. Tiếp tục?'))return;
 post('/run',{text:t.value,policy:p.value,go:go,start:start.value,map:mp.value})}
async function parse(){document.getElementById('parse').textContent='...';const j=await post('/parse',{text:t.value});
 document.getElementById('parse').textContent=JSON.stringify(j.stages||j.msg)}
async function loc(){document.getElementById('locr').textContent='...';const j=await post('/locate',{cat:cat.value});
 document.getElementById('locr').textContent=JSON.stringify(j.res||j.msg);document.getElementById('loc').src='/locate.jpg?'+Date.now()}
setInterval(()=>{const c=document.getElementById('cam');const n=new Image();n.onload=()=>c.src=n.src;n.src='/frame.jpg?'+Date.now()},150);
setInterval(async()=>{const j=await (await fetch('/state')).json();const l=document.getElementById('log');
 const atEnd=l.scrollTop+l.clientHeight>=l.scrollHeight-5;l.textContent=j.log.join('\\n');if(atEnd)l.scrollTop=l.scrollHeight;
 document.getElementById('rd').textContent=j.run_dir||'';
 document.getElementById('st').textContent=(j.vlm?'VLM ok':'VLM chưa nối')+' · '+(j.cam?'camera ok':'chưa có ảnh camera')+(j.running?' · đang chạy':'');
 if(j.boxes)document.getElementById('bx').src='/boxes.jpg?'+j.boxes},1000);
</script></body></html>"""

BLANK = None


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, d):
        self._send(200, json.dumps(d, ensure_ascii=False).encode(), "application/json")

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/":
            ch, cur = map_choices()
            opts = "".join(f'<option value="{k}"{" selected" if k == cur else ""}>{k}</option>' for k in ch)
            return self._send(200, PAGE.replace("__MAPOPTS__", opts).encode(), "text/html; charset=utf-8")
        if path == "/frame.jpg":
            with LOCK:
                j = S["jpg"]
            return self._send(200, j or BLANK, "image/jpeg")
        if path == "/locate.jpg":
            return self._send(200, S["locate_jpg"] or BLANK, "image/jpeg")
        if path == "/boxes.jpg":
            return self._send(200, last_boxes() or BLANK, "image/jpeg")
        if path == "/state":
            b = None
            if S["run_dir"] is not None:
                fs = list(S["run_dir"].glob("boxes_*.jpg"))
                b = len(fs) or None
            return self._json(dict(log=S["log"][-400:], run_dir=str(S["run_dir"] or ""), vlm=S.get("vlm_ok", False),
                                   cam=time.time() - S["t"] < 2, running=S["proc"] is not None and S["proc"].poll() is None,
                                   boxes=b))
        self._send(404, b"{}", "application/json")

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        path, _, q = self.path.partition("?")
        try:
            if path == "/run":
                return self._json(dict(msg=start_run(body["text"], body.get("policy"), body.get("go"), body.get("start"), body.get("map"))))
            if path == "/stop":
                return self._json(dict(msg=stop_run()))
            if path == "/servo":
                return self._json(dict(msg=set_servo(float(q.split("=")[1]))))
            if path == "/parse":
                d = vlm("/parse", {"text": body["text"]})
                return self._json(dict(stages=d.get("stages"), msg="parse ok"))
            if path == "/locate":
                return self._json(dict(res=locate(body["cat"]), msg="locate done"))
        except Exception as e:  # noqa: BLE001
            return self._json(dict(msg=f"error: {e!r}"))
        self._send(404, b"{}", "application/json")


def main():
    global BLANK
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-ros", action="store_true")
    ap.add_argument("--no-tunnel", action="store_true")
    a = ap.parse_args()
    BLANK = to_jpg(np.full((120, 160, 3), 200, np.uint8))
    print(f"ROS_DOMAIN_ID={os.environ.get('ROS_DOMAIN_ID', '(unset = 0)')}")
    if not a.no_ros:
        threading.Thread(target=ros_thread, daemon=True).start()
    if not a.no_tunnel:
        print(ensure_tunnel())

    def watch():
        while True:
            S["vlm_ok"] = vlm_ok()
            time.sleep(5)
    threading.Thread(target=watch, daemon=True).start()
    srv = ThreadingHTTPServer(("0.0.0.0", a.port), H)
    print(f"GUI: http://localhost:{a.port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if S["tunnel"] is not None and S["tunnel"].poll() is None:
            os.killpg(S["tunnel"].pid, signal.SIGTERM)


if __name__ == "__main__":
    main()

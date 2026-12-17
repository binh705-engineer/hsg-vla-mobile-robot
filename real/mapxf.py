"""Hallway map (scene-graph frame, used inside the planner) <-> A10_t2 map (Nav2/AMCL frame when Nav2 runs on the
older A10 map). Piecewise rigid from real/align_a10.py: one transform for the main corridor + lobby, another for the
north branch (the two SLAM maps disagree by ~4 m there), blended over 2 m where the branch meets the corridor."""
import json
import math
from pathlib import Path

ALIGN = Path(__file__).resolve().parent.parent / "results/real/a10/align.json"
MAPS = Path(__file__).resolve().parent.parent / "results/real/maps"


def align_for(nav_map):
    """align.json written by real/align_new_map.py for this Nav2 map (by file name), or None (= hallway frame)."""
    f = MAPS / Path(nav_map).stem / "align.json"
    if f.exists():
        return f
    return ALIGN if Path(nav_map).name.startswith("map_A10") and ALIGN.exists() else None


class MapXF:
    def __init__(self, path=ALIGN):
        d = json.loads(Path(path).read_text())
        self.box = d["branch_box"]
        self.m = (d["main"]["tx"], d["main"]["ty"], d["main"]["yaw"])
        self.b = (d["branch"]["tx"], d["branch"]["ty"], d["branch"]["yaw"])

    def w(self, x, y):          # 0 = main transform, 1 = branch transform (hallway-map coordinates)
        x0, x1, y0, y1 = self.box
        if not (x0 - 1.0 < x < x1 + 1.0):
            return 0.0
        return min(1.0, max(0.0, (y - (y0 - 1.0)) / 2.0))

    def _T(self, w):
        tx = (1 - w) * self.m[0] + w * self.b[0]
        ty = (1 - w) * self.m[1] + w * self.b[1]
        return tx, ty, self.m[2] + w * math.remainder(self.b[2] - self.m[2], math.tau)

    def h2a(self, x, y, yaw=0.0):
        tx, ty, th = self._T(self.w(x, y))
        c, s = math.cos(th), math.sin(th)
        return tx + c * x - s * y, ty + s * x + c * y, yaw + th

    def _inv(self, x, y, w):
        tx, ty, th = self._T(w)
        c, s = math.cos(th), math.sin(th)
        dx, dy = x - tx, y - ty
        return c * dx + s * dy, -s * dx + c * dy, th

    def a2h(self, x, y, yaw=0.0):
        # the blend weight depends on the hallway position being solved for: find w with w(inv_w(p)) == w
        hx, hy, th = self._inv(x, y, 1.0)
        if self.w(hx, hy) >= 1.0:
            return hx, hy, yaw - th
        hx, hy, th = self._inv(x, y, 0.0)
        if self.w(hx, hy) <= 0.0:
            return hx, hy, yaw - th
        lo, hi = 0.0, 1.0
        for _ in range(30):
            mid = (lo + hi) / 2
            hx, hy, th = self._inv(x, y, mid)
            if self.w(hx, hy) > mid:
                lo = mid
            else:
                hi = mid
        return hx, hy, yaw - th

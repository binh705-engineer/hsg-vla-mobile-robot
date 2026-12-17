"""Probabilistic scene graph: per-object label beliefs from individual views, and grounding with uncertainty.

Sensor (hsgvla/view_model.json, fitted from Gazebo frames by scripts/fit_view_model.py): one look at an object in
the camera FOV and range gives a box with P = p_detect(dist) * detect_mult[category]; the box label is drawn from
det_confusion[true category]. A VLM look at a crop (VERIFY) draws from vlm_confusion. Colour per detected view from
color_confusion. Positions carry a fixed Gaussian error (pos_sigma), drawn once per object.

Belief per object: posterior over categories, P(c | labels) ~ prior(c) * prod_i C[c][label_i] (naive Bayes over views,
floor EPS for label pairs never seen in fitting). Objects never detected are not in the graph.

Grounding with uncertainty: sample hard scene graphs from the beliefs, run the rule geometry (baselines.ground_stages)
on each, and read off the answer distribution. p_top1 / margin / entropy are the uncertainty signals (paper RQ1).
"""
from __future__ import annotations

import copy
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from . import baselines as B
from .ontology import CATEGORIES, COLORS
from .scene import Scene

EPS = 0.01
VM_PATH = Path(__file__).with_name("view_model.json")
CATS = [c for c in CATEGORIES if c != "door"]


def load_vm(path: Path = VM_PATH) -> dict:
    return json.loads(path.read_text())


def _row(m: dict, t: str, labels) -> dict:
    r = m.get(t, {})
    return {l: r.get(l, EPS) for l in labels}


@dataclass
class ObjBelief:
    labels: list = field(default_factory=list)        # detector labels, one per detected view
    vlm: list = field(default_factory=list)           # VLM labels from VERIFY looks
    colors: list = field(default_factory=list)
    views: int = 0                                    # looks with the object in FOV and range (detected or not)
    misses: int = 0                                   # task-time looks at its BELIEVED place that did not see it


class SensorModel:
    def __init__(self, vm: dict | None = None, prior: dict | None = None, pos_sigma: float = 0.144):
        self.vm = vm or load_vm()
        self.prior = prior or {c: 1.0 / len(CATS) for c in CATS}
        self.pos_sigma = pos_sigma
        self.half_fov = math.radians(self.vm["fov_half_deg"])

    # ---------------------------------------------------------------- sensing
    def p_detect(self, o, dist: float) -> float:
        bins = self.vm["dist_bins"]
        k = min(len(bins) - 2, sum(dist >= e for e in bins[1:-1]))
        return min(0.98, self.vm["p_detect"][k] * self.vm["detect_mult"].get(o.category, 1.0))

    def in_view(self, o, x: float, y: float, heading: float) -> float | None:
        dx, dy = o.x - x, o.y - y
        d = math.hypot(dx, dy)
        if d > self.vm["max_range"] or d < 0.3:
            return None
        da = (math.atan2(dy, dx) - heading + math.pi) % (2 * math.pi) - math.pi
        return d if abs(da) <= self.half_fov else None

    @staticmethod
    def _draw(dist: dict, rng) -> str:
        r, acc = rng.random() * sum(dist.values()), 0.0
        for k, p in dist.items():
            acc += p
            if r < acc:
                return k
        return k

    def look(self, scene: Scene, bel: dict, x: float, y: float, heading: float, rng) -> list[str]:
        """One camera frame from (x, y) looking along heading. Updates bel in place; returns ids detected."""
        got = []
        for o in scene.objects:
            if o.category == "door":
                continue
            d = self.in_view(o, x, y, heading)
            if d is None:
                continue
            b = bel.setdefault(o.id, ObjBelief())
            b.views += 1
            if rng.random() < self.p_detect(o, d):
                b.labels.append(self._draw(self.vm["det_confusion"].get(o.category, {o.category: 1.0}), rng))
                if o.color:
                    b.colors.append(self._draw(self.vm["color_confusion"].get(o.color, {o.color: 1.0}), rng))
                got.append(o.id)
        return got

    def verify(self, o, bel: dict, rng) -> str:
        lab = self._draw(self.vm["vlm_confusion"].get(o.category, {o.category: 1.0}), rng)
        bel.setdefault(o.id, ObjBelief()).vlm.append(lab)
        return lab

    # ---------------------------------------------------------------- inference
    def posterior(self, b: ObjBelief) -> dict:
        lp = {c: math.log(self.prior.get(c, EPS)) for c in CATS}
        for l in b.labels:
            for c in CATS:
                lp[c] += math.log(self.vm["det_confusion"].get(c, {}).get(l, EPS))
        for l in b.vlm:
            for c in CATS:
                lp[c] += math.log(self.vm["vlm_confusion"].get(c, {}).get(l, EPS))
        m = max(lp.values())
        z = sum(math.exp(v - m) for v in lp.values())
        return {c: math.exp(v - m) / z for c, v in lp.items()}

    def color_posterior(self, b: ObjBelief) -> dict | None:
        if not b.colors:
            return None
        lp = {c: 0.0 for c in COLORS}
        for l in b.colors:
            for c in COLORS:
                lp[c] += math.log(self.vm["color_confusion"].get(c, {}).get(l, EPS))
        m = max(lp.values())
        z = sum(math.exp(v - m) for v in lp.values())
        return {c: math.exp(v - m) / z for c, v in lp.items()}


P_MOVED_PRIOR = float(__import__("os").environ.get("HSG_PMOVED", 0.10))     # prior that a mapped object has moved by task time (a design constant, not the test rate)
P_DET_NEAR = float(__import__("os").environ.get("HSG_PDET", 0.60))        # per-look detection probability within 5 m (view_model.json)


def p_moved(misses: int) -> float:
    if not misses:
        return 0.0
    a = P_MOVED_PRIOR
    b = (1 - P_MOVED_PRIOR) * (1 - P_DET_NEAR) ** misses
    return a / (a + b)


def positions(scene: Scene, sigma: float, seed: int) -> dict:
    rng = random.Random(seed)
    return {o.id: (o.x + rng.gauss(0, sigma), o.y + rng.gauss(0, sigma)) for o in scene.objects}


def hard_scene(scene: Scene, bel: dict, sm: SensorModel, pos: dict, rng=None) -> Scene:
    """MAP scene graph (rng None) or one sample from the beliefs. Doors are landmarks: always present, exact."""
    objs = []
    for o in scene.objects:
        if o.category == "door" or o.category not in CATS:   # doors, and real-building categories the sensor
            objs.append(o)                                     # model does not know (elevator): exact landmarks
            continue
        b = bel.get(o.id)
        if not b or not (b.labels or b.vlm):
            continue
        # negative evidence: looked at where it should be and did not see it -> probably moved (stale map)
        p_gone = p_moved(b.misses)
        if (rng is None and p_gone > 0.5) or (rng is not None and rng.random() < p_gone):
            continue
        post = sm.posterior(b)
        p = copy.copy(o)
        p.category = max(post, key=post.get) if rng is None else SensorModel._draw(post, rng)
        cp = sm.color_posterior(b)
        if cp is not None:
            p.color = max(cp, key=cp.get) if rng is None else SensorModel._draw(cp, rng)
        p.x, p.y = pos[o.id]
        objs.append(p)
    return Scene(scene.layout_id, scene.split, objs, scene.rooms, dict(scene.meta, perceived=True))


def ground_dist(inst: dict, scene: Scene, bel: dict, sm: SensorModel, pos: dict, stages, n: int = 48, seed: int = 0):
    """Answer distribution over whole sequences (tuples of ids) from n sampled scene graphs + the MAP answer."""
    rng = random.Random(seed)
    cnt = Counter()
    for _ in range(n):
        cnt[tuple(B.ground_stages(inst, hard_scene(scene, bel, sm, pos, rng), stages))] += 1
    mapa = tuple(B.ground_stages(inst, hard_scene(scene, bel, sm, pos, None), stages))
    return cnt, mapa


def uncertainty(cnt: Counter, mapa: tuple) -> dict:
    n = sum(cnt.values())
    top = cnt.most_common(2)
    p1 = top[0][1] / n
    p2 = top[1][1] / n if len(top) > 1 else 0.0
    ent = -sum((k / n) * math.log(k / n) for k in cnt.values())
    return dict(p_top1=p1, margin=p1 - p2, entropy=ent, p_map=cnt.get(mapa, 0) / n, n_answers=len(cnt))


def jitter_vm(vm: dict, rng, det=(0.8, 1.15), conf=(0.5, 2.0), vlm_conf=(0.5, 2.5), mult=(0.8, 1.2)) -> dict:
    """Domain randomisation of the measured view model (for training data only): detection rates, per-category
    multipliers and the off-diagonal (confusion) mass of every confusion table are rescaled at random, so a policy
    trained on it does not over-fit one noise level."""
    import copy as _c
    v = _c.deepcopy(vm)
    s = rng.uniform(*det)
    v["p_detect"] = [min(0.97, p * s) for p in v["p_detect"]]
    v["detect_mult"] = {k: m * rng.uniform(*mult) for k, m in v["detect_mult"].items()}
    for key, rngs in (("det_confusion", conf), ("vlm_confusion", vlm_conf), ("color_confusion", conf)):
        tab = v.get(key) or {}
        for t, row in tab.items():
            off = {k: p for k, p in row.items() if k != t}
            tot = sum(off.values())
            f = rng.uniform(*rngs)
            new_tot = min(0.8, tot * f) if tot > 0 else rng.uniform(0, 0.05 * f)
            if tot > 0:
                off = {k: p * new_tot / tot for k, p in off.items()}
            elif new_tot > 0:
                others = [k for k in CATS if k != t] if key != "color_confusion" else []
                if others:
                    off = {others[rng.randrange(len(others))]: new_tot}
                else:
                    new_tot = 0.0
            row2 = dict(off)
            row2[t] = 1.0 - sum(off.values())
            tab[t] = row2
    return v

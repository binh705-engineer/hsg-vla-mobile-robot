"""Baselines the new system must beat (design doc 5.3), offline: input = instruction text, robot start pose and
the object list with categories/colours/positions (perfect perception). Output = one entity per stage.

The keyword parser only knows the words of the *seen* templates (nouns 1-2 of each category, seen relation words,
seen connectors), i.e. what a rule written while looking at training data would know.
"""
from __future__ import annotations

import math
import random
import re
from collections import Counter

from . import geometry as G
from .instructions import TEMPLATES
from .ontology import CATEGORIES, COLORS
from .scene import Scene

# ----------------------------------------------------------------------------- keyword parser
_CAT_WORDS = sorted(((w, cat) for cat, (_, en, vi) in CATEGORIES.items() for w in (*en[:2], *vi[:2])),
                    key=lambda t: -len(t[0]))
_COLOR_WORDS = sorted(((w, c) for c, (en, vi) in COLORS.items() for w in (en, vi)), key=lambda t: -len(t[0]))
_REL_WORDS = {"left_of": ["to the left of", "bên trái"], "right_of": ["to the right of", "bên phải"],
              "far": ["far from", "xa"], "near": ["near", "next to", "gần", "cạnh"]}
_SEEN_SPLITS = sorted({s.strip(" ,;") for lang in TEMPLATES for s in
                       TEMPLATES[lang]["seen"]["then"] + TEMPLATES[lang]["seen"]["finally"]} - {""}, key=len, reverse=True)


def _find_all(text: str, words):
    """Non-overlapping matches, longest words first. Returns [(start, end, value)] sorted by start."""
    taken = [False] * len(text)
    out = []
    for w, val in words:
        for m in re.finditer(r"(?<!\w)" + re.escape(w) + r"(?!\w)", text):
            if not any(taken[m.start():m.end()]):
                out.append((m.start(), m.end(), val))
                for i in range(m.start(), m.end()):
                    taken[i] = True
    return sorted(out)


def parse(text: str) -> list[dict]:
    t = text.lower()
    pattern = "|".join(re.escape(s) for s in _SEEN_SPLITS)
    chunks = [c for c in re.split(pattern, t) if c.strip(" ,;.")]
    stages = []
    for ch in chunks:
        room_go = re.search(r"(?:room|phòng)\s+(\d+)", ch)
        cats = _find_all(ch, _CAT_WORDS)
        cols = _find_all(ch, _COLOR_WORDS)
        hits = [(m.start(), rtype) for rtype, words in _REL_WORDS.items() for w in words
                for m in re.finditer(r"(?<!\w)" + re.escape(w.strip()) + r"(?!\w)", ch)]
        rel = (min(hits)[1], min(hits)[0]) if hits else None
        if rel is None and room_go and cats:
            rel = ("near_room", room_go.start() - 1)      # "by room 105"
        if not cats and room_go:
            stages.append({"kind": "room", "room": room_go.group(1)})
            continue
        if not cats:
            stages.append({"kind": "object", "category": None, "color": None, "relation": None})
            continue
        target = cats[0]
        tcol = next((c for s, e, c in cols if (rel is None or s < rel[1])), None)
        st = {"kind": "object", "category": target[2], "color": tcol, "relation": None}
        if rel is not None:
            if room_go and room_go.start() > rel[1]:
                st["relation"] = {"type": "near_room", "room": room_go.group(1)}
            else:
                after = [c for c in cats if c[0] > rel[1]]
                if after:
                    lcol = next((c for s, e, c in cols if s > rel[1]), None)
                    st["relation"] = {"type": rel[0], "landmark": {"category": after[0][2], "color": lcol}}
        stages.append(st)
    return stages or [{"kind": "object", "category": None, "color": None, "relation": None}]


# ----------------------------------------------------------------------------- helpers
def _cands(scene: Scene, st: dict):
    if st.get("kind") == "room":
        r = scene.room(st["room"])
        return [o for o in scene.objects if r and o.id == r.door_entity] or [o for o in scene.objects if o.category == "door"]
    c = [o for o in scene.objects if st.get("category") is None or o.category == st["category"]]
    if st.get("color"):
        c = [o for o in c if o.color == st["color"]] or c
    return c or list(scene.objects)


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _run_stages(inst: dict, scene: Scene, choose, stages: list[dict] | None = None) -> list[str]:
    """choose(stage, candidates, here_pose) -> Obj. The robot moves to each chosen object in turn.
    stages: an already parsed program (e.g. from the VLM); default = the keyword parser."""
    stages = parse(inst["text"]) if stages is None else stages
    pose = tuple(inst["start"])
    out = []
    for st in stages:
        o = choose(st, _cands(scene, st), pose)
        out.append(o.id)
        pose = (o.x, o.y, math.atan2(o.y - pose[1], o.x - pose[0]))
    return out


# ----------------------------------------------------------------------------- baselines
def b_random_all(inst, scene, rng: random.Random, **_):
    n = len(inst["answers"])
    return [rng.choice(scene.objects).id for _ in range(n)]


def b_random_category(inst, scene, rng: random.Random, **_):
    return _run_stages(inst, scene, lambda st, c, pose: rng.choice(c))


def b_nearest_category(inst, scene, rng=None, **_):
    return _run_stages(inst, scene, lambda st, c, pose: min(c, key=lambda o: _dist(o.xy, pose)))


def _landmarks(scene, rel):
    lm = rel.get("landmark") or {}
    out = [o for o in scene.objects if o.category == lm.get("category")]
    if lm.get("color"):
        out = [o for o in out if o.color == lm["color"]] or out
    return out


def ground_stages(inst, scene, stages):
    """Geometry grounding of a given program with the rule's choices (nearest / landmark gap / room door)."""
    return b_rule_ordinal(inst, scene, stages=stages)


def b_rule_ordinal(inst, scene, rng=None, stages=None, **_):
    """Keyword rule as in R2: near/far = closest/farthest to the nearest landmark instance;
    left/right = leftmost/rightmost candidate in the robot's view (ignores the landmark: the ordinal shortcut)."""
    def choose(st, c, pose):
        rel = st.get("relation")
        if not rel:
            return min(c, key=lambda o: _dist(o.xy, pose))
        if rel["type"] == "near_room":
            r = scene.room(rel["room"])
            return min(c, key=lambda o: _dist(o.xy, r.door_xy)) if r else c[0]
        if rel["type"] in ("left_of", "right_of"):
            key = lambda o: G.bearing(o.xy, pose)
            return max(c, key=key) if rel["type"] == "left_of" else min(c, key=key)
        lms = _landmarks(scene, rel)
        if not lms:
            return c[0]
        gap = lambda o: min(G.rect_gap(o.footprint(), l.footprint()) for l in lms if l.id != o.id) \
            if any(l.id != o.id for l in lms) else 1e9
        return min(c, key=gap) if rel["type"] == "near" else max(c, key=gap)
    return _run_stages(inst, scene, choose, stages)


def b_rule_bearing_2d(inst, scene, rng=None, **_):
    """Image-plane proxy (R2's horizontal_bbox oracle): relations judged by horizontal angle only, no depth.
    near = smallest bearing difference to a landmark, far = largest; left/right = bearing sign vs landmark."""
    def choose(st, c, pose):
        rel = st.get("relation")
        if not rel or rel["type"] == "near_room":
            return b_rule_ordinal_choose(st, c, pose, scene)
        lms = _landmarks(scene, rel)
        if not lms:
            return c[0]
        bl = [G.bearing(l.xy, pose) for l in lms]
        db = lambda o: min(abs(G.wrap(G.bearing(o.xy, pose) - b)) for b in bl)
        if rel["type"] == "near":
            return min(c, key=db)
        if rel["type"] == "far":
            return max(c, key=db)
        ref = min(bl, key=abs)
        side = (lambda o: G.wrap(G.bearing(o.xy, pose) - ref)) if rel["type"] == "left_of" else \
            (lambda o: G.wrap(ref - G.bearing(o.xy, pose)))
        pos = [o for o in c if side(o) > 0]
        return min(pos, key=side) if pos else max(c, key=side)
    return _run_stages(inst, scene, choose)


def b_rule_ordinal_choose(st, c, pose, scene):
    rel = st.get("relation")
    if rel and rel["type"] == "near_room":
        r = scene.room(rel["room"])
        return min(c, key=lambda o: _dist(o.xy, r.door_xy)) if r else c[0]
    return min(c, key=lambda o: _dist(o.xy, pose))


class UUIDBias:
    """Static per-entity bias fitted on the train split (R1 E14A): how often each entity name was a correct answer.
    'pure' ignores the instruction entirely; 'category' first restricts to the parsed category."""

    def __init__(self, train_instructions):
        self.count = Counter(i for inst in train_instructions for ans in inst["answers"] for i in ans)

    def pure(self, inst, scene, rng=None, **_):
        best = max(scene.objects, key=lambda o: (self.count[o.id], o.id))
        return [best.id] * len(inst["answers"])

    def category(self, inst, scene, rng=None, **_):
        return _run_stages(inst, scene, lambda st, c, pose: max(c, key=lambda o: (self.count[o.id], o.id)))


def _tokens(s: str) -> Counter:
    return Counter(re.findall(r"\w+", s.lower()))


def b_caption_lexical(inst, scene, rng=None, **_):
    """Stand-in for the MobileCLIP cosine prior of U59: bag-of-words cosine between the instruction and a caption
    per object ("a red chair" / "ghế đơn màu đỏ"). Pure retrieval: whole text, no parsing, no geometry.
    The real MobileCLIP run needs the model and is listed as pending in the report."""
    q = _tokens(inst["text"])
    def cos(o):
        en = f"{COLORS[o.color][0] if o.color else ''} {' '.join(CATEGORIES[o.category][1][:2])}"
        vi = f"{' '.join(CATEGORIES[o.category][2][:2])} {COLORS[o.color][1] if o.color else ''}"
        cap = _tokens(en + " " + vi)
        num = sum(q[w] * cap[w] for w in q)
        den = math.sqrt(sum(v * v for v in q.values()) * sum(v * v for v in cap.values())) or 1
        return num / den
    best = max(scene.objects, key=lambda o: (cos(o), o.id))
    return [best.id] * len(inst["answers"])


def b_oracle(inst, scene, rng=None, **_):
    return [sorted(a)[0] for a in inst["answers"]]


def b_reference_solver(inst, scene, rng=None, **_):
    """Gold program + geometry: re-derives the answers. Must score 100%; it checks the labels, it is not a baseline."""
    from .instructions import stage_answer
    out = []
    for st in inst["program"]:
        ans, _ = stage_answer(st, scene, tuple(inst["start"]))
        out.append(sorted(ans)[0] if ans else "")
    return out

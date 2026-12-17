"""Instruction generation from a ground-truth scene (design doc 5.1). Answers come from geometry, never by hand.

A program is a list of stages; each stage is either
  {"kind": "object", "category", "color", "relation"} with relation None or
      {"type": near|far|left_of|right_of, "landmark": {"category", "color"}} or {"type": "near_room", "room": "105"}
  {"kind": "room", "room": "105"}                        (go to a room: the answer is its door)
Levels: 1 category, 2 attribute, 3 relation (object or room landmark), 4 sequence of 2-3 stages, 5 go-to-room.

Two template pools per language: "seen" (train/val/most tests) and "heldout" (only the new-phrasing split).
Held-out pools also use the third synonym of each noun, which seen text never uses.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from . import relations as R
from .ontology import CATEGORIES, FIXED_CATEGORIES, color_word, noun
from .scene import Obj, Scene

# categories that can be targets or landmarks (doors via rooms or colour; notice boards only as landmarks)
TARGET_CATS = ["chair", "table", "bench", "cabinet", "plant", "shelf", "trash_bin", "recycle_bin", "door"]
LANDMARK_CATS = TARGET_CATS + ["notice_board"]
RELATIONS = ["near", "far", "left_of", "right_of", "near_room"]


# ----------------------------------------------------------------------------- answers
def stage_answer(stage: dict, scene: Scene, pose) -> tuple[list[str] | None, dict]:
    """Ids satisfying the stage, or None when any candidate is ambiguous. Also returns diagnostics."""
    if stage["kind"] == "room":
        r = scene.room(stage["room"])
        return ([r.door_entity] if r else None), {"candidates": len(scene.rooms)}
    cands = [o for o in scene.objects if o.category == stage["category"]]
    if stage.get("color"):
        cands_c = [o for o in cands if o.color == stage["color"]]
    else:
        cands_c = cands
    rel = stage.get("relation")
    if rel is None:
        return [o.id for o in cands_c], {"category_count": len(cands), "after_color": len(cands_c)}
    out = []
    for o in cands_c:
        v = _relation_value(o, rel, scene, pose)
        if v is None:
            return None, {}
        if v:
            out.append(o.id)
    return out, {"category_count": len(cands), "after_color": len(cands_c)}


def _relation_value(o: Obj, rel: dict, scene: Scene, pose) -> bool | None:
    t = rel["type"]
    if t == "near_room":
        room = scene.room(rel["room"])
        return R.near_room(o, room) if room else False
    lms = [l for l in scene.objects if l.category == rel["landmark"]["category"] and l.id != o.id
           and (rel["landmark"].get("color") is None or l.color == rel["landmark"]["color"])]
    if not lms:
        return False
    if t == "near":
        return R.any_of(R.near(o, l) for l in lms)
    if t == "far":
        # "far from the X": far from every X (existential 'near' negated)
        vals = [R.far(o, l) for l in lms]
        if all(v is True for v in vals):
            return True
        if any(v is False for v in vals):
            return False
        return None
    if t in ("left_of", "right_of"):
        return R.any_of(R.side(o, l, pose, t.split("_")[0]) for l in lms)
    raise ValueError(t)


# ----------------------------------------------------------------------------- shortcut tags
def shortcut_tags(program, answers, scene: Scene, pose) -> dict:
    """For relation stages: does the closest candidate (from the start pose) already answer it, and for
    left/right stages does the leftmost/rightmost candidate in view answer it? 'defeats_*' = the shortcut fails."""
    import math
    from . import geometry as G
    tags = {"relation_stages": 0, "defeats_nearest": 0, "lr_stages": 0, "defeats_ordinal": 0}
    for st, ans in zip(program, answers):
        if st["kind"] != "object" or not st.get("relation"):
            continue
        tags["relation_stages"] += 1
        cands = [o for o in scene.objects if o.category == st["category"]
                 and (not st.get("color") or o.color == st["color"])]
        near = min(cands, key=lambda o: math.hypot(o.x - pose[0], o.y - pose[1]))
        tags["defeats_nearest"] += near.id not in ans
        if st["relation"]["type"] in ("left_of", "right_of"):
            tags["lr_stages"] += 1
            key = lambda o: G.bearing(o.xy, pose)
            pick = max(cands, key=key) if st["relation"]["type"] == "left_of" else min(cands, key=key)
            tags["defeats_ordinal"] += pick.id not in ans
    return tags


# ----------------------------------------------------------------------------- text
TEMPLATES = {
    "en": {
        "seen": {
            "go": ["Go to {np}.", "Navigate to {np}.", "Move to {np}."],
            "room": ["Go to room {n}.", "Navigate to room {n}."],
            "then": [", then ", "; after that, "],
            "finally": [", and finally "],
            "near": ["near {l}", "next to {l}"], "far": ["far from {l}"],
            "left_of": ["to the left of {l}"], "right_of": ["to the right of {l}"],
            "near_room": ["near room {n}", "by room {n}"],
            "color": ["{det} {c} {noun}"],
        },
        "heldout": {
            "go": ["Head over to {np}.", "Can you take me to {np}?", "I need you at {np}."],
            "room": ["Take me to room {n}.", "Find room {n}."],
            "then": [" and afterwards ", ", and once there, continue to "],
            "finally": [" and lastly "],
            "near": ["close to {l}", "right by {l}"], "far": ["a long way from {l}"],
            "left_of": ["on the left-hand side of {l}"], "right_of": ["on the right-hand side of {l}"],
            "near_room": ["close to room {n}", "outside room {n}"],
            "color": ["{det} {noun} that is {c}"],
        },
    },
    "vi": {
        "seen": {
            "go": ["Đi đến {np}.", "Hãy đi tới {np}.", "Di chuyển đến {np}."],
            "room": ["Đi đến phòng {n}.", "Hãy tới phòng {n}."],
            "then": [", sau đó ", " rồi "],
            "finally": [", cuối cùng "],
            "near": ["gần {l}", "cạnh {l}"], "far": ["xa {l}"],
            "left_of": ["bên trái {l}"], "right_of": ["bên phải {l}"],
            "near_room": ["gần phòng {n}", "cạnh phòng {n}"],
            "color": ["{noun} màu {c}"],
        },
        "heldout": {
            "go": ["Bạn qua chỗ {np} nhé.", "Dẫn tôi tới {np}.", "Tìm giúp tôi {np}."],
            "room": ["Dẫn tôi tới phòng {n}.", "Tìm phòng {n}."],
            "then": [", xong rồi ", ", tiếp theo là "],
            "finally": [", sau cùng là "],
            "near": ["sát bên {l}", "ở gần {l}"], "far": ["cách xa {l}"],
            "left_of": ["phía tay trái của {l}"], "right_of": ["phía tay phải của {l}"],
            "near_room": ["ngay trước phòng {n}", "ở gần phòng {n}"],
            "color": ["{noun} {c}"],
        },
    },
}


def _np(cat: str, color: str | None, lang: str, pool: str, definite: bool, rng: random.Random) -> str:
    k = 2 if pool == "heldout" else rng.randrange(2)
    n = noun(cat, lang, k)
    if lang == "en":
        first = color_word(color, "en") if color else n
        det = "the" if definite else ("an" if first[0] in "aeiou" else "a")
        if color:
            return rng.choice(TEMPLATES[lang][pool]["color"]).format(det=det, c=color_word(color, lang), noun=n)
        return f"{det} {n}"
    if color:
        return rng.choice(TEMPLATES[lang][pool]["color"]).format(noun=n, c=color_word(color, lang))
    return n


def _stage_text(stage: dict, lang: str, pool: str, definite: bool, rng: random.Random) -> tuple[str, str]:
    """Returns (kind, phrase): kind 'room' or 'np'."""
    T = TEMPLATES[lang][pool]
    if stage["kind"] == "room":
        return "room", stage["room"]
    np_ = _np(stage["category"], stage.get("color"), lang, pool, definite, rng)
    rel = stage.get("relation")
    if rel is None:
        return "np", np_
    if rel["type"] == "near_room":
        return "np", f"{np_} " + rng.choice(T["near_room"]).format(n=rel["room"])
    lm = rel["landmark"]
    lnp = _np(lm["category"], lm.get("color"), lang, pool, False, rng)
    return "np", f"{np_} " + rng.choice(T[rel["type"]]).format(l=lnp)


def render(program: list[dict], answers: list[list[str]], lang: str, pool: str, rng: random.Random) -> str:
    T = TEMPLATES[lang][pool]
    parts = []
    for i, (st, ans) in enumerate(zip(program, answers)):
        kind, phrase = _stage_text(st, lang, pool, definite=len(ans) == 1, rng=rng)
        tmpl = rng.choice(T["room"] if kind == "room" else T["go"])
        s = tmpl.format(np=phrase, n=phrase)
        if i > 0:
            # drop sentence-final punctuation of the previous part and lowercase the new verb
            parts[-1] = parts[-1].rstrip(".?")
            s = s[0].lower() + s[1:]
            joiner = rng.choice(T["finally"] if (i == len(program) - 1 and i >= 2) else T["then"])
            parts.append(joiner + s)
        else:
            parts.append(s)
    return "".join(parts)


# ----------------------------------------------------------------------------- sampling programs
@dataclass
class GenConfig:
    level_weights: dict = field(default_factory=lambda: {1: 0.15, 2: 0.15, 3: 0.40, 4: 0.15, 5: 0.15})
    langs: tuple[str, ...] = ("en", "vi")
    pool: str = "seen"
    heldout_combos: tuple = (("chair", "red"), ("door", "brown"))
    combos_mode: str = "exclude"          # exclude | require | ignore
    target_region: str | None = None      # keep only instructions whose answers all lie in this region
    relations: tuple[str, ...] = tuple(RELATIONS)
    keep_easy: float = 0.35               # acceptance prob. for relation items a shortcut already solves


def _uses_combo(program, combos) -> bool:
    for st in program:
        if st["kind"] != "object":
            continue
        if (st["category"], st.get("color")) in combos:
            return True
        rel = st.get("relation")
        if rel and "landmark" in rel and (rel["landmark"]["category"], rel["landmark"].get("color")) in combos:
            return True
    return False


def _random_object_stage(scene: Scene, level: int, rng: random.Random, relations=tuple(RELATIONS)) -> dict:
    present = sorted({o.category for o in scene.objects})
    tcats = [c for c in TARGET_CATS if c in present]
    cat = rng.choice(tcats)
    stage = {"kind": "object", "category": cat, "color": None, "relation": None}
    colors = sorted({o.color for o in scene.objects if o.category == cat and o.color})
    if level == 2:
        if len(colors) >= 2:
            stage["color"] = rng.choice(colors)
        return stage
    if level == 3:
        if colors and rng.random() < 0.3:
            stage["color"] = rng.choice(colors)
        t = rng.choice(relations)
        if t == "near_room":
            if not scene.rooms:
                t = "near"
            else:
                stage["relation"] = {"type": "near_room", "room": rng.choice(scene.rooms).number}
                return stage
        lcats = [c for c in LANDMARK_CATS if c in present and c != cat]
        lc = rng.choice(lcats)
        lcol = sorted({o.color for o in scene.objects if o.category == lc and o.color})
        stage["relation"] = {"type": t, "landmark": {"category": lc,
                                                     "color": rng.choice(lcol) if lcol and rng.random() < 0.3 else None}}
    return stage


def sample_program(scene: Scene, level: int, rng: random.Random, relations=tuple(RELATIONS)) -> list[dict]:
    if level == 5:
        return [{"kind": "room", "room": rng.choice(scene.rooms).number}]
    if level == 4:
        n = rng.choice((2, 2, 3))
        out = []
        for _ in range(n):
            lv = rng.choice((1, 2, 3, 3, 5))
            out += sample_program(scene, lv, rng, relations)
        return out
    return [_random_object_stage(scene, level, rng, relations)]


def valid(program, answers, diags, level) -> bool:
    for st, ans, dg in zip(program, answers, diags):
        if ans is None or len(ans) == 0:
            return False
        if st["kind"] == "room":
            continue
        if st.get("color") and dg["after_color"] >= dg["category_count"]:
            return False                      # colour must narrow the set
        if st.get("relation") and len(ans) >= dg["after_color"]:
            return False                      # relation must narrow the set
    if level == 2 and not program[0].get("color"):
        return False
    if level == 3 and not program[0].get("relation"):
        return False
    # consecutive stages must not be the same object set (would make 'then' trivial)
    for a, b in zip(answers, answers[1:]):
        if set(a) == set(b):
            return False
    return True


def generate(scene: Scene, starts, n: int, cfg: GenConfig, rng: random.Random, region_of=None) -> list[dict]:
    quota = {k: max(1, round(n * w)) for k, w in cfg.level_weights.items()}
    while sum(quota.values()) > n:
        quota[max(quota, key=quota.get)] -= 1
    out, seen_keys, tries = [], set(), 0
    by_id = scene.by_id()
    filled = {k: 0 for k in quota}
    while len(out) < n and tries < n * 400:
        tries += 1
        open_levels = [k for k in quota if filled[k] < quota[k]]
        if not open_levels:
            break
        level = rng.choice(open_levels)
        si = rng.randrange(len(starts))
        pose = starts[si]
        prog = sample_program(scene, level, rng, cfg.relations)
        res = [stage_answer(st, scene, pose) for st in prog]
        answers, diags = [r[0] for r in res], [r[1] for r in res]
        if not valid(prog, answers, diags, level):
            continue
        uses = _uses_combo(prog, set(cfg.heldout_combos))
        if (cfg.combos_mode == "exclude" and uses) or (cfg.combos_mode == "require" and not uses):
            continue
        if cfg.target_region and region_of is not None:
            if not all(region_of(by_id[i].x, by_id[i].y) == cfg.target_region for a in answers for i in a):
                continue
        tags = shortcut_tags(prog, answers, scene, pose)
        # keep shortcut-solvable relation items with lower probability, so roughly half of them defeat each shortcut
        if tags["relation_stages"] and not tags["defeats_nearest"] and rng.random() > cfg.keep_easy:
            continue
        if tags["lr_stages"] and not tags["defeats_ordinal"] and rng.random() > cfg.keep_easy:
            continue
        key = (str(prog), si)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        lang = rng.choice(cfg.langs)
        text = render(prog, answers, lang, cfg.pool, rng)
        filled[level] += 1
        out.append(dict(layout_id=scene.layout_id, start_index=si, start=list(pose), level=level, lang=lang,
                        pool=cfg.pool, text=text, program=prog, answers=answers, tags=tags))
    return out

"""Abstract environment for the high-level action policy (paper section 'learned action policy').

One episode = one instruction on one layout. The scene graph starts from a simulated mapping pass (belief.py sensor
model fitted on Gazebo frames). The robot then works through the program stage by stage with actions

  0..4  PAN(k)   one camera frame at pan angle PANS[k] relative to the robot heading (servo), from where it stands
  5     GOTO1    drive to the current top-1 candidate of this stage; on arrival one frame towards it
  6     GOTO2    drive to the top-2 candidate (same)
  7     VERIFY   VLM look at the candidate the robot stands at (only valid there)
  8     FINISH   end this stage here: success iff the robot stands at a correct object of this stage
  9     GOTO_R1  region retrieval: drive to the place (corridor segment / door zone, hallway_graph.py) holding most
                 of the answer probability; on arrival one frame towards its most likely candidate. Then local
                 confirmation with PAN / GOTO1 / VERIFY inside the region, which can also find objects the mapping
                 pass missed.
  10    GOTO_R2  the second place

Cost model (seconds): PAN = 2.0 s servo + 1.5 s OWLv2 (GTX 1650); VERIFY = 1.3 s; GOTO = 1.25 x straight-line /
0.3 m/s + 3 s. Episode success = every stage FINISHed at a correct object. A stage auto-FINISHes at a step cap.

Features (no ids, no absolute coordinates; see FEATURES) are computed from the answer distribution of the
remaining program, grounded from the robot's current pose on sampled scene graphs.
"""
from __future__ import annotations

import copy
import math
import os
import random
from pathlib import Path
from collections import Counter

import numpy as np

from . import baselines as B
from . import belief as BL
from .closed_loop import at_object

PANS = [-90.0, -45.0, 0.0, 45.0, 90.0]
A_PAN, A_GOTO1, A_GOTO2, A_VERIFY, A_FINISH, A_GOTO_R1, A_GOTO_R2 = 0, 5, 6, 7, 8, 9, 10
N_ACTIONS = 11
T_PAN, T_VERIFY, T_GOTO0, V = 3.5, 1.3, 3.0, 0.3
MAX_STEPS_STAGE = 8
# HSG_SERVO3=1 (bunh 2026-12-14): the robot camera servo only reaches 45/90/135 deg, i.e. pans -45/0/+45: the +-90
# pans are masked off, and the 'scan' option looks around wherever the robot stands (also on arrival at an object
# it did not see) and then goes to the top-1 candidate (pol_scan3). Same 3 options, so the networks are compatible.
SERVO3 = os.environ.get("HSG_SERVO3") == "1"
REL_TYPES = ["none", "near", "far", "near_room", "room"]
FEATURES = (["p1", "p2", "margin", "entropy", "n_answers", "lab_ent_top1", "p_cat_top1", "lm_missing",
             "d_top1", "d_top2", "at_top1", "at_top2", "verified_here", "vlm_agrees", "steps", "stage_frac"]
            + [f"panned_{int(p)}" for p in PANS] + [f"rel_{r}" for r in REL_TYPES] + ["top1_in_pan_fov", "prev_goto"]
            + ["rp1", "rp2", "rmargin", "at_top_region", "in_region_of_top1", "n_regions", "p_target_missing", "top1_misses", "frac_missed_objs"]
            + ["n_left", "next_kind_object"])      # long commands: how many stages follow, and what kind
CLUTTER_FEATURES = ["n_same_cat_3m", "d_nearest_same", "corridor_width_top1", "n_objs_3m"]   # not used (bunh: real hallway is not cramped)
_WALLD = {}           # id(free map) -> wall distance (walls only)
_PLACES = {}          # layout_id -> (places, object id -> place index, place anchors)


def _ent(p: dict) -> float:
    return -sum(v * math.log(v) for v in p.values() if v > 0)


class ActiveEnv:
    def __init__(self, scene, inst, stages, sm: BL.SensorModel, planner=None, mapping_views: int = 80,
                 samples: int = 24, seed: int = 0, bel=None, pos=None, map_verify: bool = False,
                 true_scene=None):
        """scene: the layout at mapping time. true_scene: the layout during the task (stale-map setting: some
        furniture moved after the map was built); default = scene. Sensing and success use true_scene."""
        self.map_scene = scene
        scene = true_scene or scene
        self.scene, self.inst, self.stages, self.sm = scene, inst, stages, sm
        self.samples = samples
        self.rng = random.Random(seed)
        self.objs = scene.by_id()
        if bel is None:
            bel = {}
            cells = planner.xy[[i for i in range(len(planner.xy)) if planner.dist[tuple(planner.rc[i])] >= 0.45]]
            for _ in range(mapping_views):
                x, y = cells[self.rng.randrange(len(cells))]
                sm.look(self.map_scene, bel, float(x), float(y), self.rng.uniform(-math.pi, math.pi), self.rng)
            if map_verify:
                # mapping-time check: one targeted VLM question (whole-object crop, "single chair or bench?") for every
                # object whose belief puts most mass on chair/bench
                for oid, b in bel.items():
                    if b.labels:
                        post = sm.posterior(b)
                        if post.get("chair", 0) + post.get("bench", 0) > 0.5:
                            sm.verify(self.objs[oid], bel, self.rng)
        self.bel = bel
        self.pos = dict(pos) if pos is not None else BL.positions(self.map_scene, sm.pos_sigma, self.rng.randrange(2 ** 31))
        self.pose = tuple(inst["start"])
        self.k = 0                          # current stage
        self.chosen = []                    # object id FINISHed per stage (None = not at any object)
        self.time = 0.0
        self.steps = 0
        self.panned = set()
        self.here = None                    # object id the robot stands at (after a GOTO)
        self.verified = None                # (object id, vlm label) for the object the robot stands at
        self.prev_goto = 0
        self.n_actions = Counter()
        self._cache = None
        self.here_region = None
        if planner is not None and scene.layout_id not in _PLACES:
            from . import hallway_graph as H
            if os.environ.get("HSG_MAP") == "real":     # the real system's places (corridor shape)
                import sys as _s
                _s.path.insert(0, str(Path(__file__).resolve().parent.parent / "real"))
                import topo_places as T
                places, label, _ = T.build(planner, scene)
            else:
                places, label = H.build(planner, scene, seg_len=9.0)
            op = H.attach(places, label, planner, scene.objects)
            anchors = []
            for pl in places:
                c = planner.xy[pl.cells]
                anchors.append(tuple(c[np.argmin(np.linalg.norm(c - np.array(pl.center), axis=1))]))
            _PLACES.clear()
            _PLACES[scene.layout_id] = (places, op, anchors)
        self.places, self.obj_place, self.anchors = _PLACES[scene.layout_id]

    def region_dist(self):
        cnt, _ = self.answer_dist()
        n = sum(cnt.values())
        rd = Counter()
        for o, k in cnt.items():
            rd[self.obj_place.get(o, -1)] += k / n
        return rd

    def ranked_regions(self):
        rd = self.region_dist()
        return [r for r, _ in rd.most_common() if r >= 0]

    def p_target_missing(self):
        """P(no object of the target category is in the graph) under the beliefs: prod over graph objects of
        (1 - P(category)). High when the target was never detected."""
        st = self.stages[self.k]
        c = st.get("category")
        if st.get("kind") == "room" or not c or c == "door":
            return 0.0
        q = 1.0
        for oid, b in self.bel.items():
            if b.labels or b.vlm:
                q *= 1.0 - self.sm.posterior(b).get(c, 0.0)
        return q

    # ---------------------------------------------------------------- belief queries
    def answer_dist(self):
        """Distribution over the current stage's answer, grounding the remaining program from the current pose."""
        if self._cache is not None:
            return self._cache
        inst = dict(self.inst, start=list(self.pose))
        rest = self.stages[self.k:]
        cnt = Counter()
        for _ in range(self.samples):
            s = BL.hard_scene(self.scene, self.bel, self.sm, self.pos, self.rng)
            cnt[B.ground_stages(inst, s, rest)[0]] += 1
        mapa = B.ground_stages(inst, BL.hard_scene(self.scene, self.bel, self.sm, self.pos, None), rest)[0]
        self._cache = (cnt, mapa)
        return self._cache

    def ranked(self):
        cnt, mapa = self.answer_dist()
        order = [mapa] + [o for o, _ in cnt.most_common() if o != mapa]
        return order

    def _post(self, oid):
        b = self.bel.get(oid)
        if self.objs[oid].category == "door" or b is None:
            return None
        return self.sm.posterior(b)

    def features(self) -> np.ndarray:
        cnt, mapa = self.answer_dist()
        n = sum(cnt.values())
        r = self.ranked()
        p1 = cnt.get(r[0], 0) / n
        p2 = cnt.get(r[1], 0) / n if len(r) > 1 else 0.0
        st = self.stages[self.k]
        rel = st.get("relation") or {}
        rtype = "room" if st.get("kind") == "room" else (rel.get("type") or "none")
        post = self._post(r[0])
        lab_ent = _ent(post) if post else 0.0
        p_cat = post.get(st.get("category"), 0.0) if post else 1.0
        lm_missing = 0.0
        if rtype in ("near", "far"):
            lc = (rel.get("landmark") or {}).get("category")
            have = [o for o in self.bel if self._post(o) and max(self._post(o), key=self._post(o).get) == lc]
            lm_missing = float(not have)
        d = lambda oid: math.hypot(self.pos.get(oid, self.objs[oid].xy)[0] - self.pose[0],
                                   self.pos.get(oid, self.objs[oid].xy)[1] - self.pose[1])
        o1 = self.objs[r[0]]
        in_fov = any(self.sm.in_view(o1, self.pose[0], self.pose[1], self.pose[2] + math.radians(p)) is not None
                     for p in PANS)
        f = [p1, p2, p1 - p2, BL_ent(cnt), min(len(cnt), 6) / 6, lab_ent, p_cat, lm_missing,
             min(d(r[0]), 15) / 15, min(d(r[1]), 15) / 15 if len(r) > 1 else 1.0,
             float(self.here == r[0]), float(len(r) > 1 and self.here == r[1]),
             float(self.verified is not None and self.verified[0] == self.here),
             float(self.verified is not None and self.verified[0] == self.here and self.verified[1] == st.get("category")),
             self.steps / MAX_STEPS_STAGE, self.k / max(1, len(self.stages))]
        f += [float(p in self.panned) for p in PANS]
        f += [float(rtype == t) for t in REL_TYPES]
        f += [float(in_fov), float(self.prev_goto)]
        rd = self.region_dist()
        rr = self.ranked_regions()
        rp1 = rd.get(rr[0], 0.0) if rr else 0.0
        rp2 = rd.get(rr[1], 0.0) if len(rr) > 1 else 0.0
        f += [rp1, rp2, rp1 - rp2, float(bool(rr) and self.here_region == rr[0]),
              float(self.here_region is not None and self.here_region == self.obj_place.get(r[0])),
              min(sum(v > 0.05 for v in rd.values()), 6) / 6, self.p_target_missing(),
              min(self.bel[r[0]].misses, 3) / 3 if r[0] in self.bel else 0.0,
              sum(b.misses > 0 for b in self.bel.values()) / max(1, len(self.bel))]
        nxt = self.stages[self.k + 1] if self.k + 1 < len(self.stages) else None
        f += [min(len(self.stages) - self.k - 1, 3) / 3, float(nxt is not None and nxt.get("kind") == "object")]
        return np.asarray(f, dtype=np.float32)

    def _clutter(self, top, cat):
        """How crowded the scene is around the top candidate, from the belief only (MAP labels, believed
        positions): look-alikes nearby make 'go straight' riskier at the same answer probability."""
        free = self.planner.free
        wd = _WALLD.get(id(free))
        if wd is None:
            wd = _WALLD[id(free)] = free.wall_distance(np.zeros_like(free.free))
        tx, ty = self.pos.get(top, self.objs[top].xy)
        same, alln, dmin = 0, 0, 6.0
        for oid, b in self.bel.items():
            if oid == top or not (b.labels or b.vlm) or oid not in self.pos:
                continue
            x, y = self.pos[oid]
            d = math.hypot(x - tx, y - ty)
            if d < 3.0:
                alln += 1
            post = self._post(oid)
            if post and cat and max(post, key=post.get) == cat:
                dmin = min(dmin, d)
                same += d < 3.0
        r, c = free.to_cell(tx, ty)
        w = float(wd[r, c]) if 0 <= r < wd.shape[0] and 0 <= c < wd.shape[1] else 0.0
        return [min(same, 5) / 5, dmin / 6, min(2 * w, 4.0) / 4, min(alln, 10) / 10]

    def mask(self) -> np.ndarray:
        m = np.ones(N_ACTIONS, dtype=bool)
        for i, p in enumerate(PANS):
            m[A_PAN + i] = p not in self.panned and not (SERVO3 and abs(p) > 60)
        r = self.ranked()
        m[A_GOTO1] = self.here != r[0]
        m[A_GOTO2] = len(r) > 1 and self.here != r[1]
        m[A_VERIFY] = (self.here is not None and self.objs[self.here].category != "door"
                       and not (self.verified and self.verified[0] == self.here))
        rr = self.ranked_regions()
        m[A_GOTO_R1] = bool(rr) and self.here_region != rr[0]
        m[A_GOTO_R2] = len(rr) > 1 and self.here_region != rr[1]
        m[A_FINISH] = self.here is not None          # the robot must go somewhere before declaring the stage done
        if self.steps >= MAX_STEPS_STAGE - 1:
            m[:] = False
            m[A_FINISH] = True
        return m

    # ---------------------------------------------------------------- dynamics
    def _goto(self, oid):
        x, y = self.pos.get(oid, self.objs[oid].xy)
        dist = math.hypot(x - self.pose[0], y - self.pose[1])
        # stop ~0.6 m short of the believed position, facing it (true object is where it is; error = pos noise)
        yaw = math.atan2(y - self.pose[1], x - self.pose[0])
        back = min(0.6, dist)
        nx, ny = x - back * math.cos(yaw), y - back * math.sin(yaw)
        self.time += T_GOTO0 + 1.25 * dist / V
        self.pose = (nx, ny, yaw)
        self.here = oid
        self.here_region = self.obj_place.get(oid)
        self.panned = set()
        self._look(nx, ny, yaw)

    def _look(self, x, y, heading):
        """A frame during the task: label evidence, and the object's believed position is refreshed from depth
        (matters when the map is stale and furniture has moved since mapping)."""
        expect = []
        for oid, b in self.bel.items():
            if (b.labels or b.vlm) and oid in self.pos:
                bx, by = self.pos[oid]
                d = self.sm.in_view(type("P", (), {"x": bx, "y": by})(), x, y, heading)
                if d is not None and d < float(os.environ.get("HSG_EXPECT_R", 4.0)):
                    expect.append(oid)
        got = set(self.sm.look(self.scene, self.bel, x, y, heading, self.rng))
        self.last_seen = got
        if getattr(self, "_spot", None) != (x, y):
            self._spot, self.seen_at_spot = (x, y), set()
        self.seen_at_spot = self.seen_at_spot | got
        for oid in got:
            o = self.objs[oid]
            self.pos[oid] = (o.x + self.rng.gauss(0, self.sm.pos_sigma), o.y + self.rng.gauss(0, self.sm.pos_sigma))
            self.bel[oid].misses = 0
        # the object the robot came to was seen somewhere else (moved since mapping): it is not "here" any more,
        # so the robot drives to where it was just seen instead of finishing at the old map position
        if self.here in got and os.environ.get("HSG_REAPPROACH", "1") == "1":
            hx, hy = self.pos[self.here]
            if math.hypot(hx - x, hy - y) > 1.0:
                self.here = None
        for oid in expect:
            if oid not in got:
                self.bel[oid].misses += 1
        self._cache = None

    def _goto_region(self, ridx, ranked):
        x, y = self.anchors[ridx]
        dist = math.hypot(x - self.pose[0], y - self.pose[1])
        tgt = next((o for o in ranked if self.obj_place.get(o) == ridx), None)
        tx, ty = self.pos.get(tgt, self.objs[tgt].xy) if tgt else self.places[ridx].center
        yaw = math.atan2(ty - y, tx - x)
        self.time += T_GOTO0 + 1.25 * dist / V
        self.pose = (x, y, yaw)
        self.here, self.here_region = None, ridx
        self.panned = set()
        self._look(x, y, yaw)

    def step(self, a: int):
        """Returns (done, stage_finished)."""
        assert self.mask()[a], a
        self.steps += 1
        self.n_actions[a] += 1
        r = self.ranked()                   # the ranking the mask and the features were computed from
        self._cache = None
        if A_PAN <= a < A_PAN + len(PANS):
            p = PANS[a - A_PAN]
            self.panned.add(p)
            self.time += T_PAN
            self._look(self.pose[0], self.pose[1], self.pose[2] + math.radians(p))
            self.prev_goto = 0
        elif a in (A_GOTO1, A_GOTO2):
            self._goto(r[0] if a == A_GOTO1 or len(r) < 2 else r[1])
            self.prev_goto = 1
        elif a in (A_GOTO_R1, A_GOTO_R2):
            rr = self.ranked_regions()
            ridx = rr[0] if a == A_GOTO_R1 or len(rr) < 2 else rr[1]
            self._goto_region(ridx, r)
            self.prev_goto = 1
        elif a == A_VERIFY:
            self.time += T_VERIFY
            lab = self.sm.verify(self.objs[self.here], self.bel, self.rng)
            self.verified = (self.here, lab)
        elif a == A_FINISH:
            xy = self.pose[:2]
            at = [oid for oid in self.objs if at_object(xy, self.objs[oid])]
            ok_ids = set(self.inst["answers"][self.k]) if self.k < len(self.inst["answers"]) else set()
            hit = next((o for o in at if o in ok_ids), None)
            self.chosen.append(hit if hit else (self.here if self.here else None))
            self.stage_ok = getattr(self, "stage_ok", []) + [hit is not None]
            self.k += 1
            self.steps = 0
            self.panned = set()
            self.verified = None
            self.prev_goto = 0
            # the next stage starts from where the robot stands; 'here' stays (it may already be at the next target)
            return self.k >= len(self.stages), True
        return False, False

    def success(self) -> bool:
        st = getattr(self, "stage_ok", [])
        return len(st) == len(self.inst["answers"]) and all(st)


def BL_ent(cnt: Counter) -> float:
    n = sum(cnt.values())
    return -sum((k / n) * math.log(k / n) for k in cnt.values())


# ----------------------------------------------------------------------------- hand-written policies
def pol_no_look(env: ActiveEnv) -> int:
    """Phase 0: go to the top-1 candidate and stop."""
    m = env.mask()
    if env.here == env.ranked()[0] and m[A_FINISH]:
        return A_FINISH
    return A_GOTO1 if m[A_GOTO1] else A_FINISH


def pol_always_scan(env: ActiveEnv) -> int:
    """Look in every pan direction before each stage's GOTO, then go and stop."""
    m = env.mask()
    if not env.here == env.ranked()[0] and env.prev_goto == 0:
        for i, p in enumerate(PANS):
            if m[A_PAN + i]:
                return A_PAN + i
    return pol_no_look(env)


def make_pol_arrive(start_scan: bool = True, max_pans: int = 5):
    """Stale-map rule: (optionally) scan before the first GOTO of a stage like always_scan; after arriving at the
    top-1 object, if the arrival frame did not see it, it has probably moved: pan around (most-uncertain direction
    first) until it, or another candidate, shows up, then let the ranking decide (go there or finish)."""
    def pol(env: ActiveEnv) -> int:
        m = env.mask()
        r = env.ranked()
        if start_scan and env.prev_goto == 0 and env.here != r[0]:
            for i in range(len(PANS)):
                if m[A_PAN + i]:
                    return A_PAN + i
        if env.here is not None and env.here == r[0] and env.here not in getattr(env, "last_seen", {env.here}) \
                and len(env.panned) < max_pans:
            for i in (2, 1, 3, 0, 4):
                if m[A_PAN + i]:
                    return A_PAN + i
        return pol_no_look(env)
    return pol


def best_pan(env: ActiveEnv):
    """Pan angle whose FOV holds the most label uncertainty among objects that matter for this stage
    (candidates of the target category and landmarks), weighted by answer probability for candidates."""
    cnt, _ = env.answer_dist()
    n = sum(cnt.values())
    st = env.stages[env.k]
    want = {st.get("category"), ((st.get("relation") or {}).get("landmark") or {}).get("category")} - {None}
    best, bv = None, 0.0
    m = env.mask()
    for i, p in enumerate(PANS):
        if not m[A_PAN + i]:
            continue
        h = env.pose[2] + math.radians(p)
        v = 0.0
        for o in env.scene.objects:
            # only objects already in the graph (the robot does not know where undetected ones are)
            if o.category == "door" or not (o.id in env.bel and (env.bel[o.id].labels or env.bel[o.id].vlm)):
                continue
            xb, yb = env.pos[o.id]
            if env.sm.in_view(type("P", (), {"x": xb, "y": yb})(), env.pose[0], env.pose[1], h) is None:
                continue
            post = env._post(o.id)
            rel = sum(post.get(c, 0) for c in want)
            v += rel * _ent(post) + cnt.get(o.id, 0) / n * _ent(post)
        # looking anywhere new may reveal a target the mapping pass missed
        v += 0.5 * env.p_target_missing()
        if v > bv:
            best, bv = i, v
    return best, bv


def make_pol_threshold(tau: float = 0.8, tau_lab: float = 0.5, min_gain: float = 0.05):
    """Uncertainty-triggered rule: pan towards the most informative direction while p_top1 < tau; at the target,
    VERIFY if its label is uncertain; if after that it is no longer top-1, go to the new top-1."""
    def pol(env: ActiveEnv) -> int:
        m = env.mask()
        if m.sum() == 1:
            return int(np.argmax(m))
        cnt, _ = env.answer_dist()
        r = env.ranked()
        p1 = cnt.get(r[0], 0) / sum(cnt.values())
        if env.here == r[0]:
            post = env._post(env.here)
            if post and _ent(post) > tau_lab and m[A_VERIFY]:
                return A_VERIFY
            return A_FINISH
        if p1 < tau and env.prev_goto == 0:
            i, v = best_pan(env)
            if i is not None and v > min_gain:
                return A_PAN + i
        return A_GOTO1 if m[A_GOTO1] else A_FINISH
    return pol


def run_episode(env: ActiveEnv, policy, record=None) -> dict:
    done = False
    while not done:
        if record is not None:
            f, m = env.features(), env.mask()
        a = policy(env)
        if record is not None:
            record.append((f, m, a))
        done, _ = env.step(a)
    mo = {o.id: o for o in env.map_scene.objects}
    diag = []
    for k, ans in enumerate(env.inst["answers"]):
        a0 = ans[0] if ans else None
        if a0 is None:
            diag.append("no_answer"); continue
        moved = math.hypot(mo[a0].x - env.objs[a0].x, mo[a0].y - env.objs[a0].y) > 0.5
        b = env.bel.get(a0)
        diag.append(("moved" if moved else "static") + ("|mapped" if b and (b.labels or b.vlm) else "|unmapped"))
    return dict(success=env.success(), time=env.time, actions=dict(env.n_actions), diag=diag,
                chosen=list(env.chosen), answers=env.inst["answers"])


# ----------------------------------------------------------------------------- oracle expert (teacher for BC)
def clone(env: ActiveEnv, seed: int) -> ActiveEnv:
    e = copy.copy(env)
    e.bel = {k: BL.ObjBelief(list(v.labels), list(v.vlm), list(v.colors), v.views, v.misses) for k, v in env.bel.items()}
    e.rng = random.Random(seed)
    e.pos = dict(env.pos)
    e.panned = set(env.panned)
    e.chosen = list(env.chosen)
    e.stage_ok = list(getattr(env, "stage_ok", []))
    e.n_actions = Counter(env.n_actions)
    e._cache = env._cache          # same ranking the mask was computed from
    return e


def _finish_stage(e: ActiveEnv, completion=None) -> bool:
    """Complete the current stage with the completion policy; True iff the stage ends at a correct object."""
    completion = completion or pol_no_look
    k = e.k
    while e.k == k:
        e.step(completion(e))
    return e.stage_ok[-1]


def make_expert(rollouts: int = 3, lam: float = 0.002, seed: int = 0, allow_goto2: bool = True, completion=None):
    """Truth-aware one-step lookahead: value(a) = P(stage success | a, then go-to-top-1) - lam * seconds spent.
    It sees the true scene only through the outcome of simulated rollouts (the ground-truth answers), which is what
    makes it an oracle; the actions it picks are ones the deployed robot can take."""
    ctr = [seed]

    def pol(env: ActiveEnv) -> int:
        m = env.mask()
        if not allow_goto2 and m.sum() > 1:
            m[A_GOTO2] = False
            m[A_GOTO_R2] = False
        pol.last_values = np.full(N_ACTIONS, np.nan)
        if m.sum() == 1:
            return int(np.argmax(m))
        best, bv = None, -1e9
        for a in np.nonzero(m)[0]:
            v = 0.0
            for r in range(rollouts):
                ctr[0] += 1
                e = clone(env, ctr[0])
                t0 = e.time
                if a == A_FINISH:
                    e.step(a)
                    ok = e.stage_ok[-1]
                else:
                    e.step(int(a))
                    ok = _finish_stage(e, completion)
                v += (float(ok) - lam * (e.time - t0)) / rollouts
            pol.last_values[a] = v
            # prefer cheaper actions on ties: FINISH/GOTO1 before looks
            if v > bv + 1e-9:
                best, bv = int(a), v
        return best

    return pol


def make_pol_region(tau: float = 0.8, tau_lab: float = 0.5, min_gain: float = 0.05, tau_region: float = 0.15):
    """Region retrieval then local confirmation (bunh 2026-12-12): go to the most likely place first, look around
    there (servo) until the object answer is confident or nothing informative is left, then go to the object,
    VERIFY if its label is uncertain, FINISH. If the looks move the mass to another place, go there."""
    def pol(env: ActiveEnv) -> int:
        m = env.mask()
        if m.sum() == 1:
            return int(np.argmax(m))
        cnt, _ = env.answer_dist()
        r = env.ranked()
        p1 = cnt.get(r[0], 0) / sum(cnt.values())
        rd = env.region_dist()
        rr = env.ranked_regions()
        st = env.stages[env.k]
        if env.here == r[0]:
            post = env._post(env.here)
            if post and _ent(post) > tau_lab and m[A_VERIFY]:
                return A_VERIFY
            return A_FINISH
        if st.get("kind") == "room":
            return A_GOTO1 if m[A_GOTO1] else A_FINISH
        in_top = env.here_region is not None and rr and env.here_region == rr[0]
        if not in_top and m[A_GOTO_R1] and (env.here_region is None or
                                              rd.get(rr[0], 0) - rd.get(env.here_region, 0) > tau_region):
            return A_GOTO_R1
        if p1 < tau or env.p_target_missing() > 0.3:
            i, v = best_pan(env)
            if i is not None and v > min_gain:
                return A_PAN + i
        return A_GOTO1 if m[A_GOTO1] else A_FINISH
    return pol


def stale_scene(scene, planner, frac: float, rng: random.Random, radius: float = 0.0, passable: bool = False,
                clearance: float = 0.55, min_gap: float = 0.25):
    """Copy of scene with a fraction of the movable objects (not doors) moved to free cells: anywhere in the map
    (radius 0) or within `radius` m of where they were (furniture pushed along the hallway, the common case).
    passable=True (closed loop): a move is kept only if it does not overlap other furniture and every room approach
    and hallway checkpoint stays reachable with `clearance` m around the robot centre (Nav2's footprint needs ~0.55 m;
    people do not block a corridor when they push a bench aside)."""
    from scipy import ndimage
    from .layouts import raster
    from .layouts import CHECKPOINTS
    from .scene import Scene
    cell_idx = [i for i in range(len(planner.xy)) if planner.dist[tuple(planner.rc[i])] >= 0.6]
    cells = planner.xy[cell_idx]
    free = planner.free
    if passable:
        wd = free.wall_distance(np.zeros_like(free.free))
        cell_wd = np.array([wd[tuple(planner.rc[i])] for i in cell_idx])
    objs = [copy.copy(o) for o in scene.objects]
    goals = list(CHECKPOINTS.values()) + [tuple(r.approach[:2]) for r in scene.rooms]

    def reach_goals(objs_):
        d = free.wall_distance(raster(free, objs_))
        lab, _ = ndimage.label(d >= clearance)
        r0, c0 = free.to_cell(*CHECKPOINTS["junction"])
        out = set()
        for gi, xy in enumerate(goals):
            r, c = free.to_cell(*xy)
            if lab[r0, c0] and (lab[max(0, r - 3):r + 4, max(0, c - 3):c + 4] == lab[r0, c0]).any():
                out.add(gi)
        return out

    base_reach = reach_goals(objs) if passable else set()

    def ok(objs_, j):
        others = raster(free, [o for i, o in enumerate(objs_) if i != j])
        mine = raster(free, [objs_[j]])
        if (ndimage.binary_dilation(others, iterations=max(1, int(min_gap / free.res))) & mine).any():
            return False
        from .geometry import point_rect_dist
        fp = objs_[j].footprint()
        if any(point_rect_dist(r.approach[:2], fp) < 1.2 for r in scene.rooms):   # keep doorways clear
            return False
        return base_reach <= reach_goals(objs_)

    for j, o in enumerate(scene.objects):
        if o.category == "door" or rng.random() >= frac:
            continue
        cand = cells
        if passable:   # pushed aside = against a wall, not left in the middle of the corridor
            cand = cells[(cell_wd >= min(o.length, o.width) / 2 + 0.05) & (cell_wd <= max(o.length, o.width) / 2 + 0.35)]
        if radius > 0:
            dd = np.hypot(cand[:, 0] - o.x, cand[:, 1] - o.y)
            cand2 = cand[(dd > 1.0) & (dd < radius)]
            if len(cand2) == 0:
                if passable:
                    continue
                cand2 = cells
            cand = cand2
        for _ in range(30 if passable else 1):
            x, y = cand[rng.randrange(len(cand))]
            p = copy.copy(o)
            p.x, p.y = float(x), float(y)
            p.yaw = o.yaw if passable else rng.uniform(-math.pi, math.pi)   # pushed along the wall keeps its heading
            trial = objs[:j] + [p] + objs[j + 1:]
            if not passable or ok(trial, j):
                objs = trial
                break
    return Scene(scene.layout_id, scene.split, objs, scene.rooms, dict(scene.meta, stale=frac))


# ----------------------------------------------------------------------------- learned option selector
def pol_scan3(env: ActiveEnv) -> int:
    """'scan' for the 3-angle servo: look with every reachable angle not yet used from where the robot stands, then
    go to the top-1 candidate of the updated ranking (FINISH if the robot is already at it). Usable at a stage start
    (scan before driving) and, through the re-decision after each GOTO, on arrival at an object the arrival frame
    did not show: the robot looks around there and drives to where the object was just seen (box + depth on the
    robot), or the ranking moves on to another candidate. The arrival frame already covers 0 deg (it faces the
    object), so on arrival only -45/+45 are taken."""
    m = env.mask()
    if m.sum() == 1:
        return int(np.argmax(m))
    r = env.ranked()
    at_top = env.here is not None and env.here == r[0]
    if not (at_top and env.here in getattr(env, "seen_at_spot", set())):
        for i in ((1, 3) if at_top else (2, 1, 3, 0, 4)):
            if m[A_PAN + i]:
                return A_PAN + i
    if at_top:
        return A_FINISH
    return A_GOTO1 if m[A_GOTO1] else A_FINISH


def macros():
    """Options the high-level policy chooses between at each stage start; each runs until the stage ends."""
    return {"go": pol_no_look, "region": make_pol_region(0.8), "scan": pol_scan3 if SERVO3 else pol_always_scan}


GOTOS = (A_GOTO1, A_GOTO2, A_GOTO_R1, A_GOTO_R2)


def run_option(env: ActiveEnv, opt, max_redecide_left: int) -> bool:
    """Run option `opt` until the stage ends (returns False) or, if re-decisions are left, until the robot arrives
    somewhere new by a GOTO (returns True: a new decision point, with the arrival frame's evidence)."""
    k = env.k
    while env.k == k:
        a = opt(env)
        env.step(a)
        if env.k == k and a in GOTOS and max_redecide_left > 0:
            return True
    return False


def make_pol_macro(selector, redecide: int = 2):
    """selector(env) -> option name, called at each stage start and again (up to `redecide` times per stage) when
    the robot arrives after a GOTO, so it can react to what the arrival frame showed (object missing -> search)."""
    opts = macros()
    st = {"env": None, "k": None, "opt": None, "left": 0, "last": None}

    def pol(env: ActiveEnv) -> int:
        new_stage = st["env"] is not env or st["k"] != env.k
        if new_stage:
            st.update(env=env, k=env.k, left=redecide, last=None)
        if new_stage or (st["last"] in GOTOS and st["left"] > 0):
            if not new_stage:
                st["left"] -= 1
            st["opt"] = selector(env)
            pol.picks.append(st["opt"])
        a = opts[st["opt"]](env)
        st["last"] = a
        return a

    pol.picks = []
    return pol

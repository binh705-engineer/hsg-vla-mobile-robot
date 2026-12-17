#!/usr/bin/env python3
"""The learned option selector (go / region / scan, active_env.make_pol_macro) on the real robot.

The policy reads the same features as in simulation, computed from a belief state that is built and updated from the
real robot:
  * belief at start: one entry per scene-graph object (OWLv2 mapping pass), confident in its mapped category,
    at its mapped position;
  * GOTO (object or place): a Nav2 drive to a goal pose near it (run_command.goal_for), pose and time from TF / clock;
  * PAN k: the camera servo turns to the reachable angle (45 / 90 / 135) nearest 90 + PANS[k] and one frame is
    taken (a +-90 pan that lands on an angle already looked at from the same spot is skipped);
  * a frame: the VLM (Vast box, via the ssh tunnel) boxes every object of the stage's target category (/locate);
    each box + the Astra depth + TF (camera on the servo, AMCL pose) gives a point on the map. A point within
    MATCH m of a believed object confirms it (misses reset). A point far from every believed object is an object
    that was moved since mapping: the believed position of the object it most likely is (the one the robot came to,
    else the one with most misses) moves there, and if that is the object the robot stands at, the robot is no
    longer "at" it, so the policy drives to the new spot (same rule as the HSG_REAPPROACH fix in simulation).
    Expected objects not located get a miss. Without depth/boxes (old server, no depth) it falls back to yes/no;
  * VERIFY: a frame towards the object the robot stands at, the VLM answer becomes a VLM label for that object.
No ground truth exists on the robot, so the run records what it did and the operator judges success.

  python3 real/run_policy_real.py <scene_graph.json> "<command>"            # dry run: no ROS, drives are teleports,
                                                                            #   frames answered from the scene graph
  python3 real/run_policy_real.py <scene_graph.json> "<command>" --go       # real robot (someone by the e-stop)

Policy: --policy macro:<net.npz[+net2.npz...]>@<look bias> (default: the long-command ensemble, round 2a).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
import urllib.error
from pathlib import Path

os.environ.setdefault("HSG_MAP", "real")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np  # noqa: E402

from hsgvla import active_env as AE  # noqa: E402
from hsgvla import belief as BL  # noqa: E402
from hsgvla.baselines import parse  # noqa: E402
from hsgvla.closed_loop import Planner  # noqa: E402
from hsgvla.layouts import raster  # noqa: E402
from hsgvla.occupancy import OccMap  # noqa: E402
from hsgvla.paths import load_maps  # noqa: E402
from hsgvla.scene import Scene  # noqa: E402
from run_command import MAP_YAML, NAV_A10, NAV_ALIGN, NAV_MAP, goal_for  # noqa: E402
from run_vla import jpg_b64, vlm_call, vlm_parse  # noqa: E402

Q = ROOT / "vast_results/results/q"
# DAgger round-1 ensemble (3 seeds): best mean on real_test + ms over 15/30/50 % moved (85.3 / 79.2 / 73.0) and on
# the unseen sim worlds (79.0), ahead of round 2a (84.7 / 78.4 / 73.3, 77.8) by noise-level margins
POLICY_DAGGER = "macro:" + "+".join(str(ROOT / f"results/q_dagger/dagger_s{s}_i1_net.npz") for s in range(3)) + "@0.02"
# version 2 (bunh 2026-12-14, trained overnight on Vast): same 3 options, 'scan' = the 3 reachable servo angles where
# the robot stands, also chosen by the policy on arrival at an object it did not see (replaces the fixed search)
POLICY_SERVO3 = "macro:" + "+".join(str(ROOT / f"results/q_servo3/servo3_s{s}_i2_net.npz") for s in range(3)) + "@0.02"
POLICY_2A = "macro:" + "+".join(str(Q / f"macro_longadv_s{s}.npz") for s in range(5)) + "@0.02"
DEFAULT_POLICY = POLICY_DAGGER
LOOK_RANGE = 4.0
SERVO_ANGLES = (45.0, 90.0, 135.0)      # the only angles the camera servo can reach
RS_NEAR = 2.5      # m: --region-scan skips the place stop when the robot is already this close to the object
MATCH = 1.5        # m: a located point this close to a believed object is that object
MOVED = 1.2        # m: farther than this from where it was believed, the object has moved (located points of
                   #    unmoved objects scatter 0.2-1.6 m: VLM box centre + Astra depth, hall1 check)
MOVE_MAX = 4.0     # m: furniture is moved by a few metres; a farther point of that category is more likely a VLM
                   #    false positive (shelf boxed as "table" at 13 m in the 14/12 run) and is ignored
COMPATIBLE = {"chair", "bench"}   # the VLM calls single bench seats chairs (and the reverse)
MAX_DEPTH = 6.0    # m: farther located points are too uncertain to use


def make_selector(name):
    from train_q import load_policy
    path, _, delta = name[6:].partition("@")
    nets = [load_policy(p) for p in path.split("+")]
    names = list(AE.macros())
    bias = np.array([0.0 if n == "go" else float(delta or 0) for n in names])

    def sel(env):
        q = np.mean([n.q(env.features()) for n in nets], 0) + bias
        pick = names[int(np.argmax(q))]
        env.log.append(dict(t=round(env.time, 1), decision=pick, q=[round(float(v), 3) for v in q]))
        print(f"  [policy] stage {env.k + 1}: {pick}  (q={np.round(q, 3).tolist()})")
        return pick
    return sel


class RealEnv(AE.ActiveEnv):
    """ActiveEnv whose moves and frames are the real robot's (or a dry-run stand-in)."""

    def __init__(self, scene, text, stages, sm, planner, io, start):
        bel, pos = {}, {}
        for o in scene.objects:
            if o.category == "door":
                continue
            bel[o.id] = BL.ObjBelief(labels=[o.category] * 2, colors=[o.color] * 2 if o.color else [], views=2)
            pos[o.id] = (o.x, o.y)
        inst = {"text": text, "start": list(start), "answers": [[] for _ in stages]}
        super().__init__(scene, inst, stages, sm, planner, bel=bel, pos=pos, seed=0)
        self.io = io
        self.guard = True
        self.search = True
        self.rotate = True
        self.guarded = set()
        self.last_seen = set()
        self._looked = set()
        self._scanned = set()
        self.region_scan = False
        self._seen = {}
        self.log = []
        self.t0 = time.monotonic()

    # --------------------------------------------------------------- moves
    def _sync(self):
        self.pose = self.io.pose() or self.pose
        self.time = time.monotonic() - self.t0

    def _drive_to(self, o_xy, label, tries=3):
        """Drive to a standing point next to the object; when Nav2 fails (goal blocked by things the map does not
        have, e.g. chairs round a table that was moved), try another standing point at least 0.6 m away."""
        failed = []
        for k in range(tries):
            g = self.io.goal_near(o_xy, self.pose, failed)
            if g is None:
                self.log.append(dict(t=round(self.time, 1), move=label, result="no goal"))
                return False
            res = self.io.drive(g)
            self._sync()
            self.log.append(dict(t=round(self.time, 1), move=label, goal=[round(v, 2) for v in g], result=res,
                                 pose=[round(v, 2) for v in self.pose]))
            print(f"  [move] {label}: {res}" + (f" (standing point {k + 1})" if k else ""))
            if res == "succeeded":
                return True
            failed.append(g[:2])
        return False

    def _turn_scan(self, oid):
        """Look with the three servo angles, then (if allowed) turn the body +-90 deg in place and look again,
        until `oid` is seen from here. Returns True iff it was."""
        for sv in (90.0, 45.0, 135.0):
            if oid in self.seen_here():
                return True
            self._look(self.pose[0], self.pose[1], self.pose[2] + math.radians(sv - 90.0))
        x0, y0, yaw0 = self.pose
        for dyaw in ((math.pi / 2, -math.pi / 2) if self.rotate else ()):
            if oid in self.seen_here():
                return True
            res = self.io.drive((x0, y0, yaw0 + dyaw))
            self._sync()
            self.log.append(dict(t=round(self.time, 1), scan_turn=round(math.degrees(dyaw)), result=res))
            for sv in (90.0, 45.0, 135.0):
                if oid in self.seen_here():
                    break
                self._look(self.pose[0], self.pose[1], self.pose[2] + math.radians(sv - 90.0))
            if oid not in self.seen_here():
                self.io.drive((x0, y0, yaw0))
                self._sync()
        return oid in self.seen_here()

    def _region_first(self, oid):
        """Variant 2 (--region-scan, bunh 2026-12-14): before driving up to an object, stop at the standing point
        of its place (the corridor partition of the scene graph, real/topo_places.py), scan there, and approach only
        if it was seen (at its map spot or, located by box + depth, somewhere else nearby); if not, try the next
        candidate of the same category the same way (at most 3 places). Each place is scanned once per stage."""
        cat = self._target()
        if cat is None or cat == "door":
            return oid
        tried = set()
        for _ in range(3):
            reg = self.obj_place.get(oid)
            x, y = self.pos.get(oid, self.objs[oid].xy)
            if reg is None or (self.k, reg) in self._scanned or math.hypot(x - self.pose[0], y - self.pose[1]) < RS_NEAR:
                return oid
            self._scanned.add((self.k, reg))
            ax, ay = self.anchors[reg]
            res = self.io.drive((ax, ay, math.atan2(y - ay, x - ax)))
            self._sync()
            self.here, self.here_region = None, reg
            self.panned = set()
            self.log.append(dict(t=round(self.time, 1), region_scan=reg, place=self.places[reg].pid, for_obj=oid, result=res))
            print(f"  [region-scan] place {self.places[reg].pid} for {oid}: {res}")
            if self._turn_scan(oid):
                return oid
            tried.add(oid)
            alt = next((o for o in self.ranked() if o not in tried and o in self.bel
                        and self.sm.posterior(self.bel[o]).get(cat, 0) > 0.3), None)
            if alt is None:
                print(f"  [region-scan] {oid} not seen and no other {cat} candidate")
                return oid
            print(f"  [region-scan] {oid} not seen: next candidate {alt}")
            self.log.append(dict(t=round(self.time, 1), region_scan_next=alt, missed=oid))
            oid = alt
        return oid

    def _goto(self, oid):
        if self.region_scan:
            oid = self._region_first(oid)
        x, y = self.pos.get(oid, self.objs[oid].xy)
        self._drive_to((x, y, oid), f"goto {oid}")
        self.here = oid
        self.here_region = self.obj_place.get(oid)
        self.panned = set()
        yaw = math.atan2(y - self.pose[1], x - self.pose[0])
        self._look(self.pose[0], self.pose[1], yaw)

    def _goto_region(self, ridx, ranked):
        ax, ay = self.anchors[ridx]
        tgt = next((o for o in ranked if self.obj_place.get(o) == ridx), None)
        tx, ty = self.pos.get(tgt, self.objs[tgt].xy) if tgt else self.places[ridx].center
        res = self.io.drive((ax, ay, math.atan2(ty - ay, tx - ax)))
        self._sync()
        self.log.append(dict(t=round(self.time, 1), move=f"region {ridx}", result=res))
        print(f"  [move] place {ridx}: {res}")
        self.here, self.here_region = None, ridx
        self.panned = set()
        self._look(self.pose[0], self.pose[1], math.atan2(ty - self.pose[1], tx - self.pose[0]))

    # --------------------------------------------------------------- frames
    def _target(self):
        st = self.stages[self.k] if self.k < len(self.stages) else {}
        return None if st.get("kind") == "room" else st.get("category")

    def _servo(self, heading):
        """The camera servo only reaches 45 / 90 / 135 deg (bunh 2026-12-14): the nearest one, and the heading it
        really looks along."""
        raw = 90.0 + math.degrees(math.remainder(heading - self.pose[2], math.tau))
        servo = min(SERVO_ANGLES, key=lambda a: abs(a - raw))
        return servo, self.pose[2] + math.radians(servo - 90.0)

    def seen_here(self):
        """Objects seen in any frame taken from where the robot stands now (the policy may pan after arriving,
        which must not hide that the arrival frame already saw the object)."""
        return self._seen.get((round(self.pose[0] / 0.3), round(self.pose[1] / 0.3)), set())

    def _look(self, x, y, heading):
        cat = self._target()
        servo, heading = self._servo(heading)
        key = (round(self.pose[0] / 0.3), round(self.pose[1] / 0.3), round(self.pose[2] / 0.15), servo, self.k)
        if key in self._looked:     # a +-90 pan maps onto 45/135 already taken from this spot: nothing new to see
            self.log.append(dict(t=round(self.time, 1), skip_servo=servo))
            return
        self._looked.add(key)
        expect = []
        for oid, b in self.bel.items():
            if oid in self.pos and cat and self.sm.posterior(b).get(cat, 0) > 0.3:
                bx, by = self.pos[oid]
                d = self.sm.in_view(type("P", (), {"x": bx, "y": by})(), x, y, heading)
                if d is not None and d < LOOK_RANGE:
                    expect.append(oid)
        ctx = dict(x=x, y=y, heading=heading, in_view=lambda px, py: self.sm.in_view(
            type("P", (), {"x": px, "y": py})(), x, y, heading))
        present = self.io.frame(servo, cat, expect, ctx) if cat and cat != "door" else None
        pts = getattr(self.io, "last_pts", None) if present is not None else None
        self.log.append(dict(t=round(self.time, 1), frame_servo=round(servo), target=cat, expect=expect, present=present,
                             located=None if pts is None else [[round(v, 2) for v in p] for p in pts]))
        print(f"  [look] servo {servo:.0f}: {cat} present={present}  expected here: {expect}"
              + ("" if pts is None else f"  located: {[(round(p[0], 2), round(p[1], 2)) for p in pts]}"))
        if pts:
            self._place_points(cat, pts, expect)
            self._sync()
            self._cache = None
            return
        if present is True and expect:
            # one yes/no answer cannot tell which of several expected objects was seen: credit the one nearest the
            # image centre, leave the others unchanged
            def off(oid):
                bx, by = self.pos[oid]
                return abs(math.remainder(math.atan2(by - y, bx - x) - heading, math.tau))
            oid = min(expect, key=off)
            self.bel[oid].misses = 0
            self.bel[oid].labels.append(cat)
            expect = [oid]
        elif present is False:
            for oid in expect:
                self.bel[oid].misses += 1
        self.last_seen = set(expect) if present else set()
        self._seen.setdefault((round(self.pose[0] / 0.3), round(self.pose[1] / 0.3)), set()).update(self.last_seen)
        self._sync()
        self._cache = None

    def _place_points(self, cat, pts, expect):
        """Located map points of the target category -> confirm, or move, believed objects."""
        cands = [oid for oid, b in self.bel.items() if oid in self.pos and self.sm.posterior(b).get(cat, 0) > 0.3]
        dist = lambda oid, p: math.hypot(self.pos[oid][0] - p[0], self.pos[oid][1] - p[1])
        got = set()
        far = []
        for p in pts:
            free = [o for o in cands if o not in got]
            near = min(free, key=lambda o: dist(o, p), default=None)
            if near is not None and dist(near, p) <= MATCH:
                got.add(near)
                if dist(near, p) > MOVED:          # same object, but measurably off its believed spot: move it there
                    far.append(p)
                    got.discard(near)
            else:
                far.append(p)
        for p in far:                      # seen where nothing of that category was believed to be: a moved object
            free = [o for o in cands if o not in got and dist(o, p) < MOVE_MAX]
            if not free:
                continue
            if self.here in free:
                oid = self.here
            else:
                oid = max(free, key=lambda o: (self.bel[o].misses, -dist(o, p)))
            print(f"  [moved] {oid}: believed at ({self.pos[oid][0]:.2f}, {self.pos[oid][1]:.2f}), "
                  f"seen at ({p[0]:.2f}, {p[1]:.2f})")
            self.log.append(dict(t=round(self.time, 1), moved=oid, old=[round(v, 2) for v in self.pos[oid]],
                                 new=[round(p[0], 2), round(p[1], 2)]))
            self.pos[oid] = (p[0], p[1])
            if oid == self.here:           # the robot is no longer at it: the policy has to drive to the new spot
                self.here = None
            got.add(oid)
        for oid in got:
            self.bel[oid].misses = 0
            self.bel[oid].labels.append(cat)
        for oid in expect:
            if oid not in got:
                self.bel[oid].misses += 1
        self.last_seen = got
        self._seen.setdefault((round(self.pose[0] / 0.3), round(self.pose[1] / 0.3)), set()).update(got)

    def step(self, a):
        if a == AE.A_VERIFY and self.here is not None:     # a VLM look at the object the robot stands at
            o = self.objs[self.here]
            cat = self._target() or o.category
            servo, _ = self._servo(math.atan2(o.y - self.pose[1], o.x - self.pose[0]))
            present = self.io.frame(servo, cat, [o.id], None)
            self.steps += 1
            self.n_actions[a] += 1
            self._cache = None
            if present is not None:
                self.bel.setdefault(o.id, BL.ObjBelief()).vlm.append(cat if present else o.category if o.category != cat else "plant" if cat != "plant" else "bench")
            self.verified = (self.here, cat if present else None)
            self.log.append(dict(t=round(self.time, 1), verify=o.id, target=cat, present=present))
            print(f"  [verify] {o.id}: {cat} present={present}")
            return False, False
        if a == AE.A_FINISH:
            self._search_failed = False
        if a == AE.A_FINISH and self.search and self.here is not None and self.here not in self.seen_here():
            # arrival search (robot only, like make_pol_arrive in simulation): the object the robot came to was not in
            # the arrival frame, so before finishing, turn the camera around (centre first). If it shows up somewhere
            # else, its believed position moves there and the robot drives to it.
            for i in (2, 1, 3, 0, 4):
                if self.here is None or self.here in self.seen_here():
                    break
                if AE.PANS[i] not in self.panned:   # not a policy step: the simulation's step budget is untouched
                    self.log.append(dict(t=round(self.time, 1), search_pan=AE.PANS[i]))
                    self.panned.add(AE.PANS[i])
                    self._look(self.pose[0], self.pose[1], self.pose[2] + math.radians(AE.PANS[i]))
            # the servo covers only about 45..135 deg +- half the FOV: turn the body in place (Nav2 goal at the same
            # position, heading +-90 deg) and look again, so a table pushed to the side is still found
            for dyaw in ((math.pi / 2, -math.pi / 2) if self.rotate else ()):
                if self.here is None or self.here in self.seen_here():
                    break
                x0, y0, yaw0 = self.pose
                res = self.io.drive((x0, y0, yaw0 + dyaw))
                self._sync()
                self.log.append(dict(t=round(self.time, 1), search_turn=round(math.degrees(dyaw)), result=res))
                print(f"  [search] body turn {math.degrees(dyaw):+.0f} deg: {res}")
                for sv in (90.0, 45.0, 135.0):
                    if self.here is None or self.here in self.seen_here():
                        break
                    self._look(self.pose[0], self.pose[1], self.pose[2] + math.radians(sv - 90.0))
                if self.here is None or self.here in self.seen_here():
                    break
                res = self.io.drive((x0, y0, yaw0))         # face the believed spot again before the next try
                self._sync()
            self._search_failed = self.here is not None and self.here not in self.seen_here()
            if self.here is None:
                print("  [search] seen at a new spot: driving there")
                if self.mask()[AE.A_GOTO1]:
                    return super().step(AE.A_GOTO1)
                self._goto(self.ranked()[0])          # policy step budget used up: drive there outside it
        if a == AE.A_FINISH and self.guard and self.here is not None and self.bel.get(self.here) \
                and (self.bel[self.here].misses >= 2 or getattr(self, "_search_failed", False)) \
                and self.here not in self.guarded:
            # safety guard (robot only, not in training): do not end a stage at an object the camera has failed to
            # see twice (arrival frame and search); go to the best other candidate, once per stage
            cat = self._target()
            alt = next((o for o in self.ranked() if o != self.here and o in self.bel and o not in self.guarded
                        and (cat is None or self.sm.posterior(self.bel[o]).get(cat, 0) > 0.3)), None)
            if alt is None:
                print(f"  [guard] {self.here} not seen twice and no other {cat} candidate: finishing (not found)")
                self.log.append(dict(t=round(self.time, 1), guard=self.here, alt=None))
            if alt is not None:
                print(f"  [guard] {self.here} not seen twice: {alt} instead of finishing")
                self.log.append(dict(t=round(self.time, 1), guard=self.here, alt=alt))
                self.guarded.add(self.here)
                if self.mask()[AE.A_GOTO2] and self.ranked()[1] == alt:
                    return super().step(AE.A_GOTO2)
                if self.mask()[AE.A_GOTO1] and self.ranked()[0] == alt:
                    return super().step(AE.A_GOTO1)
                self._goto(alt)
        if a == AE.A_FINISH:
            self.guarded = set()
            self._search_failed = False
            print(f"  [finish] stage {self.k + 1} at {self.here}")
            self.log.append(dict(t=round(self.time, 1), finish=self.here, stage=self.k + 1))
        return super().step(a)


class DryIO:
    """No ROS: drives teleport to the goal, a frame says 'present' iff a mapped object of the category is expected."""

    def __init__(self, goal_fn, missing=(), moved=None, cats=None):
        self.goal_near_fn, self._pose, self.missing = goal_fn, None, set(missing)
        self.moved, self.cats = dict(moved or {}), dict(cats or {})   # id -> true (x, y); id -> category
        self.last_pts = None

    def pose(self):
        return self._pose

    def goal_near(self, o, from_pose, avoid=()):
        return self.goal_near_fn(o, from_pose, avoid)

    def drive(self, g):
        self._pose = tuple(g)
        return "succeeded"

    def frame(self, servo, cat, expect, ctx):
        # answer like /locate would, from where things really are (missing ones nowhere, moved ones at their new spot)
        self.last_pts = []
        if ctx is not None:
            for oid, (mx, my) in self.moved.items():
                d = ctx["in_view"](mx, my)
                if self.cats.get(oid) == cat and d is not None and d < LOOK_RANGE:
                    self.last_pts.append((mx, my))
        self.last_pts += self._believed(expect)
        return bool(self.last_pts)

    def _believed(self, expect):
        return [self.env_pos[o] for o in expect if o not in self.missing and o not in self.moved]


class RobotIO:
    def __init__(self, goal_fn, vlm_url, vlm_timeout, out):
        import rclpy
        from nav2_msgs.action import NavigateToPose
        from rclpy.action import ActionClient
        from rosio import Robot
        rclpy.init()
        self.rclpy = rclpy
        self.r = Robot("hsg_policy_real")
        self.r.spin_for(2.0)
        self.ac = ActionClient(self.r, NavigateToPose, "navigate_to_pose")
        if not self.ac.wait_for_server(timeout_sec=10):
            raise SystemExit("navigate_to_pose not available")
        self.goal_near_fn, self.url, self.vto, self.out = goal_fn, vlm_url, vlm_timeout, out
        self.online, self.n, self.locate_ok, self.last_pts = True, 0, True, None
        self.classify_ok, self.dropped = True, 0
        self.xf = None
        if NAV_A10:    # Nav2/AMCL on the A10_t2 map: convert poses, goals and located points (planner stays in hallway frame)
            from mapxf import MapXF
            self.xf = MapXF(NAV_ALIGN)
            print(f"Nav2 map {NAV_MAP}: converting with {NAV_ALIGN} to/from the hallway frame (real/mapxf.py)")

    def pose(self):
        from rosio import yaw_of
        for _ in range(10):  # TF from AMCL can lag right after start / between goals: retry for ~5 s
            M = self.r.lookup("map", "base_footprint")
            if M is not None:
                p = float(M[0, 3]), float(M[1, 3]), yaw_of(M)
                return self.xf.a2h(*p) if self.xf else p
            self.r.spin_for(0.5)
        return None

    def goal_near(self, o, from_pose, avoid=()):
        return self.goal_near_fn(o, from_pose, avoid)

    def drive(self, g, timeout=120.0):
        from geometry_msgs.msg import PoseStamped
        from nav2_msgs.action import NavigateToPose
        goal = NavigateToPose.Goal()
        if self.xf:
            g = self.xf.h2a(*g)
        ps = PoseStamped()
        ps.header.frame_id = "map"
        ps.header.stamp = self.r.get_clock().now().to_msg()
        ps.pose.position.x, ps.pose.position.y = g[0], g[1]
        ps.pose.orientation.z, ps.pose.orientation.w = math.sin(g[2] / 2), math.cos(g[2] / 2)
        goal.pose = ps
        fut = self.ac.send_goal_async(goal)
        self.rclpy.spin_until_future_complete(self.r, fut, timeout_sec=10)
        gh = fut.result()
        if gh is None or not gh.accepted:
            return "rejected"
        res = gh.get_result_async()
        t0 = time.monotonic()
        while not res.done() and time.monotonic() - t0 < timeout:
            self.r.spin_for(0.2)
        if not res.done():
            gh.cancel_goal_async()
            self.r.spin_for(1.0)
            return "timeout"
        return {4: "succeeded", 5: "canceled", 6: "aborted"}.get(res.result().status, str(res.result().status))

    def frame(self, servo, cat, expect, ctx=None):
        from PIL import Image
        from rclpy.time import Time
        from camgeom import box_depth, box_to_frame, depth_in_rgb
        from rosio import K_of, img_to_np
        self.last_pts = None
        self.r.look(servo)
        pair = self.r.fresh_pair()
        if not pair:
            return None
        rgb = img_to_np(pair[0])
        self.n += 1
        Image.fromarray(rgb).save(self.out / f"frame_{self.n:02d}_{int(servo)}.jpg", quality=85)
        if not self.online:
            return None
        try:
            if self.locate_ok:
                try:
                    v = vlm_call(self.url, "/locate", {"image_jpg_b64": jpg_b64(rgb), "category": cat}, self.vto)
                except urllib.error.HTTPError as e:
                    if e.code != 404:
                        raise
                    print("  VLM server has no /locate (old version): yes/no answers only")
                    self.locate_ok = False
            if not self.locate_ok:
                v = vlm_call(self.url, "/verify", {"image_jpg_b64": jpg_b64(rgb), "category": cat}, self.vto)
                return bool(v["present"])
            boxes = v.get("boxes") or []
            if boxes and self.classify_ok:     # second check of each box: multiple-choice category of the crop
                from PIL import Image as _I
                im = _I.fromarray(rgb)
                im.thumbnail((640, 640))
                kept = []
                for b in boxes:
                    w, h = b[2] - b[0], b[3] - b[1]
                    cr = im.crop((int(max(0, b[0] - .15 * w)), int(max(0, b[1] - .15 * h)),
                                  int(min(im.width, b[2] + .15 * w)), int(min(im.height, b[3] + .15 * h))))
                    try:
                        c2 = vlm_call(self.url, "/classify", {"image_jpg_b64": jpg_b64(np.asarray(cr))}, self.vto)["category"]
                    except urllib.error.HTTPError as e:
                        if e.code != 404:
                            raise
                        self.classify_ok = False
                        kept = boxes
                        break
                    if c2 == cat or {c2, cat} <= COMPATIBLE:
                        kept.append(b)
                    else:
                        print(f"  [check] a '{cat}' box looks like a {c2}: dropped")
                self.dropped += len(boxes) - len(kept)
                boxes = kept
            sent_w = min(640, rgb.shape[1]) if max(rgb.shape[:2]) <= 640 else 640 * rgb.shape[1] / max(rgb.shape[:2])
            sc = rgb.shape[1] / sent_w
            all_boxes = [[c * sc for c in b] for b in (v.get("boxes") or [])]
            boxes = [[c * sc for c in b] for b in boxes]
            try:   # frame with the VLM boxes (green kept, red dropped by /classify) for the GUI and the log
                from PIL import Image as _I, ImageDraw as _D
                im2 = _I.fromarray(rgb); dr = _D.Draw(im2)
                for b in all_boxes:
                    dr.rectangle(b, outline=(0, 220, 0) if b in boxes else (230, 0, 0), width=3)
                dr.text((6, 6), f"servo {int(servo)}  {cat}: {len(boxes)} kept / {len(all_boxes)}", fill=(255, 255, 0))
                im2.save(self.out / f"boxes_{self.n:02d}_{int(servo)}.jpg", quality=85)
            except Exception:  # noqa: BLE001
                pass
            pts = []
            try:   # boxes -> map points through depth + TF at the image time
                ri, di = self.r.last.get("rgb_info"), self.r.last.get("depth_info")
                T_map_rgb = self.r.lookup("map", pair[0].header.frame_id, Time.from_msg(pair[0].header.stamp))
                T_rgb_d = self.r.lookup(pair[0].header.frame_id, pair[1].header.frame_id)
                if boxes and ri is not None and di is not None and T_map_rgb is not None and T_rgb_d is not None:
                    dm = depth_in_rgb(img_to_np(pair[1]), K_of(di), K_of(ri), T_rgb_d, rgb.shape[:2])
                    for b in boxes:
                        z = box_depth(dm, b)
                        if z is not None and z < MAX_DEPTH:
                            p = box_to_frame(b, z, K_of(ri), T_map_rgb)
                            q = (float(p[0]), float(p[1]))
                            pts.append(self.xf.a2h(*q)[:2] if self.xf else q)
            except Exception as e:  # noqa: BLE001
                print(f"  no map point from the boxes ({e!r})")
            self.last_pts = pts or None    # boxes without depth: presence only
            return bool(boxes)
        except Exception as e:  # noqa: BLE001
            print(f"  VLM unreachable ({e!r}): frames give no evidence from now on")
            self.online = False
            return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene_graph")
    ap.add_argument("text")
    ap.add_argument("--policy", default=DEFAULT_POLICY, help="macro:<a.npz+b.npz>@<bias>, '2a' (round-2a ensemble) or 'v2' (3-angle scan retrained overnight)")
    ap.add_argument("--vlm", default="http://localhost:8080")
    ap.add_argument("--vlm-timeout", type=float, default=15.0)
    ap.add_argument("--start", default="0,0,0", help="dry run start x,y,yaw (the robot uses TF)")
    ap.add_argument("--go", action="store_true", help="real robot")
    ap.add_argument("--map", default=MAP_YAML)
    ap.add_argument("--region-scan", action="store_true", help="variant 2: stop at the object's place and scan before approaching")
    ap.add_argument("--clearance", type=float, default=None,
                    help="min distance (m) from the robot centre to walls/furniture at a standing point (default 0.55)")
    ap.add_argument("--no-turn", action="store_true", help="arrival search with the servo only (no body turns)")
    ap.add_argument("--no-search", action="store_true", help="finish at an object missing from the arrival frame without panning")
    ap.add_argument("--no-guard", action="store_true", help="let the policy finish at an object the camera missed twice")
    ap.add_argument("--dry-moved", default="", help="dry run: id:x:y[,id:x:y] objects that were moved to x, y")
    ap.add_argument("--dry-missing", default="", help="dry run: comma-separated object ids that are NOT there any more")
    a = ap.parse_args()
    servo3 = a.policy in ("v2", "servo3")
    if a.policy == "2a":
        a.policy = POLICY_2A
    if servo3:
        a.policy = POLICY_SERVO3
        AE.SERVO3 = True            # 'scan' = pol_scan3, +-90 pans masked (as in its training)
    out = ROOT / "results/real/runs" / (time.strftime("%Y%m%d_%H%M%S") + ("_policy" if a.go else "_policy_dry"))
    out.mkdir(parents=True, exist_ok=True)
    snapped = None if NAV_ALIGN is None else Path(NAV_ALIGN).parent / "scene_graph_snapped.json"
    if snapped is not None and snapped.exists() and Path(a.scene_graph).name == "scene_graph.json" \
            and Path(a.scene_graph).parent.name == "scene_owlv2-base":
        print(f"scene graph snapped to the Nav2 map's obstacles: {snapped}")   # real/snap_to_map.py
        a.scene_graph = str(snapped)
    scene = Scene.from_json(json.loads(Path(a.scene_graph).read_text()))

    stages, parser, psec = vlm_parse(a.vlm, a.text, a.vlm_timeout) if a.go or a.vlm else (None, "keyword", None)
    if stages is None:
        stages, parser = parse(a.text), "keyword"
    from hsgvla import vlm as V
    stages = V.program_to_stages(stages) if stages and "kind" not in stages[0] else stages
    if any(w in a.text.lower() for w in ("elevator", "lift", "thang máy")):
        # 'elevator' is a real-building category the sim vocabulary lacks: the parsers return None for it
        for st in stages:
            if st.get("kind") == "object" and st.get("category") is None:
                st["category"] = "elevator"
            lm = (st.get("relation") or {}).get("landmark")
            if isinstance(lm, dict) and lm.get("category") is None:
                lm["category"] = "elevator"
    print(f"parser: {parser}; stages: {stages}")

    v1 = {d["layout_id"]: Scene.from_json(d) for d in map(json.loads, (ROOT / "data/bench_v1/layouts.jsonl").read_text().splitlines())}
    from run_active import make_sm
    sm = make_sm(v1)
    planner = Planner(load_maps()[1], scene)
    m = OccMap(a.map)
    occ = raster(m, [o for o in scene.objects if o.category != "door"])
    dist = m.wall_distance(occ)
    objs = scene.by_id()

    # standing points are chosen on the map Nav2 really uses (walls as Nav2 sees them), then given back to the
    # planner in the hallway frame; doors keep their fixed stand points
    NV = None
    if NAV_ALIGN is not None:
        from mapxf import MapXF
        X = MapXF(NAV_ALIGN); mN = OccMap(NAV_MAP)
        def _to_nav(o, x=None, y=None):
            ax, ay, ayaw = X.h2a(o.x if x is None else x, o.y if y is None else y, o.yaw)
            return type(o)(**{**o.__dict__, "x": ax, "y": ay, "yaw": ayaw})
        occN = raster(mN, [_to_nav(o) for o in scene.objects if o.category != "door"])
        NV = (X, mN, occN, mN.wall_distance(occN), _to_nav)
        print(f"standing points computed on the Nav2 map {Path(NAV_MAP).name}")

    def goal_fn(o, from_pose, avoid=()):
        x, y, oid = o
        ob = objs[oid]
        if NV is not None and ob.category != "door":
            X, mN, occN, distN, _to_nav = NV
            obN = _to_nav(ob, x, y)
            fxy = X.h2a(from_pose[0], from_pose[1], 0.0)[:2]
            avN = [X.h2a(a[0], a[1], 0.0)[:2] for a in avoid]
            reach_ok = mN.reachable(occN, fxy)
            if not reach_ok.any():
                reach_ok = distN >= 0.37
            g = goal_for(mN, occN, distN, reach_ok, obN, scene, fxy, avN, a.clearance)
            return None if g is None else X.a2h(*g)
        if (x, y) != (ob.x, ob.y):                   # believed position differs from the map: a shifted copy
            ob = type(ob)(**{**ob.__dict__, "x": x, "y": y})
        reach_ok = m.reachable(occ, from_pose[:2])
        if not reach_ok.any():
            reach_ok = dist >= 0.37
        return goal_for(m, occ, dist, reach_ok, ob, scene, from_pose[:2], avoid, a.clearance)

    if a.go:
        io = RobotIO(goal_fn, a.vlm, a.vlm_timeout, out)
        start = io.pose()
        if start is None:
            raise SystemExit("no map->base_footprint TF")
    else:
        start = tuple(float(v) for v in a.start.split(","))
        moved = {t.split(":")[0]: (float(t.split(":")[1]), float(t.split(":")[2])) for t in a.dry_moved.split(",") if t}
        io = DryIO(goal_fn, [x for x in a.dry_missing.split(",") if x], moved, {o.id: o.category for o in scene.objects})
        io._pose = start
    env = RealEnv(scene, a.text, stages, sm, planner, io, start)
    io.env_pos = env.pos
    env.guard = not a.no_guard
    env.search = not a.no_search     # kept for v2 too: its policy often finishes without scanning on arrival (dry runs)
    env.rotate = not a.no_turn
    env.region_scan = a.region_scan
    pol = AE.make_pol_macro(make_selector(a.policy))
    done = False
    while not done:
        done, _ = env.step(pol(env))
    rec = dict(text=a.text, parser=parser, parse_s=psec, policy=a.policy, stages=stages, chosen=env.chosen,
               options=pol.picks, seconds=round(env.time, 1), log=env.log, go=a.go)
    (out / "run.json").write_text(json.dumps(rec, indent=1, default=str))
    if a.go:
        io.r.look(90.0)
    print(f"chosen per stage: {env.chosen}; options: {pol.picks}; {env.time:.0f}s")
    print("run:", out)


if __name__ == "__main__":
    main()

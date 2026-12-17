"""Spatial relations computed from geometry (design doc 4.6). Three-valued: True, False, or None (ambiguous).

Ambiguous cases are dropped from the benchmark so labels never depend on a threshold someone could argue about.
Thresholds are footprint gaps in metres; the 'near' band follows the design doc example (1.5 m).
"""
from __future__ import annotations

from dataclasses import dataclass

from . import geometry as G
from .scene import Obj, Room


@dataclass(frozen=True)
class Bands:
    near_yes: float = 0.8      # gap <= this: near
    near_no: float = 1.5       # gap >= this: not near
    far_yes: float = 4.0
    far_no: float = 2.5
    side_vicinity_yes: float = 2.0   # left/right of L also implies being around L
    side_vicinity_no: float = 3.0
    side_lateral: float = 0.35       # |lateral offset| needed in the viewer frame
    landmark_min_ahead: float = 0.5  # landmark must be in front of the viewer for left/right
    room_yes: float = 1.5            # object footprint to door centre
    room_no: float = 2.5


BANDS = Bands()


def _band(value: float, yes_below: float, no_above: float) -> bool | None:
    if value <= yes_below:
        return True
    if value >= no_above:
        return False
    return None


def near(o: Obj, l: Obj, b: Bands = BANDS) -> bool | None:
    return _band(G.rect_gap(o.footprint(), l.footprint()), b.near_yes, b.near_no)


def far(o: Obj, l: Obj, b: Bands = BANDS) -> bool | None:
    g = G.rect_gap(o.footprint(), l.footprint())
    if g >= b.far_yes:
        return True
    if g <= b.far_no:
        return False
    return None


def side(o: Obj, l: Obj, pose, which: str, b: Bands = BANDS) -> bool | None:
    """which in {'left', 'right'}: o is on that side of l as seen from pose (robot-egocentric frame)."""
    lx, ly = G.to_viewer(l.xy, pose)
    if lx < b.landmark_min_ahead:
        return None
    vic = _band(G.rect_gap(o.footprint(), l.footprint()), b.side_vicinity_yes, b.side_vicinity_no)
    if vic is False:
        return False
    _, oy = G.to_viewer(o.xy, pose)
    d = oy - ly if which == "left" else ly - oy
    if d >= b.side_lateral:
        lat = True
    elif d <= -b.side_lateral:
        lat = False
    else:
        lat = None
    if lat is False:
        return False
    if vic is None or lat is None:
        return None
    return True


def near_room(o: Obj, r: Room, b: Bands = BANDS) -> bool | None:
    return _band(G.point_rect_dist(r.door_xy, o.footprint()), b.room_yes, b.room_no)


def any_of(values) -> bool | None:
    vals = list(values)
    if any(v is True for v in vals):
        return True
    if any(v is None for v in vals):
        return None
    return False

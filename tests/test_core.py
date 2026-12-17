"""Unit checks for geometry, relations, answers and the keyword parser. Run: python3 -m pytest tests -q"""
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hsgvla import geometry as G  # noqa: E402
from hsgvla import relations as R  # noqa: E402
from hsgvla.baselines import parse  # noqa: E402
from hsgvla.instructions import render, stage_answer  # noqa: E402
from hsgvla.scene import Obj, Room, Scene  # noqa: E402


def obj(i, cat, x, y, color=None, l=0.5, w=0.5):
    return Obj(i, i, cat, color, x, y, 0.0, l, w, 0.8)


def test_rect_gap():
    a = G.rect_corners(0, 0, 0, 1, 1)
    b = G.rect_corners(3, 0, 0, 1, 1)
    assert abs(G.rect_gap(a, b) - 2.0) < 1e-9
    c = G.rect_corners(0.5, 0, math.pi / 4, 1, 1)
    assert G.rect_gap(a, c) == 0.0


def test_viewer_frame_left_is_positive():
    pose = (0, 0, math.pi / 2)            # facing +y
    assert G.to_viewer((-1, 1), pose)[1] > 0   # -x is to the robot's left


def test_design_doc_example():
    """Doc 4.6: yellow chair A next to the table wins; B too far; C not yellow."""
    table = obj("table", "table", 5.0, 2.0, l=0.8, w=0.8)
    a = obj("A", "chair", 5.8, 2.3, "yellow")
    b = obj("B", "chair", 9.5, 1.0, "yellow")
    c = obj("C", "chair", 4.4, 2.5, "white")
    sc = Scene("t", "t", [table, a, b, c])
    st = {"kind": "object", "category": "chair", "color": "yellow",
          "relation": {"type": "near", "landmark": {"category": "table", "color": None}}}
    ans, _ = stage_answer(st, sc, (0, 0, 0))
    assert ans == ["A"]


def test_ambiguous_band_returns_none():
    t = obj("t", "table", 0, 0, l=1, w=1)
    o = obj("o", "chair", 1.6, 0, l=0.5, w=0.5)  # gap 0.85 -> between 0.8 and 1.5
    assert R.near(o, t) is None


def test_left_right():
    pose = (0, 0, 0)                        # facing +x, left is +y
    lm = obj("lm", "table", 3, 0)
    left = obj("L", "chair", 3, 1.0)
    right = obj("R", "chair", 3, -1.0)
    assert R.side(left, lm, pose, "left") is True
    assert R.side(right, lm, pose, "left") is False
    assert R.side(right, lm, pose, "right") is True


def test_room_stage():
    sc = Scene("t", "t", [obj("room_door_101", "door", 0, 0)], [Room("101", "room_door_101", (0, 0), (0, -0.8, 1.57))])
    assert stage_answer({"kind": "room", "room": "101"}, sc, (0, 0, 0))[0] == ["room_door_101"]


def test_parser_round_trip_seen_templates():
    rng = random.Random(0)
    prog = [{"kind": "object", "category": "bench", "color": None,
             "relation": {"type": "near", "landmark": {"category": "plant", "color": None}}},
            {"kind": "room", "room": "210"}]
    for lang in ("en", "vi"):
        for _ in range(20):
            text = render(prog, [["a", "b"], ["d"]], lang, "seen", rng)
            p = parse(text)
            assert p[0]["category"] == "bench" and p[0]["relation"]["type"] == "near", text
            assert p[0]["relation"]["landmark"]["category"] == "plant", text
            assert p[1] == {"kind": "room", "room": "210"}, text

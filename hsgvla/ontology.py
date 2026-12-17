"""Object categories, attributes and their words in English and Vietnamese.

The category of a Gazebo entity comes from its model name. Nothing here is learned.
"""
from __future__ import annotations

# category -> (model-name prefixes, EN nouns, VI nouns). First noun is the canonical one.
CATEGORIES = {
    "chair":        (("eames_chair",), ("chair", "armchair", "single-seat chair"), ("ghế đơn", "ghế tựa", "ghế ngồi một người")),
    "table":        (("eiffel_32_round_dining_table",), ("round table", "table", "dining table"), ("bàn tròn", "cái bàn", "bàn")),
    "bench":        (("waiting_bench_steel",), ("waiting bench", "bench", "steel bench"), ("ghế chờ", "băng ghế", "ghế băng")),
    "cabinet":      (("kolva_cabinet",), ("cabinet", "cupboard", "storage cabinet"), ("tủ", "cái tủ", "tủ đựng đồ")),
    "plant":        (("tall_potted_house_plant",), ("potted plant", "plant", "plant pot"), ("chậu cây", "cây cảnh", "chậu cây cảnh")),
    "shelf":        (("display_shelf",), ("shelf", "display shelf", "rack"), ("kệ", "giá trưng bày", "cái kệ")),
    "notice_board": (("notice_board",), ("notice board", "bulletin board", "board"), ("bảng tin", "bảng thông báo", "bảng")),
    "trash_bin":    (("trash_bin",), ("trash bin", "trash can", "garbage can"), ("thùng rác", "sọt rác", "thùng đựng rác")),
    "recycle_bin":  (("recycle_bin",), ("recycling bin", "recycle bin", "recycling container"), ("thùng tái chế", "thùng rác tái chế", "thùng phân loại rác")),
    "door":         (("room_door",), ("door", "room door", "doorway"), ("cửa", "cửa phòng", "cánh cửa")),
}

COLORS = {
    "red":    ("red", "đỏ"),
    "yellow": ("yellow", "vàng"),
    "white":  ("white", "trắng"),
    "green":  ("green", "xanh lá"),
    "blue":   ("blue", "xanh dương"),
    "brown":  ("brown", "nâu"),
    "gray":   ("gray", "xám"),
}

# Fixed colour of each model in the existing assets (doors: from tasks_v1.json annotations).
MODEL_COLOR = {
    "eames_chair_red": "red",
    "eames_chair_yellow": "yellow",
    "eames_chair_white": "white",
    "recycle_bin_green": "green",
    "trash_bin": "gray",
    "room_door_101": "blue",
    "room_door_102": "brown",
}

# Chairs can change colour between layouts by swapping the mesh model (assets exist for these three).
CHAIR_COLORS = ("red", "yellow", "white")

# Objects that stay where they are in every layout: they are part of the building.
FIXED_CATEGORIES = {"door", "notice_board"}


def category_of(entity: str) -> str | None:
    for cat, (prefixes, _, _) in CATEGORIES.items():
        if any(entity.startswith(p) for p in prefixes):
            return cat
    return None


def color_of(entity: str) -> str | None:
    for prefix, col in sorted(MODEL_COLOR.items(), key=lambda kv: -len(kv[0])):
        if entity.startswith(prefix):
            return col
    return None


def noun(cat: str, lang: str, k: int = 0) -> str:
    en, vi = CATEGORIES[cat][1], CATEGORIES[cat][2]
    words = en if lang == "en" else vi
    return words[k % len(words)]


def color_word(col: str, lang: str) -> str:
    return COLORS[col][0 if lang == "en" else 1]

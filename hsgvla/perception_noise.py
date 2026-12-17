"""Simulated perception for the offline 'noisy' track: what a detector + depth scene graph would hand over.

Every method (baselines now, the new system later) gets the same perceived scene for a layout, so differences
come from how methods use it. Defaults are ASSUMPTIONS, loosely anchored on R2 E22B2A (bench recall 0.81,
plant recall 1.0, precision 1.0 on 12 frames); they must be re-fitted from Gazebo detector runs (phase 0b).
Doors are building landmarks from the room YAML, so they are never missed or mislabelled.
"""
from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field

from .scene import Scene

CONFUSABLE = {"chair": ["bench"], "bench": ["chair"], "cabinet": ["shelf"], "shelf": ["cabinet"],
              "trash_bin": ["recycle_bin"], "recycle_bin": ["trash_bin"], "table": ["cabinet"], "plant": ["trash_bin"]}
COLOR_CONFUSE = {"white": ["yellow", "gray"], "yellow": ["white", "brown"], "red": ["brown"], "green": ["gray"],
                 "gray": ["white"], "blue": ["gray"], "brown": ["red"]}


@dataclass
class NoiseModel:
    p_miss: float = 0.15
    p_category: float = 0.05
    p_color: float = 0.10
    pos_sigma: float = 0.15
    yaw_sigma: float = 0.15
    keep_categories: set = field(default_factory=lambda: {"door"})
    # optional measured per-category rates; when set they override p_miss / p_category for that category
    miss_by_cat: dict = field(default_factory=dict)          # category -> P(missed)
    confusion: dict = field(default_factory=dict)            # category -> {perceived category: P}
    color_confusion: dict = field(default_factory=dict)      # colour -> {perceived colour: P}; overrides p_color

    def perceive(self, scene: Scene, seed: int) -> Scene:
        rng = random.Random(seed)
        out = []
        for o in scene.objects:
            p = copy.deepcopy(o)
            if o.category not in self.keep_categories:
                if rng.random() < self.miss_by_cat.get(o.category, self.p_miss):
                    continue
                if self.confusion.get(o.category):
                    r, acc = rng.random(), 0.0
                    for cat, prob in self.confusion[o.category].items():
                        acc += prob
                        if r < acc:
                            p.category = cat
                            break
                elif rng.random() < self.p_category and o.category in CONFUSABLE:
                    p.category = rng.choice(CONFUSABLE[o.category])
                if p.color and p.color in self.color_confusion:
                    r, acc = rng.random(), 0.0
                    for col, prob in self.color_confusion[p.color].items():
                        acc += prob
                        if r < acc:
                            p.color = col
                            break
                elif p.color and rng.random() < self.p_color:
                    p.color = rng.choice(COLOR_CONFUSE.get(p.color, [p.color]))
                p.x += rng.gauss(0, self.pos_sigma)
                p.y += rng.gauss(0, self.pos_sigma)
                p.yaw += rng.gauss(0, self.yaw_sigma)
            out.append(p)
        s = Scene(scene.layout_id, scene.split, out, scene.rooms, dict(scene.meta, perceived=True))
        return s


def measured_owlv2() -> NoiseModel:
    """Fitted 2026-12-12 from OWLv2-base (threshold 0.2) on Gazebo frames with ground truth, fused over all views of
    each object (scripts/eval_detector.py, map_level). Rates are shrunk towards the defaults where a category had
    very few objects; see PROGRESS_LOG.md for the raw counts. Colour: Qwen3-VL-4B on detector crops, majority vote
    over views (scripts/run_vlm_crops.py); colours without an observed error keep the pooled p_color."""
    from .measured_noise import FIT
    return NoiseModel(p_miss=FIT["p_miss"], p_category=FIT["p_category_other"], p_color=FIT.get("p_color", 0.10),
                      pos_sigma=FIT["pos_sigma"], miss_by_cat=FIT["miss_by_cat"], confusion=FIT["confusion"],
                      color_confusion=FIT.get("color_confusion", {}))


def measured_owlv2_verify() -> NoiseModel:
    """measured_owlv2() plus the VLM verify step: crops the detector labels chair/bench are re-labelled by
    Qwen3-VL-4B (fit_noise.py 'verify'). Fitted on the same 3 layouts it is scored on, so optimistic."""
    from .measured_noise import FIT
    nm = measured_owlv2()
    nm.confusion = FIT["verify"]["confusion"]
    return nm

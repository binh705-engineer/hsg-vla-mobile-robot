"""VLM layer of the new system, phase 1a: instruction -> program (text only), and crop -> category / colour.

The program format is the one baselines.parse() produces, so the same geometry grounding (baselines.ground_stages)
runs on either parser and the comparison isolates the parser.

Fairness: the prompt names each category by its id and ONE seen noun, and the few-shot examples use only seen
templates, so the VLM knows no more of the vocabulary than the keyword rule does. Held-out nouns ("garbage can",
"rack") and phrasings ("a long way from") must come from the model's own language knowledge.
"""
from __future__ import annotations

import json
import re

from .ontology import CATEGORIES, COLORS

CAT_HINT = {c: CATEGORIES[c][1][0] if c != "table" else "table" for c in CATEGORIES}
CAT_HINT.update({"chair": "chair", "bench": "bench", "plant": "potted plant", "shelf": "shelf",
                 "notice_board": "notice board", "trash_bin": "trash bin", "recycle_bin": "recycling bin",
                 "cabinet": "cabinet", "door": "door"})

SYSTEM = (
    "You convert a robot navigation command into JSON. The robot visits one target per stage, in order.\n"
    "Object categories (use the id): " + ", ".join(f"{c} ({h})" for c, h in CAT_HINT.items()) + ".\n"
    "Colours: " + ", ".join(COLORS) + ".\n"
    "Relations: near (close to / next to the landmark), far (far away from the landmark), "
    "near_room (close to a numbered room).\n"
    'Output a JSON list of stages. A stage is either {"room": "<number>"} to go to a room, or '
    '{"category": <id>, "color": <colour or null>, "relation": null | {"type": "near"|"far", "landmark": '
    '{"category": <id>, "color": <colour or null>}} | {"type": "near_room", "room": "<number>"}}.\n'
    "Output only the JSON."
)

FEWSHOT = [
    ("Go to a bench.", [{"category": "bench", "color": None, "relation": None}]),
    ("Navigate to room 117.", [{"room": "117"}]),
    ("Move to the yellow chair; after that, go to the plant near the white chair.",
     [{"category": "chair", "color": "yellow", "relation": None},
      {"category": "plant", "color": None,
       "relation": {"type": "near", "landmark": {"category": "chair", "color": "white"}}}]),
    ("Go to the cabinet far from the table, and finally navigate to the door by room 132.",
     [{"category": "cabinet", "color": None,
       "relation": {"type": "far", "landmark": {"category": "table", "color": None}}},
      {"category": "door", "color": None, "relation": {"type": "near_room", "room": "132"}}]),
]


def messages(text: str, images: bool = False):
    """Chat messages for a text-only parse. Content as lists of parts, which both SmolVLM and Qwen-VL processors take."""
    msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]}]
    for q, a in FEWSHOT:
        msgs.append({"role": "user", "content": [{"type": "text", "text": q}]})
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": json.dumps(a)}]})
    msgs.append({"role": "user", "content": [{"type": "text", "text": text}]})
    return msgs


def _cat(x):
    if not isinstance(x, str):
        return None
    x = x.strip().lower().replace(" ", "_")
    if x in CATEGORIES:
        return x
    for c, h in CAT_HINT.items():   # tolerate the hint noun instead of the id
        if x == h.replace(" ", "_"):
            return c
    return None


def _col(x):
    return x.strip().lower() if isinstance(x, str) and x.strip().lower() in COLORS else None


def to_stages(raw: str) -> tuple[list[dict], bool]:
    """Model output -> stages in baselines.parse() format. Returns (stages, parsed_ok)."""
    m = re.search(r"\[.*\]", raw, re.S)
    try:
        data = json.loads(m.group(0)) if m else json.loads(raw)
    except Exception:
        return [{"kind": "object", "category": None, "color": None, "relation": None}], False
    if isinstance(data, dict):
        data = [data]
    out = []
    for st in data:
        if not isinstance(st, dict):
            continue
        if st.get("room") is not None and not st.get("category"):
            out.append({"kind": "room", "room": str(st["room"]).strip()})
            continue
        s = {"kind": "object", "category": _cat(st.get("category")), "color": _col(st.get("color")), "relation": None}
        rel = st.get("relation")
        if isinstance(rel, dict):
            t = str(rel.get("type", "")).lower()
            if t == "near_room" and rel.get("room") is not None:
                s["relation"] = {"type": "near_room", "room": str(rel["room"]).strip()}
            elif t in ("near", "far") and isinstance(rel.get("landmark"), dict):
                lm = rel["landmark"]
                s["relation"] = {"type": t, "landmark": {"category": _cat(lm.get("category")), "color": _col(lm.get("color"))}}
        out.append(s)
    ok = bool(out)
    return out or [{"kind": "object", "category": None, "color": None, "relation": None}], ok


def program_to_stages(program: list[dict]) -> list[dict]:
    """Gold program (instructions.py format) -> parse() format, for the 'gold parse' upper bound."""
    out = []
    for st in program:
        if st["kind"] == "room":
            out.append({"kind": "room", "room": st["room"]})
            continue
        rel = st.get("relation")
        r = None
        if rel:
            if rel["type"] == "near_room":
                r = {"type": "near_room", "room": rel["room"]}
            else:
                lm = rel.get("landmark") or {}
                r = {"type": rel["type"], "landmark": {"category": lm.get("category"), "color": lm.get("color")}}
        out.append({"kind": "object", "category": st.get("category"), "color": st.get("color"), "relation": r})
    return out


class HFParser:
    """Transformers backend. Works for SmolVLM / SmolVLM2 / Qwen2.5-VL / Qwen3-VL (AutoModelForImageTextToText)."""

    def __init__(self, model_id: str, device: str = "cuda", dtype: str = "auto", max_new_tokens: int = 200):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        self.proc = AutoProcessor.from_pretrained(model_id)
        td = {"auto": "auto", "bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=td).to(device).eval()
        self.device, self.max_new_tokens = device, max_new_tokens

    def generate(self, msgs) -> str:
        inp = self.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                            return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(**inp, max_new_tokens=self.max_new_tokens, do_sample=False)
        return self.proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]

    def parse(self, text: str) -> tuple[list[dict], bool, str]:
        raw = self.generate(messages(text))
        stages, ok = to_stages(raw)
        return stages, ok, raw

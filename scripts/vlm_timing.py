#!/usr/bin/env python3
"""Wall time of one Qwen3-VL-4B call (image + short prompt -> short answer), bf16 on the local GPU."""
import time, torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText
M = "Qwen/Qwen3-VL-4B-Instruct"
t0 = time.time()
proc = AutoProcessor.from_pretrained(M)
model = AutoModelForImageTextToText.from_pretrained(M, torch_dtype=torch.bfloat16, device_map="cuda")
print(f"load {time.time() - t0:.1f}s", flush=True)
img = Image.new("RGB", (640, 480), (120, 140, 160))
for task, prompt, n in [("verify", "Is there a waiting bench in this image? Answer yes or no.", 8),
                        ("parse", "Turn this robot command into JSON steps: 'Go to the plant near room 210, then move to a bench.'", 128)]:
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
    inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to("cuda")
    ts = []
    for _ in range(6):
        torch.cuda.synchronize(); t = time.time()
        model.generate(**inp, max_new_tokens=n, do_sample=False)
        torch.cuda.synchronize(); ts.append(time.time() - t)
    print(f"{task}: max_new_tokens {n}, median {sorted(ts[1:])[2]:.2f}s (first {ts[0]:.2f}s)", flush=True)
print(f"gpu mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")

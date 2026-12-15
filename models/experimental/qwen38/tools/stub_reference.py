"""Greedy generation from the original model with every DeltaNet block passing its input through,
the same stand-in demo-qwen38 runs until groups/gated-deltanet.h lands. Matching ids check the rest of
the path: embedding, positions, attention blocks, final norm, lm head, greedy pick, the decode loop.

  python stub_reference.py <ckpt dir> <prompt> <max new tokens>
"""

import os
import sys

os.environ.setdefault("USE_HUB_KERNELS", "NO")
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

ckpt, prompt, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
tok = AutoTokenizer.from_pretrained(ckpt)
model = AutoModelForImageTextToText.from_pretrained(ckpt, dtype=torch.float32, device_map="cpu").eval()
lm = model.model.language_model


class PassThrough(torch.nn.Module):
    def forward(self, hidden_states, *args, **kwargs):
        return hidden_states


for i, t in enumerate(lm.config.layer_types):
    if t == "linear_attention":
        lm.layers[i] = PassThrough()

text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
                               enable_thinking=False)
ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
with torch.inference_mode():
    out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False, max_new_tokens=n,
                         temperature=None, top_p=None, top_k=None, eos_token_id=[248046, 248044])
gen = out[0, ids.shape[1]:].tolist()
print(f"prompt {ids.shape[1]} tokens")
print("generated ids:", " ".join(map(str, gen)))

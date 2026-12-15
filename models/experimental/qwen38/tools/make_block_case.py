"""Cut one attention block's test out of a reference dump, for test-block-qwen38.

  python make_block_case.py <ckpt dir> <ref.safetensors> <out.safetensors>

The checkpoint's last block must be a full-attention one (the tiny model's block 3 is). transformers'
hidden_states[L - 1] is that block's input and hidden_states[L] the final norm of its output, so the
pair checks norm1, the attention, both residual adds, norm2, the FFN and the final norm on real
activations. Recomputes hidden_states[L] from hidden_states[L - 1] with the original modules first, to
be sure that is what the dump holds.

Writes x [T, D], target [T, D] and position_ids [3, T] (float32: vAi's parser reads float dtypes).
"""

import os
import sys

os.environ.setdefault("USE_HUB_KERNELS", "NO")
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForImageTextToText

ckpt, ref_path, out = sys.argv[1:4]
model = AutoModelForImageTextToText.from_pretrained(ckpt, dtype=torch.float32, device_map="cpu").eval()
lm = model.model.language_model
L = len(lm.layers)
assert lm.config.layer_types[L - 1] == "full_attention"

ref = load_file(ref_path)
hs = ref["hidden_states"]   # [L + 1, T, D]
x = hs[L - 1]
T = x.shape[0]
# Older text dumps carry no position_ids: text alone sits at 0..T-1 on all three axes.
pos = ref["position_ids"].long() if "position_ids" in ref else torch.arange(T).expand(3, -1).contiguous()

with torch.inference_mode():
    cos, sin = lm.rotary_emb(x[None], pos.unsqueeze(1))
    mask = torch.full((T, T), float("-inf")).triu(1)[None, None]
    y = lm.layers[L - 1](x[None], position_embeddings=(cos, sin), attention_mask=mask)
    y = y[0] if isinstance(y, tuple) else y
    y = lm.norm(y)[0]
print(f"T {T}: recomputed vs hidden_states[{L}] max|diff| {(y - hs[L]).abs().max().item():.3g}")

save_file({
    "x": x.contiguous(),
    "target": hs[L].contiguous(),
    "position_ids": pos.float().contiguous(),
}, out)

"""Intermediates of one full-attention layer for a dump_attention.py input, from the module's own functions.

  python debug_attention.py <ckpt dir> <attn dump> <out.safetensors>
  QWEN38_DEBUG=<out.safetensors> test-attention-qwen38 <ckpt dir> <attn dump> fp32 acc32

Saves proj (q_proj's output in the loader's [queries | gates] order), q and k after RoPE, attn (before the
gate) and gated, which test-attention-qwen38 compares stage by stage to find where vAi parts from it.
"""
import os
import sys

os.environ.setdefault("USE_HUB_KERNELS", "NO")
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForImageTextToText
from transformers.models.qwen3_5 import modeling_qwen3_5 as M

ckpt, dump, out = sys.argv[1:4]
model = AutoModelForImageTextToText.from_pretrained(ckpt, dtype=torch.float32, device_map="cpu").eval()
lm = model.model.language_model
li = lm.config.layer_types.index("full_attention")
a = lm.layers[li].self_attn
d = load_file(dump)
x = d["x"][None]
pos = d["position_ids"].long()
T = x.shape[1]
Dh = a.head_dim
with torch.inference_mode():
    cos, sin = lm.rotary_emb(x, pos.unsqueeze(1))
    qp = a.q_proj(x).view(1, T, -1, Dh * 2)
    proj = torch.cat([qp[..., :Dh].reshape(T, -1), qp[..., Dh:].reshape(T, -1)], dim=-1)   # the loader's row order
    q, gate = torch.chunk(qp, 2, dim=-1)
    gate = gate.reshape(1, T, -1)
    q = a.q_norm(q).transpose(1, 2)
    k = a.k_norm(a.k_proj(x).view(1, T, -1, Dh)).transpose(1, 2)
    v = a.v_proj(x).view(1, T, -1, Dh).transpose(1, 2)
    q, k = M.apply_rotary_pos_emb(q, k, cos, sin)
    mask = torch.full((T, T), float("-inf")).triu(1)[None, None]
    o, _ = M.eager_attention_forward(a, q, k, v, mask, scaling=a.scaling)
    o = o.reshape(1, T, -1)
    final = a.o_proj(o * torch.sigmoid(gate))
print("final vs dump out max|diff|", (final[0] - d["out"]).abs().max().item())
save_file({
    "proj": proj.contiguous(),
    "q": q[0].transpose(0, 1).contiguous(),      # [T, Hq, Dh]
    "k": k[0].transpose(0, 1).contiguous(),      # [T, Hkv, Dh]
    "attn": o[0].contiguous(),                   # [T, Hq*Dh] before the gate
    "gated": (o * torch.sigmoid(gate))[0].contiguous(),
}, out)

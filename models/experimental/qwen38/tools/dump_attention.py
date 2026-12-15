"""Save one full-attention layer's input and output from the original Qwen3.8 code, for the vAi layer test.

Runs transformers' Qwen3_5Attention (the first full_attention layer of a checkpoint) on a fixed random
input at the MRoPE positions of a reference case, with a causal mask, in fp32:

  python dump_attention.py <ckpt dir> <ref.safetensors with position_ids> <out.safetensors> [--seed 0]

Writes x [T, D] (the layer's input, after input_layernorm), position_ids [3, T] and out [T, D]
(o_proj's output, before the residual). position_ids is float32, which vAi's safetensors parser
reads and which holds any position below 2^24 exactly.
"""

import argparse
import os

os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForImageTextToText


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("ref")
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    model = AutoModelForImageTextToText.from_pretrained(args.ckpt, dtype=torch.float32, device_map="cpu")
    model.eval()
    lm = model.model.language_model
    types = lm.config.layer_types
    li = types.index("full_attention")
    attn = lm.layers[li].self_attn

    pos = load_file(args.ref)["position_ids"].long()   # [3, T]
    T = pos.shape[1]
    D = lm.config.hidden_size

    g = torch.Generator().manual_seed(args.seed)
    x = torch.randn(1, T, D, generator=g)

    with torch.inference_mode():
        cos, sin = lm.rotary_emb(x, pos.unsqueeze(1))   # position_ids [3, 1, T]
        mask = torch.full((T, T), float("-inf")).triu(1)[None, None]
        out, _ = attn(x, position_embeddings=(cos, sin), attention_mask=mask)

    save_file({
        "x": x[0].contiguous(),
        "position_ids": pos.to(torch.float32).contiguous(),   # vAi's parser reads float dtypes; exact below 2^24
        "out": out[0].float().contiguous(),
    }, args.out)
    print(f"layer {li} ({attn.config._attn_implementation}), T {T}, D {D}: out rms {out.pow(2).mean().sqrt():.4f}"
          f" -> {args.out}")


if __name__ == "__main__":
    main()

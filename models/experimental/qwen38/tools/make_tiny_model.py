"""Make a small random-weight model with the Qwen3.8 27B structure, for fast repeated checks.

It keeps every per-head shape of the real model (attention head_dim 256, 24 Q / 4 KV heads, DeltaNet
16 key / 48 value heads of 128, conv length 4, partial RoPE 25%, output gate, vocabulary) so the
vAi kernels run on the same shapes, and shrinks only what does not change a kernel:
  - 4 decoder layers: 3 linear_attention + 1 full_attention, the first block of the real pattern
  - hidden_size 1024, intermediate_size 2048
  - 2 vision blocks, vision output 1024
  - no MTP layer

Every 1-D parameter (norm weights, A_log, dt_bias, biases) gets random noise on top of its init,
so a loader that forgets the RMSNorm (1 + w) rule, or applies it to the gated norm, shows up as a
mismatch instead of passing by accident.

The output dir holds config.json, fp32 *.safetensors and the processor/tokenizer files, and can be
passed to dump_reference.py --model <dir> --dtype float32.
"""

import argparse

import torch
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--ffn", type=int, default=2048)
    ap.add_argument("--vision-depth", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = AutoConfig.from_pretrained(args.base)
    t = cfg.text_config
    t.num_hidden_layers = args.layers
    t.layer_types = t.layer_types[: args.layers]
    t.hidden_size = args.hidden
    t.intermediate_size = args.ffn
    t.mtp_num_hidden_layers = 0
    v = cfg.vision_config
    v.depth = args.vision_depth
    v.out_hidden_size = args.hidden
    v.deepstack_visual_indexes = []

    torch.manual_seed(args.seed)
    model = AutoModelForImageTextToText.from_config(cfg, dtype=torch.float32)
    gen = torch.Generator().manual_seed(args.seed + 1)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() == 1:
                p.add_(torch.randn(p.shape, generator=gen) * 0.1)

    model.save_pretrained(args.out, safe_serialization=True)
    AutoProcessor.from_pretrained(args.base).save_pretrained(args.out)
    n = sum(p.numel() for p in model.parameters())
    print(f"saved {args.out}: {n / 1e6:.0f}M params, layer_types={t.layer_types}")


if __name__ == "__main__":
    main()

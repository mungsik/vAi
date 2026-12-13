"""Check qwen-weights.h's readWeights() against the checkpoint, independently of the C++ code.

Computes, with PyTorch, the per-tensor stats check-weights-qwen38 writes (name, dtype, shape, sum,
sum of |x|) by applying the loader's transforms written out again from transformers'
modeling_qwen3_5.py, and diffs them against the C++ stats file.

  python check_weights.py <ckpt dir> <stats from check-weights-qwen38> [--dtype fp16|fp32]

The fp16 conversion is emulated as vAi does it: round to nearest even, overflow to inf, and values
below 2^-14 flushed to 0 (torch keeps fp16 subnormals, vAi does not).
"""

import argparse
import glob
import json
import math
import os
import sys

import torch
from safetensors import safe_open

FP16_MIN_NORMAL = 2.0**-14


class Ckpt:
    def __init__(self, path):
        self.files = {}
        for f in glob.glob(os.path.join(path, "*.safetensors")):
            with safe_open(f, "pt") as h:
                for k in h.keys():
                    self.files[k] = f

    def __getitem__(self, key):
        with safe_open(self.files[key], "pt") as h:
            return h.get_tensor(key).float()


def to_dt(t, dt):
    if dt == "fp32":
        return t.float()
    h = t.float().half().float()
    h[h.abs() < FP16_MIN_NORMAL] = 0.0
    return h


def config_of(path):
    cfg = json.load(open(os.path.join(path, "config.json")))
    return cfg["text_config"], cfg["vision_config"]


def expected(path, dt):
    ck = Ckpt(path)
    tc, vc = config_of(path)
    out = []

    def add(name, t, tdt):
        t = t.double()
        finite = torch.isfinite(t)
        tf = t[finite]
        shape = "x".join(str(d) for d in t.shape)
        out.append((name, tdt, shape, tf.sum().item(), tf.abs().sum().item()))

    w = lambda key: to_dt(ck[key], dt)          # a matrix at wDt
    f32 = lambda key: ck[key].float()            # an fp32 vector
    one_plus = lambda key: 1.0 + ck[key].float()  # Qwen3_5RMSNorm scale

    def ffn(p, name):
        add(name + "ffn.gateValue", torch.cat([w(p + "mlp.gate_proj.weight"), w(p + "mlp.up_proj.weight")]), dt)
        add(name + "ffn.out", w(p + "mlp.down_proj.weight"), dt)

    add("embedding", w("model.language_model.embed_tokens.weight"), dt)
    hd, hq = tc["head_dim"], tc["num_attention_heads"]
    di = ai = 0
    for i, kind in enumerate(tc["layer_types"]):
        p = f"model.language_model.layers.{i}."
        if kind == "full_attention":
            n = f"attn.{ai}."
            ai += 1
            a = p + "self_attn."
            q = w(a + "q_proj.weight")
            D = q.shape[1]
            qg = q.view(hq, 2, hd, D)
            add(n + "norm1", one_plus(p + "input_layernorm.weight"), "fp32")
            add(n + "projQGate", qg.permute(1, 0, 2, 3).reshape(2 * hq * hd, D), dt)
            add(n + "projQGate.query", qg[:, 0].reshape(hq * hd, D), dt)
            add(n + "projK", w(a + "k_proj.weight"), dt)
            add(n + "projV", w(a + "v_proj.weight"), dt)
            add(n + "normQ", one_plus(a + "q_norm.weight"), "fp32")
            add(n + "normK", one_plus(a + "k_norm.weight"), "fp32")
            add(n + "projOut", w(a + "o_proj.weight"), dt)
            add(n + "norm2", one_plus(p + "post_attention_layernorm.weight"), "fp32")
            ffn(p, n)
        else:
            n = f"delta.{di}."
            di += 1
            la = p + "linear_attn."
            conv = w(la + "conv1d.weight")
            add(n + "norm1", one_plus(p + "input_layernorm.weight"), "fp32")
            add(n + "inProjQKV", w(la + "in_proj_qkv.weight"), dt)
            add(n + "inProjZ", w(la + "in_proj_z.weight"), dt)
            add(n + "inProjB", w(la + "in_proj_b.weight"), dt)
            add(n + "inProjA", w(la + "in_proj_a.weight"), dt)
            add(n + "convWeight", conv.reshape(conv.shape[0], conv.shape[2]), dt)
            add(n + "negExpA", -f32(la + "A_log").exp(), "fp32")
            add(n + "dtBias", f32(la + "dt_bias"), "fp32")
            add(n + "outNorm", f32(la + "norm.weight"), "fp32")
            add(n + "outProj", w(la + "out_proj.weight"), dt)
            add(n + "norm2", one_plus(p + "post_attention_layernorm.weight"), "fp32")
            ffn(p, n)
    add("finalNorm", one_plus("model.language_model.norm.weight"), "fp32")
    add("lmHead", w("lm_head.weight"), dt)

    v = "model.visual."
    pe = ck[v + "patch_embed.proj.weight"]  # [Dv, C, T, P, P]
    add("vision.patchEmbed.weight", to_dt((pe[:, :, 0] + pe[:, :, 1]).reshape(pe.shape[0], -1), dt), dt)
    add("vision.patchEmbed.bias", w(v + "patch_embed.proj.bias"), dt)
    add("vision.posTable", w(v + "pos_embed.weight"), dt)
    for i in range(vc["depth"]):
        p, n = f"{v}blocks.{i}.", f"vision.{i}."
        for src, dst in (("norm1", "norm1"), ("norm2", "norm2")):
            add(n + dst + ".scale", f32(p + src + ".weight"), "fp32")
            add(n + dst + ".shift", f32(p + src + ".bias"), "fp32")
        for src, dst in (("attn.qkv", "qkv"), ("attn.proj", "proj"), ("mlp.linear_fc1", "fc1"), ("mlp.linear_fc2", "fc2")):
            add(n + dst + ".weight", w(p + src + ".weight"), dt)
            add(n + dst + ".bias", w(p + src + ".bias"), dt)
    add("vision.mergerNorm.scale", f32(v + "merger.norm.weight"), "fp32")
    add("vision.mergerNorm.shift", f32(v + "merger.norm.bias"), "fp32")
    for src, dst in (("merger.linear_fc1", "mergerFc1"), ("merger.linear_fc2", "mergerFc2")):
        add(f"vision.{dst}.weight", w(v + src + ".weight"), dt)
        add(f"vision.{dst}.bias", w(v + src + ".bias"), dt)
    return out


def close(a, b, scale):
    return abs(a - b) <= 1e-6 * max(scale, 1e-30) + 1e-12


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("stats")
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "fp32"])
    args = ap.parse_args()

    exp = {e[0]: e for e in expected(args.ckpt, args.dtype)}
    got = {}
    for line in open(args.stats):
        name, tdt, shape, s, a = line.split()
        got[name] = (name, tdt, shape, float(s), float(a))

    bad = 0
    for name in sorted(set(exp) | set(got)):
        if name not in got or name not in exp:
            print(f"{name}: only in {'python' if name in exp else 'c++'}")
            bad += 1
            continue
        e, g = exp[name], got[name]
        ok = e[1] == g[1] and e[2] == g[2] and close(e[3], g[3], e[4]) and close(e[4], g[4], e[4])
        if not ok:
            bad += 1
            print(f"MISMATCH {name}: python {e[1:]}, c++ {g[1:]}")
    print(f"{len(exp)} tensors compared, {bad} mismatched")
    print("PASS" if bad == 0 else "FAIL")
    sys.exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()

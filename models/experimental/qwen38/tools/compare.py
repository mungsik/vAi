"""Compare a vAi dump against a reference dump made by dump_reference.py.

Both files are safetensors with the same key names (see dump_reference.py). Keys missing from the
vAi dump are skipped, so a partial dump (for example only hidden_states of the first layers) works.

  integer tensors (input_ids, position_ids, image_grid_thw, generated_ids): must match exactly
  float tensors: max abs error, mean abs error, cosine similarity
  hidden_states: the same per layer, and the first layer below the cosine bar
  logits: per-position cosine and top-1 agreement
  generated_ids: matching prefix length; at the first divergence, the reference top-1/top-2 margin

Exit code 0 when every check passes, 1 otherwise.
"""

import argparse
import sys

import torch
from safetensors.torch import load_file


def cos(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return (a @ b / (a.norm() * b.norm()).clamp_min(1e-30)).item()


def float_stats(a, b):
    d = (a.double() - b.double()).abs()
    return d.max().item(), d.mean().item(), cos(a, b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("vai")
    ap.add_argument("--cos", type=float, default=0.999, help="cosine bar for float tensors")
    ap.add_argument("--top1", type=float, default=0.99, help="logits top-1 agreement bar")
    args = ap.parse_args()

    ref, vai = load_file(args.ref), load_file(args.vai)
    ok = True
    rows = []

    # Hidden states, logits and positions are compared only over the tokens both runs share: once the
    # greedy generations diverge, the two sequences are different inputs. A vAi run that teacher-forces
    # the reference full_ids shares all of them.
    t_common = None
    if "full_ids" in ref and "full_ids" in vai:
        r, v = ref["full_ids"].long(), vai["full_ids"].long()
        n = min(len(r), len(v))
        t_common = next((i for i in range(n) if r[i] != v[i]), n)
        rows.append(("full_ids", "shared prefix", f"{t_common}/{len(r)}", "later positions are not compared"))

    def common(x, dim=0):
        return x if t_common is None else x.narrow(dim, 0, min(t_common, x.shape[dim]))

    for key in ("input_ids", "image_grid_thw"):
        if key in vai and key in ref:
            same = ref[key].shape == vai[key].shape and torch.equal(ref[key].long(), vai[key].long())
            ok &= same
            rows.append((key, "exact", "match" if same else "MISMATCH", ""))

    if "position_ids" in vai and "position_ids" in ref:
        r, v = common(ref["position_ids"], 1), common(vai["position_ids"], 1)
        same = r.shape == v.shape and torch.equal(r.long(), v.long())
        ok &= same
        rows.append(("position_ids", "exact", "match" if same else "MISMATCH", ""))

    for key in ("pixel_values", "image_embeds"):
        if key in vai and key in ref:
            mx, mean, c = float_stats(ref[key], vai[key])
            good = c >= args.cos
            ok &= good
            rows.append((key, f"cos>={args.cos}", f"cos={c:.6f}", f"max={mx:.3e} mean={mean:.3e}"))

    if "hidden_states" in vai and "hidden_states" in ref:
        r, v = common(ref["hidden_states"], 1), common(vai["hidden_states"], 1)
        n = min(r.shape[0], v.shape[0])
        first_bad = None
        for i in range(n):
            mx, mean, c = float_stats(r[i], v[i])
            name = "embeddings" if i == 0 else f"layer {i - 1}"
            rows.append((f"hidden[{i}] {name}", f"cos>={args.cos}", f"cos={c:.6f}", f"max={mx:.3e} mean={mean:.3e}"))
            if c < args.cos and first_bad is None:
                first_bad = name
        if first_bad:
            ok = False
            rows.append(("hidden_states", "first below bar", first_bad, ""))

    if "logits" in vai and "logits" in ref:
        r, v = common(ref["logits"]).double(), common(vai["logits"]).double()
        t = min(r.shape[0], v.shape[0])
        r, v = r[:t], v[:t]
        pos_cos = torch.nn.functional.cosine_similarity(r, v, dim=-1)
        top1 = (r.argmax(-1) == v.argmax(-1)).double().mean().item()
        good = pos_cos.mean().item() >= args.cos and top1 >= args.top1
        ok &= good
        rows.append(("logits", f"cos mean>={args.cos}, top1>={args.top1}",
                     f"top1={top1:.4f}", f"cos min={pos_cos.min():.6f} mean={pos_cos.mean():.6f}"))

    if "generated_ids" in vai and "generated_ids" in ref:
        r, v = ref["generated_ids"], vai["generated_ids"]
        n = min(len(r), len(v))
        prefix = next((i for i in range(n) if r[i] != v[i]), n)
        detail = ""
        if prefix < max(len(r), len(v)) and "logits" in ref:
            pos = len(ref["input_ids"]) + prefix - 1
            top2 = ref["logits"][pos].topk(2).values
            detail = f"diverges at {prefix}, ref top1-top2 margin={(top2[0] - top2[1]).item():.4f}"
        same = prefix == len(r) == len(v)
        ok &= same
        rows.append(("generated_ids", "exact", f"{prefix}/{len(r)} match", detail))

    w = max(len(r[0]) for r in rows) if rows else 10
    for name, bar, result, detail in rows:
        print(f"{name:<{w}}  {bar:<24}  {result:<18}  {detail}")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

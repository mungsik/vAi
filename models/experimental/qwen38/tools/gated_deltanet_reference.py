"""Independent CPU FP32 oracle for one pre-normalized Qwen3.8 DeltaNet block.

Run this file with an output .pt path and optionally --team for the team's
1024-wide preset. Load with torch.load(path, weights_only=True). State layouts
are [history, channel] and [value head, key dimension, value dimension].
Epsilons are provisional until comparison with the pinned model.
"""

import argparse
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class Shape:
    hidden: int = 16
    keys: int = 2
    values: int = 6
    dim: int = 4

    @property
    def channels(self):
        return (2 * self.keys + self.values) * self.dim


SMALL = Shape()
TEAM = Shape(1024, 16, 48, 128)


def shapes(cfg):
    width = cfg.values * cfg.dim
    return {
        "in_proj_qkv": (cfg.channels, cfg.hidden),
        "in_proj_z": (width, cfg.hidden),
        "in_proj_a": (cfg.values, cfg.hidden),
        "in_proj_b": (cfg.values, cfg.hidden),
        "conv1d": (cfg.channels, 1, 4),
        "A_log": (cfg.values,),
        "dt_bias": (cfg.values,),
        "norm": (cfg.dim,),
        "out_proj": (cfg.hidden, width),
    }


def sample(cfg=SMALL, seed=0):
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def rand(size):
        return torch.randn(size, generator=gen, device="cpu", dtype=torch.float32)

    weights = {
        name: rand(size) / size[-1] ** 0.5 if len(size) > 1 else rand(size) * 0.1
        for name, size in shapes(cfg).items()
    }
    return rand((6, cfg.hidden)), {**weights, "norm": weights["norm"] + 1}


def conv(x, taps, history):
    padded = torch.cat((history, x))
    y = F.conv1d(padded.T[None], taps, groups=x.size(1))
    return F.silu(y[0].T), padded[-3:].clone()


def gates(a, b, a_log, bias):
    return b.sigmoid(), -a_log.exp() * F.softplus(a + bias)


def rule(q, k, v, beta, g, state):
    def heads(x):
        unit = x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)
        return unit.repeat_interleave(v.size(1) // x.size(1), dim=1)

    queries = heads(q) * (q.size(-1) ** -0.5)
    keys = heads(k)
    outputs = []
    for i in range(v.size(0)):
        decayed = state * g[i].exp()[:, None, None]
        key = keys[i, :, :, None]
        prediction = (decayed * key).sum(1)
        delta = (v[i] - prediction) * beta[i, :, None]
        state = decayed + key * delta[:, None, :]
        outputs.append((state * queries[i, :, :, None]).sum(1))
    return torch.stack(outputs), state


def check(name, tensor, size):
    if tensor.shape != size or tensor.dtype != torch.float32 or tensor.device.type != "cpu":
        raise ValueError(f"{name} requires CPU float32 {size}")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"Non-finite {name}")


def initial(cfg):
    return {
        "conv_state": torch.zeros(3, cfg.channels, dtype=torch.float32, device="cpu"),
        "rule_state": torch.zeros(cfg.values, cfg.dim, cfg.dim, dtype=torch.float32, device="cpu"),
    }


class Block:
    def __init__(self, weights, cfg=SMALL):
        for name, size in shapes(cfg).items():
            check(name, weights[name], size)
        self.cfg = cfg
        self.weights = weights
        self.position = 0
        self.state = initial(cfg)

    @torch.no_grad()
    def __call__(self, in0, processed):
        cfg, w = self.cfg, self.weights
        if processed not in (0, self.position) or in0.ndim != 2 or not len(in0):
            raise ValueError("Expected nonempty [T, hidden] and reset or current position")
        t = len(in0)
        check("in0", in0, (t, cfg.hidden))
        start = self.state if processed else initial(cfg)

        def project(name):
            return F.linear(in0, w["in_proj_" + name])

        y, history = conv(project("qkv"), w["conv1d"], start["conv_state"])
        q, k, v = y.reshape(t, -1, cfg.dim).split([cfg.keys, cfg.keys, cfg.values], dim=1)
        beta, g = gates(project("a"), project("b"), w["A_log"], w["dt_bias"])
        r, state = rule(q, k, v, beta, g, start["rule_state"])
        norm = r * torch.rsqrt(r.square().mean(-1, keepdim=True) + 1e-6)
        gated = norm * w["norm"] * F.silu(project("z").reshape_as(r))
        out = F.linear(gated.flatten(1), w["out_proj"])
        result = {
            "conv": y, "beta": beta, "g": g, "rule": r, "gated_norm": gated,
            "out0": out, "conv_state": history, "rule_state": state,
        }
        for name, tensor in result.items():
            if not torch.isfinite(tensor).all():
                raise ValueError(f"Non-finite {name}")
        self.state = {"conv_state": history.clone(), "rule_state": state.clone()}
        self.position = processed + t
        return result


def dump(path, cfg=SMALL):
    x, weights = sample(cfg)
    block = Block(weights, cfg)
    data = {
        "seed": 0, "shape": vars(cfg), "in0": x, "weights": weights,
        "initial": initial(cfg), "prefill": block(x[:5], 0), "decode": block(x[5:], 5),
    }
    torch.save(data, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--team", action="store_true")
    args = parser.parse_args()
    dump(args.output, TEAM if args.team else SMALL)

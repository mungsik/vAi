"""Vulkan gate, recurrent output and state checks against the FP32 torch oracle."""

import pytest
import pyvai
import torch
from pyvai._pyvai import model_nodes

from models.experimental.qwen38.tools import gated_deltanet_reference as ref


def _tensor(x):
    return pyvai.Tensor.from_numpy(x.contiguous().numpy())


class RuleNet(pyvai.NeuralNet):
    def __init__(self, cfg, a_log, bias):
        super().__init__(w_default_dtype=pyvai.Dtype.F32, o_default_dtype=pyvai.Dtype.F32)
        self.node = model_nodes.qwen38.DeltaRuleNode(
            key_heads=cfg.keys, value_heads=cfg.values, head_dim=cfg.dim
        )
        for name in ("in0", "a", "b"):
            self.input(name) - name / self.node
        for name in ("out0", "beta", "g", "state"):
            self.node / name - self.output(name)
        self.node["A_log"] = _tensor(a_log)
        self.node["dt_bias"] = _tensor(bias)


def _compare(actual, expected):
    for name, tensor in expected.items():
        got = torch.from_numpy(actual[name].to_numpy())
        assert torch.isfinite(got).all(), name
        torch.testing.assert_close(
            got, tensor, atol=1e-5, rtol=1e-5, msg=lambda m, key=name: f"{key}: {m}"
        )
        diff = (got - tensor).abs()
        relative = diff / tensor.abs().clamp_min(1e-8)
        print(f"{name} max_abs={diff.max().item():.3g} max_rel={relative.max().item():.3g}")


@pytest.mark.parametrize("cfg", [ref.SMALL, ref.TEAM], ids=["small", "27b_heads"])
def test_delta_rule_stream(cfg):
    rng = torch.Generator().manual_seed(37)
    qkv = torch.randn(6, cfg.channels, generator=rng)
    a, b = torch.randn(2, 6, cfg.values, generator=rng)
    a_log, bias = torch.randn(2, cfg.values, generator=rng)
    net = RuleNet(cfg, a_log, bias)
    beta, g = ref.gates(a, b, a_log, bias)
    # Recompute each prefix from scratch to check both carry and reset.
    for parts in [(5, 1), (2, 3, 1), (1,) * 6]:
        pos = 0
        for length in parts:
            end = pos + length
            net.node.kv_cache_count = pos
            assert net.node.kv_cache_count == pos
            actual = net(in0=_tensor(qkv[pos:end]), a=_tensor(a[pos:end]), b=_tensor(b[pos:end]))
            q, k, v = qkv[:end].reshape(end, -1, cfg.dim).split([cfg.keys, cfg.keys, cfg.values], 1)
            y, state = ref.rule(q, k, v, beta[:end], g[:end], ref.initial(cfg)["rule_state"])
            _compare(
                actual,
                {
                    "out0": y[pos:].flatten(1),
                    "beta": beta[pos:end],
                    "g": g[pos:end],
                    "state": state,
                },
            )
            pos = end


def test_delta_rule_near_zero_and_extreme_gates():
    cfg = ref.SMALL
    q = torch.eye(cfg.dim)[: cfg.keys].expand(3, -1, -1)
    k = q * torch.tensor([1e-5, 0.0, 1.0])[:, None, None]
    q = q * torch.tensor([1.0, 1e-5, 0.0])[:, None, None]
    v = torch.ones(3, cfg.values, cfg.dim)
    a = torch.tensor([-100.0, 0.0, 100.0]).repeat(3, 2)
    b = a.flip(1)
    zeros = torch.zeros(cfg.values)
    net = RuleNet(cfg, zeros, zeros)
    actual = net(in0=_tensor(torch.cat((q, k, v), 1).flatten(1)), a=_tensor(a), b=_tensor(b))
    beta, g = ref.gates(a, b, zeros, zeros)
    y, state = ref.rule(q, k, v, beta, g, ref.initial(cfg)["rule_state"])
    _compare(actual, {"out0": y.flatten(1), "beta": beta, "g": g, "state": state})


def test_conv_to_rule_without_snapshot():
    cfg = ref.SMALL
    x, weights = ref.sample()
    reference = ref.Block(weights, cfg)

    class Stream(pyvai.NeuralNet):
        def __init__(self):
            super().__init__(w_default_dtype=pyvai.Dtype.F32, o_default_dtype=pyvai.Dtype.F32)
            self.conv = model_nodes.qwen38.CausalConvNode(channels=cfg.channels)
            self.rule = model_nodes.qwen38.DeltaRuleNode(
                key_heads=cfg.keys, value_heads=cfg.values, head_dim=cfg.dim
            )
            self.input("x") - self.conv - "in0" / self.rule - self.output("y")
            for name in ("a", "b"):
                self.input(name) - name / self.rule
            self.conv["weight"] = _tensor(weights["conv1d"].squeeze(1))
            for name in ("A_log", "dt_bias"):
                self.rule[name] = _tensor(weights[name])

    net = Stream()
    for pos, chunk in [(0, x[:2]), (2, x[2:5]), (5, x[5:]), (0, x.flip(0))]:
        net.conv.kv_cache_count = net.rule.kv_cache_count = pos
        inputs = {
            slot: _tensor(torch.nn.functional.linear(chunk, weights["in_proj_" + proj]))
            for slot, proj in (("x", "qkv"), ("a", "a"), ("b", "b"))
        }
        output = torch.from_numpy(net(**inputs).to_numpy())
        expected = reference(chunk, pos)["rule"].flatten(1)
        torch.testing.assert_close(output, expected, atol=1e-5, rtol=1e-5)

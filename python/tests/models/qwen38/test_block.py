"""End-to-end checks of the FP32 Qwen3.8 Gated DeltaNet block."""

import os

import pytest
import pyvai
import torch
from pyvai._pyvai import model_nodes

from models.experimental.qwen38.tools import gated_deltanet_reference as ref


def _tensor(x):
    return pyvai.Tensor.from_numpy(x.contiguous().numpy())


def _block(cfg, weights):
    net = model_nodes.qwen38.GatedDeltaNet(
        hidden_size=cfg.hidden, key_heads=cfg.keys, value_heads=cfg.values, head_dim=cfg.dim
    )
    for name, value in weights.items():
        net.set_weight(name, _tensor(value))
    return net


def _run(net, x, pos):
    net.kv_cache_count = pos
    assert net.kv_cache_count == pos
    y = torch.from_numpy(net(in0=_tensor(x)).to_numpy()).clone()
    assert y.shape == x.shape and y.dtype == torch.float32
    assert torch.isfinite(y).all()
    return y


PRESETS = [pytest.param(ref.SMALL, id="small"), pytest.param(ref.TEAM, id="team")]
if os.environ.get("QWEN38_FULL_WIDTH") == "1":
    PRESETS = [*PRESETS, pytest.param(ref.Shape(5120, 16, 48, 128), id="27b_width")]


@pytest.mark.parametrize("cfg", PRESETS)
def test_block_stream(cfg):
    x, weights = ref.sample(cfg)
    net = _block(cfg, weights)
    oracle = ref.Block(weights, cfg)
    prefill = oracle(x[:5], 0)
    decode = oracle(x[5:], 5)
    expected = torch.cat([prefill["out0"], decode["out0"]])
    for parts in [(5, 1), (2, 3, 1), (1,) * 6]:
        outputs = []
        pos = 0
        for length in parts:
            outputs.append(_run(net, x[pos : pos + length], pos))
            pos += length
        state = torch.from_numpy(net.rule_state().to_numpy())
        torch.testing.assert_close(state, decode["rule_state"], atol=1e-5, rtol=1e-4)
        actual = torch.cat(outputs)
        diff = (actual - expected).abs()
        relative = diff / expected.abs().clamp_min(1e-8)
        print(f"{parts} max_abs={diff.max().item():.3g} max_rel={relative.max().item():.3g}")
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)


def test_reset_and_interleaved_layers():
    x, weights = ref.sample()
    left = _block(ref.SMALL, weights)
    right = _block(ref.SMALL, weights)
    _run(left, x[:3], 0)
    _run(right, x[2:4], 0)
    for net, start, end in [(left, 0, 3), (right, 2, 4)]:
        expected = ref.Block(weights)(x[start : end + 1], 0)["out0"][-1:]
        actual = _run(net, x[end : end + 1], end - start)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)

    fresh = _block(ref.SMALL, weights)
    second = x.flip(0)
    for pos, chunk in [(0, second[:2]), (2, second[2:3])]:
        torch.testing.assert_close(_run(left, chunk, pos), _run(fresh, chunk, pos))


def test_decoder_residual():
    cfg = ref.SMALL
    x, weights = ref.sample()
    net = model_nodes.qwen38.GatedDeltaNet(
        cfg.hidden, cfg.keys, cfg.values, cfg.dim, decoder_residual=True
    )
    for name, value in weights.items():
        net.set_weight(name, _tensor(value))
    scale = torch.linspace(0.7, 1.3, cfg.hidden)
    net.set_weight("input_norm", _tensor(scale))
    oracle = ref.Block(weights)
    for pos, chunk in [(0, x[:5]), (5, x[5:]), (0, x.flip(0))]:
        normalized = chunk * torch.rsqrt(chunk.square().mean(-1, keepdim=True) + 1e-6) * scale
        result = oracle(normalized, pos)
        actual = _run(net, chunk, pos)
        torch.testing.assert_close(actual, chunk + result["out0"], atol=1e-5, rtol=1e-4)
        gated = torch.from_numpy(net.gated_norm().to_numpy())
        torch.testing.assert_close(gated, result["gated_norm"].flatten(1), atol=1e-5, rtol=1e-4)


def test_weight_and_input_validation():
    cfg = ref.SMALL
    x, weights = ref.sample()
    net = _block(cfg, {})
    with pytest.raises(ValueError, match="missing"):
        _run(net, x, 0)
    for name in ("unknown", "norm", "conv1d"):
        with pytest.raises(ValueError):
            net.set_weight(name, _tensor(x))
    net = _block(cfg, weights)
    with pytest.raises(ValueError):
        _run(net, x[:, :-1], 0)
    _run(net, x, 0)
    with pytest.raises(ValueError, match="position"):
        _run(net, x[:1], 2)
    with pytest.raises(RuntimeError):
        net.set_weight("norm", _tensor(weights["norm"]))


@pytest.mark.parametrize("cfg", PRESETS)
def test_reset_after_tile_prefill(cfg):
    x, weights = ref.sample(cfg)
    net = _block(cfg, weights)
    long_input = x.repeat(3, 1)
    oracle = ref.Block(weights, cfg)
    for chunk in (long_input, x.flip(0)):
        net.reset_cache()
        assert net.kv_cache_count == 0
        y = torch.from_numpy(net(in0=_tensor(chunk)).to_numpy())
        result = oracle(chunk, 0)
        print(f"T={len(chunk)} max_abs={(y - result['out0']).abs().max().item():.3g}")
        torch.testing.assert_close(y, result["out0"], atol=1e-5, rtol=1e-4)
        state = torch.from_numpy(net.rule_state().to_numpy())
        torch.testing.assert_close(state, result["rule_state"], atol=1e-5, rtol=1e-4)

import pytest
import torch
from torch.testing import assert_close

from models.experimental.qwen38.tools import gated_deltanet_reference as ref


@pytest.mark.parametrize("length", [1, 2, 3])
def test_conv(length):
    x = torch.arange(1, length + 1, dtype=torch.float32)[:, None]
    taps = torch.tensor([[[1., 2., 3., 4.]]])
    y, history = ref.conv(x, taps, torch.zeros(3, 1))
    assert_close(y, torch.nn.functional.silu(torch.tensor([4., 11., 20.])[:length, None]))
    assert_close(history, torch.nn.functional.pad(x, (0, 0, 3 - length, 0)))


def test_rule():
    q = torch.eye(2)[None]
    k = torch.zeros_like(q)
    s = torch.arange(24.).reshape(6, 2, 2)
    gates = torch.zeros(1, 6)
    beta, g = ref.gates(gates, gates, gates[0], gates[0])
    assert_close(beta, torch.full_like(beta, 0.5))
    y, state = ref.rule(q, k, torch.ones(1, 6, 2), beta, g, s)
    assert_close(state, s / 2)
    expected = torch.cat((s[:3, 0], s[3:, 1])) / (2 * (2.000002**0.5))
    assert_close(y[0], expected)
    y, state = ref.rule(q * 1e-9, q, torch.ones(1, 6, 2), beta, g, torch.zeros_like(s))
    assert_close(state[:3, 0], torch.full((3, 2), 0.5 / (1.000001**0.5)))
    assert_close(y, torch.full_like(y, 0.5e-6 / 2**0.5), atol=1e-12, rtol=1e-5)


@pytest.mark.parametrize("parts", [(2, 3), (1,) * 5])
def test_stream(parts):
    x, weights = ref.sample()
    run = ref.Block(weights)
    full = run(x[:5], 0)
    decode = run(x[5:], 5)
    split = ref.Block(weights)
    chunks = []
    position = 0
    for length in parts:
        chunks.append(split(x[position : position + length], position))
        position += length
    for key, value in full.items():
        actual = chunks[-1][key] if key.endswith("state") else torch.cat([c[key] for c in chunks])
        assert_close(actual, value, atol=1e-5, rtol=1e-4)
    assert_close(split(x[5:], 5), decode, atol=1e-5, rtol=1e-4)
    assert_close(split(x[1:4], 0), ref.Block(weights)(x[1:4], 0))


def test_fixture(tmp_path):
    path = tmp_path / "test.pt"
    ref.dump(path)
    data = torch.load(path, weights_only=True)
    x, weights = ref.sample()
    assert_close(data["weights"], weights)
    assert_close(data["in0"], x)
    assert_close(data["prefill"], ref.Block(weights)(x[:5], 0))
    assert data["decode"]["out0"].shape == (1, x.size(1))
    assert data["initial"]["conv_state"].count_nonzero() == 0
    assert data["initial"]["rule_state"].count_nonzero() == 0


def test_invalid():
    x, weights = ref.sample()
    block = ref.Block(weights)
    for bad in (x[:, :-1], x * torch.nan, x.double(), x[:0]):
        with pytest.raises(ValueError):
            block(bad, 0)
    with pytest.raises(ValueError):
        block(x, 1)


def test_team_preset():
    x, weights = ref.sample(ref.TEAM)
    assert weights["in_proj_qkv"].shape == (10240, 1024)
    assert weights["in_proj_z"].shape == (6144, 1024)
    block = ref.Block(weights, ref.TEAM)
    full = block(x[:5], 0)
    decode = block(x[5:], 5)
    first = block(x[:2], 0)
    second = block(x[2:5], 2)
    for name, expected in full.items():
        actual = second[name] if name.endswith("state") else torch.cat([first[name], second[name]])
        diff = (expected - actual).abs()
        relative = diff / expected.abs().clamp_min(1e-8)
        print(name, "max_abs", diff.max().item(), "max_rel", relative.max().item())
        assert_close(actual, expected, atol=1e-5, rtol=1e-4)
    assert_close(block(x[5:], 5), decode, atol=1e-5, rtol=1e-4)


def test_nonzero_prediction():
    q = torch.ones(1, 1, 1)
    beta = torch.full((1, 1), 0.5)
    y, state = ref.rule(q, q, q * 3, beta, beta.log(), q * 2)
    key = 1 / 1.000001**0.5
    updated = 1 + key * (3 - key) / 2
    assert_close(state, q * updated, atol=1e-7, rtol=1e-6)
    assert_close(y, q * (key * updated), atol=1e-7, rtol=1e-6)


def test_interleaved_layers():
    x, weights = ref.sample()
    a, b = ref.Block(weights), ref.Block(weights)
    a(x[:2], 0)
    b(x[2:5], 0)
    for layer, start, position in ((a, 0, 2), (b, 2, 3)):
        isolated = ref.Block(weights)
        isolated(x[start : start + position], 0)
        assert_close(layer(x[5:], position), isolated(x[5:], position))

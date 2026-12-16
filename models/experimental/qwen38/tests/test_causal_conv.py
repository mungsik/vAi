"""Run with cmake --build <build-dir> --target check-qwen38-conv."""

import os
import struct
import subprocess

import numpy as np
import pytest
import torch

from models.experimental.qwen38.tools import gated_deltanet_reference as ref


@pytest.mark.parametrize("channels", [67, ref.TEAM.channels])
def test_causal_conv(tmp_path, channels):
    runner = os.environ["QWEN38_CONV_TEST"]
    gen = torch.Generator().manual_seed(42)
    x = torch.randn(34, channels, generator=gen)
    taps = torch.randn(channels, 1, 4, generator=gen)
    # Each tuple starts a fresh sequence on the same node. Repeat the prefix
    # across partitions to check the first decode against the same full input.
    sequences = [
        (1,), (2,), (3,), (5, 1), (2, 3, 1), (1,) * 6,
        (33, 1), (1, 16, 17), (2, 31, 1), (1, 1),
    ]
    source, result = tmp_path / "source.bin", tmp_path / "result.bin"
    expected = []
    with source.open("wb") as stream:
        stream.write(struct.pack("=II", channels, sum(map(len, sequences))))
        taps.numpy().tofile(stream)
        for parts in sequences:
            pos = 0
            for length in parts:
                stream.write(struct.pack("=II", pos, length))
                x[pos : pos + length].numpy().tofile(stream)
                pos += length
                # Recompute from zero without passing the implementation's state.
                y, history = ref.conv(x[:pos], taps, torch.zeros(3, channels))
                expected.append((y[-length:], history))

    subprocess.run([runner, source, result], input=b"0\n", check=True, timeout=60)
    max_abs = max_rel = 0.0
    with result.open("rb") as stream:
        for output, history in expected:
            for tensor, tol in ((output, 1e-5), (history, 0)):
                data = np.fromfile(stream, dtype=np.float32, count=tensor.numel())
                actual = torch.from_numpy(data).reshape(tensor.shape)
                assert torch.isfinite(actual).all()
                torch.testing.assert_close(actual, tensor, atol=tol, rtol=tol)
                if tol:
                    diff = (actual - tensor).abs()
                    max_abs = max(max_abs, diff.max().item())
                    max_rel = max(max_rel, (diff / tensor.abs().clamp_min(1e-8)).max().item())
        assert not stream.read(1)
    print(f"C={channels} max_abs={max_abs:.3g} max_rel={max_rel:.3g} history=exact")

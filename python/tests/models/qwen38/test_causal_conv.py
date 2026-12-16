import pyvai
import torch
from pyvai._pyvai import model_nodes

from models.experimental.qwen38.tools import gated_deltanet_reference as ref


def test_projected_qkv_stream():
    x, weights = ref.sample()
    qkv = torch.nn.functional.linear(x, weights["in_proj_qkv"])
    channels = qkv.size(1)
    taps = weights["conv1d"]

    class Net(pyvai.NeuralNet):
        def __init__(self):
            super().__init__(w_default_dtype=pyvai.Dtype.F32, o_default_dtype=pyvai.Dtype.F32)
            self.conv = model_nodes.qwen38.CausalConvNode(channels=channels)
            self.input("x") - "in0" / self.conv - self.output("y")

    net = Net()
    net.conv["weight"] = pyvai.Tensor.from_numpy(taps.squeeze(1).numpy())
    for sequence, parts in [(qkv, (2, 3, 1)), (qkv.flip(0), (1, 5))]:
        expected, _ = ref.conv(sequence, taps, torch.zeros(3, channels))
        pos = 0
        for length in parts:
            net.conv.kv_cache_count = pos
            assert net.conv.kv_cache_count == pos
            chunk = sequence[pos : pos + length]
            actual = net(x=pyvai.Tensor.from_numpy(chunk.numpy())).to_numpy()
            torch.testing.assert_close(
                torch.from_numpy(actual), expected[pos : pos + length], atol=1e-5, rtol=1e-5
            )
            pos += length

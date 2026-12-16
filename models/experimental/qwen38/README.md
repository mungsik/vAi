# Qwen3.8 Gated DeltaNet

`group::GatedDeltaNetBlock` in [groups/gated-deltanet.h](groups/gated-deltanet.h)
accepts pre-normalized FP32 `in0 [T,H]` and returns `out0 [T,H]` after the
output projection. The decoder adds the original residual in FP32. Defaults
are H=5120, K=16 key heads, V=48 value heads, D=128. The team test preset
uses H=1024 with identical head geometry.

## Decoder integration

Construct each block inside its owning net. Call `block.setFp32(dtypeKey())`
from the derived net constructor to pin the projection and normalization
outputs. Connect `preNorm - block - residualAdd` and route the original hidden
state to `"in1" / residualAdd`. The Z projection applies SiLU before the
elementwise product. The five projections opt into FP32 multiplication for
FP32 operands, including prefills longer than eight rows.

Bind the same host-coherent uint32 uniform to all layers with
`block.setKvCacheCounter(buffer)`. Wait for the previous submission with
`sync()` before changing its contents. Write the number of tokens processed
**before** this forward, then advance once for the whole decoder. Write zero
on reset. Each layer owns independent FP32 convolution history [3,C] and
recurrent state [V,D,D]. Keep the counter alive until all GPU work completes.

## Weight mapping

Call `block.setWeight(name, tensor)` before first upload, then
`block.validateWeights()`. Use FP32 tensors for this reference path.
C = (2K + V)D, W = VD.

| Local name | Shape | Meaning |
|---|---|---|
| in_proj_qkv | [C,H] | Q, K, V rows in order |
| in_proj_z | [W,H] | Gate projection |
| in_proj_a, in_proj_b | [V,H] each | Decay and update projections |
| conv1d | [C,1,4] or [C,4] | Oldest tap first |
| A_log, dt_bias | [V] each | Per-value-head parameters |
| norm | [D] | Direct gated RMS scale, no offset |
| out_proj | [H,W] | Output projection |

## Verification

After rebuilding pyvai, run from the repository root with a Vulkan device.

```sh
OMP_NUM_THREADS=2 QWEN38_FULL_WIDTH=1 python -m pytest -qs python/tests/models/qwen38/test_block.py
```

The optional width flag adds a single random-weight H=5120 block. The test
harness can include an outer RMSNorm and residual add with
`decoder_residual=True`. Supply the effective outer scale as `input_norm`.
Set `kv_cache_count` before each forward. Read `gated_norm()` and
`rule_state()` before the next call. The reference uses a provisional
epsilon of 1e-6. Validation against the pinned checkpoint, mixed precision
and the team's hybrid decoder remains outstanding.

#ifndef EXPERIMENTAL_QWEN38_GROUPS_GATED_DELTANET_H
#define EXPERIMENTAL_QWEN38_GROUPS_GATED_DELTANET_H

#include "models/experimental/qwen38/nodes/causal-conv.h"
#include "models/experimental/qwen38/nodes/delta-rule.h"
#include "vai/nodes/identity.h"
#include "vai/nodes/linear.h"
#include "vai/nodes/mul.h"
#include "vai/nodes/reshape.h"
#include "vai/nodes/rms-norm.h"

namespace model::experimental::qwen38::group {

// Decoder contract: pre-normalized [T,H] in, projected [T,H] out. Residual
// addition belongs to the decoder. Bind the same pre-forward count on every
// layer, and set it to zero after sync() to begin a fresh sequence.
struct GatedDeltaNetBlock : vai::NodeGroup
{
    struct Config
    {
        uint32_t hiddenSize = 5120;
        uint32_t keyHeads = 16;
        uint32_t valueHeads = 48;
        uint32_t headDim = 128;

        uint32_t channels() const { return (2 * keyHeads + valueHeads) * headDim; }
        uint32_t width() const { return valueHeads * headDim; }
    };

    const Config cfg;
    vai::node::Identity input;
    vai::node::Linear qkv, z, a, b;
    node::CausalConv conv;
    node::DeltaRule rule;
    vai::node::Reshape heads;
    vai::node::RmsNorm norm;
    vai::node::Reshape flat;
    vai::node::Mul gated;
    vai::node::Linear out;

    explicit GatedDeltaNetBlock(Config c)
    : cfg(c)
    , qkv({ .inDim = c.hiddenSize, .outDim = c.channels(), .preserveFp32 = true })
    , z({ .inDim = c.hiddenSize, .outDim = c.width(), .actType = vai::ActType::Silu, .preserveFp32 = true })
    , a({ .inDim = c.hiddenSize, .outDim = c.valueHeads, .preserveFp32 = true })
    , b({ .inDim = c.hiddenSize, .outDim = c.valueHeads, .preserveFp32 = true })
    , conv({ .channels = c.channels() })
    , rule({ c.keyHeads, c.valueHeads, c.headDim })
    , heads({ c.valueHeads, c.headDim }, 1)
    , norm({ .eps = 1e-6f })
    , flat({ c.width() }, 2)
    , out({ .inDim = c.width(), .outDim = c.hiddenSize, .preserveFp32 = true })
    {
        if (!c.hiddenSize || c.hiddenSize > 5120)
            throw std::invalid_argument("Expected hidden size in [1,5120]");
        // Fuse SiLU into the Z projection to avoid packing [Z | normalized].
        input - qkv - conv - rule - heads - norm - flat - gated - out;
        input - a - "a" / rule;
        input - b - "b" / rule;
        input - z - "in1" / gated;

        defineSlot("in0", input.slot("in0"));
        defineSlot("out0", out.slot("out0"));
        defineSlot("in_proj_qkv", qkv.slot("weight"));
        defineSlot("in_proj_z", z.slot("weight"));
        defineSlot("in_proj_a", a.slot("weight"));
        defineSlot("in_proj_b", b.slot("weight"));
        defineSlot("conv1d", conv.slot("weight"));
        defineSlot("A_log", rule.slot("A_log"));
        defineSlot("dt_bias", rule.slot("dt_bias"));
        defineSlot("norm", norm.slot("scale"));
        defineSlot("out_proj", out.slot("weight"));
    }

    void setKvCacheCounter(eva::Buffer counter)
    {
        conv.setKvCacheCounter(counter);
        rule.setKvCacheCounter(counter);
    }

    // Pin intermediates even when the surrounding decoder defaults to FP16.
    void setFp32(vai::DtypeKey key)
    {
        for (auto* linear : { &qkv, &z, &a, &b, &out })
            linear->setODtype(vai::Dtype::Fp32, key);
        norm.setODtype(vai::Dtype::Fp32, key);
        gated.setODtype(vai::Dtype::Fp32, key);
    }

    // Assign before upload. The gated norm uses the checkpoint scale directly.
    void setWeight(const std::string& name, const vai::Tensor& w)
    {
        const auto h = cfg.hiddenSize;
        bool valid = false;
        if (name == "in_proj_qkv") valid = w.isShapeOf(cfg.channels(), h);
        else if (name == "in_proj_z") valid = w.isShapeOf(cfg.width(), h);
        else if (name == "in_proj_a" || name == "in_proj_b") valid = w.isShapeOf(cfg.valueHeads, h);
        else if (name == "conv1d") valid = w.isShapeOf(cfg.channels(), 1, 4) || w.isShapeOf(cfg.channels(), 4);
        else if (name == "A_log" || name == "dt_bias") valid = w.isShapeOf(cfg.valueHeads);
        else if (name == "norm") valid = w.isShapeOf(cfg.headDim);
        else if (name == "out_proj") valid = w.isShapeOf(h, cfg.width());
        if (!valid || w.dtype() != vai::Dtype::Fp32 || (!w.hasHostData() && !w.gpuBufferBound()))
            throw std::invalid_argument("Invalid FP32 DeltaNet weight: " + name);
        slot(name).getValueRef() = name == "conv1d" ? w.reshape({ cfg.channels(), 4 }) : w;
    }

    void validateWeights()
    {
        for (auto name : { "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "conv1d",
                           "A_log", "dt_bias", "norm", "out_proj" })
            if (!slot(name).getValueRef().validShape())
                throw std::invalid_argument(std::string("missing DeltaNet weight: ") + name);
    }
};

}   // namespace model::experimental::qwen38::group

#endif

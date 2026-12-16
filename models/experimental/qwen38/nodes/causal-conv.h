#ifndef EXPERIMENTAL_QWEN38_NODES_CAUSAL_CONV_H
#define EXPERIMENTAL_QWEN38_NODES_CAUSAL_CONV_H

#include "vai/nodes/common.h"
#include <stdexcept>
#include <vector>

namespace model::experimental::qwen38::node {

// FP32 depthwise convolution + SiLU on projected QKV [T,C]. The checkpoint's
// [C,1,4] weights are viewed as [C,4], oldest tap first. Each layer owns the
// last three raw input rows in chronological order, matching the torch oracle.
class CausalConv : public vai::Node
{
    static constexpr uint32_t tile = 16;
    static_assert(tile >= 3);
    uint32_t channels_;
    eva::ComputePipeline pipe_;
    eva::DescriptorSet descriptors_;
    eva::Buffer counter_;

public:
    struct Config
    {
        uint32_t channels;
    };

    explicit CausalConv(Config config) : channels_(config.channels)
    {
        if (!channels_ || channels_ > 10240)
            throw std::invalid_argument("Qwen38 causal conv expects 1..10240 channels");
        addSlot("in0", vai::NodeSlot::input);
        addSlot("out0", vai::NodeSlot::output);
        addSlot("weight", vai::NodeSlot::persistent);
        addSlot("convState", vai::NodeSlot::persistent);
        (*this)["convState"] = vai::Tensor({ 3, channels_ }, vai::Dtype::Fp32)
                                   .setFloats(std::vector<float>(3 * channels_, 0.0f));
    }

    // Host writes the pre-forward token count. Zero starts a new sequence.
    void setKvCacheCounter(eva::Buffer buffer) { counter_ = buffer; }

    void prepare() override
    {
        const auto& x = (*this)["in0"];
        const auto& w = (*this)["weight"];
        const auto& state = (*this)["convState"];
        if (x.shape().size() != 2 || !x.shape()[0] || x.shape()[0] > 4096 ||
            x.shape()[1] != channels_ || !w.isShapeOf(channels_, 4) ||
            !state.isShapeOf(3, channels_) || x.dtype() != vai::Dtype::Fp32 ||
            w.dtype() != vai::Dtype::Fp32 || state.dtype() != vai::Dtype::Fp32)
            throw std::invalid_argument("Expected FP32 [T,C], [C,4], [3,C] with 1 <= T <= 4096");

        if (!pipe_)
        {
            pipe_ = pipelinePool().request(EXPERIMENTAL_QWEN38_SHADER_OUTPUT_DIR, "causal-conv",
                                           { eva::constant_id<0>(tile) });
            descriptors_ = vai::gVaiDestSetPool(pipe_.descSetLayout(0));
        }
        (*this)["out0"] = vai::Tensor({ x.shape()[0], channels_ }, vai::Dtype::Fp32);
    }

    void run(eva::CommandBuffer cmd) override
    {
        auto output = (*this)["out0"].buffer();
        auto history = (*this)["convState"].buffer();
        const auto& x = (*this)["in0"];
        descriptors_.write({ output, x.buffer(), history, (*this)["weight"].buffer(), counter_ });
        const uint32_t shape[] = { x.shape()[0], channels_ };
        cmd.bindPipeline(pipe_)
            .bindDescSets({ descriptors_ })
            .setPushConstants(0, sizeof(shape), shape)
            .dispatch(CEIL_DIV(channels_, 64u), CEIL_DIV(shape[0], tile))
            .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / output / eva::SYNC_SCOPE::COMPUTE_READ)
            .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / history / eva::SYNC_SCOPE::COMPUTE_READ);
    }
};

}   // namespace model::experimental::qwen38::node

#endif

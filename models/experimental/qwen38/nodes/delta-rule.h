#ifndef EXPERIMENTAL_QWEN38_NODES_DELTA_RULE_H
#define EXPERIMENTAL_QWEN38_NODES_DELTA_RULE_H

#include "vai/nodes/common.h"
#include <stdexcept>
#include <vector>

namespace model::experimental::qwen38::node {

// QKV is the flattened causal convolution output. K key heads serve V value
// heads in consecutive groups. The decoder supplies the pre-forward count.
class DeltaRule : public vai::Node
{
public:
    struct Config
    {
        uint32_t keyHeads;
        uint32_t valueHeads;
        uint32_t headDim;
    };

    explicit DeltaRule(Config config) : cfg_(config)
    {
        const auto [k, v, d] = cfg_;
        if (!k || k > 16 || !v || v > 48 || v % k || !d || d > 128)
            throw std::invalid_argument("Expected K=1..16, V=1..48 divisible by K, D=1..128");

        for (auto name : { "in0", "a", "b" })
            addSlot(name, vai::NodeSlot::input);
        for (auto name : { "A_log", "dt_bias", "ruleState" })
            addSlot(name, vai::NodeSlot::persistent);
        for (auto name : { "out0", "beta", "g", "state" })
            addSlot(name, vai::NodeSlot::output);
        addSlot("scales", vai::NodeSlot::temporary);
        // Keep the first read defined even if the caller starts at a nonzero offset.
        (*this)["ruleState"] = vai::Tensor({ v, d, d }, vai::Dtype::Fp32)
                                   .setFloats(std::vector<float>(v * d * d, 0.0f));
    }

    void setKvCacheCounter(eva::Buffer buffer) { counter_ = buffer; }

    void prepare() override
    {
        const auto [k, v, d] = cfg_;
        const auto& x = (*this)["in0"];
        if (x.shape().size() != 2 || !x.shape()[0] || x.shape()[0] > 4096)
            throw std::invalid_argument("Expected DeltaRule input [T,C] with 1 <= T <= 4096");
        const uint32_t t = x.shape()[0];
        check("in0", t, (2 * k + v) * d);
        check("a", t, v);
        check("b", t, v);
        check("A_log", v);
        check("dt_bias", v);
        check("ruleState", v, d, d);

        (*this)["out0"] = vai::Tensor({ t, v * d }, vai::Dtype::Fp32);
        (*this)["beta"] = vai::Tensor({ t, v }, vai::Dtype::Fp32);
        (*this)["g"] = vai::Tensor({ t, v }, vai::Dtype::Fp32);
        (*this)["scales"] = vai::Tensor({ t, k, 2 }, vai::Dtype::Fp32);
        // Only allocate a separate diagnostic snapshot when a consumer requests it.
        snapshot_ = !slot("state").connections().empty();
        (*this)["state"] = snapshot_ ? vai::Tensor({ v, d, d }, vai::Dtype::Fp32)
                                     : (*this)["ruleState"];
        if (!gates_)
        {
            gates_ = pipelinePool().request(EXPERIMENTAL_QWEN38_SHADER_OUTPUT_DIR, "delta-gates", {}, {});
            rule_ = pipelinePool().request(EXPERIMENTAL_QWEN38_SHADER_OUTPUT_DIR, "delta-rule",
                                           { eva::constant_id<0>(d) });
            gateSet_ = vai::gVaiDestSetPool(gates_.descSetLayout(0));
            ruleSet_ = vai::gVaiDestSetPool(rule_.descSetLayout(0));
        }
    }

    void run(eva::CommandBuffer cmd) override
    {
        const auto [k, v, d] = cfg_;
        const uint32_t t = (*this)["in0"].shape()[0];
        auto buf = [this](const char* name) { return (*this)[name].buffer(); };
        const auto beta = buf("beta"), g = buf("g"), scales = buf("scales");
        const auto output = buf("out0"), history = buf("ruleState");
        const auto write = eva::SYNC_SCOPE::COMPUTE_WRITE;
        const auto read = eva::SYNC_SCOPE::COMPUTE_READ;

        gateSet_.write({ buf("in0"), buf("a"), buf("b"), buf("A_log"), buf("dt_bias"),
                         beta, g, scales });
        const uint32_t gateArgs[] = { t, k, v, d };
        cmd.bindPipeline(gates_)
            .bindDescSets({ gateSet_ })
            .setPushConstants(0, sizeof(gateArgs), gateArgs)
            .dispatch(CEIL_DIV(t * v, 64u), 1)
            .barrier(write / beta / read)
            .barrier(write / g / read)
            .barrier(write / scales / read);

        ruleSet_.write({ buf("in0"), beta, g, scales, history, output, buf("state"), counter_ });
        const uint32_t ruleArgs[] = { t, k, v, snapshot_ };
        cmd.bindPipeline(rule_)
            .bindDescSets({ ruleSet_ })
            .setPushConstants(0, sizeof(ruleArgs), ruleArgs)
            .dispatch(CEIL_DIV(d, 64u), v)
            .barrier(write / output / read)
            .barrier(write / history / read);
        if (snapshot_)
            cmd.barrier(write / buf("state") / read);
    }

private:
    template<class... Dims>
    void check(const char* name, Dims... dims) const
    {
        const auto& tensor = (*this)[name];
        if (!tensor.isShapeOf(dims...) || tensor.dtype() != vai::Dtype::Fp32)
            throw std::invalid_argument(std::string("Invalid FP32 DeltaRule tensor: ") + name);
    }

    Config cfg_;
    bool snapshot_ = false;
    eva::Buffer counter_;
    eva::ComputePipeline gates_, rule_;
    eva::DescriptorSet gateSet_, ruleSet_;
};

}   // namespace model::experimental::qwen38::node

#endif

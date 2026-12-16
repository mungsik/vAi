#include "python/bindings/nodes/bind-node.h"
#include "models/experimental/qwen38/groups/gated-deltanet.h"
#include "vai/nodes/add.h"

namespace pyvai {
namespace {

// Single-layer reference harness. The optional surrounding RMSNorm and add
// exercise the decoder boundary without depending on a particular model loader.
class BlockNet : public vai::NeuralNet
{
    model::experimental::qwen38::group::GatedDeltaNetBlock block_;
    vai::node::RmsNorm preNorm_{ { .eps = 1e-6f } };
    vai::node::Add residual_;
    bool decoder_;
    uint32_t position_ = 0;
    bool started_ = false;
    eva::Buffer counter_;
    vai::Tensor result_, gated_, state_;

public:
    BlockNet(uint32_t hidden, uint32_t keys, uint32_t values, uint32_t dim, bool decoder)
    : NeuralNet({ .wDefaultDtype = vai::Dtype::Fp32, .oDefaultDtype = vai::Dtype::Fp32 })
    , block_({ hidden, keys, values, dim })
    , decoder_(decoder)
    {
        if (decoder_)
        {
            input("in0") - preNorm_ - block_ - residual_ - output("out0");
            input("in0") - "in1" / residual_;
        }
        else
            input("in0") - block_ - output("out0");
        block_.gated - output("gated");
        block_.rule / "state" - output("state");
        block_.setFp32(dtypeKey());
        counter_ = device().createBuffer({
            .size = sizeof(uint32_t),
            .usage = eva::BUFFER_USAGE::UNIFORM_BUFFER,
            .reqMemProps = eva::MEMORY_PROPERTY::HOST_VISIBLE | eva::MEMORY_PROPERTY::HOST_COHERENT,
        });
        block_.setKvCacheCounter(counter_);
        setCount(0);
    }

    ~BlockNet()
    {
        sync();
        counter_.destroy();
    }

    uint32_t count() { return *reinterpret_cast<const uint32_t*>(counter_.map()); }

    void setCount(uint32_t n)
    {
        sync();
        if (!n) position_ = 0;
        *reinterpret_cast<uint32_t*>(counter_.map()) = n;
    }

    void setWeight(const std::string& name, const vai::Tensor& w)
    {
        if (started_)
            throw std::runtime_error("Load weights before the first forward");
        if (decoder_ && name == "input_norm")
        {
            if (!w.isShapeOf(block_.cfg.hiddenSize) || w.dtype() != vai::Dtype::Fp32 ||
                (!w.hasHostData() && !w.gpuBufferBound()))
                throw std::invalid_argument("Expected effective FP32 input_norm scale [hidden_size]");
            preNorm_["scale"] = w;
        }
        else
            block_.setWeight(name, w);
    }

    vai::Tensor forward(const vai::Tensor& x)
    {
        if (count() && count() != position_)
            throw std::invalid_argument("Expected position zero or the previous stream length");
        if (!x.isShapeOf(-1, block_.cfg.hiddenSize) || !x.validShape() ||
            x.dtype() != vai::Dtype::Fp32 || (!x.hasHostData() && !x.gpuBufferBound()) ||
            x.shape()[0] > 4096 || count() > 4096 - x.shape()[0])
            throw std::invalid_argument("Expected FP32 [T,hidden_size] within the 4096-token context");
        if (!started_)
        {
            block_.validateWeights();
            if (decoder_ && !preNorm_.hasScale())
                throw std::invalid_argument("missing input_norm");
            started_ = true;
        }
        (*this)({ { "in0", x } }, { { "out0", &result_ }, { "gated", &gated_ }, { "state", &state_ } });
        sync();
        position_ = count() + x.shape()[0];
        return result_;
    }

    vai::Tensor ruleState() const { return state_; }
    vai::Tensor gatedNorm() const { return gated_; }
};

}   // namespace

static void bindBlock(nb::module_& m)
{
    nb::class_<BlockNet, vai::NeuralNet>(m, "GatedDeltaNet")
        .def(nb::init<uint32_t, uint32_t, uint32_t, uint32_t, bool>(),
             nb::arg("hidden_size"), nb::arg("key_heads"), nb::arg("value_heads"),
             nb::arg("head_dim"), nb::arg("decoder_residual") = false)
        .def("set_weight", &BlockNet::setWeight)
        .def_prop_rw("kv_cache_count", &BlockNet::count, &BlockNet::setCount)
        .def("reset_cache", [](BlockNet& net) { net.setCount(0); })
        .def("__call__", &BlockNet::forward, nb::arg("in0"), nb::keep_alive<0, 1>())
        .def("rule_state", &BlockNet::ruleState, nb::keep_alive<0, 1>())
        .def("gated_norm", &BlockNet::gatedNorm, nb::keep_alive<0, 1>());
}
PYVAI_MODEL_NODE_BINDING(qwen38, bindBlock);

}   // namespace pyvai

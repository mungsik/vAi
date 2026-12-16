#include "python/bindings/nodes/bind-node.h"
#include "models/experimental/qwen38/nodes/causal-conv.h"

#include "counted-node.h"

namespace pyvai {

using PyCausalConv = qwen38::CountedNode<model::experimental::qwen38::node::CausalConv>;

static void bindCausalConv(nb::module_& m)
{
    using C = PyCausalConv::Config;
    bindNode<PyCausalConv>(
        m,
        "CausalConvNode",
        "FP32 depthwise causal convolution and SiLU on QKV [T,C]. "
        "Weight [C,4] stores the oldest tap first.",
        required("channels", &C::channels)
            .check([](uint32_t c) { return c >= 1 && c <= 10240; }, "must be in [1, 10240]"))
        .def_prop_rw("kv_cache_count", &PyCausalConv::count, &PyCausalConv::writeCount,
                     "Tokens processed before the next forward. Zero resets history.");
}
PYVAI_MODEL_NODE_BINDING(qwen38, bindCausalConv);

}   // namespace pyvai

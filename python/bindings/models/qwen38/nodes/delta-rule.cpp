#include "python/bindings/nodes/bind-node.h"
#include "models/experimental/qwen38/nodes/delta-rule.h"
#include "counted-node.h"

namespace pyvai {

static void bindDeltaRule(nb::module_& m)
{
    using Rule = qwen38::CountedNode<model::experimental::qwen38::node::DeltaRule>;
    using C = Rule::Config;
    bindNode<Rule>(
        m,
        "DeltaRuleNode",
        "FP32 gated delta recurrence on flattened QKV, a and b. Outputs out0, beta, g "
        "and optional state [value_heads, head_dim, head_dim].",
        required("key_heads", &C::keyHeads),
        required("value_heads", &C::valueHeads),
        required("head_dim", &C::headDim))
        .def_prop_rw("kv_cache_count", &Rule::count, &Rule::writeCount,
                     "Tokens processed before the next forward. Zero resets recurrent state.");
}
PYVAI_MODEL_NODE_BINDING(qwen38, bindDeltaRule);

}   // namespace pyvai

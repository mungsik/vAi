/*=============================================================================
  Qwen3.8's full-attention mixer (transformers Qwen3_5Attention)
=============================================================================*/

#ifndef EXPERIMENTAL_QWEN38_GROUPS_ATTENTION_H
#define EXPERIMENTAL_QWEN38_GROUPS_ATTENTION_H

#include "vai/nodes/activation.h"
#include "vai/nodes/attention.h"
#include "vai/nodes/cache-manager.h"
#include "vai/nodes/identity.h"
#include "vai/nodes/linear.h"
#include "vai/nodes/mul.h"
#include "vai/nodes/reshape.h"
#include "vai/nodes/rms-norm.h"
#include "vai/nodes/rope.h"
#include "vai/nodes/slice.h"

#include <optional>


namespace model::experimental::qwen38 {


struct GatedAttentionConfig
{
    uint32_t embedDim;
    uint32_t headDim;
    uint32_t numQHeads;
    uint32_t numKVHeads;
    float normEps;               // q_norm / k_norm
    vai::RopeConfig ropeCfg;     // rotaryDim set: partial RoPE, run by the Rope nodes
    uint32_t kvCacheSize = 0;    // tokens the KV cache holds; 0 = no cache
    vai::Dtype kvCacheDtype = vai::Dtype::None;
};


/////////////////////////////////////////////////////////////////////////////////////////
// GatedAttention - GQA with per-head QK norm, partial MRoPE and a sigmoid output gate
// Input:  in0 [Tq, embedDim]    (after input_layernorm); optional residual, same shape
// Output: out0 [Tq, embedDim]   o_proj's output (+ residual)
//
// transformers:
//   q, gate = chunk(q_proj(x).view(T, Hq, 2 * Dh), 2)        per head [q_h | g_h]
//   q = rope(q_norm(q)), k = rope(k_norm(k_proj(x))), v = v_proj(x)
//   o = o_proj(attention(q, k, v) * sigmoid(gate))
//
// The loader lays q_proj's rows out as [every head's query | every head's gate], so
// projQ's output viewed as [Tq, 2 Hq, Dh] holds the queries in heads [0, Hq) and the
// gates in [Hq, 2 Hq), and two Slices cut them apart.
//
// RoPE turns only the leading rotaryDim dims of a head, which the RoPE fused into
// Attention and CacheManager cannot do: Rope nodes turn Q and K ahead of them and the
// two run without a ropeCfg of their own.
/////////////////////////////////////////////////////////////////////////////////////////
struct GatedAttention : public vai::NodeGroup
{
    using Config = GatedAttentionConfig;

    uint32_t D, Dh, Hq, Hkv;

    vai::node::Identity input;
    vai::node::Linear projQ, projK, projV;   // Q: [Tq, D] -> [Tq, 2*Hq*Dh] (queries, then gates); K/V: -> [Tq, Hkv*Dh]
    vai::node::Reshape splitQ, splitK, splitV;   // [Tq, 2*Hq, Dh], [Tq, Hkv, Dh]
    vai::node::Slice query, gate;                // [Tq, Hq, Dh] each
    vai::node::RmsNorm normQ, normK;             // per head, in place
    vai::node::Rope ropeQ, ropeK;                // the leading rotaryDim dims of each head
    vai::node::CacheManager cacheMgr;            // K / V laid out head-major, into the cache with one
    vai::node::Attention attn;                   // -> [Tq, Hq, Dh]
    vai::node::Activation gateAct;               // sigmoid(gate), in place
    vai::node::Mul gated;                        // attention * sigmoid(gate)
    vai::node::Reshape mergeOut;                 // -> [Tq, Hq*Dh]
    vai::node::Linear projOut;                   // -> [Tq, D]

    GatedAttention(Config config)
    : D(config.embedDim)
    , Dh(config.headDim)
    , Hq(config.numQHeads)
    , Hkv(config.numKVHeads)
    , projQ({ .inDim = D, .outDim = 2 * Hq * Dh })
    , projK({ .inDim = D, .outDim = Hkv * Dh })
    , projV({ .inDim = D, .outDim = Hkv * Dh })
    , splitQ({ 2 * Hq, Dh }, 1)
    , splitK({ Hkv, Dh }, 1)
    , splitV({ Hkv, Dh }, 1)
    , query({ .axis = -2, .start = 0, .count = Hq })
    , gate({ .axis = -2, .start = Hq, .count = Hq })
    , normQ({ .eps = config.normEps, .inPlace = true })
    , normK({ .eps = config.normEps, .inPlace = true })
    , ropeQ({ .cfg = config.ropeCfg, .headDim = Dh, .tokenMajor = true })
    , ropeK({ .cfg = config.ropeCfg, .headDim = Dh, .tokenMajor = true })
    , cacheMgr({
          .headDim = Dh,
          .numKVHeads = Hkv,
          .headFirst = true,
          .kvCacheSize = config.kvCacheSize,
          .kvCacheDtype = config.kvCacheDtype,
      })
    , attn({
          .headDim = Dh,
          .numQHeads = Hq,
          .numKVHeads = Hkv,
          .kvHeadFirst = true,
      })
    , gateAct({ .actType = vai::ActType::Sigmoid, .inPlace = true })
    , mergeOut({ Hq * Dh }, 2)
    , projOut({ .inDim = Hq * Dh, .outDim = D })
    {
        VAI_ASSERT(config.ropeCfg.rotaryDim != 0 && config.ropeCfg.rotaryDim < Dh);

        // clang-format off
        input - projQ - splitQ - query - normQ - ropeQ                          - "Q"/attn;
                        splitQ - gate  - gateAct                                - "in1"/gated;
        input - projK - splitK - normK - ropeK         - "K"/cacheMgr/"outK"    - "K"/attn;
        input - projV - splitV                         - "V"/cacheMgr/"outV"    - "V"/attn - "in0"/gated;
        gated - mergeOut - projOut;
        // clang-format on

        if (config.kvCacheSize > 0)
            attn.setKeyCount(cacheMgr.endPos());

        defineSlot("in0", input.slot("in0"));
        defineSlot("residual", projOut.slot("residual"));
        defineSlot("out0", projOut.slot("out0"));
    }

    // Each token's MRoPE (t, h, w) rows for this forward, [Tq, 3] uint.
    void setPositions(eva::Buffer buffer)
    {
        ropeQ.setPositions(buffer);
        ropeK.setPositions(buffer);
    }

    void setCausalMask(eva::Buffer buffer) { attn.setCausalMask(buffer); }
};


}   // namespace model::experimental::qwen38

#endif   // EXPERIMENTAL_QWEN38_GROUPS_ATTENTION_H

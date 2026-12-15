/*=============================================================================
  Qwen3.8's text decoder: Gated DeltaNet blocks and full-attention blocks, 3 : 1
=============================================================================*/

#ifndef EXPERIMENTAL_QWEN38_GROUPS_DECODER_H
#define EXPERIMENTAL_QWEN38_GROUPS_DECODER_H

#include "models/experimental/qwen38/config.h"
#include "models/experimental/qwen38/groups/attention.h"
#include "vai/groups/gated-feed-forward.h"
#include "vai/nodes/identity.h"
#include "vai/nodes/rms-norm.h"
#include "vai/nodes/slice.h"

#include <optional>
#include <vector>


namespace model::experimental::qwen38 {


/////////////////////////////////////////////////////////////////////////////////////////
// AttentionBlock - Qwen3_5DecoderLayer with layer_type full_attention
// Input:  in0 [T, D], the residual stream
// Output: out0 [T, D], its T 1 under sliceLastRow
//
// h = attn(norm1(in0)) + in0,  out0 = ffn(norm2(h)) + h
//
// Both adds ride the branch's last projection ("residual"), as in vai's TransformerBlock;
// the net keeps those projections' outputs, the residual stream, in fp32 (tuneDtypes).
/////////////////////////////////////////////////////////////////////////////////////////
struct AttentionBlock : public vai::NodeGroup
{
    struct Config
    {
        vai::TransformerConfig base;
        uint32_t kvCacheSize = 0;
        vai::Dtype kvCacheDtype = vai::Dtype::None;
        bool sliceLastRow = false;   // carry only the last row past the attention
    };

    vai::node::Identity input;
    vai::node::RmsNorm norm1;
    GatedAttention attn;
    std::optional<vai::node::Slice> lastRow;
    vai::node::RmsNorm norm2;
    vai::group::GatedFeedForward ffn;

    AttentionBlock(Config config)
    : norm1({ .eps = config.base.normEps })
    , attn({
          .embedDim = config.base.embedDim,
          .headDim = config.base.headDim,
          .numQHeads = config.base.numQHeads,
          .numKVHeads = config.base.numKVHeads,
          .normEps = config.base.normEps,
          .ropeCfg = *config.base.ropeCfg,
          .kvCacheSize = config.kvCacheSize,
          .kvCacheDtype = config.kvCacheDtype,
      })
    , norm2({ .eps = config.base.normEps })
    , ffn({
          .inDim = config.base.embedDim,
          .hiddenDim = config.base.ffnHiddenDim,
          .outDim = config.base.embedDim,
          .actType = config.base.ffnActType,
          .fuseGlu = config.base.ffnFuseGlu,
      })
    {
        if (config.sliceLastRow)
            lastRow.emplace(vai::node::Slice::Config{ .axis = -2, .start = -1 });

        // clang-format off
        input - norm1 -    attn - lastRow - norm2 -    ffn;
        input - "residual"/attn - lastRow - "residual"/ffn;
        // clang-format on

        defineSlot("in0", input.slot("in0"));
        defineSlot("out0", ffn.slot("out0"));
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// DeltaNetStub - stands in for the Gated DeltaNet block (groups/gated-deltanet.h, A)
// until it lands: out0 = in0. Its interface is the one the real block keeps:
//   in0 / out0 [T, D], the residual stream, both residual adds inside the block;
//   weights from DeltaNetBlockWeights; resetState() at a new sequence.
// With it the decoder builds and runs, but only the attention blocks compute.
/////////////////////////////////////////////////////////////////////////////////////////
struct DeltaNetStub : public vai::NodeGroup
{
    struct Config
    {
        vai::TransformerConfig base;
        DeltaNetConfig deltaNet;
        bool sliceLastRow = false;
    };

    vai::node::Identity input;
    std::optional<vai::node::Slice> lastRow;

    DeltaNetStub(Config config)
    {
        if (config.sliceLastRow)
            lastRow.emplace(vai::node::Slice::Config{ .axis = -2, .start = -1 });
        input - lastRow;
        defineSlot("in0", input.slot("in0"));
        defineSlot("out0", lastRow ? lastRow->slot("out0") : input.slot("out0"));
    }

    void resetState() {}
};


/////////////////////////////////////////////////////////////////////////////////////////
// Decoder - the blocks in checkpoint order and the final norm
// Input:  in0 [T, D]   the token (and image) embeddings
// Output: out0 [T, D], its T 1 under sliceLastRow
//
// Block i attends where (i + 1) % fullAttentionInterval == 0 (layer_types), else runs
// DeltaNet: three DeltaNet blocks, then one attention block, 16 times over in the 27B.
/////////////////////////////////////////////////////////////////////////////////////////
template <typename DeltaNetBlock = DeltaNetStub>
struct Decoder : public vai::NodeGroup
{
    struct Config
    {
        ModelConfig model;
        uint32_t kvCacheSize = 0;
        vai::Dtype kvCacheDtype = vai::Dtype::None;
        bool sliceLastRow = false;   // the last block carries only the last row
    };

    std::vector<AttentionBlock> attnBlocks;   // in block order
    std::vector<DeltaNetBlock> deltaBlocks;   // in block order
    vai::node::RmsNorm finalNorm;

    Decoder(Config config)
    : finalNorm({ .eps = config.model.language.normEps, .inPlace = true })
    {
        const ModelConfig& m = config.model;
        const uint32_t L = m.language.nBlocks;
        VAI_ASSERT(L >= 1);

        uint32_t nAttn = 0;
        for (uint32_t i = 0; i < L; ++i)
            nAttn += m.isAttentionBlock(i);
        attnBlocks.reserve(nAttn);   // the blocks' slots point back at them: no reallocation
        deltaBlocks.reserve(L - nAttn);

        std::vector<vai::NodeGroup*> order;
        for (uint32_t i = 0; i < L; ++i)
        {
            const bool last = i == L - 1;
            if (m.isAttentionBlock(i))
                order.push_back(&attnBlocks.emplace_back(AttentionBlock::Config{
                    .base = m.language,
                    .kvCacheSize = config.kvCacheSize,
                    .kvCacheDtype = config.kvCacheDtype,
                    .sliceLastRow = config.sliceLastRow && last,
                }));
            else
                order.push_back(&deltaBlocks.emplace_back(typename DeltaNetBlock::Config{
                    .base = m.language,
                    .deltaNet = m.deltaNet,
                    .sliceLastRow = config.sliceLastRow && last,
                }));
        }

        for (size_t i = 1; i < order.size(); ++i)
            *order[i - 1] - *order[i];
        *order.back() - finalNorm;

        defineSlot("in0", order.front()->slot("in0"));
        defineSlot("out0", finalNorm.slot("out0"));
    }

    // Each token's MRoPE (t, h, w) rows for this forward, [T, 3] uint.
    void setPositions(eva::Buffer buffer)
    {
        for (auto& b : attnBlocks)
            b.attn.setPositions(buffer);
    }

    void setCausalMask(eva::Buffer buffer)
    {
        for (auto& b : attnBlocks)
            b.attn.setCausalMask(buffer);
    }

    // A new sequence: the DeltaNet states start from zero. (The KV caches restart by their counters.)
    void resetState()
    {
        for (auto& b : deltaBlocks)
            b.resetState();
    }
};


}   // namespace model::experimental::qwen38

#endif   // EXPERIMENTAL_QWEN38_GROUPS_DECODER_H

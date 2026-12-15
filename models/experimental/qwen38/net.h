/*=============================================================================
  Qwen3.8's text model: embedding, the hybrid decoder, lm head, greedy pick
  Reference    transformers 5.26.0, Qwen3_5ForConditionalGeneration

  Text only so far: the vision encoder joins it at the image placeholders later
  (qwen3vl's VisionEncoder, DeepStack off). Until groups/gated-deltanet.h lands,
  the DeltaNet blocks are DeltaNetStub, so the decoder runs but does not match
  the original model.
=============================================================================*/

#ifndef EXPERIMENTAL_QWEN38_NET_H
#define EXPERIMENTAL_QWEN38_NET_H

#include "models/experimental/qwen38/config.h"
#include "models/experimental/qwen38/groups/decoder.h"
#include "models/experimental/qwen38/qwen-weights.h"
#include "vai/engine/neural-net.h"
#include "vai/nodes/argmax.h"
#include "vai/nodes/linear.h"
#include "vai/nodes/token-embedding.h"

#include <algorithm>
#include <cstdint>


namespace model::experimental::qwen38 {


struct RuntimeConfig
{
    vai::Dtype kvCacheDtype = vai::Dtype::Fp16;
    uint32_t maxRuntimeContext = 4096;   // prompt + generated tokens; the KV caches hold this many
};


// The DeltaNet block the decoder runs: groups/gated-deltanet.h's GatedDeltaNetBlock once it lands.
using DeltaNetBlock = DeltaNetStub;


struct Net : public vai::NeuralNet
{
    ModelConfig modelCfg;
    RuntimeConfig runtimeCfg;
    uint32_t maxRuntimeContext;

    vai::node::TokenEmbedding embedding;
    Decoder<DeltaNetBlock> decoder;   // the last block carries only the last row: the lm head reads one
    vai::node::Linear lmHead;
    vai::node::Argmax argmax;          // greedy (do_sample=False)

    eva::Buffer causalMask;
    eva::Buffer tokenPositions;   // [T, 3], each token's MRoPE (t, h, w) for this forward

    Net(const vai::NeuralNetConfig& netCfg, const ModelConfig& modelCfg, const RuntimeConfig& runtimeCfg = {})
    : NeuralNet(netCfg)
    , modelCfg(modelCfg)
    , runtimeCfg(runtimeCfg)
    , maxRuntimeContext(std::min(runtimeCfg.maxRuntimeContext, modelCfg.maxTrainedContext))
    , embedding({ .vocabSize = modelCfg.vocabSize, .embedDim = modelCfg.language.embedDim })
    , decoder({
          .model = modelCfg,
          .kvCacheSize = maxRuntimeContext,
          .kvCacheDtype = runtimeCfg.kvCacheDtype,
          .sliceLastRow = true,
      })
    , lmHead({ .inDim = modelCfg.language.embedDim, .outDim = modelCfg.vocabSize })
    {
        this->runtimeCfg.maxRuntimeContext = maxRuntimeContext;

        input("inTokenIds") - embedding - decoder - lmHead - argmax - output("nextTokenId");

        causalMask = vai::createCausalMask(device(), 1);
        decoder.setCausalMask(causalMask);

        tokenPositions = device().createBuffer({
            .size = maxRuntimeContext * 3 * sizeof(uint32_t),
            .usage = eva::BUFFER_USAGE::STORAGE_BUFFER,
            .reqMemProps = eva::MEMORY_PROPERTY::DEVICE_LOCAL | eva::MEMORY_PROPERTY::HOST_VISIBLE |
                           eva::MEMORY_PROPERTY::HOST_COHERENT,
        });
        decoder.setPositions(tokenPositions);

        selectDtypes<"base">();
    }

    // Weights from readWeights() into the nodes. The DeltaNet blocks take theirs once they exist.
    void load(const qwen::Weights& w)
    {
        embedding["weight"] = w.embedding;
        for (size_t i = 0; i < decoder.attnBlocks.size(); ++i)
        {
            const qwen::AttentionBlockWeights& a = w.attnBlocks[i];
            AttentionBlock& b = decoder.attnBlocks[i];
            b.norm1["scale"] = a.norm1;
            b.attn.projQ["weight"] = a.projQGate;
            b.attn.projK["weight"] = a.projK;
            b.attn.projV["weight"] = a.projV;
            b.attn.normQ["scale"] = a.normQ;
            b.attn.normK["scale"] = a.normK;
            b.attn.projOut["weight"] = a.projOut;
            b.norm2["scale"] = a.norm2;
            b.ffn.gateValue["weight"] = a.ffn.gateValue;
            b.ffn.out["weight"] = a.ffn.out;
        }
        decoder.finalNorm["scale"] = w.finalNorm;
        lmHead["weight"] = w.lmHead;
    }

    // Input: promptTokenIds [T] uint32, on the host; text only for now.
    // Output: nextTokenId [1], the first generated token.
    void prefill(const vai::Tensor& promptTokenIds, vai::Tensor* nextTokenId)
    {
        VAI_ASSERT(nextTokenId && promptTokenIds.hasHostData());
        const uint32_t T = promptTokenIds.shape()[0];
        VAI_ASSERT(tokensSoFar_ + T <= maxRuntimeContext);

        sync();   // the GPU may still be reading the positions
        // Text sits at the next position on all three MRoPE axes (images will spread over h and w).
        uint32_t* pos = (uint32_t*)tokenPositions.map();
        for (uint32_t n = 0; n < T; ++n)
            pos[3 * n] = pos[3 * n + 1] = pos[3 * n + 2] = nextPosition_++;

        step(promptTokenIds, nextTokenId);
    }

    // Input / output: inoutTokenId [1], the previous token replaced by the next.
    void decode(vai::Tensor* inoutTokenId)
    {
        VAI_ASSERT(inoutTokenId && tokensSoFar_ < maxRuntimeContext);
        sync();
        uint32_t* pos = (uint32_t*)tokenPositions.map();
        pos[0] = pos[1] = pos[2] = nextPosition_++;
        step(*inoutTokenId, inoutTokenId);
    }

    // A new sequence: empty KV caches, zero DeltaNet states, positions from 0.
    void resetCache()
    {
        sync();   // the GPU may still be reading the caches' counts
        for (auto& b : decoder.attnBlocks)
            *(uint32_t*)b.attn.cacheMgr.endPos().map() = 0;
        decoder.resetState();
        tokensSoFar_ = 0;
        nextPosition_ = 0;
    }

    uint32_t tokensSoFar() const { return tokensSoFar_; }

    // "base": the residual stream (the embedding and the outputs the residual adds land in) and the
    // logits in fp32. "acc32": that, and every Linear of the attention blocks summing in fp32.
    template <vai::FixedString Name>
    void tuneDtypes(vai::DtypeTuner& tune) = delete;

private:
    uint32_t tokensSoFar_ = 0;
    uint32_t nextPosition_ = 0;

    void step(const vai::Tensor& inTokenIds, vai::Tensor* nextTokenId)
    {
        tokensSoFar_ += inTokenIds.shape()[0];
        (*this)({ { "inTokenIds", inTokenIds } }, { { "nextTokenId", nextTokenId } }, false);
    }
};


template <>
inline void Net::tuneDtypes<"base">(vai::DtypeTuner& tune)
{
    tune(embedding.oDtype(), vai::Dtype::Fp32);
    for (auto& b : decoder.attnBlocks)
    {
        tune(b.attn.projOut.oDtype(), vai::Dtype::Fp32);
        tune(b.ffn.out.oDtype(), vai::Dtype::Fp32);
    }
    tune(lmHead.oDtype(), vai::Dtype::Fp32);   // Argmax reads fp32 logits
}

template <>
inline void Net::tuneDtypes<"acc32">(vai::DtypeTuner& tune)
{
    tuneDtypes<"base">(tune);
    for (auto& b : decoder.attnBlocks)
        for (vai::node::Linear* lin : { &b.attn.projQ, &b.attn.projK, &b.attn.projV, &b.attn.projOut,
                                        &b.ffn.gateValue, &b.ffn.out })
            tune(lin->accDtype(), vai::Dtype::Fp32);
    tune(lmHead.accDtype(), vai::Dtype::Fp32);
}


}   // namespace model::experimental::qwen38

#endif   // EXPERIMENTAL_QWEN38_NET_H

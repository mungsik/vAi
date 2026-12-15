/*=============================================================================
  Model        Qwen3.8 (27B), and a 4-block random-weight model of its shapes
               (tools/make_tiny_model.py) for quick checks
  Reference    transformers 5.26.0, Qwen3_5ForConditionalGeneration
=============================================================================*/

#ifndef EXPERIMENTAL_QWEN38_CONFIG_H
#define EXPERIMENTAL_QWEN38_CONFIG_H

#include "vai/groups/transformer.h"
#include <cstdint>


namespace model::experimental::qwen38 {


// Gated DeltaNet, the linear-attention mixer of the blocks that do not attend.
struct DeltaNetConfig
{
    uint32_t numKHeads = 16;   // query and key heads
    uint32_t numVHeads = 48;   // value heads; each key head serves numVHeads / numKHeads of them
    uint32_t headKDim = 128;
    uint32_t headVDim = 128;
    uint32_t convLen = 4;      // the causal depthwise conv over [q | k | v]

    constexpr uint32_t keyDim() const { return numKHeads * headKDim; }
    constexpr uint32_t valueDim() const { return numVHeads * headVDim; }
    constexpr uint32_t convChannels() const { return 2 * keyDim() + valueDim(); }   // in_proj_qkv's rows
};


struct ModelConfig
{
    const char* variant;                    // checkpoint folder under data/ckpts/qwen38/qwen/
    uint32_t patchSize = 16;
    uint32_t temporalPatchSize = 2;         // the patch conv spans two frames; an image is its own frame twice
    uint32_t mergeSize = 2;                 // patches per image token side
    uint32_t posTableSide = 48;             // the vision position table is posTableSide^2 rows (2304)
    uint32_t vocabSize = 248320;
    uint32_t imageTokenId = 248056;         // <|image_pad|>, one placeholder per image token
    uint32_t maxTrainedContext = 262144;    // the trained context, which caps the KV cache
    uint32_t fullAttentionInterval = 4;     // block i attends where (i + 1) % interval == 0, else runs DeltaNet
    uint32_t ropeDim = 64;                  // partial RoPE: only the first ropeDim of each 256-wide head turn
    DeltaNetConfig deltaNet;

    vai::TransformerConfig vision;
    vai::TransformerConfig language;   // the attention blocks; the DeltaNet blocks share the width, FFN and norm

    constexpr bool isAttentionBlock(uint32_t block) const { return (block + 1) % fullAttentionInterval == 0; }

    static constexpr ModelConfig _27B()
    {
        return {
            .variant = "27B",
            .vision = vm(27),
            .language = lm(64, 5120, 17408),
        };
    }

    // tools/make_tiny_model.py: the 27B's per-head shapes, 4 blocks (3 DeltaNet, 1 attention),
    // a narrower stream and FFN, 2 vision blocks. Random weights: for checks only.
    static constexpr ModelConfig Tiny()
    {
        return {
            .variant = "tiny",
            .vision = vm(2),
            .language = lm(4, 1024, 2048),
        };
    }

private:
    // The vision tower's width is the 27B's in both; only the block count differs.
    static constexpr vai::TransformerConfig vm(uint32_t nBlocks)
    {
        return {
            .nBlocks = nBlocks,
            .embedDim = 1152,
            .headDim = 72,
            .ffnHiddenDim = 4304,
            .ffnActType = vai::ActType::GeluTanh,
            .normEps = 1e-6f,
            .ropeCfg =
                vai::RopeConfig{
                    .posType = vai::RopePosType::Grid2D,
                    .base = 10000.0f,
                    .tileSize = 2,
                },
        };
    }

    // Attention: 24 query heads of 256 over 4 KV heads, QK norm, interleaved MRoPE on
    // the first 64 dims of each head (partial_rotary_factor 0.25, mrope_section 11/11/10).
    // q_proj also yields a per-head output gate, applied as sigmoid(gate) after attention.
    static constexpr vai::TransformerConfig lm(uint32_t nBlocks, uint32_t embedDim, uint32_t ffnHiddenDim)
    {
        return {
            .nBlocks = nBlocks,
            .embedDim = embedDim,
            .headDim = 256,
            .numQHeads = 24,
            .numKVHeads = 4,
            .ffnHiddenDim = ffnHiddenDim,
            .ffnActType = vai::ActType::Silu,
            .normEps = 1e-6f,
            .withQkNorm = true,
            .ropeCfg =
                vai::RopeConfig{
                    .posType = vai::RopePosType::MRoPE,
                    .base = 10000000.0f,
                    .mropeSection = { 11, 11, 10 },
                    .rotaryDim = 64,
                },
        };
    }
};


}   // namespace model::experimental::qwen38

#endif   // EXPERIMENTAL_QWEN38_CONFIG_H

/*=============================================================================
  Checkpoint   Each variant reads every *.safetensors in
               data/ckpts/qwen38/qwen/<ModelConfig::variant>/:
                 27B    Qwen/Qwen3.8-27B (bf16, 18 shards)
                 tiny   tools/make_tiny_model.py --out <dir> (fp32, random weights)
               The repository's tokenizer.json goes to data/tokenizers/qwen38/.
               No conversion script: the weights are already safetensors.

  Loading is two steps. readWeights() maps every checkpoint tensor to its place
  in Weights and applies the transforms the graph wants (below); it needs no
  net, so it is checked on its own (tools/check-weights.cpp against
  tools/check_weights.py). loadWeights(net) then hands those tensors to the
  nodes' slots; it lands with net.h.

  Transforms, each from transformers' modeling_qwen3_5.py:
    - Qwen3_5RMSNorm (input/post-attention, q_norm, k_norm, final norm) computes
      x * (1 + w): the scale is stored as 1 + w.
    - Qwen3_5RMSNormGated (linear_attn.norm) computes w * x: stored as is.
    - q_proj interleaves each head's query and output gate, [q_h | g_h] per head
      of 2 * headDim rows. Its rows are regrouped to [all q | all g], so one
      Linear yields both and a Slice parts them.
    - conv1d [C, 1, L] -> [C, L].
    - A_log -> -exp(A_log) in fp32, the decay rate g = -exp(A_log) * softplus(a + dt_bias) uses.
    - gate_proj and up_proj stack into one [2F, D] projection, gate first.
    - The patch conv's two temporal taps sum to one [D, C*P*P] kernel (an image
      is its own frame twice), as in qwen3vl.
  The mtp.* tensors (the multi-token-prediction layer, for speculative decoding)
  are not loaded.
=============================================================================*/

#ifndef EXPERIMENTAL_QWEN38_QWEN_WEIGHTS_H
#define EXPERIMENTAL_QWEN38_QWEN_WEIGHTS_H

#include "config.h"
#include "vai/engine/safetensors-parser.h"
#include "vai/engine/weights.h"
#include <cmath>
#include <cstring>
#include <filesystem>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>


namespace model::experimental::qwen38::qwen {


/////////////////////////////////////////////////////////////////////////////////////////
// TrackedCheckpoint - vai::Checkpoint that checks each tensor's shape and records
// which tensors were read, so a loader can prove it left none behind.
/////////////////////////////////////////////////////////////////////////////////////////
class TrackedCheckpoint
{
    vai::Checkpoint ckpt_;
    std::set<std::string> all_;
    std::set<std::string> used_;

public:
    explicit TrackedCheckpoint(const std::string& dir)
    : ckpt_(dir)
    {
        for (const auto& entry : std::filesystem::directory_iterator(dir))
            if (entry.path().extension() == ".safetensors")
                for (std::string& key : vai::SafetensorsParser(entry.path().string().c_str()).getTensorNames())
                    all_.insert(std::move(key));
    }

    // The tensor under key, which must have this shape.
    vai::SafetensorRef take(const std::string& key, const std::vector<uint32_t>& shape)
    {
        vai::SafetensorRef ref = ckpt_[key];
        if (ref.getShape() != shape)
        {
            std::string got, want;
            for (uint32_t d : ref.getShape())
                got += std::to_string(d) + ",";
            for (uint32_t d : shape)
                want += std::to_string(d) + ",";
            throw std::runtime_error("qwen38: " + key + " has shape [" + got + "], expected [" + want + "]");
        }
        used_.insert(key);
        return ref;
    }

    const std::set<std::string>& all() const { return all_; }

    // The tensor under key, not counted as taken: for inspection only.
    vai::SafetensorRef peek(const std::string& key) const { return ckpt_[key]; }

    // Tensors never taken, other than those under a prefix in skipped.
    std::vector<std::string> unused(const std::vector<std::string>& skipped = {}) const
    {
        std::vector<std::string> out;
        for (const std::string& key : all_)
        {
            if (used_.count(key))
                continue;
            bool skip = false;
            for (const std::string& prefix : skipped)
                skip |= key.rfind(prefix, 0) == 0;
            if (!skip)
                out.push_back(key);
        }
        return out;
    }
};

// Checkpoint prefixes readWeights leaves alone on purpose.
inline const std::vector<std::string> kSkippedPrefixes = { "mtp." };


/////////////////////////////////////////////////////////////////////////////////////////
// Weights - every tensor the graph takes, already in the layout its node reads.
// Matrices are [out, in] at wDt; norm scales, -exp(A_log) and dt_bias are Fp32.
/////////////////////////////////////////////////////////////////////////////////////////
struct FfnWeights
{
    vai::Tensor gateValue;   // [2F, D]: gate_proj rows, then up_proj rows
    vai::Tensor out;         // [D, F]: down_proj
};

struct DeltaNetBlockWeights
{
    vai::Tensor norm1;        // [D] Fp32, 1 + input_layernorm
    vai::Tensor inProjQKV;    // [2*Kd + Vd, D]: rows q (Kd), k (Kd), v (Vd); Kd = 16 * 128, Vd = 48 * 128
    vai::Tensor inProjZ;      // [Vd, D]: the output gate z
    vai::Tensor inProjB;      // [Hv, D]: beta = sigmoid(b)
    vai::Tensor inProjA;      // [Hv, D]: a, into the decay g
    vai::Tensor convWeight;   // [2*Kd + Vd, L]: depthwise causal conv over the in_proj_qkv rows, then SiLU
    vai::Tensor negExpA;      // [Hv] Fp32: -exp(A_log)
    vai::Tensor dtBias;       // [Hv] Fp32
    vai::Tensor outNorm;      // [headVDim] Fp32: the gated norm's w, as stored (no 1 +)
    vai::Tensor outProj;      // [D, Vd]
    vai::Tensor norm2;        // [D] Fp32, 1 + post_attention_layernorm
    FfnWeights ffn;
};

struct AttentionBlockWeights
{
    vai::Tensor norm1;       // [D] Fp32, 1 + input_layernorm
    vai::Tensor projQGate;   // [2 * Hq * hd, D]: rows of every head's query, then every head's gate
    vai::Tensor projK;       // [Hkv * hd, D]
    vai::Tensor projV;       // [Hkv * hd, D]
    vai::Tensor normQ;       // [hd] Fp32, 1 + q_norm
    vai::Tensor normK;       // [hd] Fp32, 1 + k_norm
    vai::Tensor projOut;     // [D, Hq * hd]
    vai::Tensor norm2;       // [D] Fp32, 1 + post_attention_layernorm
    FfnWeights ffn;
};

struct LayerNormWeights
{
    vai::Tensor scale;   // Fp32
    vai::Tensor shift;   // Fp32
};

struct BiasedLinearWeights
{
    vai::Tensor weight;
    vai::Tensor bias;
};

struct VisionBlockWeights
{
    LayerNormWeights norm1;
    BiasedLinearWeights qkv;    // [3 * Dv, Dv]
    BiasedLinearWeights proj;   // [Dv, Dv]
    LayerNormWeights norm2;
    BiasedLinearWeights fc1;    // [Fv, Dv]
    BiasedLinearWeights fc2;    // [Dv, Fv]
};

struct VisionWeights
{
    BiasedLinearWeights patchEmbed;   // [Dv, C * P * P], rows in the (c, kh, kw) order a patch row carries
    vai::Tensor posTable;             // [posTableSide^2, Dv]
    std::vector<VisionBlockWeights> blocks;
    LayerNormWeights mergerNorm;      // per patch, before the 2x2 regroup
    BiasedLinearWeights mergerFc1;    // [4 * Dv, 4 * Dv]
    BiasedLinearWeights mergerFc2;    // [D, 4 * Dv]
};

struct Weights
{
    vai::Tensor embedding;   // [V, D]
    std::vector<DeltaNetBlockWeights> deltaBlocks;   // the DeltaNet blocks, in block order
    std::vector<AttentionBlockWeights> attnBlocks;   // the attention blocks, in block order
    vai::Tensor finalNorm;   // [D] Fp32, 1 + norm
    vai::Tensor lmHead;      // [V, D]; not tied to the embedding
    VisionWeights vision;
};


/////////////////////////////////////////////////////////////////////////////////////////
// readWeights - checkpoint -> Weights
/////////////////////////////////////////////////////////////////////////////////////////
namespace detail {

// A Qwen3_5RMSNorm scale: 1 + w, in Fp32.
inline vai::Tensor onePlus(const vai::SafetensorRef& ref)
{
    const vai::Tensor w(ref, vai::Dtype::Fp32);
    const float* src = static_cast<const float*>(w.hostData());
    std::vector<float> out(src, src + w.numElements());
    for (float& v : out)
        v += 1.0f;
    return vai::Tensor(w.shape(), vai::Dtype::Fp32).setFloats(std::move(out));
}

// Rows of a [rows, cols] tensor at dt, picked in order. The bytes move as they
// are, so the converted values are those a plain load gives.
inline vai::Tensor gatherRows(const vai::Tensor& src, const std::vector<uint32_t>& rows)
{
    const uint32_t cols = src.shape()[1];
    const size_t rowBytes = size_t(cols) * vai::bytesPerElement(src.dtype());
    const auto* in = static_cast<const uint8_t*>(src.hostData());

    std::vector<uint8_t> bytes(rows.size() * rowBytes);
    for (size_t i = 0; i < rows.size(); ++i)
        std::memcpy(bytes.data() + i * rowBytes, in + size_t(rows[i]) * rowBytes, rowBytes);

    vai::Tensor out({ uint32_t(rows.size()), cols }, src.dtype());
    if (src.dtype() == vai::Dtype::Fp16)
        out.setData(reinterpret_cast<const uint16_t*>(bytes.data()));
    else
        out.setData(reinterpret_cast<const uint32_t*>(bytes.data()));
    return out;
}

}   // namespace detail


inline Weights readWeights(const ModelConfig& cfg, TrackedCheckpoint& ckpt, vai::Dtype wDt)
{
    if (wDt != vai::Dtype::Fp16 && wDt != vai::Dtype::Fp32)
        throw std::invalid_argument("qwen38::readWeights: wDt must be Fp16 or Fp32");

    const vai::Dtype normDt = vai::Dtype::Fp32;
    const vai::TransformerConfig& lm = cfg.language;
    const DeltaNetConfig& dn = cfg.deltaNet;
    const uint32_t D = lm.embedDim;
    const uint32_t F = lm.ffnHiddenDim;
    const uint32_t hd = lm.headDim;

    auto mat = [&](const std::string& key, uint32_t rows, uint32_t cols) {
        return vai::Tensor(ckpt.take(key, { rows, cols }), wDt);
    };
    auto vec = [&](const std::string& key, uint32_t n) { return vai::Tensor(ckpt.take(key, { n }), normDt); };
    auto norm = [&](const std::string& key, uint32_t n) { return detail::onePlus(ckpt.take(key, { n })); };
    auto ffn = [&](const std::string& prefix) {
        return FfnWeights{
            .gateValue = vai::concat(
                { ckpt.take(prefix + "mlp.gate_proj.weight", { F, D }), ckpt.take(prefix + "mlp.up_proj.weight", { F, D }) },
                wDt),
            .out = mat(prefix + "mlp.down_proj.weight", D, F),
        };
    };

    Weights w;
    const std::string root = "model.language_model.";
    w.embedding = mat(root + "embed_tokens.weight", cfg.vocabSize, D);

    for (uint32_t i = 0; i < lm.nBlocks; ++i)
    {
        const std::string prefix = root + "layers." + std::to_string(i) + ".";

        if (cfg.isAttentionBlock(i))
        {
            const std::string at = prefix + "self_attn.";
            const uint32_t Hq = lm.numQHeads, Hkv = lm.numKVHeads;

            // [q_0 | g_0 | q_1 | g_1 | ...] -> [q_0 | q_1 | ... | g_0 | g_1 | ...]
            const vai::Tensor qg = mat(at + "q_proj.weight", 2 * Hq * hd, D);
            std::vector<uint32_t> order;
            order.reserve(2 * Hq * hd);
            for (uint32_t part = 0; part < 2; ++part)
                for (uint32_t h = 0; h < Hq; ++h)
                    for (uint32_t r = 0; r < hd; ++r)
                        order.push_back((2 * h + part) * hd + r);

            w.attnBlocks.push_back({
                .norm1 = norm(prefix + "input_layernorm.weight", D),
                .projQGate = detail::gatherRows(qg, order),
                .projK = mat(at + "k_proj.weight", Hkv * hd, D),
                .projV = mat(at + "v_proj.weight", Hkv * hd, D),
                .normQ = norm(at + "q_norm.weight", hd),
                .normK = norm(at + "k_norm.weight", hd),
                .projOut = mat(at + "o_proj.weight", D, Hq * hd),
                .norm2 = norm(prefix + "post_attention_layernorm.weight", D),
                .ffn = ffn(prefix),
            });
        }
        else
        {
            const std::string la = prefix + "linear_attn.";
            const uint32_t C = dn.convChannels(), Hv = dn.numVHeads;

            const vai::Tensor aLog = vec(la + "A_log", Hv);
            const float* a = static_cast<const float*>(aLog.hostData());
            std::vector<float> negExpA(Hv);
            for (uint32_t h = 0; h < Hv; ++h)
                negExpA[h] = -std::exp(a[h]);

            w.deltaBlocks.push_back({
                .norm1 = norm(prefix + "input_layernorm.weight", D),
                .inProjQKV = mat(la + "in_proj_qkv.weight", C, D),
                .inProjZ = mat(la + "in_proj_z.weight", dn.valueDim(), D),
                .inProjB = mat(la + "in_proj_b.weight", Hv, D),
                .inProjA = mat(la + "in_proj_a.weight", Hv, D),
                .convWeight = vai::Tensor(ckpt.take(la + "conv1d.weight", { C, 1, dn.convLen }), wDt)
                                  .reshape({ C, dn.convLen }),
                .negExpA = vai::Tensor({ Hv }, normDt).setFloats(std::move(negExpA)),
                .dtBias = vec(la + "dt_bias", Hv),
                .outNorm = vec(la + "norm.weight", dn.headVDim),
                .outProj = mat(la + "out_proj.weight", D, dn.valueDim()),
                .norm2 = norm(prefix + "post_attention_layernorm.weight", D),
                .ffn = ffn(prefix),
            });
        }
    }

    w.finalNorm = norm(root + "norm.weight", D);
    w.lmHead = mat("lm_head.weight", cfg.vocabSize, D);

    // Vision tower and merger
    {
        const vai::TransformerConfig& vt = cfg.vision;
        const uint32_t Dv = vt.embedDim, Fv = vt.ffnHiddenDim;
        const uint32_t P = cfg.patchSize, PP = P * P, Cin = 3, Tp = cfg.temporalPatchSize;
        const uint32_t M = cfg.mergeSize * cfg.mergeSize * Dv;
        const std::string vr = "model.visual.";

        auto biased = [&](const std::string& prefix, uint32_t rows, uint32_t cols) {
            return BiasedLinearWeights{
                .weight = mat(prefix + ".weight", rows, cols),
                .bias = vai::Tensor(ckpt.take(prefix + ".bias", { rows }), wDt),
            };
        };
        auto layerNorm = [&](const std::string& prefix, uint32_t n) {
            return LayerNormWeights{ .scale = vec(prefix + ".weight", n), .shift = vec(prefix + ".bias", n) };
        };

        // [Dv, C, T, P, P] -> [Dv, C * P * P], the temporal taps summed.
        {
            VAI_ASSERT(Tp == 2);
            const vai::Tensor proj(ckpt.take(vr + "patch_embed.proj.weight", { Dv, Cin, Tp, P, P }), vai::Dtype::Fp32);
            const float* src = static_cast<const float*>(proj.hostData());
            std::vector<float> kernel(size_t(Dv) * Cin * PP);
            for (uint32_t o = 0; o < Dv; ++o)
                for (uint32_t c = 0; c < Cin; ++c)
                    for (uint32_t k = 0; k < PP; ++k)
                    {
                        const size_t frame0 = ((size_t(o) * Cin + c) * Tp) * PP + k;
                        kernel[(size_t(o) * Cin + c) * PP + k] = src[frame0] + src[frame0 + PP];
                    }
            w.vision.patchEmbed.weight = vai::Tensor({ Dv, Cin * PP }, wDt).setFloats(std::move(kernel));
            w.vision.patchEmbed.bias = vai::Tensor(ckpt.take(vr + "patch_embed.proj.bias", { Dv }), wDt);
        }
        w.vision.posTable = mat(vr + "pos_embed.weight", cfg.posTableSide * cfg.posTableSide, Dv);

        for (uint32_t i = 0; i < vt.nBlocks; ++i)
        {
            const std::string prefix = vr + "blocks." + std::to_string(i) + ".";
            w.vision.blocks.push_back({
                .norm1 = layerNorm(prefix + "norm1", Dv),
                .qkv = biased(prefix + "attn.qkv", 3 * Dv, Dv),
                .proj = biased(prefix + "attn.proj", Dv, Dv),
                .norm2 = layerNorm(prefix + "norm2", Dv),
                .fc1 = biased(prefix + "mlp.linear_fc1", Fv, Dv),
                .fc2 = biased(prefix + "mlp.linear_fc2", Dv, Fv),
            });
        }

        w.vision.mergerNorm = layerNorm(vr + "merger.norm", Dv);
        w.vision.mergerFc1 = biased(vr + "merger.linear_fc1", M, M);
        w.vision.mergerFc2 = biased(vr + "merger.linear_fc2", D, M);
    }

    return w;
}


}   // namespace model::experimental::qwen38::qwen

#endif   // EXPERIMENTAL_QWEN38_QWEN_WEIGHTS_H

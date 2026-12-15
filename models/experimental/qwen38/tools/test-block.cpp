// test-block-qwen38 — one attention block of groups/decoder.h and the final norm, on the tiny checkpoint's
// real activations, against transformers (tools/make_block_case.py):
//
//   test-block-qwen38 <tiny ckpt dir> <block case .safetensors> [fp32|fp16] [acc32]
//
// x is hidden_states[3], the last block's input; target is hidden_states[4], the final norm of its
// output. The residual stream (x and both residual adds) stays in fp32 as the net will keep it; fp16
// runs everything else in fp16. acc32 makes every Linear sum in fp32 (vAi's default is fp16 sums).
// Runs a prefill without a cache, then a cached prefill and 8 decode steps.

#include "models/experimental/qwen38/groups/decoder.h"
#include "models/experimental/qwen38/qwen-weights.h"
#include "vai/engine/neural-net.h"
#include "vai/engine/safetensors-parser.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace qwen = model::experimental::qwen38;
namespace qw = model::experimental::qwen38::qwen;   // qwen-weights.h

namespace {

struct BlockNet : vai::NeuralNet
{
    qwen::AttentionBlock block;
    vai::node::RmsNorm finalNorm;
    eva::Buffer positions, causalMask;

    template <vai::FixedString Name>
    void tuneDtypes(vai::DtypeTuner& tune) = delete;

    BlockNet(const vai::TransformerConfig& lm, vai::Dtype dt, uint32_t maxTokens, uint32_t kvCacheSize, bool acc32)
    : NeuralNet({ .oDefaultDtype = dt })
    , block({ .base = lm, .kvCacheSize = kvCacheSize, .kvCacheDtype = dt })
    , finalNorm({ .eps = lm.normEps })
    {
        input("x") - block - finalNorm - output("y", vai::Dtype::Fp32);
        positions = device().createBuffer({
            .size = maxTokens * 3 * sizeof(uint32_t),
            .usage = eva::BUFFER_USAGE::STORAGE_BUFFER,
            .reqMemProps = eva::MEMORY_PROPERTY::DEVICE_LOCAL | eva::MEMORY_PROPERTY::HOST_VISIBLE |
                           eva::MEMORY_PROPERTY::HOST_COHERENT,
        });
        block.attn.setPositions(positions);
        causalMask = vai::createCausalMask(device(), 1);
        block.attn.setCausalMask(causalMask);
        if (acc32)
            selectDtypes<"acc32">();
        else
            selectDtypes<"base">();
    }

    void load(const qw::AttentionBlockWeights& w, const vai::Tensor& finalScale)
    {
        block.norm1["scale"] = w.norm1;
        block.attn.projQ["weight"] = w.projQGate;
        block.attn.projK["weight"] = w.projK;
        block.attn.projV["weight"] = w.projV;
        block.attn.normQ["scale"] = w.normQ;
        block.attn.normK["scale"] = w.normK;
        block.attn.projOut["weight"] = w.projOut;
        block.norm2["scale"] = w.norm2;
        block.ffn.gateValue["weight"] = w.ffn.gateValue;
        block.ffn.out["weight"] = w.ffn.out;
        finalNorm["scale"] = finalScale;
    }

    std::vector<float> forward(const std::vector<float>& x, const std::vector<float>& pos, uint32_t T, uint32_t D,
                               uint32_t t0, uint32_t n)
    {
        uint32_t* p = (uint32_t*)positions.map();
        for (uint32_t i = 0; i < n; ++i)
            for (uint32_t a = 0; a < 3; ++a)
                p[i * 3 + a] = uint32_t(pos[a * T + t0 + i]);   // [3, T] -> [n, 3]

        vai::Tensor xt({ n, D }, vai::Dtype::Fp32);   // the residual stream: fp32
        xt.setFloats(&x[size_t(t0) * D]);
        vai::Tensor yt;
        (*this)({ { "x", xt } }, { { "y", &yt } });
        const float* y = yt.getData<float>();
        return std::vector<float>(y, y + size_t(n) * D);
    }
};

// The residual stream in fp32: the outputs the residual adds land in.
template <>
inline void BlockNet::tuneDtypes<"base">(vai::DtypeTuner& tune)
{
    tune(block.attn.projOut.oDtype(), vai::Dtype::Fp32);
    tune(block.ffn.out.oDtype(), vai::Dtype::Fp32);
}

template <>
inline void BlockNet::tuneDtypes<"acc32">(vai::DtypeTuner& tune)
{
    tuneDtypes<"base">(tune);
    for (vai::node::Linear* lin : { &block.attn.projQ, &block.attn.projK, &block.attn.projV, &block.attn.projOut,
                                    &block.ffn.gateValue, &block.ffn.out })
        tune(lin->accDtype(), vai::Dtype::Fp32);
}

std::vector<float> readF32(const vai::SafetensorsParser& f, const char* key, std::vector<uint32_t>* shape = nullptr)
{
    if (shape)
        *shape = f.getShape(key);
    std::vector<float> v(f.byteSize(key) / sizeof(float));
    f.readInto(key, v.data());
    return v;
}

struct Stats
{
    double maxErr = 0, dot = 0, nRef = 0, nOut = 0, maxRef = 0;
    void add(const float* out, const float* ref, size_t n)
    {
        for (size_t i = 0; i < n; ++i)
        {
            maxErr = std::max(maxErr, std::fabs(double(out[i]) - ref[i]));
            maxRef = std::max(maxRef, std::fabs(double(ref[i])));
            dot += double(out[i]) * ref[i];
            nRef += double(ref[i]) * ref[i];
            nOut += double(out[i]) * out[i];
        }
    }
    double cosine() const { return dot / std::sqrt(nRef * nOut); }
};

// Not run: makes the compiler build the whole hybrid decoder (DeltaNet stubbed) for the 27B and the tiny.
[[maybe_unused]] void buildDecoders()
{
    struct DecoderNet : vai::NeuralNet
    {
        qwen::Decoder<> decoder;
        DecoderNet(const qwen::ModelConfig& m) : decoder({ .model = m, .sliceLastRow = true })
        {
            input("x") - decoder - output("y");
        }
    };
    DecoderNet big(qwen::ModelConfig::_27B()), tiny(qwen::ModelConfig::Tiny());
}

}   // namespace

int main(int argc, char** argv)
{
    if (argc < 3)
    {
        std::fprintf(stderr, "usage: %s <tiny ckpt dir> <block case .safetensors> [fp32|fp16] [acc32]\n", argv[0]);
        return 2;
    }
    const bool fp16 = argc > 3 && std::strcmp(argv[3], "fp16") == 0;
    const bool acc32 = argc > 4 && std::strcmp(argv[4], "acc32") == 0;
    const vai::Dtype dt = fp16 ? vai::Dtype::Fp16 : vai::Dtype::Fp32;

    const qwen::ModelConfig cfg = qwen::ModelConfig::Tiny();
    qw::TrackedCheckpoint ckpt(argv[1]);
    const qw::Weights w = qw::readWeights(cfg, ckpt, dt);

    vai::SafetensorsParser f(argv[2]);
    std::vector<uint32_t> xShape;
    const auto x = readF32(f, "x", &xShape);
    const auto ref = readF32(f, "target");
    const auto pos = readF32(f, "position_ids");
    const uint32_t T = xShape[0], D = xShape[1];

    std::printf("tiny attention block + final norm, T %u, D %u, %s, Linear sums in %s\n", T, D,
                fp16 ? "fp16" : "fp32", acc32 ? "fp32" : "fp16 (vAi default)");
    const double cosMin = (fp16 || !acc32) ? 0.9999 : 0.999999;
    bool ok = true;
    {
        BlockNet net(cfg.language, dt, T, 0, acc32);
        net.load(w.attnBlocks[0], w.finalNorm);
        const auto y = net.forward(x, pos, T, D, 0, T);
        Stats s;
        s.add(y.data(), ref.data(), size_t(T) * D);
        const bool pass = s.cosine() >= cosMin;
        ok &= pass;
        std::printf("  prefill (%u tokens)            max|err| %.3g (max|ref| %.3g)  cosine %.7f  %s\n", T, s.maxErr,
                    s.maxRef, s.cosine(), pass ? "OK" : "FAIL");
    }
    {
        const uint32_t n = std::min(8u, T - 1);
        BlockNet net(cfg.language, dt, T, T, acc32);
        net.load(w.attnBlocks[0], w.finalNorm);
        Stats sPre, sDec;
        const auto y0 = net.forward(x, pos, T, D, 0, T - n);
        sPre.add(y0.data(), ref.data(), size_t(T - n) * D);
        for (uint32_t t = T - n; t < T; ++t)
        {
            const auto y = net.forward(x, pos, T, D, t, 1);
            sDec.add(y.data(), &ref[size_t(t) * D], D);
        }
        const bool pass = sPre.cosine() >= cosMin && sDec.cosine() >= cosMin;
        ok &= pass;
        std::printf("  cached prefill (%u tokens)     max|err| %.3g  cosine %.7f\n", T - n, sPre.maxErr, sPre.cosine());
        std::printf("  + %u decode steps              max|err| %.3g  cosine %.7f  %s\n", n, sDec.maxErr, sDec.cosine(),
                    pass ? "OK" : "FAIL");
    }
    std::printf("%s\n", ok ? "ALL OK" : "SOME FAILED");
    return ok ? 0 : 1;
}

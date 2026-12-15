// test-attention-qwen38 — one full-attention layer of the tiny checkpoint (groups/attention.h) against
// transformers' Qwen3_5Attention, saved by tools/dump_attention.py.
//
//   test-attention-qwen38 <tiny ckpt dir> <attn dump .safetensors> [fp32|fp16] [acc32]
//
// acc32 makes every Linear sum in fp32; by default they sum in fp16 (vAi's default since #83,
// which on AMD applies to fp32 inputs and weights too).
//
// Runs the layer twice over the same input:
//   prefill   all T tokens in one forward, no cache
//   decode    the first T - n tokens in one forward into a KV cache, then the last n one at a time
// and compares each output row with the dump: max |err|, and cosine over the whole output.

#include "models/experimental/qwen38/groups/attention.h"
#include "models/experimental/qwen38/qwen-weights.h"
#include "vai/engine/neural-net.h"
#include "vai/engine/safetensors-parser.h"

#include <cmath>
#include <cstdlib>
#include <map>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace qwen = model::experimental::qwen38;
namespace qw = model::experimental::qwen38::qwen;   // qwen-weights.h

namespace {

struct AttnNet : vai::NeuralNet
{
    qwen::GatedAttention attn;
    eva::Buffer positions, causalMask;
    std::map<std::string, std::vector<float>> debug;
    bool debugOn;   // QWEN38_DEBUG and no cache: the extra forwards would advance one

    // "acc32": every Linear sums in fp32 (the default is fp16 sums, on AMD even for fp32 I and W).
    template <vai::FixedString Name>
    void tuneDtypes(vai::DtypeTuner& tune) = delete;

    AttnNet(const qwen::GatedAttentionConfig& cfg, vai::Dtype dt, uint32_t maxTokens, bool acc32)
    : NeuralNet({ .oDefaultDtype = dt })
    , attn(cfg)
    , debugOn(std::getenv("QWEN38_DEBUG") && cfg.kvCacheSize == 0)
    {
        input("x") - attn - output("y", vai::Dtype::Fp32);   // read back in fp32 whatever the net runs in
        if (debugOn)   // intermediates, for tools/debug_attention.py's
        {
            attn.projQ - output("proj", vai::Dtype::Fp32);
            attn.ropeQ - output("q", vai::Dtype::Fp32);
            attn.ropeK - output("k", vai::Dtype::Fp32);
            attn.attn - output("attn", vai::Dtype::Fp32);
            attn.gated - output("gated", vai::Dtype::Fp32);
        }
        positions = device().createBuffer({
            .size = maxTokens * 3 * sizeof(uint32_t),
            .usage = eva::BUFFER_USAGE::STORAGE_BUFFER,
            .reqMemProps = eva::MEMORY_PROPERTY::DEVICE_LOCAL | eva::MEMORY_PROPERTY::HOST_VISIBLE |
                           eva::MEMORY_PROPERTY::HOST_COHERENT,
        });
        attn.setPositions(positions);
        causalMask = vai::createCausalMask(device(), 1);
        attn.setCausalMask(causalMask);
        if (acc32)
            selectDtypes<"acc32">();
    }

    void load(const qw::AttentionBlockWeights& w)
    {
        attn.projQ["weight"] = w.projQGate;
        attn.projK["weight"] = w.projK;
        attn.projV["weight"] = w.projV;
        attn.normQ["scale"] = w.normQ;
        attn.normK["scale"] = w.normK;
        attn.projOut["weight"] = w.projOut;
    }

    // Rows [t0, t0 + n) of x at their positions; returns [n, D] fp32.
    std::vector<float> forward(const std::vector<float>& x, const std::vector<int32_t>& pos, uint32_t T, uint32_t D,
                               uint32_t t0, uint32_t n, vai::Dtype dt)
    {
        uint32_t* p = (uint32_t*)positions.map();
        for (uint32_t i = 0; i < n; ++i)
            for (uint32_t a = 0; a < 3; ++a)
                p[i * 3 + a] = uint32_t(pos[a * T + t0 + i]);   // dump [3, T] -> [n, 3]

        vai::Tensor xt({ n, D }, dt);
        xt.setFloats(&x[size_t(t0) * D]);
        vai::Tensor yt;
        if (debugOn)
        {
            for (const char* name : { "proj", "q", "k", "attn", "gated" })
            {
                vai::Tensor t;
                (*this)({ { "x", xt } }, { { name, &t } });
                const float* v = t.getData<float>();
                debug[name] = std::vector<float>(v, v + t.numElements());
            }
        }
        (*this)({ { "x", xt } }, { { "y", &yt } });
        const float* y = yt.getData<float>();
        return std::vector<float>(y, y + size_t(n) * D);
    }
};

template <>
inline void AttnNet::tuneDtypes<"acc32">(vai::DtypeTuner& tune)
{
    for (vai::node::Linear* lin : { &attn.projQ, &attn.projK, &attn.projV, &attn.projOut })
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

}   // namespace

int main(int argc, char** argv)
{
    if (argc < 3)
    {
        std::fprintf(stderr, "usage: %s <tiny ckpt dir> <attn dump .safetensors> [fp32|fp16] [acc32]\n", argv[0]);
        return 2;
    }
    const std::string ckptDir = argv[1];
    const bool fp16 = argc > 3 && std::strcmp(argv[3], "fp16") == 0;
    const vai::Dtype dt = fp16 ? vai::Dtype::Fp16 : vai::Dtype::Fp32;
    const bool acc32 = argc > 4 && std::strcmp(argv[4], "acc32") == 0;

    const qwen::ModelConfig cfg = qwen::ModelConfig::Tiny();
    qw::TrackedCheckpoint ckpt(ckptDir);
    const qw::Weights w = qw::readWeights(cfg, ckpt, dt);

    vai::SafetensorsParser dump(argv[2]);
    std::vector<uint32_t> xShape;
    const auto x = readF32(dump, "x", &xShape);
    const auto ref = readF32(dump, "out");
    std::vector<int32_t> pos;   // [3, T]; stored as float32, exact
    for (float v : readF32(dump, "position_ids"))
        pos.push_back(int32_t(v));
    const uint32_t T = xShape[0], D = xShape[1];

    const auto& lm = cfg.language;
    qwen::GatedAttentionConfig ac{
        .embedDim = lm.embedDim,
        .headDim = lm.headDim,
        .numQHeads = lm.numQHeads,
        .numKVHeads = lm.numKVHeads,
        .normEps = lm.normEps,
        .ropeCfg = *lm.ropeCfg,
    };
    std::printf("tiny attention layer, T %u, D %u, %s, Linear sums in %s\n", T, D, fp16 ? "fp16" : "fp32",
                acc32 ? "fp32" : "fp16 (vAi default)");

    bool ok = true;
    // fp32 with fp32 sums should match to rounding; fp16 storage or fp16 sums lose about 1e-5 of cosine.
    const double cosMin = (fp16 || !acc32) ? 0.9999 : 0.999999;

    {
        AttnNet net(ac, dt, T, acc32);
        net.load(w.attnBlocks[0]);
        const auto y = net.forward(x, pos, T, D, 0, T, dt);
        Stats s;
        s.add(y.data(), ref.data(), size_t(T) * D);
        const bool pass = s.cosine() >= cosMin;
        ok &= pass;
        if (const char* dbg = std::getenv("QWEN38_DEBUG"))
        {
            vai::SafetensorsParser ref2(dbg);
            for (const char* name : { "proj", "q", "k", "attn", "gated" })
            {
                const auto r = readF32(ref2, name);
                const auto& o = net.debug[name];
                Stats d;
                d.add(o.data(), r.data(), std::min(o.size(), r.size()));
                std::printf("    %-6s %zu vs %zu values  max|err| %.3g (max|ref| %.3g)  cosine %.7f\n", name, o.size(),
                            r.size(), d.maxErr, d.maxRef, d.cosine());
            }
        }
        std::printf("  prefill (%u tokens)            max|err| %.3g (max|ref| %.3g)  cosine %.7f  %s\n", T, s.maxErr,
                    s.maxRef, s.cosine(), pass ? "OK" : "FAIL");
    }
    {
        const uint32_t n = 8;   // decoded one at a time
        ac.kvCacheSize = T;
        ac.kvCacheDtype = dt;
        AttnNet net(ac, dt, T, acc32);
        net.load(w.attnBlocks[0]);
        Stats sPre, sDec;
        const auto y0 = net.forward(x, pos, T, D, 0, T - n, dt);
        sPre.add(y0.data(), ref.data(), size_t(T - n) * D);
        for (uint32_t t = T - n; t < T; ++t)
        {
            const auto y = net.forward(x, pos, T, D, t, 1, dt);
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

/*=============================================================================
  check-weights-qwen38 - checks qwen-weights.h's readWeights() without a net

  Usage: check-weights-qwen38 <ckpt dir> <27B|tiny> <fp16|fp32> <stats out> [--range]

  1. Runs readWeights() and fails if any checkpoint tensor outside mtp.* was
     left unread (or a shape did not match, which readWeights throws on).
  2. Writes one line per tensor of Weights: name, dtype, shape, sum and sum of
     |x| over its values as loaded. tools/check_weights.py computes the same
     lines from the checkpoint with PyTorch and the transforms written out
     again, and diffs the two.
  3. With --range, reads every checkpoint tensor in fp32 and counts the values
     fp16 cannot hold: |x| > 65504 (becomes inf) and 0 < |x| < 2^-14 (the
     loader's conversion flushes these to 0).
=============================================================================*/

#include "models/experimental/qwen38/qwen-weights.h"
#include <bit>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <functional>

using namespace model::experimental::qwen38;

namespace {

float halfToFloat(uint16_t h)
{
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    if (exp == 0)
        return std::bit_cast<float>(sign) + (sign ? -1.0f : 1.0f) * std::ldexp(float(mant), -24);
    if (exp == 31)
        return std::bit_cast<float>(sign | 0x7F800000u | (mant << 13));
    return std::bit_cast<float>(sign | ((exp + 112) << 23) | (mant << 13));
}

struct Stats
{
    double sum = 0, absSum = 0;
    size_t nonFinite = 0;
};

Stats stats(const vai::Tensor& t)
{
    Stats s;
    const size_t n = t.numElements();
    auto add = [&](float v) {
        if (!std::isfinite(v))
        {
            ++s.nonFinite;
            return;
        }
        s.sum += v;
        s.absSum += std::fabs(v);
    };
    if (t.dtype() == vai::Dtype::Fp16)
    {
        const auto* p = static_cast<const uint16_t*>(t.hostData());
        for (size_t i = 0; i < n; ++i)
            add(halfToFloat(p[i]));
    }
    else
    {
        VAI_ASSERT(t.dtype() == vai::Dtype::Fp32);
        const auto* p = static_cast<const float*>(t.hostData());
        for (size_t i = 0; i < n; ++i)
            add(p[i]);
    }
    return s;
}

// Every tensor of Weights under the name check_weights.py gives it.
void forEachTensor(const qwen::Weights& w, const std::function<void(const std::string&, const vai::Tensor&)>& fn)
{
    fn("embedding", w.embedding);
    for (size_t i = 0; i < w.deltaBlocks.size(); ++i)
    {
        const auto& b = w.deltaBlocks[i];
        const std::string p = "delta." + std::to_string(i) + ".";
        fn(p + "norm1", b.norm1);
        fn(p + "inProjQKV", b.inProjQKV);
        fn(p + "inProjZ", b.inProjZ);
        fn(p + "inProjB", b.inProjB);
        fn(p + "inProjA", b.inProjA);
        fn(p + "convWeight", b.convWeight);
        fn(p + "negExpA", b.negExpA);
        fn(p + "dtBias", b.dtBias);
        fn(p + "outNorm", b.outNorm);
        fn(p + "outProj", b.outProj);
        fn(p + "norm2", b.norm2);
        fn(p + "ffn.gateValue", b.ffn.gateValue);
        fn(p + "ffn.out", b.ffn.out);
    }
    for (size_t i = 0; i < w.attnBlocks.size(); ++i)
    {
        const auto& b = w.attnBlocks[i];
        const std::string p = "attn." + std::to_string(i) + ".";
        fn(p + "norm1", b.norm1);
        fn(p + "projQGate", b.projQGate);
        // The query half on its own, so a mixed-up regroup shows even where the sums of the whole agree.
        {
            std::vector<uint32_t> rows(b.projQGate.shape()[0] / 2);
            for (uint32_t r = 0; r < rows.size(); ++r)
                rows[r] = r;
            fn(p + "projQGate.query", qwen::detail::gatherRows(b.projQGate, rows));
        }
        fn(p + "projK", b.projK);
        fn(p + "projV", b.projV);
        fn(p + "normQ", b.normQ);
        fn(p + "normK", b.normK);
        fn(p + "projOut", b.projOut);
        fn(p + "norm2", b.norm2);
        fn(p + "ffn.gateValue", b.ffn.gateValue);
        fn(p + "ffn.out", b.ffn.out);
    }
    fn("finalNorm", w.finalNorm);
    fn("lmHead", w.lmHead);

    const auto& v = w.vision;
    fn("vision.patchEmbed.weight", v.patchEmbed.weight);
    fn("vision.patchEmbed.bias", v.patchEmbed.bias);
    fn("vision.posTable", v.posTable);
    for (size_t i = 0; i < v.blocks.size(); ++i)
    {
        const auto& b = v.blocks[i];
        const std::string p = "vision." + std::to_string(i) + ".";
        fn(p + "norm1.scale", b.norm1.scale);
        fn(p + "norm1.shift", b.norm1.shift);
        fn(p + "qkv.weight", b.qkv.weight);
        fn(p + "qkv.bias", b.qkv.bias);
        fn(p + "proj.weight", b.proj.weight);
        fn(p + "proj.bias", b.proj.bias);
        fn(p + "norm2.scale", b.norm2.scale);
        fn(p + "norm2.shift", b.norm2.shift);
        fn(p + "fc1.weight", b.fc1.weight);
        fn(p + "fc1.bias", b.fc1.bias);
        fn(p + "fc2.weight", b.fc2.weight);
        fn(p + "fc2.bias", b.fc2.bias);
    }
    fn("vision.mergerNorm.scale", v.mergerNorm.scale);
    fn("vision.mergerNorm.shift", v.mergerNorm.shift);
    fn("vision.mergerFc1.weight", v.mergerFc1.weight);
    fn("vision.mergerFc1.bias", v.mergerFc1.bias);
    fn("vision.mergerFc2.weight", v.mergerFc2.weight);
    fn("vision.mergerFc2.bias", v.mergerFc2.bias);
}

}   // namespace


int main(int argc, char** argv)
{
    if (argc < 5)
    {
        std::fprintf(stderr, "usage: %s <ckpt dir> <27B|tiny> <fp16|fp32> <stats out> [--range]\n", argv[0]);
        return 2;
    }
    const std::string dir = argv[1], variant = argv[2], dtArg = argv[3], statsPath = argv[4];
    const bool range = argc > 5 && std::string(argv[5]) == "--range";
    const ModelConfig cfg = variant == "tiny" ? ModelConfig::Tiny() : ModelConfig::_27B();
    const vai::Dtype wDt = dtArg == "fp32" ? vai::Dtype::Fp32 : vai::Dtype::Fp16;

    auto t0 = std::chrono::steady_clock::now();
    qwen::TrackedCheckpoint ckpt(dir);
    const qwen::Weights w = qwen::readWeights(cfg, ckpt, wDt);
    const double loadSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    const auto unused = ckpt.unused(qwen::kSkippedPrefixes);
    size_t skipped = 0;
    for (const std::string& key : ckpt.all())
        skipped += key.rfind("mtp.", 0) == 0;
    std::printf("checkpoint tensors: %zu, read: %zu, skipped on purpose (mtp.*): %zu, left unread: %zu\n",
                ckpt.all().size(), ckpt.all().size() - skipped - unused.size(), skipped, unused.size());
    for (const std::string& key : unused)
        std::printf("  unread: %s\n", key.c_str());
    std::printf("blocks: %zu DeltaNet, %zu attention, %zu vision; read in %.1fs\n", w.deltaBlocks.size(),
                w.attnBlocks.size(), w.vision.blocks.size(), loadSec);

    std::ofstream out(statsPath);
    size_t tensors = 0, nonFinite = 0;
    forEachTensor(w, [&](const std::string& name, const vai::Tensor& t) {
        const Stats s = stats(t);
        std::string shape;
        for (uint32_t d : t.shape())
            shape += (shape.empty() ? "" : "x") + std::to_string(d);
        char line[512];
        std::snprintf(line, sizeof(line), "%s %s %s %.17g %.17g\n", name.c_str(),
                      t.dtype() == vai::Dtype::Fp16 ? "fp16" : "fp32", shape.c_str(), s.sum, s.absSum);
        out << line;
        ++tensors;
        nonFinite += s.nonFinite;
    });
    std::printf("wrote %zu tensor stats to %s; non-finite values in the loaded weights: %zu\n", tensors,
                statsPath.c_str(), nonFinite);

    if (range)
    {
        size_t over = 0, flushed = 0, total = 0;
        for (const std::string& key : ckpt.all())
        {
            const vai::Tensor t(ckpt.peek(key), vai::Dtype::Fp32);
            const float* p = static_cast<const float*>(t.hostData());
            size_t o = 0, f = 0;
            for (size_t i = 0, n = t.numElements(); i < n; ++i)
            {
                const float a = std::fabs(p[i]);
                o += a > 65504.0f;
                f += a > 0.0f && a < 6.103515625e-05f;
            }
            total += t.numElements();
            over += o;
            flushed += f;
            if (o || f > t.numElements() / 100)
                std::printf("  %s: %zu over fp16 max, %zu flushed to 0 (of %zu)\n", key.c_str(), o, f,
                            t.numElements());
        }
        std::printf("fp16 range over %zu values: %zu over 65504, %zu below 2^-14 (flushed)\n", total, over, flushed);
    }

    return unused.empty() && nonFinite == 0 ? 0 : 1;
}

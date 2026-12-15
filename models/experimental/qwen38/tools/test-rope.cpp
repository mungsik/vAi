// test-rope-qwen38 — checks vai::node::Rope's partial RoPE (RopeConfig::rotaryDim) on the token-major
// [T, H, Dh] layout against a CPU reference written from transformers' modeling_qwen3_5.py
// (Qwen3_5TextRotaryEmbedding with mrope_interleaved, apply_rotary_pos_emb with a partial rotary dim).
//
//   test-rope-qwen38            fp32 input and output
//
// Exit 0 when every case's max abs error is within tolerance.

#include "vai/nodes/rope.h"
#include "vai/engine/neural-net.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {

struct RopeNet : vai::NeuralNet
{
    vai::node::Rope rope;
    eva::Buffer positions;

    RopeNet(const vai::RopeConfig& cfg, uint32_t headDim, uint32_t maxTokens)
    : NeuralNet({ .oDefaultDtype = vai::Dtype::Fp32 })
    , rope({ .cfg = cfg, .headDim = headDim, .tokenMajor = true })
    {
        input("x") - rope - output("y");
        positions = device().createBuffer({
            .size = maxTokens * 3 * sizeof(uint32_t),
            .usage = eva::BUFFER_USAGE::STORAGE_BUFFER,
            .reqMemProps = eva::MEMORY_PROPERTY::DEVICE_LOCAL | eva::MEMORY_PROPERTY::HOST_VISIBLE |
                           eva::MEMORY_PROPERTY::HOST_COHERENT,
        });
        rope.setPositions(positions);
    }
};

// transformers: inv_freq over the rotated dims, per-axis angles interleaved (h on dims 1, 4, ..,
// w on 2, 5, ..), emb = cat(freqs, freqs), x_rot = x[:rot] * cos + rotate_half(x[:rot]) * sin.
std::vector<float> reference(const std::vector<float>& x, const std::vector<uint32_t>& pos, uint32_t T, uint32_t H,
                             uint32_t Dh, uint32_t rot, double base, const std::array<uint32_t, 3>& section)
{
    const uint32_t half = rot / 2;
    std::vector<double> invFreq(half);
    for (uint32_t j = 0; j < half; ++j)
        invFreq[j] = 1.0 / std::pow(base, double(2 * j) / double(rot));

    std::vector<float> y(x);
    for (uint32_t t = 0; t < T; ++t)
    {
        std::vector<double> ang(half);
        for (uint32_t j = 0; j < half; ++j)
        {
            uint32_t axis = 0;
            if (j % 3 == 1 && j < section[1] * 3)
                axis = 1;
            if (j % 3 == 2 && j < section[2] * 3)
                axis = 2;
            ang[j] = double(pos[t * 3 + axis]) * invFreq[j];
        }
        for (uint32_t h = 0; h < H; ++h)
        {
            const float* xi = &x[(size_t(t) * H + h) * Dh];
            float* yo = &y[(size_t(t) * H + h) * Dh];
            for (uint32_t i = 0; i < rot; ++i)
            {
                const double a = ang[i % half];
                const double rh = (i < half) ? -double(xi[i + half]) : double(xi[i - half]);
                yo[i] = float(double(xi[i]) * std::cos(a) + rh * std::sin(a));
            }
            // dims past rot: unchanged (y starts as a copy of x)
        }
    }
    return y;
}

bool runCase(const char* name, uint32_t T, uint32_t H, uint32_t Dh, uint32_t rot, const std::array<uint32_t, 3>& sec,
             uint32_t posScale, std::mt19937& rng)
{
    const double base = 10000000.0;
    vai::RopeConfig cfg{
        .posType = vai::RopePosType::MRoPE,
        .base = float(base),
        .mropeSection = sec,
        .rotaryDim = rot,
    };
    RopeNet net(cfg, Dh, T);

    std::vector<uint32_t> pos(T * 3);
    std::uniform_int_distribution<uint32_t> pd(0, posScale);
    for (auto& p : pos)
        p = pd(rng);
    uint32_t* mapped = (uint32_t*)net.positions.map();
    std::copy(pos.begin(), pos.end(), mapped);

    std::vector<float> x(size_t(T) * H * Dh);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& v : x)
        v = nd(rng);

    vai::Tensor xt({ T, H, Dh }, vai::Dtype::Fp32);
    xt.setData(x.data());
    vai::Tensor yt;
    net({ { "x", xt } }, { { "y", &yt } });
    const float* y = yt.getData<float>();

    const auto ref = reference(x, pos, T, H, Dh, rot == 0 ? Dh : rot, base, sec);
    double maxErr = 0.0, maxPass = 0.0;
    const uint32_t r = rot == 0 ? Dh : rot;
    for (size_t i = 0; i < ref.size(); ++i)
    {
        const double e = std::fabs(double(y[i]) - double(ref[i]));
        if (i % Dh < r)
            maxErr = std::max(maxErr, e);
        else
            maxPass = std::max(maxPass, e);
    }
    // fp32 angles at positions up to posScale: the GPU's cos / sin of a large angle are the limit.
    const double tol = 1e-3;
    const bool ok = maxErr <= tol && maxPass == 0.0;
    std::printf("%-28s T=%-4u H=%-3u Dh=%-3u rot=%-3u  rotated max|err| %.3g  pass-through max|err| %.3g  %s\n", name,
                T, H, Dh, r, maxErr, maxPass, ok ? "OK" : "FAIL");
    return ok;
}

}   // namespace

int main()
{
    std::mt19937 rng(1234);
    bool ok = true;
    // Qwen3.8 27B text attention: Dh 256, rot 64 (a quarter), sections 11/11/10.
    ok &= runCase("qwen38 q (24 heads)", 37, 24, 256, 64, { 11, 11, 10 }, 4096, rng);
    ok &= runCase("qwen38 k (4 heads)", 37, 4, 256, 64, { 11, 11, 10 }, 4096, rng);
    ok &= runCase("qwen38 decode (1 token)", 1, 24, 256, 64, { 11, 11, 10 }, 4096, rng);
    // rotaryDim 0 still turns the whole head (the path every other model takes).
    ok &= runCase("whole head (rotaryDim 0)", 9, 8, 128, 0, { 24, 20, 20 }, 512, rng);
    std::printf("%s\n", ok ? "ALL OK" : "SOME FAILED");
    return ok ? 0 : 1;
}

/*=============================================================================
  Task         Qwen3.8 — answers one text prompt, greedy, and reports timings
  Usage        demo-qwen38 <ckpt dir> [27B|tiny] [prompt] [max new tokens] [acc32]
                 ckpt dir   the Hugging Face snapshot (safetensors, tokenizer.json),
                            or tools/make_tiny_model.py's output with tiny
                 acc32      every attention-block Linear sums in fp32
  Assets       huggingface.co/Qwen/Qwen3.8-27B

  Text only, and until groups/gated-deltanet.h lands the DeltaNet blocks pass
  their input through, so the answer is not the original model's yet: this runs
  the path (tokenize, prefill, decode to a stop token, detokenize) end to end.
  The generated ids print too, for tools/compare.py against a reference dump.
=============================================================================*/

#include "models/experimental/qwen38/net.h"
#include "models/experimental/qwen38/processing.h"
#include "vai/utils/time-checker.h"
#include "vai/utils/tokenizer.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace vai;
namespace qwen38 = model::experimental::qwen38;


int main(int argc, char** argv)
{
    if (argc < 2)
    {
        std::fprintf(stderr, "usage: %s <ckpt dir> [27B|tiny] [prompt] [max new tokens] [acc32]\n", argv[0]);
        return 2;
    }
    const std::string ckptDir = argv[1];
    const bool tiny = argc > 2 && std::strcmp(argv[2], "tiny") == 0;
    const std::string text = argc > 3 ? argv[3] : "Vulkan이 무엇인지 세 문장으로 설명해 줘.";
    const int maxNewTokens = argc > 4 ? std::atoi(argv[4]) : 64;
    const bool acc32 = argc > 5 && std::strcmp(argv[5], "acc32") == 0;

    // Model
    const auto modelCfg = tiny ? qwen38::ModelConfig::Tiny() : qwen38::ModelConfig::_27B();
    std::printf("Qwen3.8 %s from %s\n", modelCfg.variant, ckptDir.c_str());
    qwen38::Net net({ .wDefaultDtype = Dtype::Fp16 }, modelCfg, { .maxRuntimeContext = 4096 });
    if (acc32)
        net.selectDtypes<"acc32">();

    // Weights
    {
        utils::TimeChecker t("Weights loaded in {}ms");
        qwen38::qwen::TrackedCheckpoint ckpt(ckptDir);
        net.load(qwen38::qwen::readWeights(modelCfg, ckpt, Dtype::Fp16));
    }

    // Prompt
    utils::Tokenizer tokenizer(ckptDir + "/tokenizer.json");
    const std::vector<int> stopIds = qwen38::stopTokenIds(tokenizer);
    std::vector<int> ids = tokenizer.encode(qwen38::chatPrompt(text));
    const uint32_t promptLength = uint32_t(ids.size());
    std::printf("\nPrompt (%u tokens): \"%s\"\n", promptLength, text.c_str());

    Tensor promptTokenIds = Tensor({ promptLength }).setData(ids.data());
    Tensor nextTokenId;
    auto isStop = [&](int id) { return std::find(stopIds.begin(), stopIds.end(), id) != stopIds.end(); };

    // Prefill: the prompt in one forward, the first answer token out
    {
        utils::TimeChecker t("\n▶ Prefill {} tokens in {}ms", promptLength);
        net.prefill(promptTokenIds, &nextTokenId);
        ids.push_back(int(nextTokenId.getData<uint32_t>()[0]));
    }

    // Decode: one token a step until a stop token or the limit
    int generated = 1;
    {
        utils::TimeChecker t("▶ Decode in {}ms");
        while (!isStop(ids.back()) && generated < maxNewTokens)
        {
            net.decode(&nextTokenId);
            ids.push_back(int(nextTokenId.getData<uint32_t>()[0]));
            ++generated;
        }
    }

    // Answer: what follows the prompt, the stop token left out
    std::vector<int> answer(ids.begin() + promptLength, ids.end());
    const bool stopped = !answer.empty() && isStop(answer.back());
    if (stopped)
        answer.pop_back();
    std::printf("\n=== Answer (%d tokens%s) ===\n%s\n", generated, stopped ? ", stopped" : ", limit reached",
                tokenizer.decode(answer).c_str());
    std::printf("\ngenerated ids:");
    for (size_t i = promptLength; i < ids.size(); ++i)
        std::printf(" %d", ids[i]);
    std::printf("\n");
    return 0;
}

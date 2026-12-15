/*=============================================================================
  Qwen3.8's text processing: the chat template, image placeholders, stop tokens
=============================================================================*/

#ifndef EXPERIMENTAL_QWEN38_PROCESSING_H
#define EXPERIMENTAL_QWEN38_PROCESSING_H

#include "vai/utils/tokenizer.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>


namespace model::experimental::qwen38 {


// One user turn of chat_template.jinja with enable_thinking=False and no system prompt: the
// images ahead of the text, the reply opened with an empty think block, as
//   apply_chat_template([{"role": "user", "content": [image.., text]}],
//                       add_generation_prompt=True, enable_thinking=False)
// renders it.
inline std::string chatPrompt(const std::string& text, uint32_t imageCount = 0)
{
    std::string prompt = "<|im_start|>user\n";
    for (uint32_t i = 0; i < imageCount; ++i)
        prompt += "<|vision_start|><|image_pad|><|vision_end|>";
    return prompt + text + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
}


// Each <|image_pad|> becomes tokensPerImage of them, one per token the vision merger hands an image
// (448 x 448 at patch 16, 2 x 2 merged: 196).
inline std::string expandImagePlaceholders(const std::string& prompt, uint32_t tokensPerImage)
{
    const std::string pad = "<|image_pad|>";

    std::string expanded;
    for (uint32_t i = 0; i < tokensPerImage; ++i)
        expanded += pad;

    std::string out;
    size_t last = 0;
    for (size_t pos; (pos = prompt.find(pad, last)) != std::string::npos; last = pos + pad.size())
        out += prompt.substr(last, pos - last) + expanded;

    return out + prompt.substr(last);
}


// The ids generation stops at: the 27B's generation_config.json eos_token_id, <|im_end|> (248046) and
// <|endoftext|> (248044), looked up by piece so a changed vocabulary fails loudly.
inline std::vector<int> stopTokenIds(const vai::utils::Tokenizer& tok)
{
    std::vector<int> ids;
    for (const char* piece : { "<|im_end|>", "<|endoftext|>" })
    {
        const int id = tok.pieceToId(piece);
        if (id < 0)
            throw std::runtime_error(std::string("qwen38: ") + piece + " is not in the tokenizer's vocabulary");
        ids.push_back(id);
    }
    return ids;
}


}   // namespace model::experimental::qwen38

#endif   // EXPERIMENTAL_QWEN38_PROCESSING_H

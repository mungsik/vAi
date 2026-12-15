cmake_minimum_required(VERSION 3.20)

project(check-weights-qwen38)

# check-weights-qwen38 — runs qwen-weights.h's readWeights() on a checkpoint and writes
# per-tensor stats for tools/check_weights.py to compare against PyTorch
add_executable(${PROJECT_NAME}
    tools/check-weights.cpp
)

# test-rope-qwen38 — the Rope node's partial RoPE (rotaryDim) against transformers' formula on the CPU
add_executable(test-rope-qwen38
    tools/test-rope.cpp
)

# test-attention-qwen38 — groups/attention.h on the tiny checkpoint against tools/dump_attention.py
add_executable(test-attention-qwen38
    tools/test-attention.cpp
)

# test-tokenizer-qwen38 — processing.h and the tokenizer against tools/make_tokenizer_cases.py
add_executable(test-tokenizer-qwen38
    tools/test-tokenizer.cpp
)

# test-block-qwen38 — groups/decoder.h's attention block and the final norm against tools/make_block_case.py
add_executable(test-block-qwen38
    tools/test-block.cpp
)

# demo-qwen38 — answers one text prompt, greedy (DeltaNet stubbed until groups/gated-deltanet.h lands)
add_executable(demo-qwen38
    demo.cpp
)

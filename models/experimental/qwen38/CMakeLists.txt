cmake_minimum_required(VERSION 3.20)

project(check-weights-qwen38)

# check-weights-qwen38 — runs qwen-weights.h's readWeights() on a checkpoint and writes
# per-tensor stats for tools/check_weights.py to compare against PyTorch
add_executable(${PROJECT_NAME}
    tools/check-weights.cpp
)

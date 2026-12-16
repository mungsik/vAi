#include "../nodes/causal-conv.h"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

uint32_t readUInt(std::ifstream& stream)
{
    uint32_t value;
    stream.read(reinterpret_cast<char*>(&value), sizeof(value));
    return value;
}

vai::Tensor readTensor(std::ifstream& stream, uint32_t rows, uint32_t cols)
{
    std::vector<float> values(size_t(rows) * cols);
    stream.read(reinterpret_cast<char*>(values.data()), values.size() * sizeof(float));
    return vai::Tensor({ rows, cols }).setFloats(std::move(values));
}

void run(std::ifstream& source, std::ofstream& result)
{
    const uint32_t channels = readUInt(source);
    const uint32_t steps = readUInt(source);
    if (!channels || channels > 10240 || !steps || steps > 128)
        throw std::runtime_error("Invalid test dimensions");

    vai::NeuralNet net({ .uploadChunkSizeMiB = 1,
                         .wDefaultDtype = vai::Dtype::Fp32,
                         .oDefaultDtype = vai::Dtype::Fp32 });
    model::experimental::qwen38::node::CausalConv conv({ .channels = channels });
    net.input("x") - conv - net.output("y");
    conv["weight"] = readTensor(source, channels, 4);

    const auto host = eva::MEMORY_PROPERTY::HOST_VISIBLE | eva::MEMORY_PROPERTY::HOST_COHERENT;
    auto counter = net.device().createBuffer({
        .size = sizeof(uint32_t), .usage = eva::BUFFER_USAGE::UNIFORM_BUFFER, .reqMemProps = host });
    conv.setKvCacheCounter(counter);

    // Persistent slots are not forward outputs. Bind a readable buffer and
    // poison its initial contents to catch missing zero-padding on reset.
    auto& state = conv["convState"];
    auto buffer = net.bufferPool().requestBuffer(eva::BUFFER_USAGE::STORAGE_BUFFER, host, state.numBytes());
    auto* history = buffer.buffer.map();
    std::memset(history, 0xff, state.numBytes());
    state.bindBuffer(std::move(buffer));

    vai::Tensor output;
    for (uint32_t step = 0; step < steps; ++step)
    {
        const auto pos = readUInt(source);
        const auto length = readUInt(source);
        if (!length || length > 64)
            throw std::runtime_error("Invalid chunk length");
        std::memcpy(counter.map(), &pos, sizeof(pos));
        net({ { "x", readTensor(source, length, channels) } }, { { "y", &output } });
        net.sync();
        result.write(reinterpret_cast<const char*>(output.getData<float>()), output.numBytes());
        result.write(reinterpret_cast<const char*>(history), state.numBytes());
    }
}

}   // namespace

int main(int argc, char** argv)
{
    if (argc != 3)
        return 2;
    try
    {
        std::ifstream source(argv[1], std::ios::binary);
        std::ofstream result(argv[2], std::ios::binary);
        source.exceptions(std::ios::failbit | std::ios::badbit);
        result.exceptions(std::ios::failbit | std::ios::badbit);
        run(source, result);
        result.close();
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

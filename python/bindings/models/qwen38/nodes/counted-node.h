#pragma once

#include "vai/engine/neural-net.h"

namespace pyvai::qwen38 {

template<class Node>
struct CountedNode : Node
{
    eva::Buffer counter;

    explicit CountedNode(typename Node::Config config)
    : Node(config)
    , counter(this->device().createBuffer({
          .size = sizeof(uint32_t),
          .usage = eva::BUFFER_USAGE::UNIFORM_BUFFER,
          .reqMemProps = eva::MEMORY_PROPERTY::HOST_VISIBLE | eva::MEMORY_PROPERTY::HOST_COHERENT,
      }))
    {
        *reinterpret_cast<uint32_t*>(counter.map()) = 0;
        this->setKvCacheCounter(counter);
    }

    ~CountedNode() { counter.destroy(); }

    uint32_t count() { return *reinterpret_cast<const uint32_t*>(counter.map()); }

    void writeCount(uint32_t count)
    {
        // The previous dispatch may still be reading this uniform.
        const_cast<vai::NeuralNet*>(this->ownedNet_)->sync();
        *reinterpret_cast<uint32_t*>(counter.map()) = count;
    }
};

}   // namespace pyvai::qwen38

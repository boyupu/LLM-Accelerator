#ifndef LLM_SIM_DMA_PARAMS_H
#define LLM_SIM_DMA_PARAMS_H

#include <vector>
#include <string>
#include <memory>
#include "dma_utils.h"

namespace LLM_SIM_DMA {
    // Hardware resources parameters
    const int NUM_BUFFER = 11;
    const int NUM_MAX_CHANNEL = 2;
    // resource type parameters
    const std::vector<int> buffer_size = {}; 
    // true for in (output from a module), false for out (input to a module)
    const std::vector<BufferIO_t> buffer_io_type = {}; 
    // latency estimate parameters
    const uint64_t RBW = 8;
    const uint64_t WBW = 8;
    const uint64_t overhead = 5;
    
}
#endif
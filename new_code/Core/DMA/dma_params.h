#ifndef LLM_SIM_DMA_PARAMS_H
#define LLM_SIM_DMA_PARAMS_H

#include <vector>
#include <string>
#include <memory>
#include "dma_utils.h"

namespace LLM_SIM_DMA {
    // Hardware resources parameters
    constexpr int NUM_MAX_CHANNEL = 2;
    // Buffer info parameters
    constexpr int ARRAY_NUM = 1;
    enum ARRRY_BUF_TYPES { IN, OUT, BUF_NUM }; // the sequence of the buffer type is also the index of the port
    constexpr int ARRAY_OFF = ARRAY_NUM * ARRRY_BUF_TYPES::BUF_NUM; // the offset of the array buffer in the global buffer index (for example, if we have 2 array buffers, then the first array buffer will use global buffer index 0 and 1, and the second array buffer will use global buffer index 2 and 3, so the offset for the next module will be 4)
    constexpr int VECTOR_NUM = 1;
    enum VECTOR_BUF_TYPES { IN, WEIGHT, OUT, BUF_NUM };
    constexpr int VECTOR_OFF = VECTOR_NUM * VECTOR_BUF_TYPES::BUF_NUM;
    constexpr int DRAM_NUM = 1;
    enum DRAM_BUF_TYPES { READ, WRITE, BUF_NUM };
    constexpr int DRAM_OFF = DRAM_NUM * DRAM_BUF_TYPES::BUF_NUM;
    constexpr int NOC_NUM = 1;
    enum NOC_BUF_TYPES { READ, WRITE, BUF_NUM };
    constexpr int NOC_OFF = NOC_NUM * NOC_BUF_TYPES::BUF_NUM;
    enum OTHER_BUF_TYPES { K_BUFFER, V_BUFFER, RMS_BUF, BUF_NUM };
    constexpr int OTHER_OFF = OTHER_BUF_TYPES::BUF_NUM;
    // Note: this sequence of adding is also the sequence of these ports
    constexpr int DMA_BUF_NUM = ARRAY_NUM * ARRRY_BUF_TYPES::BUF_NUM + VECTOR_NUM * VECTOR_BUF_TYPES::BUF_NUM + DRAM_NUM * DRAM_BUF_TYPES::BUF_NUM + NOC_NUM * NOC_BUF_TYPES::BUF_NUM + OTHER_BUF_TYPES::BUF_NUM;
    constexpr int IN_BUF_NUM = ARRAY_NUM + VECTOR_NUM + DRAM_NUM + NOC_NUM;
    constexpr int OUT_BUF_NUM = ARRAY_NUM + VECTOR_NUM + DRAM_NUM + NOC_NUM;

    // resource type parameters
    // true for in (output from a module), false for out (input to a module)
    // const std::vector<BufferIO_t> buffer_io_type = {}; 
    // latency estimate parameters
    const uint64_t RBW = 8;
    const uint64_t WBW = 8;
    const uint64_t overhead = 5;
    
}
#endif
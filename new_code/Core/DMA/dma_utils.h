#ifndef LLM_SIM_DMA_UTILS_H
#define LLM_SIM_DMA_UTILS_H

#include <vector>
#include <string>
#include "utils/BaseInst.h"


/*
namespace LLM_SIM_DMA {
    const int NUM_BUFFER = 11;
    const std::vector<int> buffer_size = {};
    const std::vector<std::string> buffer_name = {};
    const std::vector<bool> buffer_io_type = {}; // true for in (output from a module), false for out (input to a module)
}
*/

namespace LLM_SIM_DMA {
    enum class BufferIO_t {
        IN,
        OUT,
        NORMAL,
        NUM_TYPE,
    };
    // Transportation DataStruct
    struct DMATrans_t {
        DMATrans_t(LLM_SIM_INST::DMAInstPtr_t inst, uint64_t lat) : inst_ptr(inst), total_lat(lat) {}
        LLM_SIM_INST::DMAInstPtr_t inst_ptr;
        uint64_t curr_lat = 0;
        uint64_t total_lat;
    };
}


#endif
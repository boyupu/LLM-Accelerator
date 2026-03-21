#ifndef LLM_SIM_DRAM_UTILS_H
#define LLM_SIM_DRAM_UTILS_H

#include <iostream>
#include <vector>
#include <string>

namespace LLM_SIM_DRAM {

    // request data struct
    template <typename T>
    struct DRAMData_t {
        std::vector<T> data; // data vector, the size is determined by the request length
        std::vector<int> shape;
    };

    template <typename T>
    struct DRAMReq_t {
        uint64_t tag; // unique tag for each request, used for tracking the request when calculating latency
        uint64_t addr;
        std::string data_key;
        uint64_t len;
        bool is_read;
        DRAMData_t<T> data; // for write request, data to be written; for read request, data read from DRAM
    };
}


#endif
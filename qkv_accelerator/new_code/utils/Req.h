#ifndef LLM_SIM_REQ_H
#define LLM_SIM_REQ_H

#include <iostream>
#include <string>
#include <vector>
#include <memory>
#include <utility>

#include "utils/BaseInst.h"

namespace LLM_SIM_DRAM {

class DRAMAddr_t {
    public:
        DRAMAddr_t(const std::string& path, uint64_t offset, uint64_t size)
            : file_path(path), offset_bytes(offset), size_bytes(size) {}

        const std::string file_path;      // absolute path to the bin file
        const uint64_t offset_bytes;  // byte offset from the start of the file
        const uint64_t size_bytes;  // number of bytes to read/write
};
using DRAMAddrPtr_t = std::shared_ptr<DRAMAddr_t>;


class Req_t: public LLM_SIM_INST::BaseInst_t {
    public:
        explicit Req_t(DRAMAddrPtr_t addr_ptr, uint64_t len, bool is_read, bool bf16 = false) :
        addr_ptr(addr_ptr), len(len), is_read(is_read), bf16(bf16) {LLM_SIM_INST::BaseInst_t::type_ = LLM_SIM_INST::InstType_t::DRAM; }
        uint64_t tid = 0; // transaction id for tracking request-response pairs
        
        const DRAMAddrPtr_t addr_ptr; // address for accessing value
        // std::vector<T> data; // value from DRAM or for writing
        const uint64_t len;
        const bool is_read; // true for read request, false for write request      
        const bool bf16; // Packed 16-bit weight reads; other requests remain legacy FP32.
};

using ReqPtr_t = std::shared_ptr<Req_t>;
}

#endif

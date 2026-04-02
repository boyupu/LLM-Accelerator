#ifndef LLM_SIM_REQ_H
#define LLM_SIM_REQ_H

#include <iostream>
#include <string>
#include <vector>
#include <memory>
#include <utility>

namespace LLM_SIM_DRAM {

class DRAMAddr_t {
    public:
        DRAMAddr_t() {}
        DRAMAddr_t(const std::string& path, uint64_t offset, uint64_t size)
            : file_path(path), offset_bytes(offset), size_bytes(size) {}

        std::string file_path;      // absolute path to the bin file
        uint64_t offset_bytes = 0;  // byte offset from the start of the file
        uint64_t size_bytes   = 0;  // number of bytes to read/write
};
using DRAMAddrPtr_t = std::shared_ptr<DRAMAddr_t>;


class Req_t {
    public:
        Req_t() {}
        Req_t(const std::string& name) : addr_ptr(std::make_shared<DRAMAddr_t>()) { addr_ptr->file_path = name; }
        Req_t(const std::string& name, uint64_t offset, uint64_t size) : addr_ptr(std::make_shared<DRAMAddr_t>(name, offset, size)) {}
        Req_t(DRAMAddrPtr_t addr_ptr) : addr_ptr(addr_ptr) {}
        uint64_t tid = 0; // transaction id for tracking request-response pairs
        
        DRAMAddrPtr_t addr_ptr; // address for accessing value
        // std::vector<T> data; // value from DRAM or for writing
        uint64_t len;
        bool is_read; // true for read request, false for write request      
};

using ReqPtr_t = std::shared_ptr<Req_t>;
}

#endif
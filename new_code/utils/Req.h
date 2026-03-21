#ifndef LLM_SIM_REQ_H
#define LLM_SIM_REQ_H

#include <iostream>
#include <string>
#include <vector>
#include <memory>
#include <utility>

namespace LLM_SIM_DRAM {
template <typename T>
class Req_t {
    public:
        Req_t() {}
        Req_t(const std::string& name) : access_name(name) {}
        uint64_t tid = 0; // transaction id for tracking request-response pairs
        
        std::string access_name; // key for accessing value
        std::vector<T> data; // value from DRAM or for writing
        bool is_read; // true for read request, false for write request
        
        // customize
        bool custom_flag= false;
        uint64_t custom_latency = 0;
        
};

template <typename T>
using ReqPtr_t = std::shared_ptr<Req_t<T>>;
}

#endif
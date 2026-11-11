#ifndef LLM_SIM_DATA_MANGER_H
#define LLM_SIM_DATA_MANGER_H

#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <unordered_map>
#include <memory>
#include <mutex>
#include <systemc.h>

#include "utils/Req.h"

template <typename T>
class DataManager {
    public:
        DataManager();
        // file access API (thread-safe)
        void write_data(const LLM_SIM_DRAM::DRAMAddrPtr_t& addr_ptr, const std::vector<T>& data);
        std::vector<T> read_data(const LLM_SIM_DRAM::DRAMAddrPtr_t& addr_ptr);
        std::vector<uint16_t> read_bf16(const LLM_SIM_DRAM::DRAMAddrPtr_t& addr_ptr);

    private:
        // per-file mutex: serialises concurrent access to the same file while
        // allowing different files to be accessed in parallel
        std::mutex map_mutex_;
        std::unordered_map<std::string, std::unique_ptr<std::mutex>> file_mutexes_;

        // returns a stable reference to the mutex for 'path' (creates it on first use)
        std::mutex& get_file_mutex(const std::string& path);
};

#endif // LLM_SIM_DATA_MANGER_H

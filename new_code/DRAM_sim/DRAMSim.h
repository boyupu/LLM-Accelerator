#ifndef LLM_SIM_DRAM_SIM_H
#define LLM_SIM_DRAM_SIM_H

#include <iostream>
#include <vector>
#include <string>
// #include <yaml-cpp/yaml.h>
#include <unordered_map>

#include "buffer.h"
#include "fifo.h"
#include "dram_utils.h"
#include "DRAMOpLat.h"
#include "DRAMRead.h"
#include "DRAMWrite.h"

template <typename T>
class DRAMSim: public sc_module {
    public:
        DRAMSim(sc_module_name name, const int num_src = LLM_SIM_DRAM::NUM_SRC);
        // IO ports
        sc_in_clk clk;
        sc_vector<buffer_in<LLM_SIM_DRAM::DRAMReq_t<T>>> dram_in;
        sc_vector<fifo<LLM_SIM_DRAM::DRAMReq_t<T>>> dram_out;
    private:
        const int NUM_SRC_;
        DRAMOpLat* dram_op_lat_;
        DRAMRead<T>* dram_read_;
        DRAMWrite<T>* dram_write_;
        // main threads functions
        void run();
        // fifos for connection with submodules
        sc_vector<fifo<LLM_SIM_DRAM::DRAMReq_t<T>>> read_in_req_fifos_;
        sc_vector<fifo<LLM_SIM_DRAM::DRAMReq_t<T>>> write_in_req_fifos_;
        fifo<LLM_SIM_DRAM::DRAMReq_t<T>> read_out_req_fifo_;
        fifo<LLM_SIM_DRAM::DRAMReq_t<T>> write_out_req_fifo_;
        // helper registers
        std::unordered_map<std::string, LLM_SIM_DRAM::DRAMData_t<T>> dram_data_storage_;
        std::unordered_map<uint64_t, LLM_SIM_DRAM::DRAMReq_t<T>> accessing_reqs_; // key: tag, value: the request being accessed, used for storing the request when calculating DRAM operation latency;
        std::unordered_map<uint64_t, uint64_t> req_issue_time_; // key: tag, value: remaining time
        std::queue<LLM_SIM_DRAM::DRAMReq_t<T>> fin_reqs_queue_;
        // helper functions
        void access_dram(const LLM_SIM_DRAM::DRAMReq_t<T>& req);
        void checking_access();
    
};

#endif // LLM_SIM_DRAM_SIM_H
#ifndef LLM_SIM_DRAM_READ_H
#define LLM_SIM_DRAM_READ_H


#include <iostream>
#include <vector>
#include <string>
#include <systemc.h>
#include "dram_utils.h"
#include "fifo.h"
#include "dram_params.h"
#include "DRAMPri.h"


/*
    This a DRAM read channel for calculating BUS latency of reading data from DRAM
*/

template <typename T>
class DRAMRead: public sc_module {
    public:
        DRAMRead(sc_module_name name);
        // IO ports
        sc_in_clk clk;
        sc_vector<fifo_in<LLM_SIM_DRAM::DRAMReq_t<T>>> dram_read_ins;
        fifo_out<LLM_SIM_DRAM::DRAMData_t<T>> dram_read_out;
    private:
        DRAMPri* dram_read_pri_;
        // main thread functions
        void run();
        // helper functions
        uint64_t calculate_bus_latency(const uint64_t addr, const int size) const;
};



#endif
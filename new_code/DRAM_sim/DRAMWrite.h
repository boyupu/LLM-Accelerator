#ifndef LLM_SIM_DRAM_WRITE_H
#define LLM_SIM_DRAM_WRITE_H


#include <iostream>
#include <vector>
#include <string>
#include <systemc.h>
#include "dram_utils.h"
#include "fifo.h"
#include "dram_params.h"
#include "DRAMPri.h"


/*
    This a DRAM write channel for calculating BUS latency of writing data to DRAM
*/

template <typename T>
class DRAMWrite: public sc_module {
    public:
        DRAMWrite(sc_module_name name);
        // IO ports
        sc_in_clk clk;
        sc_vector<fifo_in<LLM_SIM_DRAM::DRAMReq_t<T>>> dram_write_ins;
        fifo_out<LLM_SIM_DRAM::DRAMData_t<T>> dram_write_out;
    private:
        DRAMPri* dram_write_pri_;
        // main thread functions
        void run();
        // helper functions
        uint64_t calculate_bus_latency(const uint64_t addr, const int size) const;
};



#endif
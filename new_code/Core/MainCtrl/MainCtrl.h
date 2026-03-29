#ifndef LLM_SIM_MAINCTRL_H
#define LLM_SIM_MAINCTRL_H


#include <iostream>
#include <vector>
#include <map>
#include <string>
#include <systemc.h>

#include "utils/BaseInst.h"
#include "utils/buffer.h"
#include "utils/fifo.h"
#include "Core/MainCtrl/PortBundle.h"
// #include "Core/MainCtrl/Decoder/Decoder.h"

template<typename T>
class MainCtrl : public sc_module {
    public:
        MainCtrl(sc_module_name name, std::string inst_file_path);
        sc_in_clk clk;
        sc_vector<sc_in<bool>> buf_busy_in;
        sc_vector<buffer_out<LLM_SIM_INST::ArrayInstPtr_t>> buf_inst_out;
        sc_vector<sc_out<bool>> array_busy_in;
        
        sc_vector<buffer_out<LLM_SIM_INST::VectorInstPtr_t>> vector_inst_out;
        sc_vector<sc_out<bool>> vector_busy_in;
        
        sc_vector<buffer_out<LLM_SIM_INST::DMAInstPtr_t>> dma_inst_out;
        sc_vector<sc_out<bool>> dma_busy_in;
        
        sc_vector<buffer_out<LLM_SIM_INST::NoCInstPtr_t>> noc_inst_out;
        
        
        sc_vector<buffer_out<LLM_SIM_INST::DRAMInstPtr_t>> dram_inst_out;
        
    private:
        PortBundle* port_bundle_;
        Decoder* decoder_;
        void run();
        std::string inst_file_path_;
        
        
};

#endif
#ifndef LLM_SIM_DMA_H
#define LLM_SIM_DMA_H

#include <iostream>
#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <fstream>
#include <systemc.h>

#include "dma_utils.h"
#include "dma_params.h"
#include "BaseInst.h"
#include "fifo.h"
#include "buffer.h"
#include "Data.h"
// #include "DMAOp.h"


template <typename T>
class DMA: public sc_module {
    public:
        DMA(sc_module_name name);
        // clk signal
        sc_in_clk clk;
        // IO ports
        sc_vector<buffer_in<LLM_SIM_DATA::DataPtr_t<T>>> in_bufs; // DMA 讀取來源的 buffer
        sc_vector<buffer_out<LLM_SIM_DATA::DataPtr_t<T>>> out_bufs; // DMA 寫入
        buffer_in<LLM_SIM_INST::DMAInstPtr_t> inst_in; // DMA 指令輸入
        sc_vector<sc_out<bool>> buf_busy;
        sc_out<bool> dma_busy;
    private:
        std::vector<std::vector<T>> bufs(LLM_SIM_DMA::NUM_BUFFER); // DMA 內部 buffer（每個 buffer 是一條 vector）
        std::vector<int> bufNum2IOIndex(LLM_SIM_DMA::NUM_BUFFER, -1); // global buffer id to IO index (for in_bufs/out_bufs)
        std::vector<int> IOIndex2BufNum_in; // IO index to global buffer id for input buffers
        std::vector<int> IOIndex2BufNum_out; // IO index to global buffer id for output buffers
        
        // Transportation Data Structure
        std::unordered_map<int, LLM_SIM_DMA::DMATrans_t> trans_data_map; // global buffer id to transportation data (for handling data hazard, we can also use a set to record which buffer is currently transporting data)
        // output buffer tracking
        std::unordered_map<int, bool> out_buf_track; // for tracking the data of output buffer is received, bool for tracking if the buffer is written in the current cycle
        // thread function
        void run();
        // helper functions
        void move_buf(const LLM_SIM_INST::DMAInstPtr_t& inst_ptr); // bufs will be moved in this function
        uint64_t cal_lat(const LLM_SIM_INST::DMAInstPtr_t& inst_ptr) const;

};


#endif
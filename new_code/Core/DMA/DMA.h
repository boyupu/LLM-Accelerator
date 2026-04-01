#ifndef LLM_SIM_DMA_H
#define LLM_SIM_DMA_H

#include <iostream>
#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <fstream>
#include <systemc.h>

#include "Core/DMA/dma_utils.h"
#include "Core/DMA/dma_params.h"
#include "utils/BaseInst.h"
#include "utils/buffer.h"
#include "utils/Data.h"
#include "utils/bufferAddr.h"
#include "utils/busyState.h"
#include "utils/TransChannel.h"
// #include "DMAOp.h"


template <typename T>
class DMA: public sc_module {
    public:
        SC_HAS_PROCESS(DMA);
        DMA(sc_module_name name);
        // clk signal
        sc_in_clk clk;
        // IO ports
        sc_vector<sc_in<LLM_SIM_DATA::DataPtr_t<T>>> in_bufs; // DMA 讀取來源的 buffer
        sc_vector<sc_out<LLM_SIM_DATA::DataPtr_t<T>>> out_bufs; // DMA 寫入
        buffer_in<LLM_SIM_INST::DMAInstPtr_t> inst_in; // DMA 指令輸入
        sc_out<LLM_SIM_BUSY::DMABusyPtr_t>     dma_busy; // busy state 輸出 port
    private:
        std::vector<LLM_SIM_DATA::Data_t<T>> other_bufs; // DMA 內部 buffer
        // 內部追蹤表，由 run() 每 cycle sync 至 dma_busy
        std::unordered_map<int, LLM_SIM_INST::DMAInstPtr_t> channel_map;
        sc_semaphore sem;
        // Channel 子模組：每個 channel 各自獨立計算 latency
        // 每個 channel_proc 永遠只寫自己的 fin/busy port → 不觸發 E115
        TransChannel* ch_;
        sc_vector<sc_signal<bool>>     SC_NAMED(start_sig_); // run() 寫，Channel 讀（one-shot pulse）
        sc_vector<sc_signal<uint64_t>> SC_NAMED(lat_sig_);   // run() 寫，Channel 讀（穩定保持）
        sc_vector<sc_signal<bool>>     SC_NAMED(fin_sig_);   // Channel 寫，run() 讀（one-cycle pulse）
        sc_vector<sc_signal<bool>>     SC_NAMED(busy_sig_);  // Channel 寫（DMA 以 channel_map 自行追蹤，此僅供連接）
        // Pending external writes —— move_buf 存入，run() 每個 clk 統一 flush 至 out_bufs
        // （run() 是 out_bufs 的唯一 driver，避免 E115）
        struct PendOutWrite { int out_idx; LLM_SIM_DATA::DataPtr_t<T> data; };
        std::vector<PendOutWrite> pend_out_;
        void run();
        // helper functions
        void move_buf(const LLM_SIM_INST::DMAInstPtr_t& inst_ptr);
        uint64_t cal_lat(const LLM_SIM_INST::DMAInstPtr_t& inst_ptr) const;
        inline int get_in_idx(const LLM_SIM_BUF::BaseAddrPtr_t buf_addr_ptr) const;
        inline int get_out_idx(const LLM_SIM_BUF::BaseAddrPtr_t buf_addr_ptr) const;
        inline int get_other_idx(const LLM_SIM_BUF::BaseAddrPtr_t buf_addr_ptr) const;

};


#endif
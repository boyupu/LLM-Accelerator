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
        // Per-channel finish signals (長度 NUM_MAX_CHANNEL)
        // channel_thread 寫入 ch_fin_[channel_id]，run() 每 cycle 讀取
        // SC_MANY_WRITERS: 不同時間點不同 sc_spawn thread 複用同一 channel_id 的 slot
        sc_vector<sc_signal<bool, SC_MANY_WRITERS>> ch_fin_;
        // Pending external writes —— channel_thread 存入，run() 每個 clk 統一 flush 至 out_bufs
        // （避免多個 sc_spawn thread 成為 out_bufs 的 second driver 觸發 E115）
        struct PendOutWrite { int out_idx; LLM_SIM_DATA::DataPtr_t<T> data; };
        std::vector<PendOutWrite> pend_out_;
        void run();
        void channel_thread(LLM_SIM_INST::DMAInstPtr_t inst_ptr, int channel_id);
        // helper functions
        void move_buf(const LLM_SIM_INST::DMAInstPtr_t& inst_ptr);
        uint64_t cal_lat(const LLM_SIM_INST::DMAInstPtr_t& inst_ptr) const;
        inline int get_in_idx(const LLM_SIM_BUF::BaseAddrPtr_t buf_addr_ptr) const;
        inline int get_out_idx(const LLM_SIM_BUF::BaseAddrPtr_t buf_addr_ptr) const;
        inline int get_other_idx(const LLM_SIM_BUF::BaseAddrPtr_t buf_addr_ptr) const;

};


#endif
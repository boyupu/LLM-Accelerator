#ifndef LLM_SIM_DMA_H
#define LLM_SIM_DMA_H

#include <iostream>
#include <string>
#include <vector>
#include <unordered_map>
#include <fstream>
#include <systemc.h>

#include "Core/DMA/dma_params.h"
#include "utils/BaseInst.h"
#include "utils/buffer.h"
#include "utils/Data.h"
#include "utils/bufferAddr.h"
#include "utils/busyState.h"
#include "utils/TransChannel.h"


template <typename T>
class DMA: public sc_module {
    public:
        SC_HAS_PROCESS(DMA);
        DMA(sc_module_name name, bool bounded_mlp = false);
        // clk signal
        sc_in_clk clk;

        // ── Non-DRAM / Non-NoC IO ports (sc_in / sc_out, unchanged) ──────
        sc_vector<sc_in<LLM_SIM_DATA::DataPtr_t<T>>>  in_bufs;  // ARRAY::OUT, VECTOR::OUT
        sc_vector<sc_out<LLM_SIM_DATA::DataPtr_t<T>>> out_bufs; // ARRAY::IN, VECTOR::IN+WEIGHT

        // ── DRAM data ports (timing is modelled internally) ─────────────
        // dram_read_in:   DRAM delivers the read payload (one DataPtr per request)
        sc_fifo_in<LLM_SIM_DATA::DataPtr_t<T>>        dram_read_in;
        // dram_write_out: DMA pushes the write payload after transfer latency
        sc_fifo_out<LLM_SIM_DATA::DataPtr_t<T>>       dram_write_out;

        // ── NoC data ports (timing is modelled internally) ────────────────
        // noc_recv_in:  Router delivers the received DataPtr to the DMA
        sc_fifo_in<LLM_SIM_DATA::DataPtr_t<T>>        noc_recv_in;
        // noc_send_out: DMA pushes the send payload after transfer latency
        sc_fifo_out<LLM_SIM_DATA::DataPtr_t<T>>       noc_send_out;

        // ── Instruction input & busy output ──────────────────────────────
        buffer_in<LLM_SIM_INST::DMAInstPtr_t>         inst_in;
        sc_out<LLM_SIM_BUSY::DMABusyPtr_t>            dma_busy;

    private:
        const bool bounded_mlp_;
        void validate_scratch_transfer(const LLM_SIM_INST::DMAInstPtr_t& inst) const;
        // ── Channel-state machine ─────────────────────────────────────────
        //   NORMAL          – ARRAY/VECTOR/DMA buf; timer → move_buf
        //   DRAM_WRITE      – local→DRAM; timer → gather_src → dram_write_out
        //   DRAM_READ_WAIT  – DRAM→local; poll dram_read_in → start timer
        //   DRAM_READ_TIMER – (phase 2);  timer → move_buf_staged
        //   NOC_SEND        – local→NoC;  timer → gather_src → noc_send_out
        //   NOC_RECV_WAIT   – NoC→local;  poll noc_recv_in → start timer
        //   NOC_RECV_TIMER  – (phase 2);  timer → move_buf_staged
        enum class ChanState {
            NORMAL,
            DRAM_WRITE,
            DRAM_READ_WAIT,
            DRAM_READ_TIMER,
            NOC_SEND,
            NOC_RECV_WAIT,
            NOC_RECV_TIMER
        };

        struct ChanEntry {
            LLM_SIM_INST::DMAInstPtr_t inst;
            ChanState                  state  = ChanState::NORMAL;
            LLM_SIM_DATA::DataPtr_t<T> staged; // data received from fifo (READ*/RECV*)
        };

        // ── Internal buffers (DMAAddr_t targets) ─────────────────────────
        std::vector<LLM_SIM_DATA::Data_t<T>> other_bufs;

        // ── Unified channel map (covers all transfer types) ───────────────
        std::unordered_map<int, ChanEntry> channel_map;
        sc_semaphore                       sem;

        // ── TransChannel (shared timer for all transfer types) ────────────
        TransChannel* ch_;
        sc_vector<sc_signal<bool>>     SC_NAMED(start_sig_);
        sc_vector<sc_signal<uint64_t>> SC_NAMED(lat_sig_);
        sc_vector<sc_signal<bool>>     SC_NAMED(fin_sig_);
        sc_vector<sc_signal<bool>>     SC_NAMED(busy_sig_);

        // ── Pending external writes (flushed each cycle by run()) ─────────
        struct PendOutWrite { int out_idx; LLM_SIM_DATA::DataPtr_t<T> data; };
        std::vector<PendOutWrite> pend_out_;

        // ── Single SC thread (replaces old run+dram_thread+noc_thread) ────
        void run();

        // ── Helper functions ─────────────────────────────────────────────
        ChanState state_from_inst(const LLM_SIM_INST::DMAInstPtr_t& inst) const;
        void start_timer(int cid, uint64_t lat);

        void move_buf(const LLM_SIM_INST::DMAInstPtr_t& inst_ptr);
        void move_buf_staged(const LLM_SIM_INST::DMAInstPtr_t& inst_ptr,
                             const LLM_SIM_DATA::DataPtr_t<T>& data);
        LLM_SIM_DATA::DataPtr_t<T> gather_src(const LLM_SIM_INST::DMAInstPtr_t& inst_ptr);

        uint64_t cal_lat(const LLM_SIM_INST::DMAInstPtr_t& inst_ptr) const;
        inline int get_in_idx (const LLM_SIM_BUF::BaseAddrPtr_t buf_addr_ptr) const;
        inline int get_out_idx(const LLM_SIM_BUF::BaseAddrPtr_t buf_addr_ptr) const;
        inline int get_other_idx(const LLM_SIM_BUF::BaseAddrPtr_t buf_addr_ptr) const;
        void sync_busy();
        int  next_channel_id() const;
};


#endif

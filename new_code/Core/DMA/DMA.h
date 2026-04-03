#ifndef LLM_SIM_DMA_H
#define LLM_SIM_DMA_H

#include <iostream>
#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <fstream>
#include <systemc.h>

#include "Core/DMA/dma_params.h"
#include "utils/BaseInst.h"
#include "utils/buffer.h"
#include "utils/fifo.h"
#include "utils/Data.h"
#include "utils/bufferAddr.h"
#include "utils/busyState.h"
#include "utils/TransChannel.h"
#include "utils/Req.h"


template <typename T>
class DMA: public sc_module {
    public:
        SC_HAS_PROCESS(DMA);
        DMA(sc_module_name name);
        // clk signal
        sc_in_clk clk;

        // ── Non-DRAM / Non-NoC IO ports (sc_in / sc_out, unchanged) ──────
        sc_vector<sc_in<LLM_SIM_DATA::DataPtr_t<T>>>  in_bufs;  // ARRAY::OUT, VECTOR::OUT
        sc_vector<sc_out<LLM_SIM_DATA::DataPtr_t<T>>> out_bufs; // ARRAY::IN, VECTOR::IN+WEIGHT

        // ── DRAM ports (sc_fifo) ──────────────────────────────────────────
        // req_out: DMA sends Req_t to DRAMSim (read or write request)
        sc_fifo_out<LLM_SIM_DRAM::ReqPtr_t>           dram_req_out;
        // dram_read_in: DMASim returns read data chunk-by-chunk
        sc_fifo_in<LLM_SIM_DATA::DataPtr_t<T>>        dram_read_in;
        // dram_write_out: DMA pushes write data chunk-by-chunk to DRAMSim
        sc_fifo_out<LLM_SIM_DATA::DataPtr_t<T>>       dram_write_out;

        // ── NoC ports (sc_fifo) ──────────────────────────────────────────
        // noc_recv_in: Router delivers a received DataPtr to the DMA
        sc_fifo_in<LLM_SIM_DATA::DataPtr_t<T>>        noc_recv_in;
        // noc_send_out: DMA sends a DataPtr to the Router for transmission
        sc_fifo_out<LLM_SIM_DATA::DataPtr_t<T>>       noc_send_out;
        // noc_inst_out: DMA writes NoCInst → Router's noc_inst_in (buffer) so
        //   the Router knows how to package DataPtr_t into PacketPtr_t
        buffer_out<LLM_SIM_INST::NoCInstPtr_t>        noc_inst_out;

        // ── Instruction input & busy output ──────────────────────────────
        buffer_in<LLM_SIM_INST::DMAInstPtr_t>         inst_in;
        sc_out<LLM_SIM_BUSY::DMABusyPtr_t>            dma_busy;

    private:
        // ── Internal buffers (DMAAddr_t targets) ─────────────────────────
        std::vector<LLM_SIM_DATA::Data_t<T>> other_bufs;

        // ── Active-channel tracking ───────────────────────────────────────
        // Normal channels (ARRAY/VECTOR): managed by TransChannel, indexed by int
        std::unordered_map<int, LLM_SIM_INST::DMAInstPtr_t> channel_map;
        sc_semaphore sem;

        // DRAM active channels: instruction waiting for in-flight DRAM traffic
        // Key: channel_id; Value: DMAInstPtr whose DRAM I/O is still in progress
        std::unordered_map<int, LLM_SIM_INST::DMAInstPtr_t> dram_channel_map;
        // NoC active channels: instruction waiting for in-flight NoC traffic
        std::unordered_map<int, LLM_SIM_INST::DMAInstPtr_t> noc_channel_map;

        // ── TransChannel sub-module (only used for non-DRAM/NoC transfers) ─
        TransChannel* ch_;
        sc_vector<sc_signal<bool>>     SC_NAMED(start_sig_);
        sc_vector<sc_signal<uint64_t>> SC_NAMED(lat_sig_);
        sc_vector<sc_signal<bool>>     SC_NAMED(fin_sig_);
        sc_vector<sc_signal<bool>>     SC_NAMED(busy_sig_);

        // ── Pending external writes (flushed each cycle by run()) ─────────
        struct PendOutWrite { int out_idx; LLM_SIM_DATA::DataPtr_t<T> data; };
        std::vector<PendOutWrite> pend_out_;

        // ── SC threads ───────────────────────────────────────────────────
        void run();          // main dispatch loop (normal + DRAM/NoC dispatch)
        void dram_thread();  // handles in-flight DRAM read/write transfers
        void noc_thread();   // handles in-flight NoC send/receive transfers

        // ── Helper functions ─────────────────────────────────────────────
        void move_buf(const LLM_SIM_INST::DMAInstPtr_t& inst_ptr);
        uint64_t cal_lat(const LLM_SIM_INST::DMAInstPtr_t& inst_ptr) const;
        inline int get_in_idx (const LLM_SIM_BUF::BaseAddrPtr_t buf_addr_ptr) const;
        inline int get_out_idx(const LLM_SIM_BUF::BaseAddrPtr_t buf_addr_ptr) const;
        inline int get_other_idx(const LLM_SIM_BUF::BaseAddrPtr_t buf_addr_ptr) const;
        void sync_busy(); // rebuild and write dma_busy from all channel maps

        // next unique channel id across all channel maps
        int next_channel_id() const;
};


#endif

#ifndef LLM_SIM_DRAM_SIM_H
#define LLM_SIM_DRAM_SIM_H

#include <iostream>
#include <vector>
#include <deque>
#include <memory>
#include <algorithm>
#include <systemc.h>

#include "DRAM_sim/dram_params.h"
#include "DRAM_sim/DataManager.h"
#include "DRAM_sim/SharedBandwidth.h"
#include "utils/buffer.h"
#include "utils/fifo.h"
#include "utils/Data.h"
#include "utils/Req.h"
#include "utils/busyState.h"

namespace LLM_SIM_DRAM {
struct TimingConfig {
    bool comparable_memory = false;
    uint64_t base_cycles = 5;
    // 25.6 GiB/s at 1 GHz, matching the gem5 SimpleMemory setting.
    double bytes_per_cycle = 25.6 * 1024 * 1024 * 1024 / 1e9;
    std::shared_ptr<SharedBandwidth> shared_bandwidth;
};
}

template <typename T>
class DRAMSim : public sc_module {
public:
    SC_HAS_PROCESS(DRAMSim);

    DRAMSim(sc_module_name name, DataManager<T>* data_manager,
            const int num_src = LLM_SIM_DRAM::NUM_SRC,
            LLM_SIM_DRAM::TimingConfig timing = {});

    // ---- IO ports ----
    sc_in_clk                                              clk;
    sc_vector<buffer_in<LLM_SIM_DRAM::ReqPtr_t>>          req_port;   // one per src, receives read/write requests
    sc_vector<sc_fifo_out<LLM_SIM_DATA::DataPtr_t<T>>>    read_port;  // one per src, DRAMSim sends read data out (nb_write)
    sc_vector<sc_fifo_in<LLM_SIM_DATA::DataPtr_t<T>>>     write_port; // one per src, DRAMSim receives write data in (nb_read)
    sc_out<LLM_SIM_BUSY::DRAMBusyPtr_t>                    dram_busy_out; // track busy state of DRAM (optional, can be used for more complex arbiter logic)
private:
    const int        NUM_SRC_;
    DataManager<T>*  data_manager_;
    uint64_t         cycle_count_;
    LLM_SIM_DRAM::TimingConfig timing_;

    // ---- priority-queue entry ----
    struct PendingReq {
        uint64_t                   arrival_cycle;
        int                        src_id;
        LLM_SIM_DRAM::ReqPtr_t     req;
    };

    // Sorted deques: front = highest priority
    // Ordering: earlier arrival_cycle first; ties broken by lower src_id
    std::deque<PendingReq> read_queue_;
    std::deque<PendingReq> write_queue_;

    sc_event new_read_event_;   // notified when a read request is enqueued
    sc_event new_write_event_;  // notified when a write request is enqueued
    sc_event busy_update_event_;// notified by add/remove_pending_req; consumed by busy_writer_thread only

    std::vector<LLM_SIM_DRAM::ReqPtr_t> all_pending_reqs_; // tracks all pending (queued + in-flight) requests

    // ---- helpers ----
    static void     insert_sorted(std::deque<PendingReq>& q, const PendingReq& pr);
    uint64_t        get_dram_latency() const;
    void            wait_memory(size_t bytes, bool read);
    void            do_read (const PendingReq& pr);
    void            do_write(const PendingReq& pr);
    void            add_pending_req(LLM_SIM_DRAM::ReqPtr_t req);    // adds req, notifies busy_update_event_
    void            remove_pending_req(LLM_SIM_DRAM::ReqPtr_t req); // removes req, notifies busy_update_event_

    // ---- SC threads ----
    void arbiter_thread();        // clocked; polls req_port every cycle and enqueues requests
    void read_processor_thread(); // event-driven; processes ONE read at a time (serialised)
    void write_processor_thread();// event-driven; processes ONE write at a time (serialised)
    void busy_writer_thread();    // sole writer to dram_busy_out; wakes on busy_update_event_
};

#endif // LLM_SIM_DRAM_SIM_H

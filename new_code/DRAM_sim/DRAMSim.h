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
#include "utils/buffer.h"
#include "utils/fifo.h"
#include "utils/Data.h"
#include "utils/Req.h"

template <typename T>
class DRAMSim : public sc_module {
public:
    DRAMSim(sc_module_name name, DataManager<T>* data_manager,
            const int num_src = LLM_SIM_DRAM::NUM_SRC);

    // ---- IO ports ----
    sc_in_clk                                              clk;
    sc_vector<buffer_in<LLM_SIM_DRAM::ReqPtr_t<T>>>       req_port;   // one per src, receives read/write requests
    sc_vector<fifo_out<LLM_SIM_DATA::DataPtr_t<T>>>        read_port;  // one per src, DRAMSim sends read data out
    sc_vector<fifo_in<LLM_SIM_DATA::DataPtr_t<T>>>         write_port; // one per src, DRAMSim receives write data in

private:
    const int        NUM_SRC_;
    DataManager<T>*  data_manager_;
    uint64_t         cycle_count_;

    // ---- priority-queue entry ----
    struct PendingReq {
        uint64_t                    arrival_cycle;
        int                         src_id;
        LLM_SIM_DRAM::ReqPtr_t<T>  req;
    };

    // Sorted deques: front = highest priority
    // Ordering: earlier arrival_cycle first; ties broken by lower src_id
    std::deque<PendingReq> read_queue_;
    std::deque<PendingReq> write_queue_;

    sc_event new_req_event_; // notified when at least one new request is enqueued

    // ---- helpers ----
    static void     insert_sorted(std::deque<PendingReq>& q, const PendingReq& pr);
    uint64_t        get_dram_latency() const; // returns DRAM access latency in clock cycles
    void            do_read (const PendingReq& pr);
    void            do_write(const PendingReq& pr);

    // ---- SC threads ----
    void arbiter_thread();   // clocked; polls req_port every cycle and enqueues requests
    void processor_thread(); // event-driven; processes one request at a time (read > write)
};

#endif // LLM_SIM_DRAM_SIM_H
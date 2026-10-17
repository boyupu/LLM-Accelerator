#include "DRAM_sim/DRAMSim.h"
#include <cmath>

// ---------------------------------------------------------------------------
// Constructor
// ---------------------------------------------------------------------------
template <typename T>
DRAMSim<T>::DRAMSim(sc_module_name name, DataManager<T>* data_manager, const int num_src,
                    LLM_SIM_DRAM::TimingConfig timing)
    : sc_module(name)
    , NUM_SRC_(num_src)
    , data_manager_(data_manager)
    , cycle_count_(0)
    , timing_(timing)
{
    // initialise port vectors
    req_port  .init(NUM_SRC_);
    read_port .init(NUM_SRC_);
    write_port.init(NUM_SRC_);

    // arbiter: clocked, collects incoming requests every rising edge
    SC_THREAD(arbiter_thread);
    sensitive << clk.pos();

    // read and write processors run concurrently; each serialises its own queue
    SC_THREAD(read_processor_thread);
    SC_THREAD(write_processor_thread);

    // sole writer to dram_busy_out
    SC_THREAD(busy_writer_thread);
}

// ---------------------------------------------------------------------------
// add_pending_req / remove_pending_req
// ---------------------------------------------------------------------------
template <typename T>
void DRAMSim<T>::add_pending_req(LLM_SIM_DRAM::ReqPtr_t req) {
    all_pending_reqs_.push_back(req);
    busy_update_event_.notify(SC_ZERO_TIME);
}

template <typename T>
void DRAMSim<T>::remove_pending_req(LLM_SIM_DRAM::ReqPtr_t req) {
    auto it = std::find(all_pending_reqs_.begin(), all_pending_reqs_.end(), req);
    if (it != all_pending_reqs_.end())
        all_pending_reqs_.erase(it);
    busy_update_event_.notify(SC_ZERO_TIME);
}

// ---------------------------------------------------------------------------
// busy_writer_thread
//   Sole writer to dram_busy_out. Wakes whenever add/remove_pending_req fires
//   busy_update_event_, rebuilds the DRAMBusy_t snapshot, and writes to port.
// ---------------------------------------------------------------------------
template <typename T>
void DRAMSim<T>::busy_writer_thread() {
    // Initialise the port before simulation starts
    dram_busy_out.write(std::make_shared<LLM_SIM_BUSY::DRAMBusy_t>());
    while (true) {
        wait(busy_update_event_);
        auto b = std::make_shared<LLM_SIM_BUSY::DRAMBusy_t>();
        b->pending_reqs = all_pending_reqs_;
        b->busy = !all_pending_reqs_.empty();
        dram_busy_out.write(b);
    }
}

// ---------------------------------------------------------------------------
// insert_sorted
//   Inserts pr into q so that the deque remains ordered by
//   (arrival_cycle ASC, src_id ASC) — front element has the highest priority.
// ---------------------------------------------------------------------------
template <typename T>
void DRAMSim<T>::insert_sorted(std::deque<PendingReq>& q, const PendingReq& pr) {
    auto it = std::find_if(q.begin(), q.end(), [&](const PendingReq& existing) {
        if (pr.arrival_cycle != existing.arrival_cycle)
            return pr.arrival_cycle < existing.arrival_cycle;
        return pr.src_id < existing.src_id;
    });
    q.insert(it, pr);
}

// ---------------------------------------------------------------------------
// get_dram_latency
//   Returns the DRAM access latency in clock cycles.
//   Placeholder: always returns 5. Update this function for accurate timing.
// ---------------------------------------------------------------------------
template <typename T>
uint64_t DRAMSim<T>::get_dram_latency() const {
    return timing_.comparable_memory ? timing_.base_cycles : 5;
}

// ---------------------------------------------------------------------------
// arbiter_thread
//   Triggered every rising clock edge. Scans all req_port[i] for new
//   requests and enqueues them into the appropriate priority-sorted deque.
// ---------------------------------------------------------------------------
template <typename T>
void DRAMSim<T>::arbiter_thread() {
    while (true) {
        wait(); // wait for rising clock edge
        ++cycle_count_;

        bool got_new = false;
        for (int i = 0; i < NUM_SRC_; ++i) {
            LLM_SIM_DRAM::ReqPtr_t req;
            if (req_port[i].nb_read(req)) {
                PendingReq pr{cycle_count_, i, req};
                if (req->is_read) {
                    insert_sorted(read_queue_, pr);
                    new_read_event_.notify(SC_ZERO_TIME);
                } else {
                    insert_sorted(write_queue_, pr);
                    new_write_event_.notify(SC_ZERO_TIME);
                }
                add_pending_req(req);
                got_new = true;
            }
        }

        if (got_new) { /* events already notified per-queue above */ }
    }
}

// ---------------------------------------------------------------------------
// read_processor_thread
//   Processes ONE read request at a time. Concurrent with write_processor_thread.
// ---------------------------------------------------------------------------
template <typename T>
void DRAMSim<T>::read_processor_thread() {
    while (true) {
        while (read_queue_.empty())
            wait(new_read_event_);
        PendingReq pr = read_queue_.front();
        read_queue_.pop_front();
        do_read(pr);
    }
}

// ---------------------------------------------------------------------------
// write_processor_thread
//   Processes ONE write request at a time. Concurrent with read_processor_thread.
// ---------------------------------------------------------------------------
template <typename T>
void DRAMSim<T>::write_processor_thread() {
    while (true) {
        while (write_queue_.empty())
            wait(new_write_event_);
        PendingReq pr = write_queue_.front();
        write_queue_.pop_front();
        do_write(pr);
    }
}

// ---------------------------------------------------------------------------
// do_read
//   1. Fetch ALL data from DataManager in one call.
//   2. Wait get_dram_latency() + data_size / DRAM_BUS_BANDWIDTH clock cycles.
//   3. Send all data as a single packet via non-blocking write (poll until success).
// ---------------------------------------------------------------------------
template <typename T>
void DRAMSim<T>::do_read(const PendingReq& pr) {
    // 1. Read all data from backing store at once
    auto data_ptr = std::make_shared<LLM_SIM_DATA::Data_t<T>>();
    if (pr.req->bf16) data_ptr->packed_bf16 = data_manager_->read_bf16(pr.req->addr_ptr);
    else data_ptr->value = data_manager_->read_data(pr.req->addr_ptr);

    // 2. Model DRAM access latency: base + transfer time
    const size_t bytes = pr.req->bf16 ? data_ptr->packed_bf16.size() * sizeof(uint16_t)
                                      : data_ptr->value.size() * sizeof(T);
    const uint64_t transfer = timing_.comparable_memory
        ? static_cast<uint64_t>(std::ceil(bytes / timing_.bytes_per_cycle))
        : bytes / (static_cast<uint64_t>(LLM_SIM_DRAM::DRAM_BUS_BANDWIDTH) * sizeof(T));
    const uint64_t latency = get_dram_latency() + transfer;
    for (uint64_t c = 0; c < latency; ++c)
        wait(clk.posedge_event());

    // 3. Send all data as a single packet via non-blocking write
    data_ptr->id    = pr.req->tid;
    while (!read_port[pr.src_id].nb_write(data_ptr))
        wait(clk.posedge_event());

    remove_pending_req(pr.req);
}

// ---------------------------------------------------------------------------
// do_write
//   1. Receive ALL data as a single packet via non-blocking read (poll until success).
//   2. Wait get_dram_latency() + data_size / DRAM_BUS_BANDWIDTH clock cycles.
//   3. Write all data to the backing store via DataManager in one call.
// ---------------------------------------------------------------------------
template <typename T>
void DRAMSim<T>::do_write(const PendingReq& pr) {
    // 1. Receive all data as a single packet via non-blocking read
    LLM_SIM_DATA::DataPtr_t<T> data_ptr;
    while (!write_port[pr.src_id].nb_read(data_ptr))
        wait(clk.posedge_event());

    // 2. Model DRAM write latency: base + transfer time
    const size_t bytes = data_ptr->value.size() * sizeof(T);
    const uint64_t transfer = timing_.comparable_memory
        ? static_cast<uint64_t>(std::ceil(bytes / timing_.bytes_per_cycle))
        : static_cast<uint64_t>(data_ptr->value.size()) / LLM_SIM_DRAM::DRAM_BUS_BANDWIDTH;
    const uint64_t latency = get_dram_latency() + transfer;
    for (uint64_t c = 0; c < latency; ++c)
        wait(clk.posedge_event());

    // 3. Write all data to backing store at once
    data_manager_->write_data(pr.req->addr_ptr, data_ptr->value);

    remove_pending_req(pr.req);
}

template class DRAMSim<int>;
template class DRAMSim<float>;

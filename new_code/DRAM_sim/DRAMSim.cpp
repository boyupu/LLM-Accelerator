#include "DRAM_sim/DRAMSim.h"

// ---------------------------------------------------------------------------
// Constructor
// ---------------------------------------------------------------------------
template <typename T>
DRAMSim<T>::DRAMSim(sc_module_name name, DataManager<T>* data_manager, const int num_src)
    : sc_module(name)
    , NUM_SRC_(num_src)
    , data_manager_(data_manager)
    , cycle_count_(0)
{
    // initialise port vectors
    req_port  .init(NUM_SRC_);
    read_port .init(NUM_SRC_);
    write_port.init(NUM_SRC_);

    // arbiter: clocked, collects incoming requests every rising edge
    SC_THREAD(arbiter_thread);
    sensitive << clk.pos();

    // processor: event-driven, works through queued requests one at a time
    SC_THREAD(processor_thread);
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
    return 5;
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
            LLM_SIM_DRAM::ReqPtr_t<T> req;
            if (req_port[i].nb_read(req)) {
                PendingReq pr{cycle_count_, i, req};
                if (req->is_read) {
                    insert_sorted(read_queue_, pr);
                } else {
                    insert_sorted(write_queue_, pr);
                }
                got_new = true;
            }
        }

        if (got_new) {
            new_req_event_.notify(SC_ZERO_TIME);
        }
    }
}

// ---------------------------------------------------------------------------
// processor_thread
//   Processes one request at a time.
//   Read requests always have higher priority than write requests.
//   Within the same class, the front of the sorted deque is highest priority.
// ---------------------------------------------------------------------------
template <typename T>
void DRAMSim<T>::processor_thread() {
    while (true) {
        // sleep until at least one request is available
        while (read_queue_.empty() && write_queue_.empty()) {
            wait(new_req_event_);
        }

        if (!read_queue_.empty()) {
            PendingReq pr = read_queue_.front();
            read_queue_.pop_front();
            do_read(pr);
        } else {
            PendingReq pr = write_queue_.front();
            write_queue_.pop_front();
            do_write(pr);
        }
    }
}

// ---------------------------------------------------------------------------
// do_read
//   1. Fetch data from DataManager using the address in the request.
//   2. Wait get_dram_latency() clock cycles.
//   3. Slice the data into chunks of DRAM_BUS_WIDTH elements and push each
//      chunk through read_port[src_id] (blocking write).
// ---------------------------------------------------------------------------
template <typename T>
void DRAMSim<T>::do_read(const PendingReq& pr) {
    // 1. Read from backing store
    std::vector<T> data = data_manager_->read_data(pr.req->addr_ptr);

    // 2. Model DRAM access latency
    const uint64_t latency = get_dram_latency();
    for (uint64_t c = 0; c < latency; ++c) {
        wait(clk.posedge_event());
    }

    // 3. Send data in bus-width-sized chunks
    const std::size_t total      = data.size();
    const std::size_t chunk_elems = static_cast<std::size_t>(LLM_SIM_DRAM::DRAM_BUS_WIDTH);
    std::size_t offset = 0;

    while (offset < total) {
        std::size_t end = std::min(offset + chunk_elems, total);

        auto data_ptr = std::make_shared<LLM_SIM_DATA::Data_t<T>>();
        data_ptr->id    = pr.req->tid;
        data_ptr->value.assign(data.cbegin() + offset, data.cbegin() + end);

        read_port[pr.src_id].write(data_ptr); // blocks until the downstream FIFO has space
        offset = end;
    }
}

// ---------------------------------------------------------------------------
// do_write
//   1. Collect ceil(len / DRAM_BUS_WIDTH) data chunks from write_port[src_id]
//      (each chunk carries up to DRAM_BUS_WIDTH elements).
//   2. Wait get_dram_latency() clock cycles.
//   3. Write the aggregated data to the backing store via DataManager.
// ---------------------------------------------------------------------------
template <typename T>
void DRAMSim<T>::do_write(const PendingReq& pr) {
    const uint64_t chunk_elems = static_cast<uint64_t>(LLM_SIM_DRAM::DRAM_BUS_WIDTH);
    const uint64_t n_chunks    = (pr.req->len + chunk_elems - 1) / chunk_elems;

    // 1. Collect all data chunks from the source
    std::vector<T> aggregated;
    aggregated.reserve(pr.req->len);

    for (uint64_t i = 0; i < n_chunks; ++i) {
        LLM_SIM_DATA::DataPtr_t<T> data_ptr;
        write_port[pr.src_id].read(data_ptr); // blocks until a chunk arrives
        aggregated.insert(aggregated.end(),
                          data_ptr->value.cbegin(),
                          data_ptr->value.cend());
    }

    // 2. Model DRAM write latency
    const uint64_t latency = get_dram_latency();
    for (uint64_t c = 0; c < latency; ++c) {
        wait(clk.posedge_event());
    }

    // 3. Write to backing store
    data_manager_->write_data(pr.req->addr_ptr, aggregated);
}

template class DRAMSim<int>;
template class DRAMSim<float>;

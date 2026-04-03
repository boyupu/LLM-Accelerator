#include "Core/DMA/DMA.h"

template <typename T>
DMA<T>::DMA(sc_module_name name)
    : sc_module(name), sem(LLM_SIM_DMA::NUM_MAX_CHANNEL)
{
    // in_bufs: ARRAY::OUT + VECTOR::OUT only (DRAM/NoC moved to sc_fifo ports)
    in_bufs.init(LLM_SIM_DMA::ARRAY_NUM  * LLM_SIM_DMA::ARRAY_OUT_BUF_NUM
               + LLM_SIM_DMA::VECTOR_NUM * LLM_SIM_DMA::VECTOR_OUT_BUF_NUM);
    // out_bufs: ARRAY::IN + VECTOR::IN+WEIGHT only
    out_bufs.init(LLM_SIM_DMA::ARRAY_NUM  * LLM_SIM_DMA::ARRAY_IN_BUF_NUM
                + LLM_SIM_DMA::VECTOR_NUM * LLM_SIM_DMA::VECTOR_IN_BUF_NUM);
    other_bufs.resize(LLM_SIM_DMA::DMA_OTHER_BUF_NUM);

    start_sig_.init(LLM_SIM_DMA::NUM_MAX_CHANNEL);
    lat_sig_.init(LLM_SIM_DMA::NUM_MAX_CHANNEL);
    fin_sig_.init(LLM_SIM_DMA::NUM_MAX_CHANNEL);
    busy_sig_.init(LLM_SIM_DMA::NUM_MAX_CHANNEL);

    ch_ = new TransChannel("ch", LLM_SIM_DMA::NUM_MAX_CHANNEL);
    ch_->clk(clk);
    for (int i = 0; i < LLM_SIM_DMA::NUM_MAX_CHANNEL; ++i) {
        ch_->start[i](start_sig_[i]);
        ch_->lat_in[i](lat_sig_[i]);
        ch_->fin[i](fin_sig_[i]);
        ch_->busy[i](busy_sig_[i]);
    }

    SC_THREAD(run);
    sensitive << clk.pos();

    SC_THREAD(dram_thread);
    sensitive << clk.pos();

    SC_THREAD(noc_thread);
    sensitive << clk.pos();
}

// ─────────────────────────────────────────────────────────────────────────────
// sync_busy
//   Rebuilds dma_busy from all three channel maps (normal + DRAM + NoC).
//   Called by run() whenever any map changes.  run() is the sole writer of
//   dma_busy, so E115 is not possible.
// ─────────────────────────────────────────────────────────────────────────────
template <typename T>
void DMA<T>::sync_busy() {
    auto cur = std::make_shared<LLM_SIM_BUSY::DMABusy_t>();
    cur->buf_busy_map = channel_map; // normal channels
    // merge DRAM and NoC channels into the same map view
    for (auto& [id, inst] : dram_channel_map) cur->buf_busy_map[id] = inst;
    for (auto& [id, inst] : noc_channel_map)  cur->buf_busy_map[id] = inst;
    cur->busy = (static_cast<int>(cur->buf_busy_map.size()) >= LLM_SIM_DMA::NUM_MAX_CHANNEL);
    dma_busy.write(cur);
}

// ─────────────────────────────────────────────────────────────────────────────
// next_channel_id
//   Returns the smallest non-negative int not present in any of the three maps.
// ─────────────────────────────────────────────────────────────────────────────
template <typename T>
int DMA<T>::next_channel_id() const {
    int id = 0;
    while (channel_map.count(id) || dram_channel_map.count(id) || noc_channel_map.count(id))
        ++id;
    return id;
}

// ─────────────────────────────────────────────────────────────────────────────
// run  (normal + DRAM/NoC dispatch)
//
// Each posedge:
//   1. Clear start pulses from previous cycle.
//   2. Collect TransChannel fin signals → move_buf for normal transfers.
//   3. Flush pend_out_ to out_bufs.
//   4. Sync dma_busy.
//   5. Dispatch new instruction if a channel slot is free:
//      • is_dram → hand to dram_thread via dram_channel_map  (uses sem slot)
//      • is_noc  → hand to noc_thread  via noc_channel_map   (uses sem slot)
//      • else    → normal TransChannel path
// ─────────────────────────────────────────────────────────────────────────────
template <typename T>
void DMA<T>::run() {
    dma_busy.write(std::make_shared<LLM_SIM_BUSY::DMABusy_t>());

    while (true) {
        wait(clk.posedge_event());

        // Step 1: clear start pulses
        for (int i = 0; i < LLM_SIM_DMA::NUM_MAX_CHANNEL; ++i)
            start_sig_[i].write(false);

        // Step 2: collect finished normal channels
        for (auto it = channel_map.begin(); it != channel_map.end(); ) {
            if (fin_sig_[it->first].read()) {
                move_buf(it->second);
                it = channel_map.erase(it);
                sem.post();
            } else {
                ++it;
            }
        }

        // Step 3: flush pending external writes
        for (auto& pw : pend_out_)
            out_bufs[pw.out_idx].write(pw.data);
        pend_out_.clear();

        // Step 4: sync busy
        sync_busy();

        // Step 5: dispatch new instruction
        if (!inst_in.empty() && sem.trywait() == 0) {
            LLM_SIM_INST::DMAInstPtr_t inst;
            inst_in.nb_read(inst);
            int cid = next_channel_id();

            if (inst->is_dram) {
                // DRAM path: register in dram_channel_map; dram_thread picks it up
                dram_channel_map[cid] = inst;
                sync_busy();
            } else if (inst->is_noc) {
                // NoC path: register in noc_channel_map; noc_thread picks it up
                noc_channel_map[cid] = inst;
                sync_busy();
            } else {
                // Normal path: start TransChannel timer
                channel_map[cid] = inst;
                start_sig_[cid].write(true);
                lat_sig_[cid].write(cal_lat(inst));
                sync_busy();
            }
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// dram_thread
//
// Runs independently from run().  Scans dram_channel_map each posedge.
// For each registered DRAM instruction:
//
//   READ  (req->is_read == true):
//     1. Send ReqPtr to DRAMSim via dram_req_out.
//     2. Keep src/dst busy until all data chunks arrive through dram_read_in.
//        req->len tells us how many elements are expected; we reconstruct
//        them into other_bufs or forward directly, per the dst_buf address.
//     3. Remove from dram_channel_map and release the semaphore.
//
//   WRITE (req->is_read == false):
//     1. Set busy (already reflected by dram_channel_map).
//     2. Read data from the src buffer (other_bufs or in_bufs).
//     3. Push it chunk-by-chunk to DRAMSim via dram_write_out.
//     4. Remove from dram_channel_map and release the semaphore.
// ─────────────────────────────────────────────────────────────────────────────
template <typename T>
void DMA<T>::dram_thread() {
    while (true) {
        wait(); // posedge clk

        // Work through a snapshot of current DRAM channels
        std::vector<int> finished_ids;
        for (auto& [cid, inst] : dram_channel_map) {
            if (!inst->req_ptr) continue; // malformed inst, skip

            const auto& req = inst->req_ptr;

            if (req->is_read) {
                // ── DRAM READ ───────────────────────────────────────────
                // Send request (non-blocking; retry next cycle if FIFO full)
                if (!dram_req_out.nb_write(req)) continue;

                // Receive data chunks.  Each chunk is one DataPtr_t<T>.
                // DRAMSim delivers exactly req->len elements total, chunked
                // according to DRAM bandwidth.  We accumulate them here.
                auto& dst_buf = inst->dst_ptr;
                size_t total   = static_cast<size_t>(req->len);
                size_t received = 0;

                // Accumulate in an internal staging vector
                std::vector<T> staging;
                staging.reserve(total);

                while (received < total) {
                    // Block (cycle-by-cycle) until a chunk arrives
                    LLM_SIM_DATA::DataPtr_t<T> chunk;
                    while (!dram_read_in.nb_read(chunk))
                        wait();
                    staging.insert(staging.end(),
                                   chunk->value.begin(), chunk->value.end());
                    received += chunk->value.size();
                }

                // Write accumulated data to destination
                if (dst_buf->getModuleType() == LLM_SIM_BUF::ModuleType_t::DMA) {
                    auto& dst_vec = other_bufs[get_other_idx(dst_buf)].value;
                    size_t start_ = inst->index;
                    if (dst_vec.size() < start_ + total)
                        dst_vec.resize(start_ + total);
                    std::copy(staging.begin(), staging.end(),
                              dst_vec.begin() + start_);
                } else {
                    // External dst: push through out_bufs on next run() cycle
                    auto out_data = std::make_shared<LLM_SIM_DATA::Data_t<T>>();
                    out_data->value = std::move(staging);
                    out_data->size_ = {static_cast<int>(out_data->value.size())};
                    pend_out_.push_back({get_out_idx(dst_buf), out_data});
                }

                finished_ids.push_back(cid);

            } else {
                // ── DRAM WRITE ──────────────────────────────────────────
                // Gather source data
                const auto& src_buf = inst->src_ptr;
                std::vector<T>* src_vec = nullptr;
                LLM_SIM_DATA::DataPtr_t<T> in_data;

                if (src_buf->getModuleType() == LLM_SIM_BUF::ModuleType_t::DMA) {
                    src_vec = &other_bufs[get_other_idx(src_buf)].value;
                } else {
                    // sc_in port – read() blocks until data is available via sc_buffer
                    in_data = in_bufs[get_in_idx(src_buf)].read();
                    src_vec = &in_data->value;
                }

                // Send request to DRAMSim
                if (!dram_req_out.nb_write(req)) continue; // retry next cycle

                // Push write data chunk-by-chunk
                const size_t BW = LLM_SIM_DMA::WBW;
                size_t total    = inst->length;
                size_t start_   = inst->index;
                for (size_t off = 0; off < total; off += BW) {
                    auto chunk = std::make_shared<LLM_SIM_DATA::Data_t<T>>();
                    size_t end_ = std::min(off + BW, total);
                    chunk->value.assign(src_vec->begin() + start_ + off,
                                        src_vec->begin() + start_ + end_);
                    // Block until DRAMSim write FIFO has room
                    while (!dram_write_out.nb_write(chunk))
                        wait();
                }

                finished_ids.push_back(cid);
            }
        }

        // Release finished DRAM channels
        // Note: sync_busy() is driven exclusively by run() every posedge to
        // avoid E115 (multiple drivers on sc_out); run() merges all maps.
        for (int id : finished_ids) {
            dram_channel_map.erase(id);
            sem.post();
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// noc_thread
//
// Runs independently from run() and dram_thread().
// Scans noc_channel_map each posedge.
//
//   RECEIVE (is_noc && noc_inst_ptr != nullptr, src_id != router_id):
//     The remote side sent data via the Router.  Wait on noc_recv_in FIFO for
//     one DataPtr_t (Router delivers the whole payload as a single object).
//     Move it to the dst buffer exactly like a normal buffer transfer.
//
//   SEND (is_noc && noc_inst_ptr != nullptr, src=local):
//     Read data from src_buf, push it out via noc_send_out FIFO.
//     The Router picks it up (together with a NoCInst) and forwards it.
//     Once noc_send_out.nb_write() succeeds, the channel is done.
//
// We distinguish send vs. receive by checking whether the instruction's
// src_id == router_id (i.e., the local core is the sender).
// ─────────────────────────────────────────────────────────────────────────────
template <typename T>
void DMA<T>::noc_thread() {
    while (true) {
        wait(); // posedge clk

        std::vector<int> finished_ids;
        for (auto& [cid, inst] : noc_channel_map) {
            if (!inst->noc_inst_ptr) continue; // safety check
            // A send instruction has src_ptr set (data flows out to NoC).
            // A receive instruction has src_ptr == nullptr (data flows in from NoC).
            const bool sending = (inst->src_ptr != nullptr);

            if (!sending) {
                // ── NoC RECEIVE ─────────────────────────────────────────
                // Wait for the Router to deliver the payload
                LLM_SIM_DATA::DataPtr_t<T> data;
                if (!noc_recv_in.nb_read(data)) continue; // not ready yet

                // Move data to dst buffer
                const auto& dst_buf = inst->dst_ptr;
                if (dst_buf->getModuleType() == LLM_SIM_BUF::ModuleType_t::DMA) {
                    auto& dst_vec = other_bufs[get_other_idx(dst_buf)].value;
                    size_t start_ = inst->index;
                    size_t len_   = inst->length;
                    if (dst_vec.size() < start_ + len_)
                        dst_vec.resize(start_ + len_);
                    std::copy(data->value.begin(),
                              data->value.begin() + len_,
                              dst_vec.begin() + start_);
                } else {
                    // External dst buffer
                    auto out_data = std::make_shared<LLM_SIM_DATA::Data_t<T>>();
                    out_data->value.assign(data->value.begin(),
                                          data->value.begin() + inst->length);
                    out_data->size_ = {static_cast<int>(out_data->value.size())};
                    pend_out_.push_back({get_out_idx(dst_buf), out_data});
                }

                finished_ids.push_back(cid);

            } else {
                // ── NoC SEND ────────────────────────────────────────────
                // Gather source data
                const auto& src_buf = inst->src_ptr;
                std::vector<T>* src_vec = nullptr;
                LLM_SIM_DATA::DataPtr_t<T> in_data;

                if (src_buf->getModuleType() == LLM_SIM_BUF::ModuleType_t::DMA) {
                    src_vec = &other_bufs[get_other_idx(src_buf)].value;
                } else {
                    in_data = in_bufs[get_in_idx(src_buf)].read();
                    src_vec = &in_data->value;
                }

                // Build the payload DataPtr and push to Router's send FIFO
                auto send_data = std::make_shared<LLM_SIM_DATA::Data_t<T>>();
                size_t start_  = inst->index;
                size_t len_    = inst->length;
                send_data->value.assign(src_vec->begin() + start_,
                                        src_vec->begin() + start_ + len_);
                send_data->size_ = {static_cast<int>(len_)};

                // Write NoCInst first so the Router knows how to package the packet
                if (noc_inst_out.full()) continue; // buffer occupied, retry next cycle
                noc_inst_out.nb_write(inst->noc_inst_ptr);

                if (!noc_send_out.nb_write(send_data)) continue; // retry next cycle

                finished_ids.push_back(cid);
            }
        }

        // Release finished NoC channels
        // Note: sync_busy() is driven exclusively by run() every posedge.
        for (int id : finished_ids) {
            noc_channel_map.erase(id);
            sem.post();
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// move_buf (normal transfers only – no DRAM/NoC path)
// ─────────────────────────────────────────────────────────────────────────────
template <typename T>
void DMA<T>::move_buf(const LLM_SIM_INST::DMAInstPtr_t& inst_ptr) {
    const auto& src_ptr = inst_ptr->src_ptr;
    const auto& dst_ptr = inst_ptr->dst_ptr;
    const size_t start  = inst_ptr->index;
    const size_t len    = inst_ptr->length;

    LLM_SIM_DATA::DataPtr_t<T> in_data;
    std::vector<T>* src_vec = nullptr;

    if (src_ptr->getModuleType() == LLM_SIM_BUF::ModuleType_t::DMA) {
        src_vec = &other_bufs[get_other_idx(src_ptr)].value;
    } else {
        in_data = in_bufs[get_in_idx(src_ptr)].read();
        src_vec = &in_data->value;
    }

    if (dst_ptr->getModuleType() == LLM_SIM_BUF::ModuleType_t::DMA) {
        auto& dst_vec = other_bufs[get_other_idx(dst_ptr)].value;
        if (dst_vec.size() < start + len) dst_vec.resize(start + len);
        std::copy(src_vec->begin() + start,
                  src_vec->begin() + start + len,
                  dst_vec.begin()  + start);
    } else {
        auto out_data = std::make_shared<LLM_SIM_DATA::Data_t<T>>();
        out_data->value.resize(start + len);
        std::copy(src_vec->begin() + start,
                  src_vec->begin() + start + len,
                  out_data->value.begin() + start);
        pend_out_.push_back({get_out_idx(dst_ptr), out_data});
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// get_in_idx  (ARRAY/VECTOR only – DRAM/NoC use fifo ports)
// Layout: [ ARRAY[0..N-1]::OUT | VECTOR[0..N-1]::OUT ]
// ─────────────────────────────────────────────────────────────────────────────
template <typename T>
inline int DMA<T>::get_in_idx(const LLM_SIM_BUF::BaseAddrPtr_t buf_addr_ptr) const {
    using namespace LLM_SIM_BUF;
    using namespace LLM_SIM_DMA;
    constexpr int VECTOR_BASE = ARRAY_NUM * ARRAY_OUT_BUF_NUM;

    switch (buf_addr_ptr->getModuleType()) {
        case ModuleType_t::ARRAY: {
            auto p = std::dynamic_pointer_cast<ArrayAddr_t>(buf_addr_ptr);
            return p->getId() * ARRAY_OUT_BUF_NUM;
        }
        case ModuleType_t::VECTOR: {
            auto p = std::dynamic_pointer_cast<VectorAddr_t>(buf_addr_ptr);
            return VECTOR_BASE + p->getId() * VECTOR_OUT_BUF_NUM;
        }
        default:
            throw std::invalid_argument("get_in_idx: unsupported type (use fifo port for DRAM/NoC)");
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// get_out_idx (ARRAY/VECTOR only)
// Layout: [ ARRAY[0..N-1]::IN | VECTOR[0..N-1]::IN+WEIGHT ]
// ─────────────────────────────────────────────────────────────────────────────
template <typename T>
inline int DMA<T>::get_out_idx(const LLM_SIM_BUF::BaseAddrPtr_t buf_addr_ptr) const {
    using namespace LLM_SIM_BUF;
    using namespace LLM_SIM_DMA;
    constexpr int VECTOR_BASE = ARRAY_NUM * ARRAY_IN_BUF_NUM;

    switch (buf_addr_ptr->getModuleType()) {
        case ModuleType_t::ARRAY: {
            auto p = std::dynamic_pointer_cast<ArrayAddr_t>(buf_addr_ptr);
            return p->getId() * ARRAY_IN_BUF_NUM;
        }
        case ModuleType_t::VECTOR: {
            auto p = std::dynamic_pointer_cast<VectorAddr_t>(buf_addr_ptr);
            int local = static_cast<int>(p->getBufType()); // IN=0, WEIGHT=1
            return VECTOR_BASE + p->getId() * VECTOR_IN_BUF_NUM + local;
        }
        default:
            throw std::invalid_argument("get_out_idx: unsupported type (use fifo port for DRAM/NoC)");
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// get_other_idx  (DMA internal buffers)
// ─────────────────────────────────────────────────────────────────────────────
template <typename T>
inline int DMA<T>::get_other_idx(const LLM_SIM_BUF::BaseAddrPtr_t buf_addr_ptr) const {
    auto p = std::dynamic_pointer_cast<LLM_SIM_BUF::DMAAddr_t>(buf_addr_ptr);
    if (!p) throw std::invalid_argument("get_other_idx: not a DMAAddr_t");
    return static_cast<int>(p->getBufType());
}

template <typename T>
uint64_t DMA<T>::cal_lat(const LLM_SIM_INST::DMAInstPtr_t& inst_ptr) const {
    uint64_t len = inst_ptr->length;
    auto read_lat  = (len + LLM_SIM_DMA::RBW - 1) / LLM_SIM_DMA::RBW;
    auto write_lat = (len + LLM_SIM_DMA::WBW - 1) / LLM_SIM_DMA::WBW;
    return LLM_SIM_DMA::overhead + std::max(read_lat, write_lat);
}

template class DMA<float>;
template class DMA<int>;

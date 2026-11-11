#include "Core/DMA/DMA.h"
#include "Core/ArrayUnit/array_params.h"

template <typename T>
DMA<T>::DMA(sc_module_name name, bool bounded_mlp)
    : sc_module(name), bounded_mlp_(bounded_mlp), sem(LLM_SIM_DMA::NUM_MAX_CHANNEL)
{
    // in_bufs: ARRAY::OUT + VECTOR::OUT
    in_bufs.init(LLM_SIM_DMA::ARRAY_NUM  * LLM_SIM_DMA::ARRAY_OUT_BUF_NUM
               + LLM_SIM_DMA::VECTOR_NUM * LLM_SIM_DMA::VECTOR_OUT_BUF_NUM);
    // out_bufs: ARRAY::IN + VECTOR::IN+WEIGHT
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
}

// ─────────────────────────────────────────────────────────────────────────────
// state_from_inst
//   Determines channel state from src/dst addr types.
//   DRAM/NoC addr on src → READ/RECV (wait for fifo_in, then timer).
//   DRAM/NoC addr on dst → WRITE/SEND (timer, then write to fifo_out).
//   Otherwise → NORMAL (timer → move_buf).
// ─────────────────────────────────────────────────────────────────────────────
template <typename T>
typename DMA<T>::ChanState
DMA<T>::state_from_inst(const LLM_SIM_INST::DMAInstPtr_t& inst) const {
    using MT = LLM_SIM_BUF::ModuleType_t;
    const MT src_mt = inst->src_ptr->getModuleType();
    const MT dst_mt = inst->dst_ptr->getModuleType();

    if (src_mt == MT::DRAM) return ChanState::DRAM_READ_WAIT;
    if (dst_mt == MT::DRAM) return ChanState::DRAM_WRITE;
    if (src_mt == MT::NOC)  return ChanState::NOC_RECV_WAIT;
    if (dst_mt == MT::NOC)  return ChanState::NOC_SEND;
    return ChanState::NORMAL;
}

// ─────────────────────────────────────────────────────────────────────────────
// start_timer
//   Pulses start_sig_[cid] high for one cycle (cleared at next run() step 1).
//   TransChannel picks up the rising edge at the following posedge.
// ─────────────────────────────────────────────────────────────────────────────
template <typename T>
void DMA<T>::start_timer(int cid, uint64_t lat) {
    start_sig_[cid].write(true);
    lat_sig_[cid].write(lat);
}

// ─────────────────────────────────────────────────────────────────────────────
// sync_busy
//   Rebuilds dma_busy from the unified channel_map.
//   Called by run() whenever the map changes.
// ─────────────────────────────────────────────────────────────────────────────
template <typename T>
void DMA<T>::sync_busy() {
    auto cur = std::make_shared<LLM_SIM_BUSY::DMABusy_t>();
    for (auto& [id, entry] : channel_map)
        cur->buf_busy_map[id] = entry.inst;
    cur->busy = (static_cast<int>(cur->buf_busy_map.size()) >= LLM_SIM_DMA::NUM_MAX_CHANNEL);
    dma_busy.write(cur);
}

// ─────────────────────────────────────────────────────────────────────────────
// next_channel_id
//   Returns the smallest non-negative int not present in channel_map.
// ─────────────────────────────────────────────────────────────────────────────
template <typename T>
int DMA<T>::next_channel_id() const {
    int id = 0;
    while (channel_map.count(id)) ++id;
    return id;
}

// ─────────────────────────────────────────────────────────────────────────────
// run  (unified state-machine for all transfer types)
//
// Each posedge:
//   1. Clear start pulses from previous cycle.
//   2. Advance every active channel's state machine:
//      NORMAL          – fin? → move_buf, release slot.
//      DRAM_WRITE      – fin? → gather_src → dram_write_out, release slot.
//      DRAM_READ_WAIT  – poll dram_read_in; data arrived? → staged, start timer → DRAM_READ_TIMER.
//      DRAM_READ_TIMER – fin? → move_buf_staged, release slot.
//      NOC_SEND        – fin? → gather_src → noc_send_out, release slot.
//      NOC_RECV_WAIT   – poll noc_recv_in;  data arrived? → staged, start timer → NOC_RECV_TIMER.
//      NOC_RECV_TIMER  – fin? → move_buf_staged, release slot.
//   3. Flush pend_out_ to out_bufs.
//   4. Sync busy.
//   5. Dispatch new instruction if a channel slot is free:
//      Determine ChanState from addr type; start timer immediately for
//      NORMAL/DRAM_WRITE/NOC_SEND; defer timer for *_WAIT states.
// ─────────────────────────────────────────────────────────────────────────────
template <typename T>
void DMA<T>::run() {
    dma_busy.write(std::make_shared<LLM_SIM_BUSY::DMABusy_t>());

    while (true) {
        wait(clk.posedge_event());

        // Step 1: clear start pulses
        for (int i = 0; i < LLM_SIM_DMA::NUM_MAX_CHANNEL; ++i)
            start_sig_[i].write(false);

        // Step 2: advance state machines
        std::vector<int> to_erase;
        for (auto& [cid, entry] : channel_map) {
            switch (entry.state) {

                case ChanState::NORMAL:
                    if (fin_sig_[cid].read()) {
                        move_buf(entry.inst);
                        to_erase.push_back(cid);
                    }
                    break;

                case ChanState::DRAM_WRITE:
                    if (fin_sig_[cid].read()) {
                        auto data = gather_src(entry.inst);
                        if (!dram_write_out.nb_write(data))
                            SC_REPORT_WARNING("DMA/DRAM_WRITE", "dram_write_out fifo is full");
                        to_erase.push_back(cid);
                    }
                    break;

                case ChanState::DRAM_READ_WAIT: {
                    LLM_SIM_DATA::DataPtr_t<T> chunk;
                    if (dram_read_in.nb_read(chunk)) {
                        entry.staged = chunk;
                        entry.state  = ChanState::DRAM_READ_TIMER;
                        start_timer(cid, cal_lat(entry.inst));
                    }
                    break;
                }

                case ChanState::DRAM_READ_TIMER:
                    if (fin_sig_[cid].read()) {
                        move_buf_staged(entry.inst, entry.staged);
                        to_erase.push_back(cid);
                    }
                    break;

                case ChanState::NOC_SEND:
                    if (fin_sig_[cid].read()) {
                        auto data = gather_src(entry.inst);
                        if (!noc_send_out.nb_write(data))
                            SC_REPORT_WARNING("DMA/NOC_SEND", "noc_send_out fifo is full");
                        to_erase.push_back(cid);
                    }
                    break;

                case ChanState::NOC_RECV_WAIT: {
                    LLM_SIM_DATA::DataPtr_t<T> chunk;
                    if (noc_recv_in.nb_read(chunk)) {
                        entry.staged = chunk;
                        entry.state  = ChanState::NOC_RECV_TIMER;
                        start_timer(cid, cal_lat(entry.inst));
                    }
                    break;
                }

                case ChanState::NOC_RECV_TIMER:
                    if (fin_sig_[cid].read()) {
                        move_buf_staged(entry.inst, entry.staged);
                        to_erase.push_back(cid);
                    }
                    break;
            }
        }
        for (int cid : to_erase) {
            channel_map.erase(cid);
            sem.post();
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
            validate_scratch_transfer(inst);
            int cid           = next_channel_id();
            ChanState st      = state_from_inst(inst);
            channel_map[cid]  = {inst, st, nullptr};

            // Start timer immediately for states that don't need fifo_in data first
            switch (st) {
                case ChanState::NORMAL:
                case ChanState::DRAM_WRITE:
                case ChanState::NOC_SEND:
                    start_timer(cid, cal_lat(inst));
                    break;
                default:
                    break; // WAIT states: timer deferred until fifo_in delivers data
            }
            sync_busy();
        }
    }
}

// Reject oversized Array transfers before staging data or resizing a buffer.
// Vector and DMA-internal buffers retain their separate existing models.
template <typename T>
void DMA<T>::validate_scratch_transfer(const LLM_SIM_INST::DMAInstPtr_t& inst) const {
    if (!bounded_mlp_) return;
    if (!inst || !inst->src_ptr || !inst->dst_ptr)
        throw std::runtime_error("DMA: invalid bounded transfer");
    for (const auto& address : {inst->src_ptr, inst->dst_ptr}) {
        if (address->getModuleType() != LLM_SIM_BUF::ModuleType_t::ARRAY) continue;
        const auto array = std::dynamic_pointer_cast<LLM_SIM_BUF::ArrayAddr_t>(address);
        const size_t bytes = array->getBufType() == LLM_SIM_BUF::ArrayAddr_t::ArrayBufType_t::OUT
            ? LLM_SIM_ARRAY::MLP_OUTPUT_SCRATCH_BYTES : LLM_SIM_ARRAY::MLP_INPUT_SCRATCH_BYTES;
        const size_t capacity = bytes / sizeof(T);
        if (inst->length > capacity || inst->index > capacity - inst->length)
            throw std::runtime_error("DMA: Array transfer exceeds 4 KiB MLP scratch capacity");
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// gather_src
//   Reads [index, index+length) from the source buffer and returns it as a
//   new DataPtr_t.  Used by DRAM_WRITE and NOC_SEND on timer completion.
// ─────────────────────────────────────────────────────────────────────────────
template <typename T>
LLM_SIM_DATA::DataPtr_t<T>
DMA<T>::gather_src(const LLM_SIM_INST::DMAInstPtr_t& inst_ptr) {
    const auto& src_ptr = inst_ptr->src_ptr;
    const size_t start  = inst_ptr->index;
    const size_t len    = inst_ptr->length;

    std::vector<T>* src_vec = nullptr;
    LLM_SIM_DATA::DataPtr_t<T> in_data;

    if (src_ptr->getModuleType() == LLM_SIM_BUF::ModuleType_t::DMA) {
        src_vec = &other_bufs[get_other_idx(src_ptr)].value;
    } else {
        in_data = in_bufs[get_in_idx(src_ptr)].read();
        src_vec = &in_data->value;
    }

    auto out = std::make_shared<LLM_SIM_DATA::Data_t<T>>();
    out->value.assign(src_vec->begin() + start,
                      src_vec->begin() + start + len);
    out->size_ = {static_cast<int>(len)};
    return out;
}

// ─────────────────────────────────────────────────────────────────────────────
// move_buf_staged
//   Writes pre-fetched data (staged from fifo_in) to dst.
//   Used by DRAM_READ_TIMER and NOC_RECV_TIMER on timer completion.
// ─────────────────────────────────────────────────────────────────────────────
template <typename T>
void DMA<T>::move_buf_staged(const LLM_SIM_INST::DMAInstPtr_t& inst_ptr,
                             const LLM_SIM_DATA::DataPtr_t<T>& data) {
    const auto& dst_ptr = inst_ptr->dst_ptr;
    const size_t start  = inst_ptr->index;
    const size_t len    = inst_ptr->length;
    const size_t avail  = data ? data->value.size() : 0;
    const size_t copy_n = std::min(len, avail);

    if (dst_ptr->getModuleType() == LLM_SIM_BUF::ModuleType_t::DMA) {
        auto& dst_vec = other_bufs[get_other_idx(dst_ptr)].value;
        if (dst_vec.size() < start + len) dst_vec.resize(start + len);
        std::copy(data->value.begin(),
                  data->value.begin() + copy_n,
                  dst_vec.begin() + start);
    } else {
        auto out_data = std::make_shared<LLM_SIM_DATA::Data_t<T>>();
        out_data->value.resize(len);
        std::copy(data->value.begin(),
                  data->value.begin() + copy_n,
                  out_data->value.begin());
        out_data->size_ = {static_cast<int>(len)};
        pend_out_.push_back({get_out_idx(dst_ptr), out_data});
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// move_buf (normal transfers only)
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
// get_in_idx  (ARRAY/VECTOR only)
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
            throw std::invalid_argument("get_in_idx: unsupported type");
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
            throw std::invalid_argument("get_out_idx: unsupported type");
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

// ─────────────────────────────────────────────────────────────────────────────
// cal_lat
//   Transfer latency = overhead + max(ceil(len/RBW), ceil(len/WBW)).
//   Same formula regardless of transfer type (NORMAL / DRAM / NoC).
// ─────────────────────────────────────────────────────────────────────────────
template <typename T>
uint64_t DMA<T>::cal_lat(const LLM_SIM_INST::DMAInstPtr_t& inst_ptr) const {
    uint64_t len = inst_ptr->length;
    auto read_lat  = (len + LLM_SIM_DMA::RBW - 1) / LLM_SIM_DMA::RBW;
    auto write_lat = (len + LLM_SIM_DMA::WBW - 1) / LLM_SIM_DMA::WBW;
    return LLM_SIM_DMA::overhead + std::max(read_lat, write_lat);
}

template class DMA<float>;
template class DMA<int>;

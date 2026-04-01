#include "Core/DMA/DMA.h"

template <typename T>
DMA<T>::DMA(sc_module_name name)
    : sc_module(name),
      sem(LLM_SIM_DMA::NUM_MAX_CHANNEL),
      ch_fin_("ch_fin")
{
    // in_bufs: DMA sc_in ports — receives data FROM other modules' output/read buffers
    //   layout: [ARRAY::OUT x ARRAY_NUM | VECTOR::OUT x VECTOR_NUM | DRAM::READ x DRAM_NUM | NOC::READ x NOC_NUM]
    in_bufs.init(LLM_SIM_DMA::ARRAY_NUM  * LLM_SIM_DMA::ARRAY_OUT_BUF_NUM
               + LLM_SIM_DMA::VECTOR_NUM * LLM_SIM_DMA::VECTOR_OUT_BUF_NUM
               + LLM_SIM_DMA::DRAM_NUM   * LLM_SIM_DMA::DRAM_OUT_BUF_NUM
               + LLM_SIM_DMA::NOC_NUM    * LLM_SIM_DMA::NOC_OUT_BUF_NUM);
    // out_bufs: DMA sc_out ports — sends data TO other modules' input/write buffers
    //   layout: [ARRAY::IN x ARRAY_NUM | VECTOR::IN+WEIGHT x VECTOR_NUM | DRAM::WRITE x DRAM_NUM | NOC::WRITE x NOC_NUM]
    out_bufs.init(LLM_SIM_DMA::ARRAY_NUM  * LLM_SIM_DMA::ARRAY_IN_BUF_NUM
                + LLM_SIM_DMA::VECTOR_NUM * LLM_SIM_DMA::VECTOR_IN_BUF_NUM
                + LLM_SIM_DMA::DRAM_NUM   * LLM_SIM_DMA::DRAM_IN_BUF_NUM
                + LLM_SIM_DMA::NOC_NUM    * LLM_SIM_DMA::NOC_IN_BUF_NUM);
    other_bufs.resize(LLM_SIM_DMA::DMA_OTHER_BUF_NUM);
    // ch_fin_: per-channel finish signals (index == channel_id)
    ch_fin_.init(LLM_SIM_DMA::NUM_MAX_CHANNEL);

    SC_THREAD(run);
    sensitive << clk.pos();
}

/*****************************************************************/
/*
    Warning: This DMA module WONT HELP YOU HANDLE DATA HAZARD !!!
    The instruction issuer guarantees hazard-free ordering based
    on the busy state exposed through busy_state.
*/
/*****************************************************************/

template <typename T>
void DMA<T>::run() {
    // 初始化 dma_busy — 唯一會寫入此 port 的 process
    dma_busy.write(std::make_shared<LLM_SIM_BUSY::DMABusy_t>());

    while(true) {
        // 只等 clk.posedge，不再使用 pend_event_
        wait(clk.posedge_event());

        // 每個 cycle flush pending external writes（run() 是 out_bufs 的唯一 driver）
        for (auto& pw : pend_out_)
            out_bufs[pw.out_idx].write(pw.data);
        pend_out_.clear();

        // 掃描所有 active channel 的 finish signal
        // ch_fin_[id] 由 channel_thread 拉高維持一個 cycle，這裡是唯一的讀取點
        for (auto it = channel_map.begin(); it != channel_map.end(); ) {
            if (ch_fin_[it->first].read()) {
                it = channel_map.erase(it);
                sem.post();
            } else {
                ++it;
            }
        }

        // 將 channel_map 同步至 dma_busy（唯一的寫入點）
        auto cur = std::make_shared<LLM_SIM_BUSY::DMABusy_t>();
        cur->buf_busy_map = channel_map;
        cur->busy = (static_cast<int>(channel_map.size()) >= LLM_SIM_DMA::NUM_MAX_CHANNEL);
        dma_busy.write(cur);

        if(!inst_in.empty() && sem.trywait() == 0) {
            LLM_SIM_INST::DMAInstPtr_t inst;
            inst_in.nb_read(inst);

            int channel_id = 0;
            while(channel_map.count(channel_id)) ++channel_id;

            channel_map[channel_id] = inst;
            // 立刻再 sync 一次（新 inst 加入後 busy flag 可能改變）
            auto updated = std::make_shared<LLM_SIM_BUSY::DMABusy_t>();
            updated->buf_busy_map = channel_map;
            updated->busy = (static_cast<int>(channel_map.size()) >= LLM_SIM_DMA::NUM_MAX_CHANNEL);
            dma_busy.write(updated);

            sc_spawn([this, inst, channel_id]() {
                channel_thread(inst, channel_id);
            });
        }
    }
}

template <typename T>
void DMA<T>::channel_thread(LLM_SIM_INST::DMAInstPtr_t inst_ptr, int channel_id) {
    const uint64_t latency = cal_lat(inst_ptr);
    for(uint64_t i = 0; i < latency; ++i)
        wait(clk.posedge_event());

    // move_buf 會將輸出資料存入 pend_out_，由 run() 在下一個 clk flush 至 out_bufs
    move_buf(inst_ptr);

    // 將 finish signal 拉高，維持一個 cycle 讓 run() 讀到後釋放 channel
    ch_fin_[channel_id].write(true);
    wait(clk.posedge_event());
    ch_fin_[channel_id].write(false);
    // thread 結束；channel_map 的清除與 sem.post() 由 run() 負責
}


// moving buffer function
template <typename T>
void DMA<T>::move_buf(const LLM_SIM_INST::DMAInstPtr_t& inst_ptr) {
    const auto& src_ptr = inst_ptr->src_ptr;
    const auto& dst_ptr = inst_ptr->dst_ptr;
    const size_t start  = inst_ptr->index;
    const size_t len    = inst_ptr->length;

    // --- 取得來源資料向量的指標 ---
    // in_data 用來延長 shared_ptr 的生命週期，確保 src_vec 在複製期間有效
    LLM_SIM_DATA::DataPtr_t<T> in_data;
    std::vector<T>* src_vec = nullptr;

    if(src_ptr->getModuleType() == LLM_SIM_BUF::ModuleType_t::DMA) {
        // 來源為 DMA 內部 buffer
        src_vec = &other_bufs[get_other_idx(src_ptr)].value;
    } else {
        // 來源為外部模組，透過 sc_in port 讀取
        in_data = in_bufs[get_in_idx(src_ptr)].read();
        src_vec = &in_data->value;
    }

    // --- 寫入目的地 ---
    if(dst_ptr->getModuleType() == LLM_SIM_BUF::ModuleType_t::DMA) {
        // 目的地為 DMA 內部 buffer，直接切片寫入
        auto& dst_vec = other_bufs[get_other_idx(dst_ptr)].value;
        if(dst_vec.size() < start + len)
            dst_vec.resize(start + len);
        std::copy(src_vec->begin() + start,
                  src_vec->begin() + start + len,
                  dst_vec.begin()  + start);
    } else {
        // 目的地為外部模組
        // 存入 pending queue，由 run() 每個 clk 統一 flush（保持 run() 為 out_bufs 唯一 driver，避免 E115）
        auto out_data = std::make_shared<LLM_SIM_DATA::Data_t<T>>();
        out_data->value.resize(start + len);
        std::copy(src_vec->begin() + start,
                  src_vec->begin() + start + len,
                  out_data->value.begin() + start);
        pend_out_.push_back({get_out_idx(dst_ptr), out_data});
    }
}


// ─────────────────────────────────────────────────────────────────────────────
// in_bufs port 佈局（DMA 從外部模組「讀入」的 ports）:
//   [ ARRAY[0..ARRAY_NUM-1]::OUT  | VECTOR[0..VECTOR_NUM-1]::OUT
//   | DRAM[0..DRAM_NUM-1]::READ   | NOC[0..NOC_NUM-1]::READ ]
// ─────────────────────────────────────────────────────────────────────────────
template <typename T>
inline int DMA<T>::get_in_idx(const LLM_SIM_BUF::BaseAddrPtr_t buf_addr_ptr) const {
    using namespace LLM_SIM_BUF;
    using namespace LLM_SIM_DMA;
    // 各模組在 in_bufs 中的起始 offset
    constexpr int VECTOR_BASE = ARRAY_NUM  * ARRAY_OUT_BUF_NUM;
    constexpr int DRAM_BASE   = VECTOR_BASE + VECTOR_NUM * VECTOR_OUT_BUF_NUM;
    constexpr int NOC_BASE    = DRAM_BASE   + DRAM_NUM   * DRAM_OUT_BUF_NUM;

    switch(buf_addr_ptr->getModuleType()) {
        case ModuleType_t::ARRAY: {
            // ARRAY 只有 1 個可讀 port（OUT），local_offset 固定為 0
            auto p = std::dynamic_pointer_cast<ArrayAddr_t>(buf_addr_ptr);
            return p->getId() * ARRAY_OUT_BUF_NUM;
        }
        case ModuleType_t::VECTOR: {
            // VECTOR 只有 1 個可讀 port（OUT），local_offset 固定為 0
            auto p = std::dynamic_pointer_cast<VectorAddr_t>(buf_addr_ptr);
            return VECTOR_BASE + p->getId() * VECTOR_OUT_BUF_NUM;
        }
        case ModuleType_t::DRAM: {
            // DRAM 只有 1 個可讀 port（READ），local_offset 固定為 0
            auto p = std::dynamic_pointer_cast<DRAMAddr_t>(buf_addr_ptr);
            return DRAM_BASE + p->getId() * DRAM_OUT_BUF_NUM;
        }
        case ModuleType_t::NOC: {
            // NOC 只有 1 個可讀 port（READ），NOC_NUM=1 故 id 固定為 0
            // 注：NocAddr_t 目前無 getId()，若 NOC_NUM > 1 請先補上 getId()
            return NOC_BASE;
        }
        default:
            throw std::invalid_argument("get_in_idx: unsupported module type");
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// out_bufs port 佈局（DMA 向外部模組「寫出」的 ports）:
//   [ ARRAY[0..ARRAY_NUM-1]::IN   | VECTOR[0..VECTOR_NUM-1]::IN + ::WEIGHT
//   | DRAM[0..DRAM_NUM-1]::WRITE  | NOC[0..NOC_NUM-1]::WRITE ]
// ─────────────────────────────────────────────────────────────────────────────
template <typename T>
inline int DMA<T>::get_out_idx(const LLM_SIM_BUF::BaseAddrPtr_t buf_addr_ptr) const {
    using namespace LLM_SIM_BUF;
    using namespace LLM_SIM_DMA;
    // 各模組在 out_bufs 中的起始 offset
    constexpr int VECTOR_BASE = ARRAY_NUM  * ARRAY_IN_BUF_NUM;
    constexpr int DRAM_BASE   = VECTOR_BASE + VECTOR_NUM * VECTOR_IN_BUF_NUM;
    constexpr int NOC_BASE    = DRAM_BASE   + DRAM_NUM   * DRAM_IN_BUF_NUM;

    switch(buf_addr_ptr->getModuleType()) {
        case ModuleType_t::ARRAY: {
            // ARRAY 只有 1 個可寫 port（IN），local_offset 固定為 0
            auto p = std::dynamic_pointer_cast<ArrayAddr_t>(buf_addr_ptr);
            return p->getId() * ARRAY_IN_BUF_NUM;
        }
        case ModuleType_t::VECTOR: {
            // VECTOR 有 2 個可寫 port：IN(=0), WEIGHT(=1)
            // VectorBufType_t::IN==0, WEIGHT==1，直接用 enum 值作 local_offset
            auto p = std::dynamic_pointer_cast<VectorAddr_t>(buf_addr_ptr);
            int local = static_cast<int>(p->getBufType()); // IN=0, WEIGHT=1
            return VECTOR_BASE + p->getId() * VECTOR_IN_BUF_NUM + local;
        }
        case ModuleType_t::DRAM: {
            // DRAM 只有 1 個可寫 port（WRITE），local_offset 固定為 0
            auto p = std::dynamic_pointer_cast<DRAMAddr_t>(buf_addr_ptr);
            return DRAM_BASE + p->getId() * DRAM_IN_BUF_NUM;
        }
        case ModuleType_t::NOC: {
            // NOC 只有 1 個可寫 port（WRITE），NOC_NUM=1 故 id 固定為 0
            return NOC_BASE;
        }
        default:
            throw std::invalid_argument("get_out_idx: unsupported module type");
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// other_bufs 佈局（DMA 內部 buffer，對應 DMAAddr_t::DMABufType_t）:
//   [ K_BUFFER(0) | V_BUFFER(1) | RMS_BUF(2) ]
// ─────────────────────────────────────────────────────────────────────────────
template <typename T>
inline int DMA<T>::get_other_idx(const LLM_SIM_BUF::BaseAddrPtr_t buf_addr_ptr) const {
    auto p = std::dynamic_pointer_cast<LLM_SIM_BUF::DMAAddr_t>(buf_addr_ptr);
    if(!p) throw std::invalid_argument("get_other_idx: not a DMAAddr_t");
    return static_cast<int>(p->getBufType()); // K_BUFFER=0, V_BUFFER=1, RMS_BUF=2
}


template <typename T>
uint64_t DMA<T>::cal_lat(const LLM_SIM_INST::DMAInstPtr_t& inst_ptr) const{    
    uint64_t len = inst_ptr->length;
    auto read_latency = (len + LLM_SIM_DMA::RBW - 1) / LLM_SIM_DMA::RBW;
    auto write_latency = (len + LLM_SIM_DMA::WBW - 1) / LLM_SIM_DMA::WBW;
    auto max_latency= std::max(read_latency, write_latency);
    return (LLM_SIM_DMA::overhead + max_latency);
}

template class DMA<float>; // explicit instantiation for float type (FP32)
template class DMA<int>;   // explicit instantiation for int type (for testing or other purposes)
#include "Core/MainCtrl/Decoder/DMADec/DMADec.h"
#include "utils/BaseInst.h"
#include "utils/bufferAddr.h"
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace LLM_SIM_INST;
using namespace LLM_SIM_BUF;

// Text format:
//   DMA <src_mod> <src_buftype> <src_id> <dst_mod> <dst_buftype> <dst_id> <length> <index>
// src/dst_mod : ARRAY | VECTOR | DMA | DRAM | NOC
// buf types:
//   ARRAY  -> IN | OUT
//   VECTOR -> IN | WEIGHT | OUT
//   DMA    -> K_BUFFER | V_BUFFER | RMS_BUF
//   DRAM   -> READ | WRITE
//   NOC    -> READ | WRITE

static std::mt19937& dmaRng() {
    static std::mt19937 rng(44);
    return rng;
}

// Pre-defined transfer pairs (src, dst) used for random generation.
// These cover the most common DMA scenarios including NoC recv buffer reads.
struct DMATransfer {
    BaseAddrPtr_t src;
    BaseAddrPtr_t dst;
};

static const std::vector<DMATransfer>& transferTypes() {
    static std::vector<DMATransfer> v = {
        // DRAM → Array::IN
        { std::make_shared<DRAMAddr_t>(0, DRAMAddr_t::DramBufType_t::READ),
          std::make_shared<ArrayAddr_t>(0, ArrayAddr_t::ArrayBufType_t::IN) },
        // Array::OUT → DRAM
        { std::make_shared<ArrayAddr_t>(0, ArrayAddr_t::ArrayBufType_t::OUT),
          std::make_shared<DRAMAddr_t>(0, DRAMAddr_t::DramBufType_t::WRITE) },
        // DRAM → Vector::IN
        { std::make_shared<DRAMAddr_t>(0, DRAMAddr_t::DramBufType_t::READ),
          std::make_shared<VectorAddr_t>(0, VectorAddr_t::VectorBufType_t::IN) },
        // DRAM → Vector::WEIGHT
        { std::make_shared<DRAMAddr_t>(0, DRAMAddr_t::DramBufType_t::READ),
          std::make_shared<VectorAddr_t>(0, VectorAddr_t::VectorBufType_t::WEIGHT) },
        // Vector::OUT → DRAM
        { std::make_shared<VectorAddr_t>(0, VectorAddr_t::VectorBufType_t::OUT),
          std::make_shared<DRAMAddr_t>(0, DRAMAddr_t::DramBufType_t::WRITE) },
        // NoC recv buffer → Array::IN  (DMA pulls from NoC recv buffer)
        { std::make_shared<NocAddr_t>(0, NocAddr_t::NocBufType_t::READ),
          std::make_shared<ArrayAddr_t>(0, ArrayAddr_t::ArrayBufType_t::IN) },
        // NoC recv buffer → Vector::IN
        { std::make_shared<NocAddr_t>(0, NocAddr_t::NocBufType_t::READ),
          std::make_shared<VectorAddr_t>(0, VectorAddr_t::VectorBufType_t::IN) },
        // Array::OUT → NoC send buffer
        { std::make_shared<ArrayAddr_t>(0, ArrayAddr_t::ArrayBufType_t::OUT),
          std::make_shared<NocAddr_t>(0, NocAddr_t::NocBufType_t::WRITE) },
    };
    return v;
}

BaseInstPtr_t DMADec::decode() {
    auto& rng = dmaRng();
    const auto& ts = transferTypes();
    const auto& t = ts[rng() % ts.size()];
    size_t length = (static_cast<size_t>(rng() % 16) + 1) * 64;
    size_t index  = 0; // single DMA channel
    return std::make_shared<DMAInst_t>(t.src, t.dst, length, index);
}

// ── decode(string) parser helpers ──────────────────────────────────────────
static BaseAddrPtr_t parseAddr(std::istringstream& iss) {
    std::string mod_str, buf_str;
    int id = 0;
    iss >> mod_str >> buf_str >> id;

    if (mod_str == "ARRAY") {
        auto bt = (buf_str == "OUT") ? ArrayAddr_t::ArrayBufType_t::OUT
                                     : ArrayAddr_t::ArrayBufType_t::IN;
        return std::make_shared<ArrayAddr_t>(id, bt);
    }
    if (mod_str == "VECTOR") {
        auto bt = (buf_str == "WEIGHT") ? VectorAddr_t::VectorBufType_t::WEIGHT
                : (buf_str == "OUT")    ? VectorAddr_t::VectorBufType_t::OUT
                                        : VectorAddr_t::VectorBufType_t::IN;
        return std::make_shared<VectorAddr_t>(id, bt);
    }
    if (mod_str == "DMA") {
        auto bt = (buf_str == "V_BUFFER") ? DMAAddr_t::DMABufType_t::V_BUFFER
                : (buf_str == "RMS_BUF")  ? DMAAddr_t::DMABufType_t::RMS_BUF
                                          : DMAAddr_t::DMABufType_t::K_BUFFER;
        return std::make_shared<DMAAddr_t>(id, bt);
    }
    if (mod_str == "DRAM") {
        auto bt = (buf_str == "WRITE") ? DRAMAddr_t::DramBufType_t::WRITE
                                       : DRAMAddr_t::DramBufType_t::READ;
        return std::make_shared<DRAMAddr_t>(id, bt);
    }
    // NOC (default)
    auto bt = (buf_str == "WRITE") ? NocAddr_t::NocBufType_t::WRITE
                                   : NocAddr_t::NocBufType_t::READ;
    return std::make_shared<NocAddr_t>(id, bt);
}

BaseInstPtr_t DMADec::decode(const std::string& inst_str) {
    // Format: DMA <src_mod> <src_buftype> <src_id>
    //             <dst_mod> <dst_buftype> <dst_id>
    //             <length> <index>
    std::istringstream iss(inst_str);
    std::string opcode;
    iss >> opcode;
    auto src = parseAddr(iss);
    auto dst = parseAddr(iss);
    size_t length = 64, index = 0;
    iss >> length >> index;
    return std::make_shared<DMAInst_t>(src, dst, length, index);
}

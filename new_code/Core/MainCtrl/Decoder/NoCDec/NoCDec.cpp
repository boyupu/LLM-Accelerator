#include "Core/MainCtrl/Decoder/NoCDec/NoCDec.h"
#include "utils/BaseInst.h"
#include "utils/bufferAddr.h"
#include "NoC_sim/noc_utils.h"
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace LLM_SIM_INST;
using namespace LLM_SIM_BUF;

// Text format:
//   NOC <src_id> <dst_id[,dst_id...]>
//       <src_mod> <src_buftype> <src_bufid>
//       <dst_mod> <dst_buftype> <dst_bufid>
//       <index> <length>

static std::mt19937& nocRng() {
    static std::mt19937 rng(45);
    return rng;
}

static BaseAddrPtr_t nocMakeAddr(int id, bool is_array, bool is_output) {
    if (is_array) {
        auto bt = is_output ? ArrayAddr_t::ArrayBufType_t::OUT
                            : ArrayAddr_t::ArrayBufType_t::IN;
        return std::make_shared<ArrayAddr_t>(id, bt);
    }
    auto bt = is_output ? VectorAddr_t::VectorBufType_t::OUT
                        : VectorAddr_t::VectorBufType_t::IN;
    return std::make_shared<VectorAddr_t>(id, bt);
}

BaseInstPtr_t NoCDec::decode() {
    auto& rng = nocRng();
    int src_id = static_cast<int>(rng() % LLM_SIM_NOC::MESH_WIDTH);
    int dst_id = static_cast<int>(rng() % LLM_SIM_NOC::MESH_WIDTH);
    if (dst_id == src_id) dst_id = (dst_id + 1) % LLM_SIM_NOC::MESH_WIDTH;

    // src_buf: local Array::OUT or Vector::OUT
    bool src_is_array  = (rng() % 2 == 0);
    auto src_buf  = nocMakeAddr(0, src_is_array, true /*output*/);

    // dst_buf: remote Array::IN or Vector::IN (could be NoC recv buffer intermediary)
    bool dst_is_array  = (rng() % 2 == 0);
    auto dst_buf  = nocMakeAddr(0, dst_is_array, false /*input*/);

    int index  = 0;
    int length = static_cast<int>((rng() % 16 + 1) * 64);

    auto inst = std::make_shared<NoCInst_t>(src_id, dst_id, src_buf, dst_buf, index, length);
    inst->cast_type = LLM_SIM_NOC::CastType::UNICAST;
    return inst;
}

static BaseAddrPtr_t nocParseAddr(std::istringstream& iss) {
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
    if (mod_str == "NOC") {
        auto bt = (buf_str == "WRITE") ? NocAddr_t::NocBufType_t::WRITE
                                       : NocAddr_t::NocBufType_t::READ;
        return std::make_shared<NocAddr_t>(id, bt);
    }
    // DRAM fallback
    auto bt = (buf_str == "WRITE") ? DRAMAddr_t::DramBufType_t::WRITE
                                   : DRAMAddr_t::DramBufType_t::READ;
    return std::make_shared<DRAMAddr_t>(id, bt);
}

BaseInstPtr_t NoCDec::decode(const std::string& inst_str) {
    // Format: NOC <src_id> <dst_id[,dst_id...]>
    //             <src_mod> <src_buftype> <src_bufid>
    //             <dst_mod> <dst_buftype> <dst_bufid>
    //             <index> <length>
    std::istringstream iss(inst_str);
    std::string opcode;
    int src_id = 0, index = 0, length = 64;
    std::string destinations;
    iss >> opcode >> src_id >> destinations;
    std::vector<int> dst_ids;
    std::stringstream destination_stream(destinations);
    std::string destination;
    while (std::getline(destination_stream, destination, ',')) {
        if (destination.empty())
            throw std::invalid_argument("NOC destination list contains an empty node ID");
        dst_ids.push_back(std::stoi(destination));
    }
    if (dst_ids.empty())
        throw std::invalid_argument("NOC instruction requires at least one destination");
    auto src_buf = nocParseAddr(iss);
    auto dst_buf = nocParseAddr(iss);
    iss >> index >> length;

    auto inst = std::make_shared<NoCInst_t>(src_id, std::move(dst_ids), src_buf, dst_buf, index, length);
    inst->cast_type = inst->dst_ids.size() == 1
        ? LLM_SIM_NOC::CastType::UNICAST
        : LLM_SIM_NOC::CastType::MULTICAST;
    return inst;
}

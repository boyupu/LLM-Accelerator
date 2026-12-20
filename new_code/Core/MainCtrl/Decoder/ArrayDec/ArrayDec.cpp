#include "Core/MainCtrl/Decoder/ArrayDec/ArrayDec.h"
#include "Core/ArrayUnit/array_params.h"
#include "utils/BaseInst.h"
#include "utils/Req.h"
#include <iomanip>
#include <random>
#include <sstream>
#include <string>
#include <stdexcept>

using namespace LLM_SIM_INST;

// Text format: ARRAY <mode_str> <row> <col> [<filepath> <offset_bytes> <size_bytes>]
// mode_str: IS | OS | QK | SV

static std::mt19937& arrayRng() {
    static std::mt19937 rng(42);
    return rng;
}

BaseInstPtr_t ArrayDec::decode() {
    auto& rng = arrayRng();
    auto mode = static_cast<ArrayInst_t::ArrayMode_t>(
        rng() % static_cast<int>(ArrayInst_t::ArrayMode_t::NUM_MODES));
    int row = static_cast<int>(rng() % 16) + 1;
    int col = static_cast<int>(rng() % 16) + 1;
    return std::make_shared<ArrayInst_t>(mode, row, col, nullptr);
}

BaseInstPtr_t ArrayDec::decode(const std::string& inst_str) {
    // Format: ARRAY <mode_str> <row> <col>
    std::istringstream iss(inst_str);
    std::string opcode, mode_str;
    int row = 1, col = 1;
    if (!(iss >> opcode >> mode_str >> row >> col) || row <= 0 || col <= 0)
        throw std::invalid_argument("Invalid ARRAY dimensions");
    if (mode_str == "ACCUM") {
        int slot, count, begin, end;
        std::string extra;
        if (!(iss >> slot >> count >> begin >> end) || (iss >> extra) || count < 1 || count > 4 ||
            slot < 0 || slot >= count || begin < 0 || begin > 1 || end < 0 || end > 1 ||
            (begin && slot != 0) || (end && slot != count - 1) ||
            size_t(count) * col * sizeof(float) > LLM_SIM_ARRAY::MLP_OUTPUT_SCRATCH_BYTES)
            throw std::invalid_argument("Invalid ARRAY ACCUM batch slot or scratch size");
        const ArrayInst_t::BatchTile batch{slot, count, begin != 0, end != 0};
        return std::make_shared<ArrayInst_t>(ArrayInst_t::IS, row, col, nullptr,
                                            ArrayInst_t::WeightAction_t::ACCUMULATE, false, batch);
    }
    const bool bf16 = mode_str == "LOAD_BF16" || mode_str == "IS_BF16" || mode_str == "OS_BF16";
    if (bf16) mode_str.resize(mode_str.size() - 5);

    ArrayInst_t::ArrayMode_t mode = ArrayInst_t::ArrayMode_t::IS;
    if      (mode_str == "OS") mode = ArrayInst_t::ArrayMode_t::OS;
    else if (mode_str == "QK") mode = ArrayInst_t::ArrayMode_t::QK;
    else if (mode_str == "SV") mode = ArrayInst_t::ArrayMode_t::SV;
    else if (mode_str != "IS" && mode_str != "LOAD")
        throw std::invalid_argument("Unknown ARRAY mode");
    using Action = ArrayInst_t::WeightAction_t;
    auto action = mode_str == "LOAD" ? Action::LOAD_ONLY : Action::FETCH_AND_COMPUTE;

    // Optional weight address: <filepath> <offset_bytes> <size_bytes>.
    LLM_SIM_DRAM::ReqPtr_t req;
    std::string path;
    uint64_t offset = 0, size = 0;
    if (iss >> std::quoted(path)) {
        if (path == "REUSE") {
            std::string extra;
            if (action == Action::LOAD_ONLY || (iss >> extra))
                throw std::invalid_argument("Invalid ARRAY REUSE syntax");
            return std::make_shared<ArrayInst_t>(mode, row, col, nullptr, Action::REUSE, bf16);
        }
        if (!(iss >> offset >> size) || row <= 0 || col <= 0 ||
            size != static_cast<uint64_t>(row) * col * (bf16 ? sizeof(uint16_t) : sizeof(float)) ||
            offset % (bf16 ? sizeof(uint16_t) : sizeof(float)))
            throw std::invalid_argument("Invalid ARRAY weight address or dimensions");
        auto addr = std::make_shared<LLM_SIM_DRAM::DRAMAddr_t>(path, offset, size);
        req = std::make_shared<LLM_SIM_DRAM::Req_t>(addr, size, true, bf16);
        std::string extra;
        if (iss >> extra) throw std::invalid_argument("Unexpected ARRAY address field");
    }
    if (action == Action::LOAD_ONLY && !req)
        throw std::invalid_argument("ARRAY LOAD requires a weight address");
    return std::make_shared<ArrayInst_t>(mode, row, col, req, action, bf16);
}

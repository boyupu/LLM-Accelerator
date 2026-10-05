#include "Core/MainCtrl/Decoder/ArrayDec/ArrayDec.h"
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
    iss >> opcode >> mode_str >> row >> col;

    ArrayInst_t::ArrayMode_t mode = ArrayInst_t::ArrayMode_t::IS;
    if      (mode_str == "OS") mode = ArrayInst_t::ArrayMode_t::OS;
    else if (mode_str == "QK") mode = ArrayInst_t::ArrayMode_t::QK;
    else if (mode_str == "SV") mode = ArrayInst_t::ArrayMode_t::SV;

    // Optional weight address: <filepath> <offset_bytes> <size_bytes>.
    LLM_SIM_DRAM::ReqPtr_t req;
    std::string path;
    uint64_t offset = 0, size = 0;
    if (iss >> std::quoted(path)) {
        if (!(iss >> offset >> size) || row <= 0 || col <= 0 ||
            size != static_cast<uint64_t>(row) * col * sizeof(float))
            throw std::invalid_argument("Invalid ARRAY weight address or dimensions");
        auto addr = std::make_shared<LLM_SIM_DRAM::DRAMAddr_t>(path, offset, size);
        req = std::make_shared<LLM_SIM_DRAM::Req_t>(addr, size, true);
    }
    return std::make_shared<ArrayInst_t>(mode, row, col, req);
}

#include "Core/MainCtrl/Decoder/DRAMDec/DRAMDec.h"
#include "utils/BaseInst.h"
#include "utils/Req.h"
#include <random>
#include <sstream>
#include <string>

using namespace LLM_SIM_INST;

// Text format: DRAM <is_read:0|1> <filepath> <offset_bytes> <size_bytes>
// Note: DRAMInst_t is not used; DRAM instructions are represented as Req_t
//       (which inherits BaseInst_t with type == InstType_t::DRAM).

static std::mt19937& dramRng() {
    static std::mt19937 rng(46);
    return rng;
}

BaseInstPtr_t DRAMDec::decode() {
    // For random mode: use a dummy file path and offsets.
    // The DRAMStub test will not actually open the file.
    auto& rng = dramRng();
    bool is_read   = (rng() % 2 == 0);
    uint64_t offset = (rng() % 64) * 4096ULL;
    uint64_t size   = ((rng() % 4) + 1) * 4096ULL;
    auto addr = std::make_shared<LLM_SIM_DRAM::DRAMAddr_t>("/dev/null", offset, size);
    return std::make_shared<LLM_SIM_DRAM::Req_t>(addr, size, is_read);
}

BaseInstPtr_t DRAMDec::decode(const std::string& inst_str) {
    // Format: DRAM <is_read> <filepath> <offset> <size>
    std::istringstream iss(inst_str);
    std::string opcode, filepath;
    int is_read_int = 1;
    uint64_t offset = 0, size = 4096;
    iss >> opcode >> is_read_int >> filepath >> offset >> size;
    auto addr = std::make_shared<LLM_SIM_DRAM::DRAMAddr_t>(filepath, offset, size);
    return std::make_shared<LLM_SIM_DRAM::Req_t>(addr, size, is_read_int != 0);
}

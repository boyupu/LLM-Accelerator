#include "Core/MainCtrl/Decoder/VectorDec/VectorDec.h"
#include "utils/BaseInst.h"
#include <random>
#include <sstream>
#include <string>

using namespace LLM_SIM_INST;

// Text format: VECTOR <mode_str> <dim>
// mode_str: RMS | RMS_NORM | ROPE | SOFTMAX | SILU | ADD | MUL | SILU_MUL

static std::mt19937& vecRng() {
    static std::mt19937 rng(43);
    return rng;
}

BaseInstPtr_t VectorDec::decode() {
    auto& rng = vecRng();
    // Skip IDLE (index 0)
    auto mode = static_cast<VectorInst_t::VectorMode_t>(
        static_cast<int>(rng() % (VectorInst_t::VectorMode_t::NUM_OPS - 1)) + 1);
    int dim = static_cast<int>(rng() % 512) + 64;
    return std::make_shared<VectorInst_t>(mode, dim);
}

BaseInstPtr_t VectorDec::decode(const std::string& inst_str) {
    // Format: VECTOR <mode_str> <dim>
    std::istringstream iss(inst_str);
    std::string opcode, mode_str;
    int dim = 64;
    iss >> opcode >> mode_str >> dim;

    VectorInst_t::VectorMode_t mode = VectorInst_t::VectorMode_t::RMS;
    if      (mode_str == "ROPE")    mode = VectorInst_t::VectorMode_t::ROPE;
    else if (mode_str == "SOFTMAX") mode = VectorInst_t::VectorMode_t::SOFTMAX;
    else if (mode_str == "SILU")    mode = VectorInst_t::VectorMode_t::SILU;
    else if (mode_str == "ADD")     mode = VectorInst_t::VectorMode_t::ADD;
    else if (mode_str == "MUL")     mode = VectorInst_t::VectorMode_t::MUL;
    else if (mode_str == "SILU_MUL") mode = VectorInst_t::VectorMode_t::SILU_MUL;

    return std::make_shared<VectorInst_t>(mode, dim, mode_str == "RMS_NORM");
}

#ifndef LLM_SIM_DRAMDEC_H
#define LLM_SIM_DRAMDEC_H

#include <string>
#include "utils/BaseInst.h"

class DRAMDec {
public:
    DRAMDec() = default;
    LLM_SIM_INST::BaseInstPtr_t decode();
    LLM_SIM_INST::BaseInstPtr_t decode(const std::string& inst_str);
};

#endif

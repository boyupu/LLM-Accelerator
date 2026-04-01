#ifndef LLM_SIM_NOCDEC_H
#define LLM_SIM_NOCDEC_H

#include <string>
#include "utils/BaseInst.h"

class NoCDec {
public:
    NoCDec() = default;
    LLM_SIM_INST::BaseInstPtr_t decode();
    LLM_SIM_INST::BaseInstPtr_t decode(const std::string& inst_str);
};

#endif

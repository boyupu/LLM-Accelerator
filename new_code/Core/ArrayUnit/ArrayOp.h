#ifndef LLM_SIM_ARRAY_OP_H
#define LLM_SIM_ARRAY_OP_H

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "Core/ArrayUnit/array_params.h"
#include "utils/BaseInst.h"
#include "utils/Data.h"


template <typename T>
class ArrayOp {
    public:
        ArrayOp() = default;
        LLM_SIM_DATA::Data_t<T> execute(const LLM_SIM_INST::ArrayInstPtr_t& inst_ptr, const LLM_SIM_DATA::Data_t<T> &in, const LLM_SIM_DATA::Data_t<T> &weight) const;
    private:
        LLM_SIM_DATA::Data_t<T> IS(int row, int col, const LLM_SIM_DATA::Data_t<T> &in, const LLM_SIM_DATA::Data_t<T> &weight) const;
        LLM_SIM_DATA::Data_t<T> OS(int row, int col, const LLM_SIM_DATA::Data_t<T> &in, const LLM_SIM_DATA::Data_t<T> &weight) const;
        LLM_SIM_DATA::Data_t<T> QK(int row, int col, const LLM_SIM_DATA::Data_t<T> &in, const LLM_SIM_DATA::Data_t<T> &weight) const;
        LLM_SIM_DATA::Data_t<T> SV(int row, int col, const LLM_SIM_DATA::Data_t<T> &in, const LLM_SIM_DATA::Data_t<T> &weight) const;
};





#endif
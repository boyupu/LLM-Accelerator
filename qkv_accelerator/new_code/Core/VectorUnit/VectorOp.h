#ifndef LLM_SIM_VECTOROP_H
#define LLM_SIM_VECTOROP_H

#include <iostream>
#include <vector>
#include <memory>
#include <cmath>
#include <utility>

#include "Core/VectorUnit/vector_params.h"
#include "Core/VectorUnit/vector_utils.h"
#include "utils/BaseInst.h"
#include "utils/Data.h"

template <typename T>
class VectorOp {
    // using namespace LLM_SIM_INST;
    
    public:
        VectorOp();
        std::pair<std::vector<T>, uint64_t> execute(const LLM_SIM_INST::VectorInst_t& inst, const std::vector<T>& input, const std::vector<T>& weight, const std::vector<T>& out_buffer);
    private:
        // type upcasting
        // will be used in the future when we want to support FP16, bfloat16, or other types
        // --- Operation implementations ---//
        std::pair<std::vector<T>, uint64_t> execute_rms(const std::vector<T>& input, const std::vector<T>& weight, const std::vector<T>& out_buffer, const int dim, bool standard_rms);
        std::pair<std::vector<T>, uint64_t> execute_rope(const std::vector<T>& input, const std::vector<T>& weight, const std::vector<T>& out_buffer, const int dim);
        std::pair<std::vector<T>, uint64_t> execute_softmax(const std::vector<T>& input, const std::vector<T>& out_buffer, const int dim);
        std::pair<std::vector<T>, uint64_t> execute_silu(const std::vector<T>& input, const std::vector<T>& out_buffer, const int dim);
        std::pair<std::vector<T>, uint64_t> execute_add(const std::vector<T>& input, const std::vector<T>& weight, const std::vector<T>& out_buffer, const int dim);
        std::pair<std::vector<T>, uint64_t> execute_mul(const std::vector<T>& input, const std::vector<T>& weight, const std::vector<T>& out_buffer, const int dim);
};


#endif

#include "Core/VectorUnit/VectorOp.h"

using namespace LLM_SIM_VEC;

template <typename T>
VectorOp<T>::VectorOp() {}

template <typename T>
std::pair<std::vector<T>, uint64_t> VectorOp<T>::execute(const LLM_SIM_INST::VectorInst_t& inst, const std::vector<T>& input, const std::vector<T>& weight, const std::vector<T>& out_buffer) {
    // upcasting functions
    std::cout << "Executing vector operation with mode = " << inst.mode << " and dim = " << inst.dim << std::endl; // Debug print
    switch (inst.mode) {
        case LLM_SIM_INST::VectorInst_t::VectorMode_t::RMS:
            return execute_rms(input, weight, out_buffer, inst.dim, inst.standard_rms);
        case LLM_SIM_INST::VectorInst_t::VectorMode_t::ROPE:
            return execute_rope(input, weight, out_buffer, inst.dim);
        case LLM_SIM_INST::VectorInst_t::VectorMode_t::SOFTMAX:
            return execute_softmax(input, out_buffer, inst.dim);
        case LLM_SIM_INST::VectorInst_t::VectorMode_t::SILU:
            return execute_silu(input, out_buffer, inst.dim);
        case LLM_SIM_INST::VectorInst_t::VectorMode_t::ADD:
            return execute_add(input, weight, out_buffer, inst.dim);
        case LLM_SIM_INST::VectorInst_t::VectorMode_t::MUL:
            return execute_mul(input, weight, out_buffer, inst.dim);
        case LLM_SIM_INST::VectorInst_t::VectorMode_t::SILU_MUL: {
            if (inst.dim <= 0 || inst.dim > VEC_SIZE || input.size() < static_cast<size_t>(inst.dim)
                || weight.size() < static_cast<size_t>(inst.dim) || out_buffer.size() < static_cast<size_t>(inst.dim))
                throw std::invalid_argument("Invalid SILU_MUL operands");
            auto activated = execute_silu(input, out_buffer, inst.dim).first;
            return {execute_mul(activated, weight, out_buffer, inst.dim).first, silu_mul_cycles(inst.dim)};
        }
        case LLM_SIM_INST::VectorInst_t::VectorMode_t::IDLE:
            return {input, 0}; // No operation, zero latency
        default:
            throw std::invalid_argument("Unsupported vector operation");
    }
}


// THIS FUNCTION GOT SOME RPOBLEMS
template <typename T>
std::pair<std::vector<T>, uint64_t> VectorOp<T>::execute_rms(const std::vector<T>& input, const std::vector<T>& weight, const std::vector<T>& out_buffer, const int dim, bool standard_rms) {
    // --- RMS implementation ---
    using std::sqrt; // Argument-Dependent Lookup (preventing other sqrt functions)
    assert(dim > 0 && dim <= input.size() && dim <= weight.size());
    assert(dim <= out_buffer.size());
    float sum_sq = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        sum_sq += static_cast<float>(input[i]) * static_cast<float>(input[i]);
    }
    float rms = sqrt(sum_sq / dim);
    if (!standard_rms && rms == 0.0) {
        rms = 1.0; // Avoid division by zero
        std::cout << "[WARNING] RMS is zero, it is set to 1.0 to avoid division by zero." << std::endl;
    }
    float eps = 1e-5;
    const float denominator = standard_rms ? sqrt(sum_sq / dim + eps) : rms + eps;
    std::vector<T> output = out_buffer;
    for (size_t i = 0; i < dim; ++i) {
        float in_val = static_cast<float>(input[i]);
        float w_val = static_cast<float>(weight[i]);
        float out_float = (in_val * w_val) / denominator;
        output[i] = T(out_float);
    }

    return {output, LLM_SIM_VEC::RMS_LATENCY};
}



template <typename T>
std::pair<std::vector<T>, uint64_t> VectorOp<T>::execute_rope(const std::vector<T>& input, const std::vector<T>& weight, const std::vector<T>& out_buffer, const int dim) {
    // --- ROPE implementation (placeholder) ---
    assert(dim > 0 && dim <= VEC_SIZE);
    std::vector<T> output = out_buffer; // Placeholder: actual ROPE logic to be implemented
    const int pairs = dim / 2;
    for (size_t k = 0; k < pairs; ++k) {
        
        // If you want to use the old-vesion code to run llama3
        // Please commente this line and uncomment line below to reach the real RoPE in llama3
        const int i0 = 2 * k, i1 = i0 + 1;
        // const int i0 = k; i1 = i0 + pair; // huggingface version


        // casting may be needed in the future when we want to support more types
        const float a = static_cast<float>(input[i0]);
        const float b = static_cast<float>(input[i1]);
        const float cos = static_cast<float>(weight[i0]); // cos
        const float sin = static_cast<float>(weight[i1]); // sin
        const float y0 = (a * cos) - (b * sin);
        const float y1 = (a * sin) + (b * cos);
        output[i0] = T(y0);
        output[i1] = T(y1);
    }
    if (dim % 2 == 1) {
        std::cout << "[WARNING] ROPE dimension is odd, last element unchanged." << std::endl;
        output[dim - 1] = input[dim - 1];
    }
    

    uint64_t latency = ceil((dim / static_cast<float>(LLM_SIM_VEC::PROCESS_CHUNK)) - 1) * LLM_SIM_VEC::ROPE_LATENCY + LLM_SIM_VEC::ROPE_OVERHEAD;
    return {output, latency};
}

// this function must be operated in float32
template <typename T>
std::pair<std::vector<T>, uint64_t> VectorOp<T>::execute_softmax(const std::vector<T>& input, const std::vector<T>& out_buffer, const int dim) {
    // --- Softmax implementation (placeholder) ---
    using std::exp; // Argument-Dependent Lookup (preventing other exp functions)
    assert(dim > 0 && dim <= input.size());
    assert(dim <= out_buffer.size());
    std::vector<T> output = out_buffer; // Placeholder: actual softmax logic to be implemented
    float x_max = -std::numeric_limits<float>::infinity(); // this part may need to be reimplemented in the future
    for (size_t i = 0; i < dim; ++i) {
        float in = static_cast<float>(input[i]);
        if (in > x_max)
            x_max = in;
    }
    std::vector<float> exps(dim);
    float denom = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        float in = static_cast<float>(input[i]);
        exps[i] = exp(in - x_max); // this part may need to be reimplemented in the future
        denom += exps[i];
    }
    for (size_t i = 0; i < dim; ++i) {
        output[i] = T(exps[i] / denom);
    }
    
    
    uint64_t latency = ceil((dim / static_cast<float>(LLM_SIM_VEC::PROCESS_CHUNK))) * LLM_SIM_VEC::SOFTMAX_LATENCY + LLM_SIM_VEC::SOFTMAX_OVERHEAD;
    // std::cout << "Softmax latency calculated: " << latency << " ns for dim = " << dim << std::endl; // Debug print
    return {output, latency};
}



// this function will be implemented in BF16 or FP16 in the future
template <typename T>
std::pair<std::vector<T>, uint64_t> VectorOp<T>::execute_silu(const std::vector<T>& input, const std::vector<T>& out_buffer, const int dim) {
    // --- SiLU implementation (placeholder) ---
    using std::exp; // Argument-Dependent Lookup (preventing other exp functions)
    assert(dim > 0 && dim <= input.size());
    assert(dim <= out_buffer.size());
    std::vector<T> output = out_buffer; // Start with the output buffer as base
    for(size_t i = 0; i < dim; ++i) {
        T sigmoid;
        if (input[i] >= 0.0f) {
            sigmoid = 1.0f / (1.0f + exp(-input[i])); // this part may need to be reimplemented in the future
        } else {
            sigmoid = exp(input[i]) / (1.0f + exp(input[i])); // this part may need to be reimplemented in the future
        }
        output[i] = (input[i] * sigmoid); // this part may need to be reimplemented in the future
    }
    
    uint64_t latency = ceil((dim / static_cast<float>(LLM_SIM_VEC::PROCESS_CHUNK)) - 1) * LLM_SIM_VEC::SILU_LATENCY + LLM_SIM_VEC::SILU_OVERHEAD;
    return {output, latency};
}

template <typename T>
std::pair<std::vector<T>, uint64_t> VectorOp<T>::execute_add(const std::vector<T>& input, const std::vector<T>& weight, const std::vector<T>& out_buffer, const int dim) {
    // --- Element-wise ADD implementation ---
    assert(dim > 0 && dim <= input.size() && dim <= weight.size());
    assert(dim <= out_buffer.size());
    std::vector<T> output = out_buffer; // Start with the output buffer as base
    for (size_t i = 0; i < dim; ++i) {
        output[i] = input[i] + weight[i];
    }
    
    uint64_t latency = ceil((dim / static_cast<float>(LLM_SIM_VEC::PROCESS_CHUNK)) - 1) * LLM_SIM_VEC::ADD_LATENCY + LLM_SIM_VEC::ELEMENTWISE_OVERHEAD;
    return {output, latency};
}

template <typename T>
std::pair<std::vector<T>, uint64_t> VectorOp<T>::execute_mul(const std::vector<T>& input, const std::vector<T>& weight, const std::vector<T>& out_buffer, const int dim) {
    // --- Element-wise MULT implementation ---
   // std::cout << "Executing MUL for dim = " << dim << std::endl; // Debug print
    assert(dim > 0 && dim <= input.size() && dim <= weight.size());
    assert(dim <= out_buffer.size());
    std::vector<T> output = out_buffer; // Start with the output buffer as base
    for (size_t i = 0; i < dim; ++i) {
        output[i] = input[i] * weight[i];
        // std::cout << output[i] << " ";
    }
    // std::cout << std::endl;
    
    uint64_t latency = ceil((dim / static_cast<float>(LLM_SIM_VEC::PROCESS_CHUNK)) - 1) * LLM_SIM_VEC::MUL_LATENCY + LLM_SIM_VEC::ELEMENTWISE_OVERHEAD;
    return {output, latency};
}


template class VectorOp<float>;
// other template instantiations can be added here if needed

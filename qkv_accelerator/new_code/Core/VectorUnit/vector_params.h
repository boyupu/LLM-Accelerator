#ifndef LLM_SIM_VECTOR_PARAMS_H
#define LLM_SIM_VECTOR_PARAMS_H

#include <cstddef>
#include <cstdint>

namespace LLM_SIM_VEC {

    // VectorUnit parameters
    const int NUM_UNIT = 4;
    const int BUFFER_SIZE = 512;
    constexpr int VEC_SIZE = NUM_UNIT * BUFFER_SIZE; // Vector size (number of elements processed in one instruction)
    constexpr int PROCESS_NUM = 32;
    constexpr int PROCESS_CHUNK = NUM_UNIT * PROCESS_NUM;
    constexpr std::size_t RMS_LANES = 8;
    constexpr uint64_t RMS_SETUP_CYCLES = 2;
    constexpr uint64_t RMS_INVERSE_CYCLES = 8;
    constexpr unsigned rms_tree_stages() {
        unsigned stages = 0;
        for (std::size_t lanes = RMS_LANES; lanes > 1; lanes >>= 1) ++stages;
        return stages;
    }
    constexpr unsigned RMS_TREE_STAGES = rms_tree_stages();
    static_assert(RMS_LANES > 0 && (RMS_LANES & (RMS_LANES - 1)) == 0,
                  "RMS lanes must be a power of two");
    constexpr uint64_t rms_pipeline_cycles(uint64_t dim) {
        const uint64_t chunks = (dim + RMS_LANES - 1) / RMS_LANES;
        return RMS_SETUP_CYCLES + chunks + RMS_TREE_STAGES + 1
            + RMS_INVERSE_CYCLES + 2 * chunks;
    }
    constexpr std::size_t SOFTMAX_MAX_LANES = 8, SOFTMAX_EXP_LANES = 4, SOFTMAX_SCALE_LANES = 8;
    constexpr unsigned tree_stages(std::size_t lanes) {
        unsigned stages = 0;
        for (; lanes > 1; lanes >>= 1) ++stages;
        return stages;
    }
    constexpr unsigned SOFTMAX_MAX_STAGES = tree_stages(SOFTMAX_MAX_LANES);
    constexpr unsigned SOFTMAX_SUM_STAGES = tree_stages(SOFTMAX_EXP_LANES);
    constexpr std::size_t SOFTMAX_EXP_PIPELINE_CYCLES = 8;
    constexpr uint64_t SOFTMAX_SETUP_CYCLES = 2, SOFTMAX_INVERSE_CYCLES = 4;
    static_assert(SOFTMAX_MAX_LANES > 0 && (SOFTMAX_MAX_LANES & (SOFTMAX_MAX_LANES - 1)) == 0,
                  "Softmax max lanes must be a power of two");
    static_assert(SOFTMAX_EXP_LANES > 0 && (SOFTMAX_EXP_LANES & (SOFTMAX_EXP_LANES - 1)) == 0,
                  "Softmax exp lanes must be a power of two");
    static_assert(SOFTMAX_EXP_PIPELINE_CYCLES > 0 && SOFTMAX_SCALE_LANES > 0, "Invalid Softmax pipeline");
    constexpr uint64_t softmax_pipeline_cycles(uint64_t dim) {
        return SOFTMAX_SETUP_CYCLES + (dim + SOFTMAX_MAX_LANES - 1) / SOFTMAX_MAX_LANES
            + SOFTMAX_MAX_STAGES + 1 + (dim + SOFTMAX_EXP_LANES - 1) / SOFTMAX_EXP_LANES
            + SOFTMAX_EXP_PIPELINE_CYCLES + SOFTMAX_SUM_STAGES + 1 + SOFTMAX_INVERSE_CYCLES
            + (dim + SOFTMAX_SCALE_LANES - 1) / SOFTMAX_SCALE_LANES;
    }
    // Fused SwiGLU: exp -> stable sigmoid -> x*sigmoid -> *up.
    constexpr std::size_t SILU_MUL_LANES = 4;
    constexpr unsigned SILU_MUL_EXP_CYCLES = 8, SILU_MUL_SIGMOID_CYCLES = 4;
    constexpr unsigned SILU_MUL_PIPELINE_CYCLES = SILU_MUL_EXP_CYCLES + SILU_MUL_SIGMOID_CYCLES + 2;
    constexpr uint64_t SILU_MUL_SETUP_CYCLES = 2;
    constexpr uint64_t silu_mul_pipeline_cycles(uint64_t dim) {
        return SILU_MUL_SETUP_CYCLES + (dim + SILU_MUL_LANES - 1) / SILU_MUL_LANES
            + SILU_MUL_PIPELINE_CYCLES;
    }
    // latency parameters
    const uint64_t RMS_LATENCY = 951;      // 固定延遲
    const uint64_t ROPE_LATENCY = 10;      // 每 128 elements 的延遲
    const uint64_t ROPE_OVERHEAD = 14;     // 固定開銷
    const uint64_t SILU_LATENCY = 20;      // 每 128 elements 的延遲
    const uint64_t SILU_OVERHEAD = 23;     // 固定開銷
    const uint64_t SOFTMAX_LATENCY = 69;   // 每 128 elements 的延遲（另有固定開銷）
    const uint64_t SOFTMAX_OVERHEAD = 244; // 固定開銷
    const uint64_t ADD_LATENCY = 11; // 每 128 elements 的延遲（element-wise 加法）
    const uint64_t MUL_LATENCY = 11; // 每 128 elements 的延遲（element-wise 乘法，預設與加法相同）
    const uint64_t ELEMENTWISE_OVERHEAD = 14; // element-wise 運算的固定開銷
    const uint64_t MAC = 980;                 // 固定開銷（如有需要可拆成

    // These are complete instruction latencies from the original VectorOp,
    // not setup costs to add on top of the new pipeline schedule.
    constexpr uint64_t legacy_softmax_cycles(uint64_t dim) {
        return ((dim + PROCESS_CHUNK - 1) / PROCESS_CHUNK) * SOFTMAX_LATENCY
            + SOFTMAX_OVERHEAD;
    }
    constexpr uint64_t legacy_silu_cycles(uint64_t dim) {
        return ((dim - 1) / PROCESS_CHUNK) * SILU_LATENCY + SILU_OVERHEAD;
    }
    constexpr uint64_t legacy_mul_cycles(uint64_t dim) {
        return ((dim - 1) / PROCESS_CHUNK) * MUL_LATENCY + ELEMENTWISE_OVERHEAD;
    }
    constexpr uint64_t rms_cycles(uint64_t dim) {
        return rms_pipeline_cycles(dim) > RMS_LATENCY ? rms_pipeline_cycles(dim) : RMS_LATENCY;
    }
    constexpr uint64_t softmax_cycles(uint64_t dim) {
        return softmax_pipeline_cycles(dim) > legacy_softmax_cycles(dim)
            ? softmax_pipeline_cycles(dim) : legacy_softmax_cycles(dim);
    }
    constexpr uint64_t silu_mul_cycles(uint64_t dim) {
        const uint64_t original = legacy_silu_cycles(dim) + legacy_mul_cycles(dim);
        return silu_mul_pipeline_cycles(dim) > original ? silu_mul_pipeline_cycles(dim) : original;
    }
}


#endif

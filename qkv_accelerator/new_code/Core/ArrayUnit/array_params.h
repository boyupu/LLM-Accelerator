#ifndef LLM_SIM_ARRAY_PARAMS_H
#define LLM_SIM_ARRAY_PARAMS_H

#include <cstddef>
#include <cstdint>

namespace LLM_SIM_ARRAY {
    constexpr int TILE_SIZE = 8;
    constexpr int DATA_SIZE = 16;
    constexpr int WEIGHT_BUF_OVERHEAD = 5;
    constexpr int WEIGHT_BUF_BANDWIDTH = 1024 / DATA_SIZE;
    constexpr std::size_t RESIDENT_WEIGHT_ELEMENTS = 4096; // 16 KiB for float32
    constexpr std::size_t MLP_INPUT_SCRATCH_BYTES = 4096;
    constexpr std::size_t MLP_OUTPUT_SCRATCH_BYTES = 4096;
    constexpr std::size_t RESIDENT_WEIGHT_BYTES = RESIDENT_WEIGHT_ELEMENTS * sizeof(float);
    constexpr std::size_t RESIDENT_WRITE_BYTES_PER_CYCLE = 64 * sizeof(float);
    constexpr std::size_t BF16_CONVERT_LANES = 8;
    constexpr uint64_t bf16_convert_cycles(uint64_t rows) {
        return (rows + BF16_CONVERT_LANES - 1) / BF16_CONVERT_LANES;
    }
    constexpr std::size_t RESIDENT_WRITE_ELEMENTS_PER_CYCLE = 64;
    constexpr std::size_t MAC_LANES = 8;
    constexpr uint64_t COMPUTE_PIPELINE_CYCLES = 5;
    constexpr uint64_t QK_SCALE_CYCLES_PER_TILE = 1;
    static_assert(MAC_LANES > 0, "Array needs at least one MAC lane");

    constexpr uint64_t compute_cycles(uint64_t rows, uint64_t cols, bool qk = false) {
        return ((cols + MAC_LANES - 1) / MAC_LANES)
            * (rows + (qk ? QK_SCALE_CYCLES_PER_TILE : 0)) + COMPUTE_PIPELINE_CYCLES;
    }
}

#endif // LLM_SIM_ARRAY_PARAMS_H

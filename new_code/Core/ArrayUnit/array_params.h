#ifndef LLM_SIM_ARRAY_PARAMS_H
#define LLM_SIM_ARRAY_PARAMS_H

namespace LLM_SIM_ARRAY {
    constexpr int TILE_SIZE = 8;
    constexpr int DATA_SIZE = 16;
    constexpr int WEIGHT_BUF_OVERHEAD = 5;
    constexpr int WEIGHT_BUF_BANDWIDTH = 1024 / DATA_SIZE;
}

#endif // LLM_SIM_ARRAY_PARAMS_H
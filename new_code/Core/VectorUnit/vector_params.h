#ifndef LLM_SIM_VECTOR_PARAMS_H
#define LLM_SIM_VECTOR_PARAMS_H

namespace LLM_SIM_VEC {

    // VectorUnit parameters
    const int NUM_UNIT = 4;
    const int BUFFER_SIZE = 512;
    constexpr int VEC_SIZE = NUM_UNIT * BUFFER_SIZE; // Vector size (number of elements processed in one instruction)
    constexpr int PROCESS_NUM = 32;
    constexpr int PROCESS_CHUNK = NUM_UNIT * PROCESS_NUM;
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
}


#endif
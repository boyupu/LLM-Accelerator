#ifndef LLM_SIM_BFLOAT16_H
#define LLM_SIM_BFLOAT16_H

#include <cstdint>
#include <cstring>

namespace LLM_SIM_NUMERIC {
// IEEE-style round-to-nearest, ties-to-even. Preserve NaN rather than rounding
// a small NaN payload to infinity; finite overflow may round to infinity.
inline uint16_t to_bfloat16(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7fffffffU) > 0x7f800000U)
        return static_cast<uint16_t>((bits >> 16) | 0x0040U);
    return static_cast<uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}
inline float from_bfloat16(uint16_t value) {
    const uint32_t bits = static_cast<uint32_t>(value) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}
}
#endif

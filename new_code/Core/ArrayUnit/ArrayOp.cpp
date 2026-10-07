#include "Core/ArrayUnit/ArrayOp.h"

// ─── execute ────────────────────────────────────────────────────────────────

template <typename T>
LLM_SIM_DATA::Data_t<T> ArrayOp<T>::execute(const LLM_SIM_INST::ArrayInstPtr_t& inst_ptr, const LLM_SIM_DATA::Data_t<T> &in, const LLM_SIM_DATA::Data_t<T> &weight) const{
    if (inst_ptr->bf16)
        throw std::invalid_argument("ArrayOp is a legacy FP32 helper; execute BF16 through ArrayUnit");
    switch (inst_ptr->mode) {
        case LLM_SIM_INST::ArrayInst_t::IS:
            return IS(inst_ptr->row, inst_ptr->col, in, weight);
        case LLM_SIM_INST::ArrayInst_t::OS:
            return OS(inst_ptr->row, inst_ptr->col, in, weight);
        case LLM_SIM_INST::ArrayInst_t::QK:
            return QK(inst_ptr->row, inst_ptr->col, in, weight);
        case LLM_SIM_INST::ArrayInst_t::SV:
            return SV(inst_ptr->row, inst_ptr->col, in, weight);
        default:
            throw std::runtime_error("Unsupported Array Mode");
    }
}

// ─── IS ─────────────────────────────────────────────────────────────────────
// Input Stationary GEMV:
//   in     : input vector   x[row]           (in.value[0..row-1])
//   weight : weight matrix  W[row][col]       (weight.value, row-major)
//   output : y[col]  where  y[j] = Σ_i x[i] * W[i*col + j]

template <typename T>
LLM_SIM_DATA::Data_t<T> ArrayOp<T>::IS(int row, int col, const LLM_SIM_DATA::Data_t<T> &in, const LLM_SIM_DATA::Data_t<T> &weight) const {
    if (row <= 0 || col <= 0)
        throw std::runtime_error("ArrayOp::IS: row and col must be >= 1");

    std::vector<T> acc(col, T{});
    for (int i = 0; i < row; ++i) {
        const T xi = in.value[i];
        const int base = i * col;
        for (int j = 0; j < col; ++j)
            acc[j] += xi * weight.value[base + j];
    }

    LLM_SIM_DATA::Data_t<T> out;
    out.size_ = {col};
    out.value = std::move(acc);
    return out;
}

// ─── OS ─────────────────────────────────────────────────────────────────────
// Output Stationary GEMV — mathematically identical to IS:
//   in     : input vector   x[row]
//   weight : weight matrix  W[row][col]  (row-major)
//   output : y[col]  where  y[j] = Σ_i x[i] * W[i*col + j]

template <typename T>
LLM_SIM_DATA::Data_t<T> ArrayOp<T>::OS(int row, int col, const LLM_SIM_DATA::Data_t<T> &in, const LLM_SIM_DATA::Data_t<T> &weight) const {
    if (row <= 0 || col <= 0)
        throw std::runtime_error("ArrayOp::OS: row and col must be >= 1");

    std::vector<T> acc(col, T{});
    for (int i = 0; i < row; ++i) {
        const T xi = in.value[i];
        const int base = i * col;
        for (int j = 0; j < col; ++j)
            acc[j] += xi * weight.value[base + j];
    }

    LLM_SIM_DATA::Data_t<T> out;
    out.size_ = {col};
    out.value = std::move(acc);
    return out;
}

// ─── QK ─────────────────────────────────────────────────────────────────────
// Attention score computation (scaled dot-product Q·K):
//   row    : head_dim (e.g. 64)
//   col    : tp  (number of tokens whose score is computed, 1-based)
//   in     : Q vector   Q[row]                 (in.value[0..row-1])
//   weight : K matrix   K[col][row]  row-major  (weight.value[t*row + i] = K[t][i])
//   output : scores[col]  where  scores[t] = (1/√head_dim) * Σ_i Q[i]*K[t][i]
//   Note: 1/√64 = 1/8 is used as the attention scale factor.

template <typename T>
LLM_SIM_DATA::Data_t<T> ArrayOp<T>::QK(int row, int col, const LLM_SIM_DATA::Data_t<T> &in, const LLM_SIM_DATA::Data_t<T> &weight) const {
    if (row <= 0 || col <= 0)
        throw std::runtime_error("ArrayOp::QK: row and col must be >= 1");

    // Attention scale: 1 / sqrt(head_dim), always float regardless of T
    const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(row));

    LLM_SIM_DATA::Data_t<T> out;
    out.size_ = {col};
    out.value.resize(col);

    for (int t = 0; t < col; ++t) {
        float sum = 0.0f;
        const int base = t * row;
        for (int i = 0; i < row; ++i)
            sum += static_cast<float>(in.value[i]) * static_cast<float>(weight.value[base + i]);
        out.value[t] = static_cast<T>(sum * inv_sqrt_hd);
    }
    return out;
}

// ─── SV (PV) ────────────────────────────────────────────────────────────────
// Attention context vector (weighted sum of Values):
//   row    : tp  (number of tokens)
//   col    : head_dim (e.g. 64)
//   in     : softmax score vector  P[row]         (in.value[0..row-1])
//   weight : V matrix              V[row][col]     (weight.value[t*col + j] = V[t][j])
//   output : context[col]  where   context[j] = Σ_t P[t] * V[t][j]

template <typename T>
LLM_SIM_DATA::Data_t<T> ArrayOp<T>::SV(int row, int col, const LLM_SIM_DATA::Data_t<T> &in, const LLM_SIM_DATA::Data_t<T> &weight) const {
    if (row <= 0 || col <= 0)
        throw std::runtime_error("ArrayOp::SV: row and col must be >= 1");

    std::vector<T> acc(col, T{});
    for (int t = 0; t < row; ++t) {
        const T pt  = in.value[t];
        const int base = t * col;
        for (int j = 0; j < col; ++j)
            acc[j] += pt * weight.value[base + j];
    }

    LLM_SIM_DATA::Data_t<T> out;
    out.size_ = {col};
    out.value = std::move(acc);
    return out;
}


template class ArrayOp<float>;
// template class ArrayOp<int>;

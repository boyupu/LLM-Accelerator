#include "Core/VectorUnit/VectorUnit.h"
#include <algorithm>
#include <array>
#include <limits>


template <typename T>
VectorUnit<T>::VectorUnit(sc_module_name name, const int id) : sc_module(name), id_(id) {
    vector_op_ = new VectorOp<T>();
    softmax_exp_buffer_.resize(LLM_SIM_VEC::VEC_SIZE);
    SC_THREAD(run);
    sensitive << clk.pos();
}


template <typename T>
void VectorUnit<T>::run() {
    // Initialize busy signal so reads don't dereference nullptr
    vector_busy.write(std::make_shared<LLM_SIM_BUSY::VectorBusy_t>(id_));

    while(true) {
        wait(); // Wait for clock edge
        if (vector_inst_in.empty()) {
            continue; // No instruction, stay idle
        }
        // main operation
        LLM_SIM_INST::VectorInstPtr_t inst_ptr;
        if (vector_inst_in.nb_read(inst_ptr)) {
            auto busy = *vector_busy.read();
            busy.busy = true;
            vector_busy.write(std::make_shared<LLM_SIM_BUSY::VectorBusy_t>(busy));
            // Read data directly from sc_in ports
            auto input_data_ = *input_buffer_in.read(); // Assuming Data_t has a member 'value' which is a std::vector<T>
            auto weight_data_ = *weight_buffer_in.read();
            auto output_data_ = *output_buffer_out.read(); // Read current output buffer value for in-place updates
            if (inst_ptr->dim <= 0 || input_data_.value.size() < static_cast<size_t>(inst_ptr->dim))
                throw std::invalid_argument("VectorUnit: insufficient input data");
            if (output_data_.value.size() < static_cast<size_t>(inst_ptr->dim))
                output_data_.value.resize(inst_ptr->dim);

            if (inst_ptr->mode == LLM_SIM_INST::VectorInst_t::RMS) {
                output_data_.value = execute_rms_pipeline(*inst_ptr, input_data_.value,
                                                         weight_data_.value, output_data_.value);
            } else if (inst_ptr->mode == LLM_SIM_INST::VectorInst_t::SOFTMAX) {
                output_data_.value = execute_softmax_pipeline(*inst_ptr, input_data_.value, output_data_.value);
            } else if (inst_ptr->mode == LLM_SIM_INST::VectorInst_t::SILU_MUL) {
                output_data_.value = execute_silu_mul_pipeline(*inst_ptr, input_data_.value,
                                                              weight_data_.value, output_data_.value);
            } else {
                auto [vec_out, latency] = vector_op_->execute(*inst_ptr, input_data_.value,
                                                             weight_data_.value, output_data_.value);
                wait(latency);
                output_data_.value = std::move(vec_out);
            }
            output_buffer_out.write(std::make_shared<LLM_SIM_DATA::Data_t<T>>(output_data_)); // Write output data to sc_out port
            busy.busy = false;
            vector_busy.write(std::make_shared<LLM_SIM_BUSY::VectorBusy_t>(busy)); // Clear busy signal after operation
        }
    }
}

template <typename T>
std::vector<T> VectorUnit<T>::execute_rms_pipeline(
    const LLM_SIM_INST::VectorInst_t& inst, const std::vector<T>& input,
    const std::vector<T>& weight, const std::vector<T>& output) {
    using namespace LLM_SIM_VEC;
    const size_t dim = inst.dim;
    if (dim > static_cast<size_t>(VEC_SIZE) || weight.size() < dim)
        throw std::invalid_argument("VectorUnit: RMS capacity or gamma size exceeded");
    const size_t chunks = (dim + RMS_LANES - 1) / RMS_LANES;
    std::array<std::array<float, RMS_LANES>, RMS_TREE_STAGES + 1> pipe{};
    std::array<bool, RMS_TREE_STAGES + 1> valid{};
    float sum = 0;
    wait(static_cast<int>(RMS_SETUP_CYCLES));
    rms_cycles_ += RMS_SETUP_CYCLES;
    // Square and tree stages advance together; masked tail lanes contribute zero.
    for (size_t cycle = 0; cycle < chunks + RMS_TREE_STAGES + 1; ++cycle) {
        if (valid[RMS_TREE_STAGES]) sum += pipe[RMS_TREE_STAGES][0];
        for (unsigned stage = RMS_TREE_STAGES; stage > 0; --stage) {
            valid[stage] = valid[stage - 1];
            if (valid[stage])
                for (size_t lane = 0; lane < (RMS_LANES >> stage); ++lane)
                    pipe[stage][lane] = pipe[stage - 1][2 * lane] + pipe[stage - 1][2 * lane + 1];
        }
        valid[0] = cycle < chunks;
        if (valid[0]) {
            pipe[0].fill(0);
            const size_t base = cycle * RMS_LANES, count = std::min(RMS_LANES, dim - base);
            for (size_t lane = 0; lane < count; ++lane) {
                const float value = input[base + lane];
                pipe[0][lane] = value * value;
            }
            rms_square_elements_ += count;
        }
        wait();
        ++rms_cycles_;
    }
    const float mean = sum / dim;
    float denominator = inst.standard_rms ? std::sqrt(mean + 1e-5f) : std::sqrt(mean);
    if (!inst.standard_rms) denominator = (denominator == 0 ? 1.0f : denominator) + 1e-5f;
    const float inverse = 1.0f / denominator;
    wait(static_cast<int>(RMS_INVERSE_CYCLES));
    rms_cycles_ += RMS_INVERSE_CYCLES;
    std::vector<T> result = output;
    for (size_t base = 0; base < dim; base += RMS_LANES) {
        const size_t count = std::min(RMS_LANES, dim - base);
        for (size_t lane = 0; lane < count; ++lane)
            result[base + lane] = input[base + lane] * weight[base + lane];
        wait(); ++rms_cycles_;
        for (size_t lane = 0; lane < count; ++lane)
            result[base + lane] *= inverse;
        wait(); ++rms_cycles_;
    }
    // The original 951 cycles describe the whole RMS instruction. Hold the
    // result until that latency is met; adding 951 would count the pipeline twice.
    const uint64_t rms_hold = rms_cycles(dim) - rms_pipeline_cycles(dim);
    if (rms_hold) { wait(static_cast<int>(rms_hold)); rms_cycles_ += rms_hold; }
    ++rms_calls_;
    return result;
}

template <typename T>
std::vector<T> VectorUnit<T>::execute_softmax_pipeline(
    const LLM_SIM_INST::VectorInst_t& inst, const std::vector<T>& input, const std::vector<T>& output) {
    using namespace LLM_SIM_VEC;
    const size_t dim = inst.dim;
    if (dim > static_cast<size_t>(VEC_SIZE)) throw std::invalid_argument("VectorUnit: Softmax capacity exceeded");
    const float negative_inf = -std::numeric_limits<float>::infinity();
    std::array<std::array<float, SOFTMAX_MAX_LANES>, SOFTMAX_MAX_STAGES + 1> max_pipe{};
    std::array<bool, SOFTMAX_MAX_STAGES + 1> max_valid{};
    float maximum = negative_inf;
    const size_t max_chunks = (dim + SOFTMAX_MAX_LANES - 1) / SOFTMAX_MAX_LANES;
    wait(static_cast<int>(SOFTMAX_SETUP_CYCLES)); softmax_cycles_ += SOFTMAX_SETUP_CYCLES;
    for (size_t cycle = 0; cycle < max_chunks + SOFTMAX_MAX_STAGES + 1; ++cycle) {
        if (max_valid[SOFTMAX_MAX_STAGES]) maximum = std::max(maximum, max_pipe[SOFTMAX_MAX_STAGES][0]);
        for (unsigned stage = SOFTMAX_MAX_STAGES; stage > 0; --stage) {
            max_valid[stage] = max_valid[stage - 1];
            if (max_valid[stage])
                for (size_t lane = 0; lane < (SOFTMAX_MAX_LANES >> stage); ++lane)
                    max_pipe[stage][lane] = std::max(max_pipe[stage - 1][2 * lane], max_pipe[stage - 1][2 * lane + 1]);
        }
        max_valid[0] = cycle < max_chunks;
        if (max_valid[0]) {
            max_pipe[0].fill(negative_inf);
            const size_t base = cycle * SOFTMAX_MAX_LANES, count = std::min(SOFTMAX_MAX_LANES, dim - base);
            for (size_t lane = 0; lane < count; ++lane) {
                const float value = input[base + lane];
                if (std::isnan(value) || value == std::numeric_limits<float>::infinity())
                    throw std::invalid_argument("VectorUnit: Softmax input contains NaN or positive infinity");
                max_pipe[0][lane] = value;
            }
        }
        wait(); ++softmax_cycles_;
    }
    if (!std::isfinite(maximum)) throw std::invalid_argument("VectorUnit: Softmax needs an unmasked finite input");

    std::array<std::array<float, SOFTMAX_EXP_LANES>, SOFTMAX_EXP_PIPELINE_CYCLES> exp_pipe{};
    std::array<bool, SOFTMAX_EXP_PIPELINE_CYCLES> exp_valid{};
    std::array<size_t, SOFTMAX_EXP_PIPELINE_CYCLES> exp_tag{};
    std::array<std::array<float, SOFTMAX_EXP_LANES>, SOFTMAX_SUM_STAGES + 1> sum_pipe{};
    std::array<bool, SOFTMAX_SUM_STAGES + 1> sum_valid{};
    const size_t exp_chunks = (dim + SOFTMAX_EXP_LANES - 1) / SOFTMAX_EXP_LANES;
    float denominator = 0;
    // Exponent results become visible only after the modeled SFU pipeline latency.
    for (size_t cycle = 0; cycle < exp_chunks + SOFTMAX_EXP_PIPELINE_CYCLES + SOFTMAX_SUM_STAGES + 1; ++cycle) {
        if (sum_valid[SOFTMAX_SUM_STAGES]) denominator += sum_pipe[SOFTMAX_SUM_STAGES][0];
        for (unsigned stage = SOFTMAX_SUM_STAGES; stage > 0; --stage) {
            sum_valid[stage] = sum_valid[stage - 1];
            if (sum_valid[stage])
                for (size_t lane = 0; lane < (SOFTMAX_EXP_LANES >> stage); ++lane)
                    sum_pipe[stage][lane] = sum_pipe[stage - 1][2 * lane] + sum_pipe[stage - 1][2 * lane + 1];
        }
        sum_valid[0] = exp_valid[SOFTMAX_EXP_PIPELINE_CYCLES - 1];
        if (sum_valid[0]) {
            sum_pipe[0] = exp_pipe[SOFTMAX_EXP_PIPELINE_CYCLES - 1];
            const size_t base = exp_tag[SOFTMAX_EXP_PIPELINE_CYCLES - 1] * SOFTMAX_EXP_LANES;
            for (size_t lane = 0; lane < std::min(SOFTMAX_EXP_LANES, dim - base); ++lane)
                softmax_exp_buffer_[base + lane] = sum_pipe[0][lane];
        }
        for (size_t stage = SOFTMAX_EXP_PIPELINE_CYCLES - 1; stage > 0; --stage) {
            exp_valid[stage] = exp_valid[stage - 1];
            exp_pipe[stage] = exp_pipe[stage - 1]; exp_tag[stage] = exp_tag[stage - 1];
        }
        exp_valid[0] = cycle < exp_chunks;
        if (exp_valid[0]) {
            exp_pipe[0].fill(0); exp_tag[0] = cycle;
            const size_t base = cycle * SOFTMAX_EXP_LANES, count = std::min(SOFTMAX_EXP_LANES, dim - base);
            for (size_t lane = 0; lane < count; ++lane) exp_pipe[0][lane] = std::exp(input[base + lane] - maximum);
            softmax_exp_elements_ += count;
        }
        wait(); ++softmax_cycles_;
    }
    if (!(denominator > 0) || !std::isfinite(denominator)) throw std::runtime_error("VectorUnit: invalid Softmax denominator");
    const float inverse = 1.0f / denominator;
    wait(static_cast<int>(SOFTMAX_INVERSE_CYCLES)); softmax_cycles_ += SOFTMAX_INVERSE_CYCLES;
    std::vector<T> result = output;
    for (size_t base = 0; base < dim; base += SOFTMAX_SCALE_LANES) {
        for (size_t lane = 0; lane < std::min(SOFTMAX_SCALE_LANES, dim - base); ++lane)
            result[base + lane] = softmax_exp_buffer_[base + lane] * inverse;
        wait(); ++softmax_cycles_;
    }
    const uint64_t softmax_hold = softmax_cycles(dim) - softmax_pipeline_cycles(dim);
    if (softmax_hold) { wait(static_cast<int>(softmax_hold)); softmax_cycles_ += softmax_hold; }
    ++softmax_calls_;
    return result;
}

template <typename T>
std::vector<T> VectorUnit<T>::execute_silu_mul_pipeline(
    const LLM_SIM_INST::VectorInst_t& inst, const std::vector<T>& input,
    const std::vector<T>& weight, const std::vector<T>& output) {
    using namespace LLM_SIM_VEC;
    const size_t dim = inst.dim;
    if (dim > static_cast<size_t>(VEC_SIZE) || weight.size() < dim)
        throw std::invalid_argument("VectorUnit: SILU_MUL capacity or up size exceeded");
    struct Chunk {
        std::array<float, SILU_MUL_LANES> x{}, up{}, value{};
        size_t base = 0, count = 0;
        bool valid = false;
    };
    std::array<Chunk, SILU_MUL_PIPELINE_CYCLES> pipe{};
    std::vector<T> result = output;
    const size_t chunks = (dim + SILU_MUL_LANES - 1) / SILU_MUL_LANES;
    wait(static_cast<int>(SILU_MUL_SETUP_CYCLES));
    silu_mul_cycles_ += SILU_MUL_SETUP_CYCLES;
    for (size_t cycle = 0; cycle < chunks + SILU_MUL_PIPELINE_CYCLES; ++cycle) {
        const auto& completed = pipe.back();
        if (completed.valid)
            for (size_t lane = 0; lane < completed.count; ++lane)
                result[completed.base + lane] = completed.value[lane];
        // Move from back to front so each chunk advances only one stage per edge.
        for (size_t stage = pipe.size() - 1; stage > 0; --stage) {
            pipe[stage] = pipe[stage - 1];
            auto& chunk = pipe[stage];
            if (!chunk.valid) continue;
            for (size_t lane = 0; lane < chunk.count; ++lane) {
                if (stage == SILU_MUL_EXP_CYCLES) {
                    const float ex = chunk.value[lane];
                    chunk.value[lane] = chunk.x[lane] >= 0 ? 1.0f / (1.0f + ex) : ex / (1.0f + ex);
                } else if (stage == SILU_MUL_EXP_CYCLES + SILU_MUL_SIGMOID_CYCLES) {
                    chunk.value[lane] = chunk.x[lane] * chunk.value[lane];
                } else if (stage == SILU_MUL_PIPELINE_CYCLES - 1) {
                    // SiLU stays in pipeline registers: no intermediate OUT/DRAM write.
                    chunk.value[lane] *= chunk.up[lane];
                }
            }
        }
        auto& issued = pipe[0];
        issued.valid = cycle < chunks;
        if (issued.valid) {
            issued.base = cycle * SILU_MUL_LANES;
            issued.count = std::min(SILU_MUL_LANES, dim - issued.base);
            for (size_t lane = 0; lane < issued.count; ++lane) {
                const float x = input[issued.base + lane];
                issued.x[lane] = x;
                issued.up[lane] = weight[issued.base + lane];
                issued.value[lane] = std::exp(x >= 0 ? -x : x);
            }
            silu_mul_elements_ += issued.count;
        }
        wait(); ++silu_mul_cycles_;
    }
    const uint64_t fused_hold = silu_mul_cycles(dim) - silu_mul_pipeline_cycles(dim);
    if (fused_hold) { wait(static_cast<int>(fused_hold)); silu_mul_cycles_ += fused_hold; }
    ++silu_mul_calls_;
    return result;
}

template class VectorUnit<float>;
// template class VectorUnit<double>;

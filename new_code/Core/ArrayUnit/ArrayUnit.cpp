#include "Core/ArrayUnit/ArrayUnit.h"
#include <algorithm>
#include <array>
#include "utils/bfloat16.h"
#include <cmath>

template <typename T>
ArrayUnit<T>::ArrayUnit(sc_module_name name, const int id, bool bounded_mlp)
    : sc_module(name), id_(id), bounded_mlp_(bounded_mlp) {
    weight_buffer.value.reserve(LLM_SIM_ARRAY::RESIDENT_WEIGHT_ELEMENTS);
    SC_THREAD(run);
    sensitive << clk.pos();
}

template <typename T>
void ArrayUnit<T>::run() {
    // Initialize busy signals
    array_busy.write(std::make_shared<LLM_SIM_BUSY::ArrayBusy_t>(id_));

    while (true) {
        wait(); // posedge clk

        if (inst_in.empty()) continue;

        // Read instruction
        LLM_SIM_INST::ArrayInstPtr_t inst_ptr;
        inst_in.nb_read(inst_ptr);

        // Pull up busy signals on the same cycle
        // auto busy_on = std::make_shared<LLM_SIM_BUSY::ArrayBusy_t>(id_);
        auto busy_on = *array_busy.read();
        busy_on.busy = true;
        array_busy.write(std::make_shared<LLM_SIM_BUSY::ArrayBusy_t>(busy_on));
        using Action = LLM_SIM_INST::ArrayInst_t::WeightAction_t;
        if (!inst_ptr || inst_ptr->row <= 0 || inst_ptr->col <= 0)
            throw std::runtime_error("ArrayUnit: invalid dimensions");
        const size_t elements = static_cast<size_t>(inst_ptr->row) * inst_ptr->col;
        const size_t element_bytes = inst_ptr->bf16 ? sizeof(uint16_t) : sizeof(T);
        if (inst_ptr->bf16 && inst_ptr->mode != LLM_SIM_INST::ArrayInst_t::IS &&
            inst_ptr->mode != LLM_SIM_INST::ArrayInst_t::OS)
            throw std::runtime_error("BF16 supports IS/OS projections only");
        const auto action = inst_ptr->weight_action;
        if (bounded_mlp_ && (static_cast<size_t>(inst_ptr->row) > LLM_SIM_ARRAY::MLP_INPUT_SCRATCH_BYTES / sizeof(T) ||
                             static_cast<size_t>(inst_ptr->col) > LLM_SIM_ARRAY::MLP_OUTPUT_SCRATCH_BYTES / sizeof(T)))
            throw std::runtime_error("ArrayUnit: MLP input/output exceeds 4 KiB scratch capacity");
        LLM_SIM_DATA::Data_t<T> streamed_weight;
        const LLM_SIM_DATA::Data_t<T>* weights = &weight_buffer;
        if (bounded_mlp_ && action == Action::FETCH_AND_COMPUTE) {
            auto input = in_buf_in.read();
            if (!input || input->value.size() < static_cast<size_t>(inst_ptr->row))
                throw std::runtime_error("ArrayUnit: insufficient input data");
            if (input->value.size() > LLM_SIM_ARRAY::MLP_INPUT_SCRATCH_BYTES / sizeof(T))
                throw std::runtime_error("ArrayUnit: MLP input buffer exceeds scratch capacity");
            peak_input_scratch_bytes_ = std::max(peak_input_scratch_bytes_, input->value.size() * sizeof(T));
            resident_valid_ = false;
            auto result = execute_bounded(inst_ptr, *input);
            peak_output_scratch_bytes_ = std::max(peak_output_scratch_bytes_, result.value.size() * sizeof(T));
            out_buf_out.write(std::make_shared<LLM_SIM_DATA::Data_t<T>>(std::move(result)));
        } else if (action == Action::REUSE || action == Action::ACCUMULATE) {
            if (!resident_valid_)
                throw std::runtime_error("ArrayUnit: REUSE requires a prior LOAD");
            if (resident_rows_ != inst_ptr->row || resident_cols_ != inst_ptr->col || resident_bf16_ != inst_ptr->bf16)
                throw std::runtime_error("ArrayUnit: REUSE shape does not match resident weights");
        } else {
            if (action == Action::LOAD_ONLY && elements > LLM_SIM_ARRAY::RESIDENT_WEIGHT_BYTES / element_bytes)
                throw std::runtime_error("ArrayUnit: LOAD exceeds resident weight capacity");
            auto req = packet_req(*inst_ptr);
            if (!req || !req->addr_ptr || !req->is_read || req->bf16 != inst_ptr->bf16 ||
                req->addr_ptr->size_bytes != elements * element_bytes)
                throw std::runtime_error("ArrayUnit: invalid weight read request");
            // A replacement/legacy fetch invalidates the old bank before loading.
            resident_valid_ = false;
            weight_buffer.value.clear();
            weight_buffer.packed_bf16.clear();
            dram_req_out.write(req);
            while (weight_buf_in.num_available() == 0) wait();
            auto chunk = weight_buf_in.read();
            if (!chunk || (inst_ptr->bf16 ? chunk->packed_bf16.size() : chunk->value.size()) != elements ||
                (inst_ptr->bf16 ? !chunk->value.empty() : !chunk->packed_bf16.empty()))
                throw std::runtime_error("ArrayUnit: weight read returned an incorrect size");
            ++weight_read_requests_;
            weight_read_bytes_ += elements * element_bytes;
            if (action == Action::LOAD_ONLY) {
                if (inst_ptr->bf16) weight_buffer.packed_bf16 = chunk->packed_bf16;
                else weight_buffer.value = chunk->value;
                resident_bf16_ = inst_ptr->bf16;
                resident_rows_ = inst_ptr->row;
                resident_cols_ = inst_ptr->col;
                const auto fill_cycles = (elements * element_bytes + LLM_SIM_ARRAY::RESIDENT_WRITE_BYTES_PER_CYCLE - 1)
                    / LLM_SIM_ARRAY::RESIDENT_WRITE_BYTES_PER_CYCLE;
                wait(static_cast<int>(LLM_SIM_ARRAY::WEIGHT_BUF_OVERHEAD + fill_cycles));
                weight_bank_fill_cycles_ += LLM_SIM_ARRAY::WEIGHT_BUF_OVERHEAD + fill_cycles;
                peak_weight_bank_bytes_ = std::max(peak_weight_bank_bytes_, elements * element_bytes);
                resident_valid_ = true;
            } else {
                // Compatibility path: old instructions still fetch and compute once.
                streamed_weight = *chunk;
                weights = &streamed_weight;
            }
        }
        if (action != Action::LOAD_ONLY && !(bounded_mlp_ && action == Action::FETCH_AND_COMPUTE)) {
            auto input = in_buf_in.read();
            if (!input || input->value.size() < static_cast<size_t>(inst_ptr->row))
                throw std::runtime_error("ArrayUnit: insufficient input data");
            if (bounded_mlp_) {
                if (input->value.size() > LLM_SIM_ARRAY::MLP_INPUT_SCRATCH_BYTES / sizeof(T))
                    throw std::runtime_error("ArrayUnit: MLP input buffer exceeds scratch capacity");
                peak_input_scratch_bytes_ = std::max(peak_input_scratch_bytes_, input->value.size() * sizeof(T));
            }
            if (action == Action::ACCUMULATE) {
                accumulate_batch(*inst_ptr, *input);
            } else {
                auto result = execute_lanes(inst_ptr, *input, *weights);
                if (bounded_mlp_)
                    peak_output_scratch_bytes_ = std::max(peak_output_scratch_bytes_, result.value.size() * sizeof(T));
                out_buf_out.write(std::make_shared<LLM_SIM_DATA::Data_t<T>>(std::move(result)));
            }
            if (action == Action::REUSE || action == Action::ACCUMULATE) ++reuse_computations_;
        }

        auto busy_off = *array_busy.read();
        busy_off.busy = false;
        array_busy.write(std::make_shared<LLM_SIM_BUSY::ArrayBusy_t>(busy_off));
    }
}

template <typename T>
LLM_SIM_DATA::Data_t<T> ArrayUnit<T>::execute_bounded(
    const LLM_SIM_INST::ArrayInstPtr_t& inst, const LLM_SIM_DATA::Data_t<T>& input) {
    using Mode = LLM_SIM_INST::ArrayInst_t;
    if (inst->bf16)
        throw std::runtime_error("ArrayUnit: bounded MLP currently supports FP32 only");
    const size_t rows = inst->row, cols = inst->col;
    const size_t total_bytes = rows * cols * sizeof(T);
    auto original = packet_req(*inst);
    if (!original || !original->addr_ptr || !original->is_read || original->bf16 ||
        original->addr_ptr->size_bytes != total_bytes)
        throw std::runtime_error("ArrayUnit: invalid bounded weight request");
    // Attention uses its original QK/SV layout. It must fit the same physical
    // bank; only IS/OS projections use row tiling below.
    if (inst->mode == Mode::QK || inst->mode == Mode::SV) {
        if (total_bytes > LLM_SIM_ARRAY::RESIDENT_WEIGHT_BYTES)
            throw std::runtime_error("ArrayUnit: attention matrix exceeds 16 KiB bank");
        dram_req_out.write(original);
        while (weight_buf_in.num_available() == 0) wait();
        auto packet = weight_buf_in.read();
        if (!packet || packet->value.size() != rows * cols || !packet->packed_bf16.empty())
            throw std::runtime_error("ArrayUnit: bounded attention read has incorrect size");
        weight_buffer.value = std::move(packet->value);
        weight_buffer.packed_bf16.clear();
        ++weight_read_requests_;
        weight_read_bytes_ += total_bytes;
        peak_weight_bank_bytes_ = std::max(peak_weight_bank_bytes_, total_bytes);
        const size_t fill = LLM_SIM_ARRAY::WEIGHT_BUF_OVERHEAD +
            (total_bytes + LLM_SIM_ARRAY::RESIDENT_WRITE_BYTES_PER_CYCLE - 1) /
                LLM_SIM_ARRAY::RESIDENT_WRITE_BYTES_PER_CYCLE;
        wait(static_cast<int>(fill));
        weight_bank_fill_cycles_ += fill;
        return execute_lanes(inst, input, weight_buffer);
    }
    if (inst->mode != Mode::IS && inst->mode != Mode::OS)
        throw std::runtime_error("ArrayUnit: unsupported bounded compute mode");
    const size_t tile_rows = LLM_SIM_ARRAY::RESIDENT_WEIGHT_BYTES / (cols * sizeof(T));
    if (tile_rows == 0)
        throw std::runtime_error("ArrayUnit: one weight row exceeds 16 KiB bank");
    LLM_SIM_DATA::Data_t<T> result;
    result.value.assign(cols, T{});
    result.size_ = {inst->col};
    for (size_t first_row = 0; first_row < rows; first_row += tile_rows) {
        const size_t count = std::min(tile_rows, rows - first_row);
        const size_t bytes = count * cols * sizeof(T);
        auto address = std::make_shared<LLM_SIM_DRAM::DRAMAddr_t>(
            original->addr_ptr->file_path,
            original->addr_ptr->offset_bytes + first_row * cols * sizeof(T), bytes);
        auto request = std::make_shared<LLM_SIM_DRAM::Req_t>(address, count * cols, true);
        request->tid = original->tid;
        dram_req_out.write(request);
        while (weight_buf_in.num_available() == 0) wait();
        auto packet = weight_buf_in.read();
        if (!packet || packet->value.size() != count * cols || !packet->packed_bf16.empty())
            throw std::runtime_error("ArrayUnit: bounded weight tile has incorrect size");
        weight_buffer.value = std::move(packet->value);
        weight_buffer.packed_bf16.clear();
        ++weight_read_requests_;
        weight_read_bytes_ += bytes;
        peak_weight_bank_bytes_ = std::max(peak_weight_bank_bytes_, bytes);
        const size_t fill = LLM_SIM_ARRAY::WEIGHT_BUF_OVERHEAD +
            (bytes + LLM_SIM_ARRAY::RESIDENT_WRITE_BYTES_PER_CYCLE - 1) /
                LLM_SIM_ARRAY::RESIDENT_WRITE_BYTES_PER_CYCLE;
        wait(static_cast<int>(fill));
        weight_bank_fill_cycles_ += fill;
        accumulate_rows(count, cols, input.value.data() + first_row, weight_buffer.value.data(), result.value.data());
    }
    wait(static_cast<int>(LLM_SIM_ARRAY::COMPUTE_PIPELINE_CYCLES));
    compute_cycles_ += LLM_SIM_ARRAY::COMPUTE_PIPELINE_CYCLES;
    return result;
}

template <typename T>
void ArrayUnit<T>::accumulate_batch(const LLM_SIM_INST::ArrayInst_t& inst,
                                   const LLM_SIM_DATA::Data_t<T>& input) {
    const auto batch = inst.batch;
    const size_t rows = inst.row, cols = inst.col;
    if (inst.bf16 || inst.mode != LLM_SIM_INST::ArrayInst_t::IS || batch.count < 1 || batch.count > 4 ||
        batch.slot < 0 || batch.slot >= batch.count || (batch.begin && batch.slot != 0) ||
        (batch.end && batch.slot != batch.count - 1) || input.value.size() != rows ||
        rows * sizeof(T) > LLM_SIM_ARRAY::MLP_INPUT_SCRATCH_BYTES ||
        batch.count * cols * sizeof(T) > LLM_SIM_ARRAY::MLP_OUTPUT_SCRATCH_BYTES)
        throw std::runtime_error("ArrayUnit: invalid resident batch accumulation");
    if (batch.begin) {
        if (batch_output_) throw std::runtime_error("ArrayUnit: previous accumulation batch still open");
        batch_output_ = std::make_shared<LLM_SIM_DATA::Data_t<T>>();
        batch_output_->value.assign(batch.count * cols, T{});
        batch_output_->size_ = {batch.count, inst.col};
    }
    if (!batch_output_ || batch_output_->size_[0] != batch.count || batch_output_->size_[1] != inst.col ||
        batch.slot != next_batch_slot_)
        throw std::runtime_error("ArrayUnit: unexpected accumulation batch slot");

    peak_input_scratch_bytes_ = std::max(peak_input_scratch_bytes_, rows * sizeof(T));
    peak_output_scratch_bytes_ = std::max(peak_output_scratch_bytes_, batch_output_->value.size() * sizeof(T));
    accumulate_rows(rows, cols, input.value.data(), weight_buffer.value.data(),
                    batch_output_->value.data() + batch.slot * cols);
    wait(static_cast<int>(LLM_SIM_ARRAY::COMPUTE_PIPELINE_CYCLES));
    compute_cycles_ += LLM_SIM_ARRAY::COMPUTE_PIPELINE_CYCLES;
    next_batch_slot_ = (next_batch_slot_ + 1) % batch.count;
    if (batch.end) {
        out_buf_out.write(batch_output_);
        batch_output_.reset();
    }
}

template <typename T>
void ArrayUnit<T>::accumulate_rows(size_t rows, size_t cols, const T* input, const T* weights, T* partial) {
    for (size_t base = 0; base < cols; base += LLM_SIM_ARRAY::MAC_LANES) {
        const size_t valid = std::min(LLM_SIM_ARRAY::MAC_LANES, cols - base);
        for (size_t row = 0; row < rows; ++row) {
            for (size_t lane = 0; lane < valid; ++lane)
                partial[base + lane] += input[row] * weights[row * cols + base + lane];
            mac_operations_ += valid;
            ++active_mac_cycles_;
            ++compute_cycles_;
            wait();
        }
        ++output_tiles_;
    }
}

template <typename T>
LLM_SIM_DATA::Data_t<T> ArrayUnit<T>::execute_lanes(
    const LLM_SIM_INST::ArrayInstPtr_t& inst,
    const LLM_SIM_DATA::Data_t<T>& input,
    const LLM_SIM_DATA::Data_t<T>& weights) {
    using Mode = LLM_SIM_INST::ArrayInst_t;
    if (inst->mode != Mode::IS && inst->mode != Mode::OS && inst->mode != Mode::QK && inst->mode != Mode::SV)
        throw std::runtime_error("ArrayUnit: unsupported compute mode");
    const size_t rows = inst->row, cols = inst->col;
    const bool qk = inst->mode == Mode::QK;
    const float scale = qk ? 1.0f / std::sqrt(static_cast<float>(rows)) : 1.0f;
    LLM_SIM_DATA::Data_t<T> result;
    result.value.resize(cols);
    result.size_ = {inst->col};
    std::vector<uint16_t> packed_input;
    if (inst->bf16) {
        packed_input.resize(rows);
        for (size_t base = 0; base < rows; base += LLM_SIM_ARRAY::BF16_CONVERT_LANES) {
            const size_t valid = std::min(LLM_SIM_ARRAY::BF16_CONVERT_LANES, rows - base);
            for (size_t lane = 0; lane < valid; ++lane)
                packed_input[base + lane] = LLM_SIM_NUMERIC::to_bfloat16(input.value[base + lane]);
            bf16_convert_elements_ += valid;
            wait(); ++bf16_convert_cycles_;
        }
        ++bf16_computations_;
    }
    for (size_t base = 0; base < cols; base += LLM_SIM_ARRAY::MAC_LANES) {
        const size_t valid = std::min(LLM_SIM_ARRAY::MAC_LANES, cols - base);
        std::array<T, LLM_SIM_ARRAY::MAC_LANES> accumulators{};
        // Each lane owns one output accumulator; one input is broadcast per cycle.
        for (size_t row = 0; row < rows; ++row) {
            for (size_t lane = 0; lane < valid; ++lane) {
                const size_t index = qk ? (base + lane) * rows + row : row * cols + base + lane;
                const float x = inst->bf16 ? LLM_SIM_NUMERIC::from_bfloat16(packed_input[row]) : input.value[row];
                const float w = inst->bf16 ? LLM_SIM_NUMERIC::from_bfloat16(weights.packed_bf16[index]) : weights.value[index];
                // BF16 values are expanded only at the modeled multiplier input;
                // product and accumulation are separately rounded to FP32.
                const float product = x * w;
                accumulators[lane] += product;
            }
            mac_operations_ += valid;
            if (inst->bf16) bf16_mac_operations_ += valid;
            ++active_mac_cycles_;
            ++compute_cycles_;
            wait();
        }
        for (size_t lane = 0; lane < valid; ++lane)
            result.value[base + lane] = qk ? static_cast<T>(accumulators[lane] * scale) : accumulators[lane];
        if (qk) {
            wait(static_cast<int>(LLM_SIM_ARRAY::QK_SCALE_CYCLES_PER_TILE));
            compute_cycles_ += LLM_SIM_ARRAY::QK_SCALE_CYCLES_PER_TILE;
        }
        ++output_tiles_;
    }
    wait(static_cast<int>(LLM_SIM_ARRAY::COMPUTE_PIPELINE_CYCLES));
    compute_cycles_ += LLM_SIM_ARRAY::COMPUTE_PIPELINE_CYCLES;
    return result;
}

template <typename T>
LLM_SIM_DRAM::ReqPtr_t ArrayUnit<T>::packet_req(const LLM_SIM_INST::ArrayInst_t& curr_inst) {
    return curr_inst.req_ptr;
}

template class ArrayUnit<float>;

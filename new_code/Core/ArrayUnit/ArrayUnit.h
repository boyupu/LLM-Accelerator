#ifndef LLM_SIM_ARRAYUNIT_H
#define LLM_SIM_ARRAYUNIT_H

#include <iostream>
#include <string>
#include <vector>
#include <systemc.h>

#include "utils/BaseInst.h"
#include "utils/Data.h"
#include "utils/buffer.h"
#include "utils/Req.h"
#include "Core/ArrayUnit/ArrayOp.h"
#include "Core/ArrayUnit/array_params.h"
#include "utils/bufferAddr.h"
#include "utils/busyState.h"

template <typename T>
class ArrayUnit : public sc_core::sc_module {
    public:
        SC_HAS_PROCESS(ArrayUnit);

        // constructor
        ArrayUnit(sc_module_name name, const int id, bool bounded_mlp = false);
        uint64_t weightReadRequests() const { return weight_read_requests_; }
        uint64_t weightReadBytes() const { return weight_read_bytes_; }
        uint64_t weightBankFillCycles() const { return weight_bank_fill_cycles_; }
        size_t peakWeightBankBytes() const { return peak_weight_bank_bytes_; }
        size_t peakInputScratchBytes() const { return peak_input_scratch_bytes_; }
        size_t peakOutputScratchBytes() const { return peak_output_scratch_bytes_; }
        uint64_t reuseComputations() const { return reuse_computations_; }
        size_t residentWeightElements() const {
            return resident_valid_ ? (resident_bf16_ ? weight_buffer.packed_bf16.size() : weight_buffer.value.size()) : 0;
        }
        size_t residentWeightBytes() const { return residentWeightElements() * (resident_bf16_ ? 2 : sizeof(T)); }
        uint64_t bf16Computations() const { return bf16_computations_; }
        uint64_t bf16MacOperations() const { return bf16_mac_operations_; }
        uint64_t bf16ConvertCycles() const { return bf16_convert_cycles_; }
        uint64_t bf16ConvertElements() const { return bf16_convert_elements_; }
        uint64_t computeCycles() const { return compute_cycles_; }
        uint64_t macOperations() const { return mac_operations_; }
        uint64_t activeMacCycles() const { return active_mac_cycles_; }
        uint64_t outputTiles() const { return output_tiles_; }
        // ports
        sc_in_clk clk;
        sc_in<LLM_SIM_DATA::DataPtr_t<T>>       in_buf_in;
        sc_out<LLM_SIM_DATA::DataPtr_t<T>>      out_buf_out;
        sc_fifo_in<LLM_SIM_DATA::DataPtr_t<T>>  weight_buf_in;
        buffer_in<LLM_SIM_INST::ArrayInstPtr_t> inst_in;
        sc_fifo_out<LLM_SIM_DRAM::ReqPtr_t>          dram_req_out;   // send request to DRAM
        sc_fifo_out<LLM_SIM_DATA::DataPtr_t<T>>        dram_write_out; // send write data to DRAM
        sc_out<LLM_SIM_BUSY::ArrayBusyPtr_t> array_busy;
    private:
        void run();
        LLM_SIM_DATA::Data_t<T> execute_lanes(const LLM_SIM_INST::ArrayInstPtr_t& inst,
                                             const LLM_SIM_DATA::Data_t<T>& input,
                                             const LLM_SIM_DATA::Data_t<T>& weights);
        LLM_SIM_DATA::Data_t<T> execute_bounded(const LLM_SIM_INST::ArrayInstPtr_t& inst,
                                               const LLM_SIM_DATA::Data_t<T>& input);
        void accumulate_batch(const LLM_SIM_INST::ArrayInst_t& inst, const LLM_SIM_DATA::Data_t<T>& input);
        void accumulate_rows(size_t rows, size_t cols, const T* input, const T* weights, T* partial);
        const int id_;
        const bool bounded_mlp_;
        LLM_SIM_DRAM::ReqPtr_t packet_req(const LLM_SIM_INST::ArrayInst_t& curr_inst);
        LLM_SIM_DATA::Data_t<T> weight_buffer;
        LLM_SIM_DATA::DataPtr_t<T> batch_output_;
        int next_batch_slot_ = 0;
        bool resident_valid_ = false;
        bool resident_bf16_ = false;
        int resident_rows_ = 0, resident_cols_ = 0;
        uint64_t weight_read_requests_ = 0, weight_read_bytes_ = 0, reuse_computations_ = 0;
        uint64_t weight_bank_fill_cycles_ = 0;
        size_t peak_weight_bank_bytes_ = 0;
        size_t peak_input_scratch_bytes_ = 0, peak_output_scratch_bytes_ = 0;
        uint64_t compute_cycles_ = 0, mac_operations_ = 0, active_mac_cycles_ = 0, output_tiles_ = 0;
        uint64_t bf16_computations_ = 0, bf16_mac_operations_ = 0;
        uint64_t bf16_convert_cycles_ = 0, bf16_convert_elements_ = 0;
};


#endif

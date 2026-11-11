#ifndef LLM_SIM_VECTORUNIT_H
#define LLM_SIM_VECTORUNIT_H

#include <iostream>
#include <vector>
#include <cmath>
#include <memory>
#include <utility>
#include <systemc.h>

#include "Core/VectorUnit/vector_params.h"
#include "utils/BaseInst.h"
#include "utils/fifo.h"
#include "utils/buffer.h"
#include "Core/VectorUnit/VectorOp.h"
#include "utils/Data.h"
#include "utils/busyState.h"

template <typename T>
class VectorUnit: public sc_module {

    public:
        SC_HAS_PROCESS(VectorUnit);

        VectorUnit(sc_module_name name, const int id);
        uint64_t rmsCalls() const { return rms_calls_; }
        uint64_t rmsCycles() const { return rms_cycles_; }
        uint64_t rmsSquareElements() const { return rms_square_elements_; }
        uint64_t softmaxCalls() const { return softmax_calls_; }
        uint64_t softmaxCycles() const { return softmax_cycles_; }
        uint64_t softmaxExpElements() const { return softmax_exp_elements_; }
        uint64_t siluMulCalls() const { return silu_mul_calls_; }
        uint64_t siluMulCycles() const { return silu_mul_cycles_; }
        uint64_t siluMulElements() const { return silu_mul_elements_; }
        // IO ports
        sc_in_clk clk;
        sc_in<LLM_SIM_DATA::DataPtr_t<T>> input_buffer_in;
        sc_in<LLM_SIM_DATA::DataPtr_t<T>> weight_buffer_in;
        sc_out<LLM_SIM_DATA::DataPtr_t<T>> output_buffer_out;

        // control signals
        sc_out<LLM_SIM_BUSY::VectorBusyPtr_t> vector_busy;
        buffer_in<LLM_SIM_INST::VectorInstPtr_t> vector_inst_in;
        
    private:
        void run();
        std::vector<T> execute_rms_pipeline(const LLM_SIM_INST::VectorInst_t& inst,
                                           const std::vector<T>& input, const std::vector<T>& weight,
                                           const std::vector<T>& output);
        std::vector<T> execute_softmax_pipeline(const LLM_SIM_INST::VectorInst_t& inst,
                                               const std::vector<T>& input, const std::vector<T>& output);
        const int id_;
        std::vector<T> execute_silu_mul_pipeline(const LLM_SIM_INST::VectorInst_t& inst,
                                                const std::vector<T>& input, const std::vector<T>& weight,
                                                const std::vector<T>& output);
        VectorOp<T>* vector_op_;
        uint64_t rms_calls_ = 0, rms_cycles_ = 0, rms_square_elements_ = 0;
        uint64_t softmax_calls_ = 0, softmax_cycles_ = 0, softmax_exp_elements_ = 0;
        std::vector<float> softmax_exp_buffer_;
        uint64_t silu_mul_calls_ = 0, silu_mul_cycles_ = 0, silu_mul_elements_ = 0;
        // LLM_SIM_INST::VectorInst_t current_inst_;
};



#endif

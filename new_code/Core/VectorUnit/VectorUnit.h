#ifndef LLM_SIM_VECTORUNIT_H
#define LLM_SIM_VECTORUNIT_H

#include <iostream>
#include <vector>
#include <cmath>
#include <memory>
#include <utility>
#include <systemc.h>

#include "vector_params.h"
#include "BaseInst.h"
#include "fifo.h"
#include "buffer.h"
#include "VectorOp.h"
#include "Data.h"

template <typename T>
class VectorUnit: public sc_module {

    public:
        VectorUnit(sc_module_name name);
        // IO ports
        sc_in_clk clk;
        sc_in<LLM_SIM_DATA::DataPtr_t<T>> input_buffer_in;
        sc_in<LLM_SIM_DATA::DataPtr_t<T>> weight_buffer_in;
        sc_out<LLM_SIM_DATA::DataPtr_t<T>> output_buffer_out;

        // control signals
        sc_out<bool> vector_busy;
        buffer_in<LLM_SIM_INST::VectorInstPtr_t> vector_inst_in;
        
    private:
        void run();
        VectorOp<T>* vector_op_;
        // LLM_SIM_INST::VectorInst_t current_inst_;
};



#endif
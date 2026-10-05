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
        const int id_;
        VectorOp<T>* vector_op_;
        // LLM_SIM_INST::VectorInst_t current_inst_;
};



#endif

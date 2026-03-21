#ifndef LLM_SIM_ARRAYUNIT_H
#define LLM_SIM_ARRAYUNIT_H

#include <iostream>
#include <string>
#include <vector>
#include <systemc.h>

#include "BaseInst.h"
#include "Data.h"
#include "buffer.h"
#include "Req.h"
#include "ArrayOp.h"
#include "array_params.h"

template <typename T>
class ArrayUnit : public sc_core::sc_module {
    public:
        // constructor
        ArrayUnit(sc_module_name name);
        // ports
        sc_in_clk clk;
        sc_in<LLM_SIM_DATA::DataPtr_t<T>>       in_buf_in;
        sc_out<LLM_SIM_DATA::DataPtr_t<T>>      out_buf_out;
        sc_fifo_in<LLM_SIM_DRAM::ReqPtr_t<T>>   dram_data_in;
        sc_fifo_in<LLM_SIM_DATA::DataPtr_t<T>>   kv_buf_in;
        buffer_in<LLM_SIM_INST::ArrayInstPtr_t> inst_in;
        sc_fifo_out<LLM_SIM_DRAM::ReqPtr_t<T>> dram_req_out;
        sc_out<bool> array_busy;
        sc_out<bool> array_out_busy;
    private:
        void run();
        LLM_SIM_DRAM::ReqPtr_t<T> packet_req(const LLM_SIM_INST::ArrayInst_t& curr_inst);
        ArrayOp<T>* array_op;
        LLM_SIM_DATA::Data_t<T> weight_buffer;
        LLM_SIM_INST::ArrayInst_t current_inst;
};


#endif
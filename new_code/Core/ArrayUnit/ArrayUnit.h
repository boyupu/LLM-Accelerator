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
        ArrayUnit(sc_module_name name, const int id);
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
        int get_overhead();
        const int id_;
        LLM_SIM_DRAM::ReqPtr_t packet_req(const LLM_SIM_INST::ArrayInst_t& curr_inst);
        ArrayOp<T>* array_op;
        LLM_SIM_DATA::Data_t<T> weight_buffer;
};


#endif

#include "ArrayUnit.h"

template <typename T>
ArrayUnit<T>::ArrayUnit(sc_module_name name) : sc_module(name) {
    array_op = new ArrayOp<T>();
    SC_THREAD(run);
    sensitive << clk.pos();
}

template <typename T>
void ArrayUnit<T>::run() {
    array_busy.write(false);
    array_out_busy.write(false);

    while (true) {
        wait(); // posedge clk

        if (inst_in.empty()) continue;

        // Read instruction
        LLM_SIM_INST::ArrayInstPtr_t inst_ptr;
        inst_in.nb_read(inst_ptr);
        current_inst = *inst_ptr;

        // Pull up busy signals on the same cycle
        array_busy.write(true);
        array_out_busy.write(true);

        // Send DRAM request (blocks if fifo is full)
        dram_req_out.write(packet_req(current_inst));

        // Receive weight data chunk by chunk
        const int total_elems = current_inst.row * current_inst.col;
        const int chunks = (total_elems + LLM_SIM_ARRAY::WEIGHT_BUF_BANDWIDTH - 1)
                           / LLM_SIM_ARRAY::WEIGHT_BUF_BANDWIDTH;

        weight_buffer.value.clear();
        weight_buffer.value.reserve(total_elems);

        const bool use_kv = (current_inst.mode == LLM_SIM_INST::ArrayInst_t::QK ||
                               current_inst.mode == LLM_SIM_INST::ArrayInst_t::SV);

        for (int r = 0; r < chunks; ++r) {
            if (use_kv) {
                while (kv_buf_in.num_available() == 0)
                    wait();
                LLM_SIM_DATA::DataPtr_t<T> chunk = kv_buf_in.read();
                weight_buffer.value.insert(weight_buffer.value.end(),
                                           chunk->value.begin(),
                                           chunk->value.end());
            } else {
                while (dram_data_in.num_available() == 0)
                    wait();
                LLM_SIM_DRAM::ReqPtr_t<T> req = dram_data_in.read();
                weight_buffer.value.insert(weight_buffer.value.end(),
                                           req->data.begin(),
                                           req->data.end());
            }
        }

        // Read current input from signal
        LLM_SIM_DATA::DataPtr_t<T> in_ptr = in_buf_in.read();

        // Execute array operation
        auto result = array_op->execute(inst_ptr, *in_ptr, weight_buffer);

        // Simulate output latency
        wait(LLM_SIM_ARRAY::WEIGHT_BUF_OVERHEAD);

        // Write result to output signal
        out_buf_out.write(std::make_shared<LLM_SIM_DATA::Data_t<T>>(std::move(result)));

        // Free weight buffer memory
        weight_buffer.value.clear();
        weight_buffer.value.shrink_to_fit();

        array_busy.write(false);
        array_out_busy.write(false);
    }
}

template <typename T>
LLM_SIM_DRAM::ReqPtr_t<T> ArrayUnit<T>::packet_req(const LLM_SIM_INST::ArrayInst_t& curr_inst) {
    auto req = std::make_shared<LLM_SIM_DRAM::Req_t<T>>(curr_inst.access_name);
    req->is_read = true;
    req->data.resize(curr_inst.row * curr_inst.col); // signals to DRAM the total elements to fetch
    return req;
}

template class ArrayUnit<float>;

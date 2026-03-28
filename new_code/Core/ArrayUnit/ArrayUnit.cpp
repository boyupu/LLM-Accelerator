#include "Core/ArrayUnit/ArrayUnit.h"

template <typename T>
ArrayUnit<T>::ArrayUnit(sc_module_name name, const int id) : sc_module(name), id_(id) {
    array_op = new ArrayOp<T>();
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
        // Send DRAM request (blocks if fifo is full)
        dram_req_out.write(packet_req(*inst_ptr));

        // Receive weight data chunk by chunk
        const int total_elems = inst_ptr->row * inst_ptr->col;
        const int chunks = (total_elems + LLM_SIM_ARRAY::WEIGHT_BUF_BANDWIDTH - 1)
                           / LLM_SIM_ARRAY::WEIGHT_BUF_BANDWIDTH;

        weight_buffer.value.clear();
        weight_buffer.value.reserve(total_elems);

        for (int r = 0; r < chunks; ++r) {
            while (weight_buf_in.num_available() == 0)
                wait();
            LLM_SIM_DATA::DataPtr_t<T> chunk = weight_buf_in.read();
            weight_buffer.value.insert(weight_buffer.value.end(),
                                       chunk->value.begin(),
                                       chunk->value.end());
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

        auto busy_off = *array_busy.read();
        busy_off.busy = false;
        array_busy.write(std::make_shared<LLM_SIM_BUSY::ArrayBusy_t>(busy_off));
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

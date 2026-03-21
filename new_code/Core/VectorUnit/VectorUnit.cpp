#include "VectorUnit.h"


template <typename T>
VectorUnit<T>::VectorUnit(sc_module_name name) : sc_module(name) {
    vector_op_ = new VectorOp<T>();
    SC_THREAD(run);
    sensitive << clk.pos();
}


template <typename T>
void VectorUnit<T>::run() {
    while(true) {
        wait(); // Wait for clock edge
        if (vector_inst_in.empty()) {
            continue; // No instruction, stay idle
        }
        // main operation
        LLM_SIM_INST::VectorInstPtr_t inst_ptr;
        if (vector_inst_in.nb_read(inst_ptr)) {
            vector_busy.write(true);
            // Read data directly from sc_in ports
            auto input_data_ = *input_buffer_in.read(); // Assuming Data_t has a member 'value' which is a std::vector<T>
            auto weight_data_ = *weight_buffer_in.read();
            auto output_data_ = *output_buffer_out.read(); // Read current output buffer value for in-place updates

            auto [vec_out, latency] = vector_op_->execute(*inst_ptr, input_data_.value, weight_data_.value, output_data_.value);
            wait(latency); // Simulate operation latency
            output_data_.value = vec_out; // Update output data
            output_buffer_out.write(std::make_shared<LLM_SIM_DATA::Data_t<T>>(output_data_)); // Write output data to sc_out port
            vector_busy.write(false);
        }
    }
}

template class VectorUnit<float>;
// template class VectorUnit<double>;
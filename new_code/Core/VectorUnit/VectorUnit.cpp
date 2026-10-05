#include "Core/VectorUnit/VectorUnit.h"


template <typename T>
VectorUnit<T>::VectorUnit(sc_module_name name, const int id) : sc_module(name), id_(id) {
    vector_op_ = new VectorOp<T>();
    SC_THREAD(run);
    sensitive << clk.pos();
}


template <typename T>
void VectorUnit<T>::run() {
    // Initialize busy signal so reads don't dereference nullptr
    vector_busy.write(std::make_shared<LLM_SIM_BUSY::VectorBusy_t>(id_));

    while(true) {
        wait(); // Wait for clock edge
        if (vector_inst_in.empty()) {
            continue; // No instruction, stay idle
        }
        // main operation
        LLM_SIM_INST::VectorInstPtr_t inst_ptr;
        if (vector_inst_in.nb_read(inst_ptr)) {
            auto busy = *vector_busy.read();
            busy.busy = true;
            vector_busy.write(std::make_shared<LLM_SIM_BUSY::VectorBusy_t>(busy));
            // Read data directly from sc_in ports
            auto input_data_ = *input_buffer_in.read(); // Assuming Data_t has a member 'value' which is a std::vector<T>
            auto weight_data_ = *weight_buffer_in.read();
            auto output_data_ = *output_buffer_out.read(); // Read current output buffer value for in-place updates
            if (inst_ptr->dim <= 0 || input_data_.value.size() < static_cast<size_t>(inst_ptr->dim))
                throw std::invalid_argument("VectorUnit: insufficient input data");
            if (output_data_.value.size() < static_cast<size_t>(inst_ptr->dim))
                output_data_.value.resize(inst_ptr->dim);

            auto [vec_out, latency] = vector_op_->execute(*inst_ptr, input_data_.value, weight_data_.value, output_data_.value);
            wait(latency); // Simulate operation latency
            output_data_.value = vec_out; // Update output data
            output_buffer_out.write(std::make_shared<LLM_SIM_DATA::Data_t<T>>(output_data_)); // Write output data to sc_out port
            busy.busy = false;
            vector_busy.write(std::make_shared<LLM_SIM_BUSY::VectorBusy_t>(busy)); // Clear busy signal after operation
        }
    }
}

template class VectorUnit<float>;
// template class VectorUnit<double>;

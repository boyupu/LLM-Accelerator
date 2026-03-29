#include "Core/MainCtrl/MainCtrl.h"


template<typename T>
MainCtrl<T>::MainCtrl(sc_module_name name, std::string inst_file_path) : sc_module(name), inst_file_path_(inst_file_path) {
    // Initialize port bundle and decoder
    port_bundle_ = new PortBundle();
    decoder_ = new Decoder();

    // Register ports in the bundle
    for (size_t i = 0; i < buf_inst_out.size(); ++i) {
        port_bundle_->addPort(InstType_t::ARRAY, &buf_inst_out[i], &buf_busy_in[i]);
    }
    for (size_t i = 0; i < vector_inst_out.size(); ++i) {
        port_bundle_->addPort(InstType_t::VECTOR, &vector_inst_out[i], &vector_busy_in[i]);
    }
    for (size_t i = 0; i < dma_inst_out.size(); ++i) {
        port_bundle_->addPort(InstType_t::DMA, &dma_inst_out[i], &dma_busy_in[i]);
    }
    for (size_t i = 0; i < noc_inst_out.size(); ++i) {
        port_bundle_->addPort(InstType_t::NOC, &noc_inst_out[i], nullptr); // assuming NoC has no busy signal for simplicity
    }
    for (size_t i = 0; i < dram_inst_out.size(); ++i) {
        port_bundle_->addPort(InstType_t::DRAM, &dram_inst_out[i], nullptr); // assuming DRAM has no busy signal for simplicity
    }

    SC_THREAD(run);
    sensitive << clk.pos();
}


template class MainCtrl<float>;
template class MainCtrl<int>;
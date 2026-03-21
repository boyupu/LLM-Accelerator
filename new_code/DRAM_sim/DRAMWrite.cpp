#include "DRAMWrite.h"

template <typename T>
DRAMWrite<T>::DRAMWrite(sc_module_name name) : sc_module(name) {
    dram_write_pri_ = new DRAMPri(LLM_SIM_DRAM::WRITE_RAM_POLICY);
    // initialize IO ports
    dram_write_ins.resize(LLM_SIM_DRAM::NUM_SRC);
    for(int i=0; i<LLM_SIM_DRAM::NUM_SRC; i++) {
        dram_write_ins[i].init("dram_write_in_" + std::to_string(i));
    }
    dram_write_out.init("dram_write_out");

    // main thread
    SC_THREAD(run);
    sensitive << clk.pos();
}


template <typename T>
void DRAMWrite<T>::run() {
    while(true) {
        wait();
        std::vector<bool> candidates;
        if(!dram_write_ins.empty())            
            candidates.push_back(true);
        else                                    
            candidates.push_back(false);
        int pri_id = dram_write_pri_->get_pri(candidates);
        auto req = dram_write_ins[pri_id].nb_read();
        uint64_t bus_latency = calculate_bus_latency(req.addr, req.len);
        wait(bus_latency);
        dram_write_out.nb_write(req.data);
    }
}

template <typename T>
uint64_t DRAMWrite<T>::calculate_bus_latency(const uint64_t addr, const int size) const {
    // calculate bus latency based on the address and size of the request
    // this is a simplified model, in real case the latency may depend on many factors such as the current state of the DRAM, the interleaving scheme, etc.
    uint64_t latency = 0;
    // calculate the number of bursts needed to transfer the data
    int burst_size = LLM_SIM_DRAM::DRAM_BUS_WIDTH / 8;
    int num_bursts = (size + burst_size - 1) / burst_size;
    latency = num_bursts * (LLM_SIM_DRAM::DRAM_DATA_RATE / 8) / burst_size; // in cycles
    return latency;
}


template class DRAMWrite<int>;
template class DRAMWrite<float>;
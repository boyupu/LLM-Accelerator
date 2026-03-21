#include "DMA.h"

template <typename T>
DMA<T>::DMA(sc_module_name name) : sc_module(name) {
    // check if the configuration is correct
    assert(LLM_SIM_DMA::buffer_size.size() == LLM_SIM_DMA::NUM_BUFFER && 
            LLM_SIM_DMA::buffer_name.size() == LLM_SIM_DMA::NUM_BUFFER && 
            LLM_SIM_DMA::buffer_io_type.size() == LLM_SIM_DMA::NUM_BUFFER);
    // initialize buffers
    int num_in_bufs = 0, num_out_bufs = 0;
    for (int i = 0; i < LLM_SIM_DMA::NUM_BUFFER; ++i) {
        // initialize each buffer with the specified size
        bufs[i] = std::vector<T>(LLM_SIM_DMA::buffer_size[i]);
        // check if this is a input buffer or output buffer and count them
        if(LLM_SIM_DMA::buffer_io_type[i] == LLM_SIM_DMA::BufferIO_t::IN) { // input buffer (output of a module)
            bufNum2IOIndex[i] = num_in_bufs; // map buffer index to IO index
            num_in_bufs++;
            IOIndex2BufNum_in.push_back(i); // map IO index to buffer index
        }
        else if(LLM_SIM_DMA::buffer_io_type[i] == LLM_SIM_DMA::BufferIO_t::OUT) { // output buffer (input of a module)
            bufNum2IOIndex[i] = num_out_bufs; // map buffer index to IO index
            num_out_bufs++;
            IOIndex2BufNum_out.push_back(i); // map IO index to buffer index
        }
    }
    in_bufs.init(num_in_bufs);
    out_bufs.init(num_out_bufs);
    bufs_busy.init(LLM_SIM_DMA::NUM_BUFFER);

    // sc_thread declarations
    SC_THREAD(run);
    sensitive << clk.pos();
}

/*****************************************************************/
/*
    Warning: This DMA module WONT HELP YOU HANDLE DATA HAZARD !!!
*/
/*****************************************************************/


template <typename T>
void DMA<T>::run() {
    // initialize busy signals
    dma_busy.write(false);
    for(int i=0;i<LLM_SIM_DMA::NUM_BUFFER;++i) {
        buf_busy[i].write(false);
    }
    // main loop
    while(true) {
        wait();
        // check every input buffer and read data if it's not empty (we can also read data in the execute function, but I think it's better to read data here and pass the data to the execute function, which is more close to the actual hardware implementation)
        for(int in_idx=0;in_idx<in_bufs.size();++in_idx) {
            if(!in_bufs[in_idx].empty()) {
                LLM_SIM_DATA::DataPtr_t data_ptr;
                in_bufs[in_idx].nb_read(data_ptr);
                // find the corresponding global buffer index and write data to the internal buffer
                int buf_idx = IOIndex2BufNum_in[in_idx];
                bufs[buf_idx] = data_ptr->value; // write data to the internal buffer
            }
        }
        
        // read instruction if inst. fifo is not emtpy right now
        DMAPtr_t inst;
        if(!inst_in.empty() && trans_data_map.size() < LLM_SIM_DMA::NUM_MAX_CHANNEL) { // if there is instruction and we have free channel to execute this instruction (we can also check the instruction type here and decide whether we need to check data hazard or not, but for simplicity, we just check the number of transportation data)
            inst_in.nb_read(inst);
            buf_busy[inst->src].write(true);
            buf_busy[inst->dst].write(true);
            if(trans_data_map.size() + 1 >= LLM_SIM_DMA::NUM_MAX_CHANNEL) {
                dma_busy.write(true);
            }
            else {
                dma_busy.write(false);
            }
            // insert new inst
            uint64_t latency = cal_lat(inst);
            for(int i=0;i<LLM_SIM_DMA::NUM_BUFFER;++i) {
                if(trans_data_map.find(i) == trans_data_map.end()) {
                    trans_data_map[i] = LLM_SIM_DMA::DMATrans_t(inst, latency);
                }
            }
        }
        // check if the latency in trans_map is arrived
        auto it = trans_data_map.begin();
        while(it != trans_data_map.end() && trans_data_map.size() > 0) {
            auto& trans = it->second;
            if(trans.curr_lat < trans.total_lat) {
                trans.curr_lat++;
                it++;
            }
            else {
                // move buffer and remove this transportation data
                move_buf(trans.inst_ptr);
                out_buf_track.insert(it->first, true); // mark the output buffer is written in this cycle
                out_bufs[bufNum2IOIndex[trans.inst_ptr->dst]].nb_write(bufs[trans.inst_ptr->dst]);
                it++;
            }
        }

        // check if the output buffers are read
        auto it = out_buf_track.begin();
        while(it != out_buf_track.end()) {
            if(it->second) {
                it->second = false;
                it++;
                continue;
            }
            else if(!out_bufs[bufNum2IOIndex[trans_data_map[it->first].inst_ptr->dst]].full()) { // if buffer is not full, 
            // turn the busy signals of src and dst, erase the tracking obj. in tracking DS
                DataPtr_t data_ptr = trans_data_map[it->first].inst_ptr;
                int channel_num = it->first;
                int src = data_ptr->stc, dst = data_ptr->dst;
                trans_data_map.erase(channel_num);
                buf_busy[src].write(false);
                buf_busy[dst].write(false);
                it = out_buf_track.erase(it);
            }
        }
    }
}


// moving buffer function
template <typename T>
void DMA<T>::move_buf(const LLM_SIM_INST::DMAInstPtr_t& inst_ptr) {
    for(int curr_len=0; curr_len<inst_ptr->index+inst_ptr->length; ++curr_len) {
        bufs[inst_ptr->dst][inst_ptr->index+curr_len] = bufs[inst_ptr->src][inst_ptr->index+curr_len];    
    }
    if(IOIndex2BufNum_out.find(inst_ptr->dst) != IOIndex2BufNum_out.end()) { // if the destination buffer is an output buffer, we need to write data to the output buffer
        int out_idx = IOIndex2BufNum_out[inst_ptr->dst];
        LLM_SIM_DATA::DataPtr_t<T> data_ptr = std::make_shared<LLM_SIM_DATA::Data_t<T>>(0, bufs[inst_ptr->dst]);
        out_bufs[out_idx].nb_write(data_ptr);
    }
}

template <typename T>
uint64_t DMA<T>::cal_lat(const LLM_SIM_INST::DMAInstPtr_t& inst_ptr) const{    
    uint64_t len = inst_ptr->length;
    auto read_latency = (len + LLM_SIM_DMA::RBW - 1) / LLM_SIM_DMA::RBW;
    auto write_latency = (len + LLM_SIM_DMA::WBW - 1) / LLM_SIM_DMA::WBW;
    auto max_latency= std::max(read_latency, write_latency);
    return (LLM_SIM_DMA::overhead + max_latency);
}

template class DMA<float>; // explicit instantiation for float type (FP32)
template class DMA<int>;   // explicit instantiation for int type (for testing or other purposes)
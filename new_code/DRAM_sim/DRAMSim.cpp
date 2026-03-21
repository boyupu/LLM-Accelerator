#include "DRAMSim.h"


template <typename T>
DRAMSim<T>::DRAMSim(sc_module_name name, const int num_src): sc_module(name), NUM_SRC_(num_src) {
    // initialize DRAM operation latency calculator
    dram_op_lat_ = new DRAMOpLat();
    // initialize DRAM priority arbiters
    dram_read_ = new DRAMRead<T>("DRAMRead");
    dram_write_ = new DRAMWrite<T>("DRAMWrite");
    // initialize IO ports
    dram_in.resize(NUM_SRC_);
    dram_out.resize(NUM_SRC_);
    for(int i=0; i<NUM_SRC_; i++) {
        dram_in[i].init("dram_in_" + std::to_string(i));
        dram_out[i].init("dram_out_" + std::to_string(i));
    }
    // submodules connection
    for(int i=0; i<NUM_SRC_; i++) {
        read_in_req_fifos_.push_back(fifo<LLM_SIM_DRAM::DRAMReq_t<T>>("read_in_req_fifo_" + std::to_string(i)));
        write_in_req_fifos_.push_back(fifo<LLM_SIM_DRAM::DRAMReq_t<T>>("write_in_req_fifo_" + std::to_string(i)));
        dram_read_->dram_read_ins[i](read_in_req_fifos_[i]);
        dram_write_->dram_write_ins[i](write_in_req_fifos_[i]);
    }
    dram_read_->dram_read_out(read_out_req_fifo_);
    dram_write_->dram_write_out(write_out_req_fifo_);

    // main threads
    SC_THREAD(run);
    sensitive << clk.pos();
}

template <typename T>
void DRAMSim<T>::run() {
    while(true) {
        wait();
        // check every src in ports
        for(size_t src_id=0; src_id < NUM_SRC_; src_id++) {
            if(!dram_in[src_id].empty()) {
                auto in_req = dram_in[src_id].nb_read();
                if(!in_req.is_read) { // go to write channel
                    write_in_req_fifos_[src_id].nb_write(in_req);
                }
                else {// access dram if it's read request
                    access_dram(in_req);
                }
            }
            checking_access();
            while(!fin_reqs_queue_.empty()) {
                auto fin_req = fin_reqs_queue_.front();
                fin_reqs_queue_.pop();
                if(fin_req.is_read) { // go to read channel
                    read_in_req_fifos_[src_id].nb_write(fin_req);
                } else { // if it's write, go to output port directly
                    dram_out[src_id].nb_write(fin_req);
                }
            }
        }
    }
}



// helper functions
template <typename T>
void DRAMSim<T>::access_dram(const LLM_SIM_DRAM::DRAMReq_t<T>& req) {
    // calculate DRAM operation latency based on the request information such as address, size, and type (read/write)
    uint64_t op_latency = dram_op_lat_->get_latency(req.addr, req.len, req.is_read);
    accessing_reqs_[req.tag] = req;
    req_issue_time_[req.tag] = op_latency;
}

template <typename T>
void DRAMSim<T>::checking_access() {
    // check the status of the accessing requests, if the request has been accessed for enough time, then send the request to the output port and remove it from the accessing_reqs_
    std::vector<uint64_t> completed_reqs;
    for(auto& [tag, remaining_time] : req_issue_time_) {
        if(remaining_time > 0) {
            req_issue_time_[tag]--;
        } else {
            completed_reqs.push_back(tag);
        }
    }
    for(auto& tag : completed_reqs) {
        auto req = accessing_reqs_[tag];
        // modify data in data_storage
        if(req.is_read) {
            req.data = dram_data_storage_[req.data_key]; // for read request, get the data from dram_data_storage_; for write request, the data has been stored in dram_data_storage_ when the request is issued
        } else {
            dram_data_storage_[req.data_key] = req.data; // for write request, store the data to dram_data_storage_ when the request is issued
        }
        
        fin_reqs_queue_.push(req);
        accessing_reqs_.erase(tag);
        req_issue_time_.erase(tag);
    }
}

template class DRAMSim<int>;
template class DRAMSim<float>;
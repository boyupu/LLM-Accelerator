#include "NoC_sim/NoC_sim.h"
#include <iomanip>


template <typename T>
NoCSim<T>::NoCSim(sc_module_name name) : sc_module(name) {
    // Initialize NoCLat and RouteAlgo with shared_ptr
    noc_lat = std::make_shared<NoCLat>();
    route_algo = std::make_shared<RouteAlgo>();

    // Initialize alloutq with proper dimensions [NODE_NUM][NUM_DIR]
    alloutq.clear();
    alloutq.resize(LLM_SIM_NOC::NODE_NUM);
    for(size_t i = 0; i < alloutq.size(); i++) {
        alloutq[i].resize(static_cast<size_t>(LLM_SIM_NOC::DIR::NUM_DIR));
    }

    in_ports.init(LLM_SIM_NOC::NODE_NUM);
    out_fifos.init(LLM_SIM_NOC::NODE_NUM);
    
    // Register the main process
    SC_THREAD(run);
    sensitive << clk.pos();
}

// main function
template <typename T>
void NoCSim<T>::run() {
    while(true) {
        wait();
        ++cycle_;
        check_alloutq(alloutq); // check if any packet finishes at this cycle and update states
        
        for(size_t src_num = 0; src_num < in_ports.size(); ++src_num) {
            if(!this->send_busy[src_num] && pending_packets.find(src_num) == pending_packets.end()) { // if not busy and has packet
                if(in_ports[src_num].num_available() == 0)
                    continue; // no packet to send
                    
                LLM_SIM_NOC::PacketPtr_t<T> pkt;
                in_ports[src_num].nb_read(pkt);
                pending_packets[src_num] = pkt; // store the packet in pending state
            }

            else if(!this->send_busy[src_num]) { // found but still not send yet
                bool any_dst_busy = false;
                for(size_t dst_idx = 0; dst_idx < pending_packets[src_num]->dst_ids.size(); ++dst_idx) {
                    int dst_id = pending_packets[src_num]->dst_ids[dst_idx];
                    if(this->recv_busy[dst_id]) {
                        any_dst_busy = true;
                        break;
                    }
                }
                if(any_dst_busy) continue; // wait until all destinations are free
                this->send_busy[src_num] = true; // mark src as busy
                for(size_t dst_idx = 0; dst_idx < pending_packets[src_num]->dst_ids.size(); ++dst_idx) {
                    this->recv_busy[pending_packets[src_num]->dst_ids[dst_idx]] = true; // mark all dst as busy
                }
                
                // get latency and path for all receiver
                auto [pathunion, allpath] = route_algo->get_path(src_num, pending_packets[src_num]->dst_ids);
                auto [lat, hop_vec] = noc_lat->get_latency(alloutq, *(pending_packets[src_num]), allpath, cycle_);

                const uint64_t hop_svc_time = hop_svc_cycle(pending_packets[src_num]->flit_size);
                insert_alloutq(alloutq, hop_vec, hop_svc_time); // insert the new hops into alloutq for future congestion tracking
                
                
                LLM_SIM_NOC::TransState_t trans_state;
                trans_state.src_id = src_num;
                trans_state.dst2time = lat;
                trans_states[src_num] = trans_state; // store the transaction state
            }
        }
        
        // Check all trans_states for completed transactions (outside the src loop)  
        for(auto& [src_id, trans_state] : trans_states) {
            for(auto it = trans_state.dst2time.begin(); it != trans_state.dst2time.end();) {
                if(it->second <= 0) {
                    if (out_fifos[it->first].nb_write(pending_packets[src_id])) {
                        this->recv_busy[it->first] = false;
                        it = trans_state.dst2time.erase(it);
                    } else {
                        ++it; // Keep the packet and reservation until delivery succeeds.
                    }
                } else {
                    it->second -= 1; // decrease the remaining time for each dst
                    ++it; // manually increment iterator
                }
            }
            
            // If all destinations for this source are completed, clean up the source state
            if(trans_state.dst2time.empty()) {
                this->send_busy[src_id] = false; // mark src as not busy
                pending_packets.erase(src_id); // clear the pending packet
            }
        }
        
        // Clean up empty trans_states entries
        for(auto it = trans_states.begin(); it != trans_states.end();) {
            if(it->second.dst2time.empty()) {
                it = trans_states.erase(it);
            } else {
                ++it;
            }
        }
    }
}


// helper functions
template <typename T>
void NoCSim<T>::check_alloutq(LLM_SIM_NOC::AllOutQ_t& alloutq) {
    for(size_t router_id = 0; router_id < alloutq.size(); ++router_id) {
        for(size_t dir = 0; dir < alloutq[router_id].size(); ++dir) {
            while(!alloutq[router_id][dir].empty() &&
                  alloutq[router_id][dir].front().ready_at + alloutq[router_id][dir].front().remaining <= cycle_) {
                alloutq[router_id][dir].pop();
            }
        }
    }
}

template <typename T>
void NoCSim<T>::insert_alloutq(LLM_SIM_NOC::AllOutQ_t& alloutq, const std::vector<LLM_SIM_NOC::UnionHop_t>& hop_vec, const uint64_t packet_remaining_time) {
    for(const auto& hop: hop_vec) {
        for(const auto& [dir, ready_at]: hop.dir_dist) {
            alloutq[hop.curr_id][static_cast<size_t>(dir)].push({ready_at, packet_remaining_time});
        }
    }
}

template <typename T>
uint64_t NoCSim<T>::hop_svc_cycle(const int& flit_size) const {
    const uint64_t L = std::max(1, flit_size);
    const uint64_t svc = LLM_SIM_NOC::FLIT_CYCLE + (L - 1) / LLM_SIM_NOC::LANES;
    return svc;
}


template class NoCSim<int>;
template class NoCSim<float>;
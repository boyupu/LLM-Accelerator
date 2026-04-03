#ifndef LLM_SIM_NOCLAT_H
#define LLM_SIM_NOCLAT_H

#include <iostream>
#include <vector>
#include <string>
#include <unordered_map>
#include <systemc.h>

#include "NoC_sim/noc_utils.h"

class NoCLat {
    public:
        NoCLat();
        // user APIs
        template <typename T>
        std::unordered_map<int, uint64_t> get_latency(const LLM_SIM_NOC::AllOutQ_t& alloutq, const LLM_SIM_NOC::Packet_t<T>& packet, const LLM_SIM_NOC::AllPath_t& allpath) const {
            std::unordered_map<int, uint64_t> latencies;
            const int src_id = packet.src_id;
            // check all unicast paths from the same source
            for(size_t dst_idx = 0; dst_idx < packet.dst_ids.size(); dst_idx++) {
                const int dst_id = packet.dst_ids[dst_idx];
                if(allpath.find(dst_id) == allpath.end()) continue;
                const auto& path = allpath.at(dst_id);
                uint64_t total_wait = 0;
                for(const auto& hop: path) { // congestion estimation
                    // Add boundary check for alloutq access
                    if(hop.curr_id >= 0 && static_cast<size_t>(hop.curr_id) < alloutq.size() && 
                       static_cast<int>(hop.dir) >= 0 && static_cast<size_t>(hop.dir) < alloutq[hop.curr_id].size()) {
                        uint64_t arrival = static_cast<uint64_t>(sc_time_stamp().to_double()) + LLM_SIM_NOC::FLIT_CYCLE;
                        auto finish = port_finish_time(alloutq[hop.curr_id][static_cast<size_t>(hop.dir)]);
                        auto wait = std::max(arrival, finish) - arrival;
                        total_wait += wait;
                    } else {
                        std::cerr << "[ERROR] Invalid alloutq access: hop.curr_id=" << hop.curr_id 
                                  << ", hop.dir=" << static_cast<int>(hop.dir) 
                                  << ", alloutq.size()=" << alloutq.size() << std::endl;
                    }
                }
                latencies[dst_id] = total_wait + physical_latency(src_id, dst_id);
            }
            return latencies;
        }
    private:
        // latency data structure
        // assitant methods
        uint64_t physical_latency(const int& src, const int& dst) const;
        uint64_t port_finish_time(const LLM_SIM_NOC::OutQ_t& queue) const;
        uint64_t hop_svc_cycle(const int& flit_size) const;
        // distance calculations
        inline uint64_t mandist(const int & src_id, const int & dst_id) const;
        // id to coord mapping functions
        inline std::pair<int, int> id2coor(const int& id) const;
};

#endif
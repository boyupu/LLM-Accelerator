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
        std::pair<std::unordered_map<int, uint64_t>, std::vector<LLM_SIM_NOC::UnionHop_t>>
        get_latency(const LLM_SIM_NOC::AllOutQ_t& alloutq, const LLM_SIM_NOC::Packet_t<T>& packet, const LLM_SIM_NOC::AllPath_t& allpath) const {
            std::unordered_map<int, uint64_t> latencies;
            std::unordered_map<int, LLM_SIM_NOC::UnionHop_t> hop_map;
            const uint64_t now = static_cast<uint64_t>(sc_time_stamp().to_double());
            // check all unicast paths from the same source
            for(size_t dst_idx = 0; dst_idx < packet.dst_ids.size(); dst_idx++) {
                const int dst_id = packet.dst_ids[dst_idx];
                if(allpath.find(dst_id) == allpath.end()) continue;
                const auto& path = allpath.at(dst_id);
                uint64_t current_arrival = now; // actual arrival time at current router node
                for(const auto& hop: path) { // congestion estimation with accumulated arrival
                    // Add boundary check for alloutq access
                    if(hop.curr_id >= 0 && static_cast<size_t>(hop.curr_id) < alloutq.size() && 
                       static_cast<int>(hop.dir) >= 0 && static_cast<size_t>(hop.dir) < alloutq[hop.curr_id].size()) {
                        auto port_finish = port_finish_time(alloutq[hop.curr_id][static_cast<size_t>(hop.dir)]);
                        uint64_t service_start = std::max(current_arrival, port_finish);
                        uint64_t departure = service_start + hop_svc_cycle(packet.flit_size);
                        uint64_t cumulative_lat = departure - now;
                        // Merge into hop_map: one UnionHop_t per router
                        if(hop_map.find(hop.curr_id) == hop_map.end()) {
                            hop_map[hop.curr_id].curr_id = hop.curr_id;
                        }
                        hop_map[hop.curr_id].dir_dist.emplace_back(hop.dir, cumulative_lat);
                        current_arrival = departure + LLM_SIM_NOC::FLIT_CYCLE; // link traversal to next router
                    } else {
                        std::cerr << "[ERROR] Invalid alloutq access: hop.curr_id=" << hop.curr_id 
                                  << ", hop.dir=" << static_cast<int>(hop.dir) 
                                  << ", alloutq.size()=" << alloutq.size() << std::endl;
                    }
                }
                latencies[dst_id] = current_arrival - now;
            }
            // Convert hop_map to vector
            std::vector<LLM_SIM_NOC::UnionHop_t> hop_vec;
            hop_vec.reserve(hop_map.size());
            for(auto& [id, uhop] : hop_map) {
                hop_vec.push_back(std::move(uhop));
            }
            return {latencies, hop_vec};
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
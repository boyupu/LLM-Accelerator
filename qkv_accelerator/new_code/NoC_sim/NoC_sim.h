#ifndef LLM_SIM_NOC_SIM_H
#define LLM_SIM_NOC_SIM_H

#include <iostream>
#include <utility>
#include <vector>
#include <algorithm>
#include <memory>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <queue>
#include <systemc.h>

// #include "Router.h"
#include "NoC_sim/noc_param.h"
#include "NoC_sim/noc_utils.h"
#include "NoC_sim/NoCLat.h"
#include "NoC_sim/RouteAlgo.h"
#include "utils/fifo.h"

/*
 * NoC Simulator for LLM workloads
 * Features:
 * - Adaptive routing with congestion awareness
 * - SystemC-based cycle-accurate simulation
 * - Configurable mesh topology
 * - Performance statistics collection
 * - Multiple routing algorithms (XY, Adaptive, Congestion-aware)
 */


template <typename T>
class NoCSim : public sc_module {
    public:
        SC_HAS_PROCESS(NoCSim);

        NoCSim(sc_module_name name);
        // Network-side completion only; callers must also check destination
        // Router/FIFO/DMA state after advancing the SystemC delta cycles.
        bool idle() const {
            if (!pending_packets.empty() || !trans_states.empty()) return false;
            for (size_t node = 0; node < in_ports.size(); ++node) {
                if (send_busy[node] || recv_busy[node] ||
                    in_ports[node].num_available() != 0) return false;
            }
            return true;
        }
        // IO ports
        sc_in_clk SC_NAMED(clk);
        sc_vector<sc_fifo_in<LLM_SIM_NOC::PacketPtr_t<T>>> in_ports;
        sc_vector<fifo_out<LLM_SIM_NOC::PacketPtr_t<T>>> out_fifos;
    
    private:
        uint64_t cycle_ = 0; // Count existing clock edges, independent of time resolution.
        std::shared_ptr<NoCLat> noc_lat;
        std::shared_ptr<RouteAlgo> route_algo;
        LLM_SIM_NOC::AllOutQ_t alloutq;
        // busy state
        bool send_busy[LLM_SIM_NOC::NODE_NUM] = {false};
        bool recv_busy[LLM_SIM_NOC::NODE_NUM] = {false};
        std::unordered_map<int, LLM_SIM_NOC::PacketPtr_t<T>> pending_packets;
        std::unordered_map<int, LLM_SIM_NOC::TransState_t> trans_states;
        // Buffers for each node
        void run();
        void check_alloutq(LLM_SIM_NOC::AllOutQ_t& alloutq);
        void insert_alloutq(LLM_SIM_NOC::AllOutQ_t& alloutq, const std::vector<LLM_SIM_NOC::UnionHop_t>& hop_vec, const uint64_t packet_remaining_time);
        // helper function
        uint64_t hop_svc_cycle(const int& flit_size) const;
};

#endif

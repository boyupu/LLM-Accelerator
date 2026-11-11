#ifndef LLM_SIM_NOC_UTILS_H
#define LLM_SIM_NOC_UTILS_H

#include <iostream>
#include <systemc.h>
#include <vector>
#include <queue>
#include <array>
#include <deque>
#include <memory>
#include <unordered_map>
#include <utility>
#include <unordered_set>
#include <unordered_map>
#include <algorithm>
#include "utils/bufferAddr.h"

namespace LLM_SIM_NOC {

    const int MESH_WIDTH = 8;
    const int FLIT_CYCLE = 3;
    const int LANES = 8;
    
    enum class DIR { // more direction may be added in the future
        E = 0, S = 1, W = 2, N = 3, NUM_DIR = 4, LOCAL = 5
    };
    

    struct Hop_t {
        int curr_id; // Sending router whose output port is reserved.
        LLM_SIM_NOC::DIR dir;
    };
    struct UnionHop_t {
        int curr_id; // Sending router whose output port is reserved.
        std::vector<std::pair<LLM_SIM_NOC::DIR, uint64_t>> dir_dist;
        // std::unordered_map<DIR, uint64_t> dir2dist;
    };
    
    // global states DS declaration
    struct OutEntry_t {
        uint64_t ready_at; // Absolute NoC cycle when reserved service starts.
        uint64_t remaining; // Fixed service duration in cycles, not a countdown.
    };

    // queue related types
    using OutQ_t = std::queue<OutEntry_t>;
    using AllOutQ_t = std::vector<std::vector<std::queue<OutEntry_t>>>; // [router_id][dir]
    // path related types
    using PathUnion_t = std::unordered_map<int, LLM_SIM_NOC::UnionHop_t>; // passed router_id to hops
    using Path_t = std::vector<LLM_SIM_NOC::Hop_t>; // unicast path
    using AllPath_t = std::unordered_map<int, LLM_SIM_NOC::Path_t>; // dst_id to path_t
    
    // Packet structures
    enum class CastType {
        UNICAST,
        MULTICAST
    };

    template<typename T>
    struct Payload_t {
        Payload_t() {};
        std::vector<T> data;
        LLM_SIM_BUF::BaseAddrPtr_t dst_addr_ptr;
    };
    
    template <typename T>
    struct Packet_t {
        Packet_t() {};
        Payload_t<T> payload;
        int src_id;
        std::vector<int> dst_ids; // dst core ids
        int flit_size;
        CastType cast_type;
    };

    template <typename T>
    using PacketPtr_t = std::shared_ptr<Packet_t<T>>;

    struct TransState_t {
        int src_id;
        std::unordered_map<int, uint64_t> dst2time; // dst_id to hops left
    };
    
}

#endif
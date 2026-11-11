#include "NoCLat.h"

NoCLat::NoCLat() {}

// assistant methods
uint64_t NoCLat::physical_latency(const int& src, const int& dst) const {
    // Assume each hop takes 2 cycles and each flit takes 1 cycle to process
    return LLM_SIM_NOC::FLIT_CYCLE * mandist(src, dst);

}

uint64_t NoCLat::hop_svc_cycle(const int& flit_size) const {
    const uint64_t L = std::max(1, flit_size);
    const uint64_t svc = LLM_SIM_NOC::FLIT_CYCLE + (L - 1) / LLM_SIM_NOC::LANES;
    return svc;
}


uint64_t NoCLat::port_finish_time(const LLM_SIM_NOC::OutQ_t& queue, uint64_t now_cycle) const {
    uint64_t finish = now_cycle;
    auto entries = queue;
    while (!entries.empty()) {
        const auto& entry = entries.front();
        finish = std::max(finish, entry.ready_at + entry.remaining);
        entries.pop();
    }
    return finish;
}

// dist calculations
inline uint64_t NoCLat::mandist(const int& src_id, const int& dst_id) const {
    std::pair<int, int> src_coor = id2coor(src_id);
    std::pair<int, int> dst_coor = id2coor(dst_id);
    return abs(src_coor.first - dst_coor.first) + abs(src_coor.second - dst_coor.second);
}

inline std::pair<int, int> NoCLat::id2coor(const int& id) const {
    int x = id % LLM_SIM_NOC::MESH_WIDTH;
    int y = id / LLM_SIM_NOC::MESH_WIDTH;
    return {x, y};
}
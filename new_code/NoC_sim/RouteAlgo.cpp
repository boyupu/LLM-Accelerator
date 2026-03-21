#include "RouteAlgo.h"

RouteAlgo::RouteAlgo() : route_name_("XY") {} // default to XY routing
RouteAlgo::RouteAlgo(std::string route_name) : route_name_(route_name) {}

// user APIs
std::pair<LLM_SIM_NOC::PathUnion_t, LLM_SIM_NOC::AllPath_t> RouteAlgo::get_path(const int& src_id, const int& dst_id) { // for unicast
    if(route_name_ == "XY") {
        return xy_route(src_id, {dst_id});
    }
    else {
        return xy_route(src_id, {dst_id}); // default to XY routing
    }
}
std::pair<LLM_SIM_NOC::PathUnion_t, LLM_SIM_NOC::AllPath_t> RouteAlgo::get_path(const int& src_id, const std::vector<int>& dst_ids) { // for multicast
    if(route_name_ == "XY") {
        return xy_route(src_id, dst_ids);
    }
    else {
        return xy_route(src_id, dst_ids); // default to XY routing
    }
}

// routing algorithms
std::pair<LLM_SIM_NOC::PathUnion_t, LLM_SIM_NOC::AllPath_t> RouteAlgo::xy_route(const int& src_id, const std::vector<int>& dst_ids) {
    LLM_SIM_NOC::PathUnion_t paths;
    LLM_SIM_NOC::AllPath_t all_unicast_paths;
    for(size_t dst_idx = 0; dst_idx < dst_ids.size(); dst_idx++) {
        const int dst_id = dst_ids[dst_idx];
        // unicast xy routing
        LLM_SIM_NOC::Path_t unicast_path;
        auto src_coor = id2coord(src_id);
        auto dst_coor = id2coord(dst_id);
        int curr_id = src_id;
        
        while(src_coor.first != dst_coor.first) {
            if(src_coor.first < dst_coor.first) {
                // move east
                src_coor.first += 1;
                curr_id = coord2id(src_coor);
                unicast_path.push_back({curr_id, LLM_SIM_NOC::DIR::E});
            }
            else {
                // move west
                src_coor.first -= 1;
                curr_id = coord2id(src_coor);
                unicast_path.push_back({curr_id, LLM_SIM_NOC::DIR::W});
            }
        }
        while(src_coor.second != dst_coor.second) {
            if(src_coor.second < dst_coor.second) {
                // move south
                src_coor.second += 1;
                curr_id = coord2id(src_coor);
                unicast_path.push_back({curr_id, LLM_SIM_NOC::DIR::S});
            }
            else {
                // move north
                src_coor.second -= 1;
                curr_id = coord2id(src_coor);
                unicast_path.push_back({curr_id, LLM_SIM_NOC::DIR::N});
            }
        }
        if(all_unicast_paths.find(dst_id) == all_unicast_paths.end()) {
            all_unicast_paths[dst_id] = unicast_path;
        }
        path_union(paths, unicast_path);
    } 

    return {paths, all_unicast_paths};
}


void RouteAlgo::path_union(LLM_SIM_NOC::PathUnion_t& paths, const LLM_SIM_NOC::Path_t& unicast_path) const {
    // check if the path is in the paths
        for(size_t hop_idx = 0; hop_idx < unicast_path.size(); hop_idx++) {
            int route_id = unicast_path[hop_idx].curr_id;
            LLM_SIM_NOC::DIR dir = unicast_path[hop_idx].dir;

            if(paths.find(route_id) != paths.end()) { // the router id is already recorded
                auto dir_dist = paths[route_id].dir_dist;
                bool dir_found = false;
                for(size_t dd_idx = 0; dd_idx < dir_dist.size(); dd_idx++) {
                    if(dir_dist[dd_idx].first == dir) { // the direction is already recorded
                        if(dir_dist[dd_idx].second > hop_idx + 1)
                            dir_dist[dd_idx].second = (hop_idx + 1);
                        paths[route_id].dir_dist = dir_dist;
                        dir_found = true;
                        break;
                    }
                }
                if(!dir_found)
                    paths[route_id].dir_dist.push_back({dir, (hop_idx + 1)});
            }
            else { // The router is not recorded yet
                std::vector<std::pair<LLM_SIM_NOC::DIR, uint64_t>> dir_dist;
                dir_dist.push_back({dir, (hop_idx + 1)});
                LLM_SIM_NOC::UnionHop_t path;
                path.curr_id = route_id;
                path.dir_dist = dir_dist;
                paths[route_id] = path;
            }
        }
}


// helper methods
inline std::pair<int, int> RouteAlgo::id2coord(const int& id) const {
    int x = id % LLM_SIM_NOC::MESH_WIDTH;
    int y = id / LLM_SIM_NOC::MESH_WIDTH;
    return {x, y};
}
inline int RouteAlgo::coord2id(const std::pair<int, int>& coord) const {
    return coord.second * LLM_SIM_NOC::MESH_WIDTH + coord.first;
}
#ifndef LLM_SIM_ROUTER_ROUTEALGO_H
#define LLM_SIM_ROUTER_ROUTEALGO_H

#include <iostream>
#include <vector>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "NoC_sim/noc_utils.h"

class RouteAlgo {

    public:
        RouteAlgo(); // default to xy routing
        RouteAlgo(std::string route_name);
        // user APIs
        std::pair<LLM_SIM_NOC::PathUnion_t, LLM_SIM_NOC::AllPath_t> get_path(const int& src_id, const int& dst_id); // for unicast
        std::pair<LLM_SIM_NOC::PathUnion_t, LLM_SIM_NOC::AllPath_t> get_path(const int& src_id, const std::vector<int>& dst_ids); // for multicast

    private:
        const std::string route_name_;
        // routing algorithm
        std::pair<LLM_SIM_NOC::PathUnion_t, LLM_SIM_NOC::AllPath_t> xy_route(const int& src_id, const std::vector<int>& dst_ids);
        void path_union(LLM_SIM_NOC::PathUnion_t& paths, const LLM_SIM_NOC::Path_t& unicast_path) const;
        // helper methods
        inline std::pair<int, int> id2coord(const int& id) const;
        inline int coord2id(const std::pair<int, int>& coord) const;
};

#endif
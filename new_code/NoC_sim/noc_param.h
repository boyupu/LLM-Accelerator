#ifndef LLM_SIM_NOC_PARAM_H
#define LLM_SIM_NOC_PARAM_H

#include "systemc.h"

namespace LLM_SIM_NOC {
    constexpr int NODE_NUM = 64;      // Total number of nodes (8x8 mesh)
    constexpr int NOC_WIDTH = 8;      // Network width (X dimension)
    constexpr int NOC_HEIGHT = 8;     // Network height (Y dimension)
    constexpr int NOC_LANES = 8;      // Data lanes per link
    constexpr int BUFFER_DEPTH = 4;   // Router buffer depth
    constexpr int PACKET_SIZE = 32;   // Default packet size in flits
    constexpr int MAX_HOPS = 14;      // Maximum hops in 8x8 mesh
    
    // Congestion thresholds
    constexpr double CONGESTION_THRESHOLD_LOW = 0.3;
    constexpr double CONGESTION_THRESHOLD_HIGH = 0.7;
    
    // Timing parameters
    constexpr int ROUTER_DELAY = 1;   // Cycles per router hop
    constexpr int LINK_DELAY = 1;     // Cycles per link traversal
}

#endif
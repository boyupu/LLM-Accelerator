#include "Router.h"
#include "congest_model/CongestionModel.h"
#include <climits>

namespace LLM_SIM_NOC {

template <typename T>
std::pair<int, int> Router<T>::id2coord(int id) {
    return std::make_pair(id % NOC_WIDTH, id / NOC_WIDTH);
}

template <typename T>
int Router<T>::coord2id(std::pair<int, int> coord) {
    return coord.second * NOC_WIDTH + coord.first;
}

template <typename T>
int Router<T>::calculate_manhattan_distance(std::pair<int, int> src, std::pair<int, int> dst) {
    return std::abs(src.first - dst.first) + std::abs(src.second - dst.second);
}

template <typename T>
bool Router<T>::is_valid_direction(DIR dir, std::pair<int, int> target) {
    std::pair<int, int> next_coord = coord_;
    
    switch (dir) {
        case E: next_coord.first++; break;
        case W: next_coord.first--; break;
        case S: next_coord.second++; break;
        case N: next_coord.second--; break;
        case LOCAL: return target == coord_;
    }
    
    return next_coord.first >= 0 && next_coord.first < NOC_WIDTH &&
           next_coord.second >= 0 && next_coord.second < NOC_HEIGHT;
}

template <typename T>
DIR Router<T>::get_minimal_direction(std::pair<int, int> src, std::pair<int, int> dst) {
    if (dst.first > src.first && src.first < NOC_WIDTH - 1) return E;
    if (dst.first < src.first && src.first > 0) return W;
    if (dst.second > src.second && src.second < NOC_HEIGHT - 1) return S;
    if (dst.second < src.second && src.second > 0) return N;
    return LOCAL;
}

template <typename T>
DIR Router<T>::xy_routing(const Packet& packet) {
    std::pair<int, int> dst_coord = id2coord(packet.dst_id);
    
    // XY routing: route in X dimension first, then Y dimension
    if (dst_coord.first != coord_.first) {
        if (dst_coord.first > coord_.first) return E;
        else return W;
    } else if (dst_coord.second != coord_.second) {
        if (dst_coord.second > coord_.second) return S;
        else return N;
    }
    
    return LOCAL;
}

template <typename T>
DIR Router<T>::adaptive_routing(const Packet& packet) {
    std::pair<int, int> dst_coord = id2coord(packet.dst_id);
    
    if (dst_coord == coord_) return LOCAL;
    
    std::vector<DIR> possible_dirs;
    
    // Add all productive directions
    if (dst_coord.first > coord_.first && coord_.first < NOC_WIDTH - 1) {
        possible_dirs.push_back(E);
    }
    if (dst_coord.first < coord_.first && coord_.first > 0) {
        possible_dirs.push_back(W);
    }
    if (dst_coord.second > coord_.second && coord_.second < NOC_HEIGHT - 1) {
        possible_dirs.push_back(S);
    }
    if (dst_coord.second < coord_.second && coord_.second > 0) {
        possible_dirs.push_back(N);
    }
    
    if (possible_dirs.empty()) return LOCAL;
    
    // Choose the direction with lowest congestion
    DIR best_dir = possible_dirs[0];
    double min_congestion = 1.0;
    
    if (congestion_model_) {
        for (DIR dir : possible_dirs) {
            double congestion = congestion_model_->get_link_congestion(node_id_, dir);
            if (congestion < min_congestion) {
                min_congestion = congestion;
                best_dir = dir;
            }
        }
    }
    
    return best_dir;
}

template <typename T>
DIR Router<T>::congestion_aware_routing(const Packet& packet) {
    std::pair<int, int> dst_coord = id2coord(packet.dst_id);
    
    if (dst_coord == coord_) return LOCAL;
    
    // Get available (non-congested) directions from congestion model
    if (congestion_model_) {
        std::vector<DIR> available_dirs = congestion_model_->get_available_directions(node_id_, dst_coord);
        
        if (!available_dirs.empty()) {
            // Among available directions, choose the one that minimizes Manhattan distance
            DIR best_dir = available_dirs[0];
            int min_distance = INT_MAX;
            
            for (DIR dir : available_dirs) {
                std::pair<int, int> next_coord = coord_;
                switch (dir) {
                    case E: next_coord.first++; break;
                    case W: next_coord.first--; break;
                    case S: next_coord.second++; break;
                    case N: next_coord.second--; break;
                    case LOCAL: break;
                }
                
                int distance = calculate_manhattan_distance(next_coord, dst_coord);
                if (distance < min_distance) {
                    min_distance = distance;
                    best_dir = dir;
                }
            }
            
            return best_dir;
        }
    }
    
    // Fall back to adaptive routing if congestion model unavailable
    return adaptive_routing(packet);
}

template <typename T>
void Router<T>::route_packets() {
    if (reset.read()) {
        // Clear all buffers on reset
        for (int i = 0; i < 5; ++i) {
            input_buffers_[i].clear();
            output_buffers_[i].clear();
        }
        return;
    }
    
    // Read packets from input ports first
    for (int dir = 0; dir < 5; ++dir) {
        if (input_ports[dir] != nullptr) {
            Packet packet;
            while (input_ports[dir]->nb_read(packet)) {
                if (input_buffers_[dir].size() < BUFFER_DEPTH) {
                    input_buffers_[dir].push_back(packet);
                } else {
                    stats.packets_dropped++;
                    break; // Buffer full
                }
            }
        }
    }
    
    // Process packets in input buffers
    for (int dir = 0; dir < 5; ++dir) {
        if (!input_buffers_[dir].empty()) {
            Packet packet = input_buffers_[dir].front();
            input_buffers_[dir].erase(input_buffers_[dir].begin());
            
            // Determine output direction based on routing algorithm
            DIR output_dir;
            switch (packet.type) {
                case DATA:
                    output_dir = congestion_aware_routing(packet);
                    break;
                case CONTROL:
                    output_dir = xy_routing(packet);
                    break;
                case ACK:
                    output_dir = xy_routing(packet);
                    break;
                default:
                    output_dir = xy_routing(packet);
            }
            
            // Update packet statistics
            packet.hop_count++;
            
            // Try to place packet in output buffer
            if (output_buffers_[output_dir].size() < BUFFER_DEPTH) {
                output_buffers_[output_dir].push_back(packet);
                stats.packets_received++;
            } else {
                // Drop packet if buffer is full
                stats.packets_dropped++;
            }
        }
    }
}

template <typename T>
void Router<T>::switch_arbitration() {
    if (reset.read()) return;
    
    // Round-robin arbitration among output buffers
    update_arbitration_priority();
    
    for (int i = 0; i < 5; ++i) {
        int dir = arbitration_priority_[i];
        if (!output_buffers_[dir].empty() && output_ports[dir] != nullptr) {
            if (output_ports[dir]->nb_write(output_buffers_[dir].front())) {
                output_buffers_[dir].erase(output_buffers_[dir].begin());
                stats.packets_sent++;
                
                // Update congestion model
                if (congestion_model_) {
                    congestion_model_->update_link_utilization(node_id_, static_cast<DIR>(dir), true);
                }
            }
        }
    }
}

template <typename T>
void Router<T>::update_arbitration_priority() {
    // Simple round-robin priority update
    static int priority_base = 0;
    for (int i = 0; i < 5; ++i) {
        arbitration_priority_[i] = (priority_base + i) % 5;
    }
    priority_base = (priority_base + 1) % 5;
}

template <typename T>
void Router<T>::update_statistics() {
    // Update buffer occupancy statistics
    for (int i = 0; i < 5; ++i) {
        stats.buffer_occupancy[i] = input_buffers_[i].size() + output_buffers_[i].size();
    }
}

template <typename T>
bool Router<T>::inject_packet(const Packet& packet) {
    if (input_buffers_[LOCAL].size() < BUFFER_DEPTH) {
        input_buffers_[LOCAL].push_back(packet);
        return true;
    }
    return false;
}

template <typename T>
bool Router<T>::can_accept_packet(DIR from_dir) {
    return input_buffers_[from_dir].size() < BUFFER_DEPTH;
}

template <typename T>
void Router<T>::set_congestion_model(CongestionModel* model) {
    congestion_model_ = model;
}

// Template instantiation
template class Router<int>;
template class Router<float>;
template class Router<double>;

} // namespace LLM_SIM_NOC
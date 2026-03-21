#include "DRAMPri.h"

DRAMPri::DRAMPri(const std::string& name): prior_name_(name), prioty_({}) {}
DRAMPri::DRAMPri(const std::string& name, const std::vector<int>& prioty): prior_name_(name), prioty_(prioty) {
    // check for priorty values
    const int size = prioty_.size();
    for(int pri : prioty_) {
        if(pri < 0 || pri > size-1) {
            std::cerr << "Invalid priority value: " << pri << ". Priority values should be non-negative and within the range of candidates." << std::endl;
            exit(1);
        }
    }
}


int DRAMPri::get_pri(const std::vector<bool>& candidates) {
    if(prior_name_ == "fix") {
        return fix_priority(candidates);
    } else if(prior_name_ == "round_robin") {
        return round_robin(candidates);
    } else if(prior_name_ == "random") {
        return random_priority(candidates);
    }
    else { // default to random
        return round_robin(candidates);
    }
}

int DRAMPri::fix_priority(const std::vector<bool>& candidates) const {
    for(int pri : prioty_) { // we assume prioty_ is initialized correctly
        if(candidates[pri]) {
            return pri;
        }
    }
    return -1; // no candidate found
}
int DRAMPri::round_robin(const std::vector<bool>& candidates) {
    int num_candidates = candidates.size();
    if(num_candidates == 0) return -1; // no candidate
    last_pri_ = (last_pri_ + 1) % num_candidates;
    return candidates[last_pri_];
}

int DRAMPri::random_priority(const std::vector<bool>& candidates) const {
    if(candidates.empty()) return -1; // no candidate
    int rand_index = rand() % candidates.size();
    return candidates[rand_index];
}
#include "Core/MainCtrl/PortBundle.h"

void PortBundle::addPort(InstType_t type,
                         buffer_out<LLM_SIM_INST::BaseInstPtr_t>* inst_out,
                         sc_in<LLM_SIM_BUSY::BaseBusyPtr_t>*      busy_ptr_out) {
    size_t local_idx = ports_[type].size();
    ports_[type].push_back(PortPair_t{inst_out, busy_ptr_out, nullptr});
    flat_index_.push_back({type, local_idx});
}

PortPair_t& PortBundle::operator()(InstType_t type, size_t index) {
    auto it = ports_.find(type);
    if (it == ports_.end() || index >= it->second.size()) {
        throw std::out_of_range("PortBundle: invalid type or index");
    }
    return it->second[index];
}

const PortPair_t& PortBundle::operator()(InstType_t type, size_t index) const {
    auto it = ports_.find(type);
    if (it == ports_.end() || index >= it->second.size()) {
        throw std::out_of_range("PortBundle: invalid type or index");
    }
    return it->second[index];
}

PortPair_t& PortBundle::operator[](size_t flat_idx) {
    if (flat_idx >= flat_index_.size()) {
        throw std::out_of_range("PortBundle: flat index out of range");
    }
    auto [type, local_idx] = flat_index_[flat_idx];
    return ports_.at(type)[local_idx];
}

const PortPair_t& PortBundle::operator[](size_t flat_idx) const {
    if (flat_idx >= flat_index_.size()) {
        throw std::out_of_range("PortBundle: flat index out of range");
    }
    auto [type, local_idx] = flat_index_[flat_idx];
    return ports_.at(type)[local_idx];
}

size_t PortBundle::size() const {
    return flat_index_.size();
}

void PortBundle::syncLocalBusy() {
    for (size_t i = 0; i < flat_index_.size(); ++i) {
        auto [type, local_idx] = flat_index_[i];
        PortPair_t& pair = ports_.at(type)[local_idx];

        if (pair.inst_out->full()) {
            // An instruction is still pending in inst_out: keep the predicted
            // local_busy unchanged.  The full BaseBusyPtr_t state (e.g.
            // DMABusy_t::buf_busy_map) must survive until the module accepts
            // the instruction and its actual busy signal catches up.
            continue;
        }

        // inst_out is empty: the module accepted the last instruction (or no
        // instruction was ever sent).  Refresh local_busy from the actual signal
        // using clone() to guarantee the stored copy is a fully independent
        // object — never an alias of what busy_ptr_out->read() returns.
        if (pair.busy_ptr_out) {
            const LLM_SIM_BUSY::BaseBusyPtr_t actual = pair.busy_ptr_out->read();
            if (actual) {
                pair.local_busy = actual->clone();
                // Post-condition invariant:
                //   pair.local_busy.get() != pair.busy_ptr_out->read().get()
                // i.e. the two objects are distinct, so in-place mutations by the
                // module (e.g. busy_ptr->busy = true) cannot corrupt local_busy.
            }
        }
    }
}

size_t PortBundle::count(InstType_t type) const {
    auto it = ports_.find(type);
    return (it != ports_.end()) ? it->second.size() : 0;
}

bool PortBundle::hasType(InstType_t type) const {
    return ports_.find(type) != ports_.end();
}

std::vector<PortPair_t>& PortBundle::getPorts(InstType_t type) {
    auto it = ports_.find(type);
    if (it == ports_.end()) {
        throw std::out_of_range("PortBundle: type not found");
    }
    return it->second;
}

const std::vector<PortPair_t>& PortBundle::getPorts(InstType_t type) const {
    auto it = ports_.find(type);
    if (it == ports_.end()) {
        throw std::out_of_range("PortBundle: type not found");
    }
    return it->second;
}

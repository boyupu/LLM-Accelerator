#include "PortBundle.h"

void PortBundle::addPort(InstType_t type, buffer_out<BaseInstPtr_t>* inst_out, sc_out<bool>* busy) {
    ports_[type].push_back(PortPair_t{inst_out, busy});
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
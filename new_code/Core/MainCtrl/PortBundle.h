#ifndef LLM_SIM_PORTBUNDLE_H
#define LLM_SIM_PORTBUNDLE_H

#include "BaseInst.h"
#include "buffer.h"
#include "fifo.h"
#include <map>
#include <vector>
#include <stdexcept>
#include <string>

using namespace LLM_SIM_INST;

// A single IO port pair: instruction input + busy output
struct PortPair_t {
    buffer_out<BaseInstPtr_t>* inst_out;
    sc_out<bool>*             busy;
};

// PortBundle: manages port pairs indexed by InstType_t and per-type index.
// Usage:
//   bundle.addPort(InstType_t::ARRAY, &array0_inst_out, &array0_busy);
//   bundle.addPort(InstType_t::ARRAY, &array1_inst_out, &array1_busy);
//   auto& pair = bundle(InstType_t::ARRAY, 0);  // access first ARRAY port
//   pair.inst_out->nb_write(...);
class PortBundle {
public:
    // Register a port pair under a given InstType_t
    void addPort(InstType_t type, buffer_out<BaseInstPtr_t>* inst_in, sc_out<bool>* busy);

    // Access a port pair by type and index (mutable)
    PortPair_t&       operator()(InstType_t type, size_t index);
    // Access a port pair by type and index (const)
    const PortPair_t& operator()(InstType_t type, size_t index) const;

    // Number of registered port pairs for a given type
    size_t count(InstType_t type) const;

    // Whether any port pairs are registered for a given type
    bool hasType(InstType_t type) const;

    // Get all port pairs for a given type
    std::vector<PortPair_t>&       getPorts(InstType_t type);
    const std::vector<PortPair_t>& getPorts(InstType_t type) const;

private:
    std::map<InstType_t, std::vector<PortPair_t>> ports_;
};

#endif
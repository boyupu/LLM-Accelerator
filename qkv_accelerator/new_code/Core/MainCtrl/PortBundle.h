#ifndef LLM_SIM_PORTBUNDLE_H
#define LLM_SIM_PORTBUNDLE_H

#include <map>
#include <utility>
#include <vector>
#include <stdexcept>
#include <string>

#include "utils/BaseInst.h"
#include "utils/buffer.h"
#include "utils/fifo.h"
#include "utils/busyState.h"

using namespace LLM_SIM_INST;

// A single IO port pair: instruction output + busy state input + local busy prediction.
//
// local_busy holds the scheduler's *predicted* busy state for this port.
// It is an independent deep clone — never the same object as whatever
// busy_ptr_out->read() returns — so in-place mutations made by the connected
// module cannot corrupt the prediction.  Use BaseBusyPtr_t (not bool) because
// some busy checks are per-address (e.g. DMABusy_t::isBusy(addr_ptr)), and the
// full state (including buf_busy_map) must survive across delta cycles.
struct PortPair_t {
    buffer_out<LLM_SIM_INST::BaseInstPtr_t>* inst_out;     // write instructions to the connected module
    sc_in<LLM_SIM_BUSY::BaseBusyPtr_t>*     busy_ptr_out;  // read busy state reported by the connected module
    LLM_SIM_BUSY::BaseBusyPtr_t              local_busy;   // predicted busy state used for same-cycle scheduling
};

// PortBundle: manages port pairs indexed by InstType_t and per-type index,
// and also by a flat (global) index across all registered types.
//
// Usage:
//   bundle.addPort(InstType_t::ARRAY, &array0_inst_out, &array0_busy_in);
//   bundle.addPort(InstType_t::ARRAY, &array1_inst_out, &array1_busy_in);
//   auto& pair = bundle(InstType_t::ARRAY, 0);  // access first ARRAY port by type+index
//   auto& pair = bundle[0];                     // access first registered port by flat index
//
// Scheduling flow per cycle:
//   1. syncLocalBusy()              — refresh predictions from actual signals
//   2. query pair.local_busy        — check whether assigning an inst is safe
//   3. assign inst, update pair.local_busy via clone() + mutation
class PortBundle {
public:
    // Register a port pair under a given InstType_t.
    // local_busy is initialised to nullptr; call syncLocalBusy() before the first
    // scheduling decision to populate it.
    void addPort(InstType_t type,
                 buffer_out<LLM_SIM_INST::BaseInstPtr_t>* inst_out,
                 sc_in<LLM_SIM_BUSY::BaseBusyPtr_t>*      busy_ptr_out);

    // Access a port pair by type + per-type index (mutable / const)
    PortPair_t&       operator()(InstType_t type, size_t index);
    const PortPair_t& operator()(InstType_t type, size_t index) const;

    // Access a port pair by flat (global) registration index (mutable / const)
    PortPair_t&       operator[](size_t flat_idx);
    const PortPair_t& operator[](size_t flat_idx) const;

    // Total number of registered port pairs across all types
    size_t size() const;

    // Sync local_busy from the actual signal for every port whose inst_out is empty.
    // Uses clone() so local_busy is always an independent copy — never an alias of
    // the object held inside busy_ptr_out.
    // For ports whose inst_out is full the predicted state is left unchanged;
    // the full BaseBusyPtr_t state (e.g. DMABusy_t::buf_busy_map) therefore survives
    // the delta cycle in which the module consumes the instruction.
    void syncLocalBusy();

    // Number of registered port pairs for a given type
    size_t count(InstType_t type) const;

    // Whether any port pairs are registered for a given type
    bool hasType(InstType_t type) const;

    // Get all port pairs for a given type
    std::vector<PortPair_t>&       getPorts(InstType_t type);
    const std::vector<PortPair_t>& getPorts(InstType_t type) const;

private:
    std::map<InstType_t, std::vector<PortPair_t>> ports_;
    // flat_index_[i] == {type, local_idx}: maps global registration order to (type, per-type index)
    std::vector<std::pair<InstType_t, size_t>>    flat_index_;
};

#endif

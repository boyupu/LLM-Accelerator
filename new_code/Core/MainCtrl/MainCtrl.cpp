#include "Core/MainCtrl/MainCtrl.h"

// ─────────────────────────────────────────────────────────────────────────────
// Constructor
// ─────────────────────────────────────────────────────────────────────────────
MainCtrl::MainCtrl(sc_module_name name, std::string inst_file_path)
    : sc_module(name),
      inst_file_path_(std::move(inst_file_path))
{
    using namespace LLM_SIM_MAINCTRL;

    // Initialise sc_vector ports with the sizes from main_ctrl_params.h.
    array_inst_out.init(NUM_ARRAY_UNITS);   array_busy_in.init(NUM_ARRAY_UNITS);
    vector_inst_out.init(NUM_VECTOR_UNITS); vector_busy_in.init(NUM_VECTOR_UNITS);
    dma_inst_out.init(NUM_DMA_UNITS);       dma_busy_in.init(NUM_DMA_UNITS);
    noc_inst_out.init(NUM_NOC_UNITS);       noc_busy_in.init(NUM_NOC_UNITS);
    dram_inst_out.init(NUM_DRAM_UNITS);     dram_busy_in.init(NUM_DRAM_UNITS);

    port_bundle_ = new PortBundle();
    decoder_     = new Decoder();

    // Register every (inst_out, busy_in) pair with PortBundle immediately
    // after init() so the bundle knows the layout before simulation starts.
    for (int i = 0; i < NUM_ARRAY_UNITS;  ++i)
        port_bundle_->addPort(InstType_t::ARRAY,  &array_inst_out[i],  &array_busy_in[i]);
    for (int i = 0; i < NUM_VECTOR_UNITS; ++i)
        port_bundle_->addPort(InstType_t::VECTOR, &vector_inst_out[i], &vector_busy_in[i]);
    for (int i = 0; i < NUM_DMA_UNITS;   ++i)
        port_bundle_->addPort(InstType_t::DMA,    &dma_inst_out[i],    &dma_busy_in[i]);
    for (int i = 0; i < NUM_NOC_UNITS;   ++i)
        port_bundle_->addPort(InstType_t::NOC,    &noc_inst_out[i],    &noc_busy_in[i]);
    for (int i = 0; i < NUM_DRAM_UNITS;  ++i)
        port_bundle_->addPort(InstType_t::DRAM,   &dram_inst_out[i],   &dram_busy_in[i]);

    SC_THREAD(run);
    sensitive << clk.pos();
}

// ─────────────────────────────────────────────────────────────────────────────
// checkHazard
//
// Returns true when dispatching `inst` would create a data hazard.
// `local_busy` is the predicted busy state for the TARGET port; cross-module
// dependencies are resolved by querying port_bundle_ directly.
//
// Rules per spec (Core Controller Dependancies):
//
//   ARRAY  — stall if (a) any DMA channel is moving an Array IN/OUT buffer,
//             OR (b) any DRAM port has a pending request.
//
//   VECTOR — stall if any DMA channel is moving a Vector IN/WEIGHT/OUT buffer.
//
//   DMA    — stall if (a) the target Array buffer's Array unit is busy,
//             OR (b) the target Vector buffer's Vector unit is busy,
//             OR (c) the same DMA channel/buffer is already in-flight
//             (DMABusy_t::isBusy per-buffer check).
//             Additionally stall if DMA reads from NoC recv buffer while NoC
//             is still depositing data to that same recv buffer.
//
//   DRAM   — stall if (a) DRAM already has a pending request (DRAMBusy_t::isBusy),
//             OR (b) any Array unit is busy (Array depends on DRAM; DRAM depends on
//             Array having finished writing its output).
//
//   NOC    — stall if (a) there are pending NoC sends in flight,
//             OR (b) NoC has received data (dst_addr_ptr set) destined for
//             a buffer whose owning module (Array / Vector) is busy, or
//             that a DMA channel is already moving.
// ─────────────────────────────────────────────────────────────────────────────

// Helper: scan buf_busy_map of a DMABusy_t and return true if any active DMA
// channel touches a buffer belonging to `mod_type`.
// Intentionally does NOT rely on DMABusy_t::isBusy(addr) because that method
// returns true for *any* address when the overall `busy` flag is set, which
// would produce false-positive stalls for unrelated module types.
static bool dmaHasEntryForModule(const LLM_SIM_BUSY::DMABusy_t& dma_b,
                                 LLM_SIM_BUF::ModuleType_t       mod_type) {
    for (const auto& [ch_id, di] : dma_b.buf_busy_map) {
        if (!di) continue;
        if (di->src_ptr->getModuleType() == mod_type ||
            di->dst_ptr->getModuleType() == mod_type)
            return true;
    }
    return false;
}

bool MainCtrl::checkHazard(const BaseInstPtr_t& inst,
                            const BaseBusyPtr_t& local_busy) const {
    switch (inst->getType()) {

        // ── ARRAY ──────────────────────────────────────────────────────────
        case InstType_t::ARRAY: {
            if (local_busy && local_busy->isBusy()) return true;
            const auto array_inst = std::dynamic_pointer_cast<LLM_SIM_INST::ArrayInst_t>(inst);
            const bool load_only = array_inst && array_inst->weight_action ==
                LLM_SIM_INST::ArrayInst_t::WeightAction_t::LOAD_ONLY;
            const bool reuse = array_inst && (array_inst->weight_action ==
                LLM_SIM_INST::ArrayInst_t::WeightAction_t::REUSE || array_inst->weight_action ==
                LLM_SIM_INST::ArrayInst_t::WeightAction_t::ACCUMULATE);
            // (a) DMA currently moving any Array buffer?
            if (!load_only && port_bundle_->hasType(InstType_t::DMA)) {
                for (size_t i = 0; i < port_bundle_->count(InstType_t::DMA); ++i) {
                    const PortPair_t& dp = (*port_bundle_)(InstType_t::DMA, i);
                    auto dma_b = std::dynamic_pointer_cast<LLM_SIM_BUSY::DMABusy_t>(dp.local_busy);
                    if (dma_b && dmaHasEntryForModule(*dma_b, LLM_SIM_BUF::ModuleType_t::ARRAY))
                        return true;
                }
            }
            // (b) Any DRAM port has pending requests?
            // Check `busy` (set by updateLocalBusy when inst is in-buffer)
            // AND `isBusy()` (checks pending_reqs when DRAMStub is executing).
            if (!reuse && port_bundle_->hasType(InstType_t::DRAM)) {
                for (size_t i = 0; i < port_bundle_->count(InstType_t::DRAM); ++i) {
                    const PortPair_t& dp = (*port_bundle_)(InstType_t::DRAM, i);
                    auto dram_b = std::dynamic_pointer_cast<LLM_SIM_BUSY::DRAMBusy_t>(dp.local_busy);
                    if (dram_b && (dram_b->busy || dram_b->isBusy())) return true;
                }
            }
            return false;
        }

        // ── VECTOR ─────────────────────────────────────────────────────────
        case InstType_t::VECTOR: {
            if (local_busy && local_busy->isBusy()) return true;
            // DMA currently moving any Vector buffer?
            if (port_bundle_->hasType(InstType_t::DMA)) {
                for (size_t i = 0; i < port_bundle_->count(InstType_t::DMA); ++i) {
                    const PortPair_t& dp = (*port_bundle_)(InstType_t::DMA, i);
                    auto dma_b = std::dynamic_pointer_cast<LLM_SIM_BUSY::DMABusy_t>(dp.local_busy);
                    if (dma_b && dmaHasEntryForModule(*dma_b, LLM_SIM_BUF::ModuleType_t::VECTOR))
                        return true;
                }
            }
            return false;
        }

        // ── DMA ────────────────────────────────────────────────────────────
        case InstType_t::DMA: {
            auto dma_inst = std::dynamic_pointer_cast<LLM_SIM_INST::DMAInst_t>(inst);
            if (!dma_inst) return local_busy ? local_busy->isBusy() : false;

            // (a) Target is an Array buffer → check every Array unit's busy state.
            if (dma_inst->src_ptr->getModuleType() == LLM_SIM_BUF::ModuleType_t::ARRAY ||
                dma_inst->dst_ptr->getModuleType() == LLM_SIM_BUF::ModuleType_t::ARRAY) {
                auto src_arr = std::dynamic_pointer_cast<LLM_SIM_BUF::ArrayAddr_t>(dma_inst->src_ptr);
                auto dst_arr = std::dynamic_pointer_cast<LLM_SIM_BUF::ArrayAddr_t>(dma_inst->dst_ptr);
                for (size_t i = 0; i < port_bundle_->count(InstType_t::ARRAY); ++i) {
                    const PortPair_t& ap = (*port_bundle_)(InstType_t::ARRAY, i);
                    auto ab = std::dynamic_pointer_cast<LLM_SIM_BUSY::ArrayBusy_t>(ap.local_busy);
                    if (ab) {
                        if (src_arr && ab->isBusy(src_arr)) return true;
                        if (dst_arr && ab->isBusy(dst_arr)) return true;
                    }
                }
            }

            // (b) Target is a Vector buffer → check every Vector unit's busy state.
            if (dma_inst->src_ptr->getModuleType() == LLM_SIM_BUF::ModuleType_t::VECTOR ||
                dma_inst->dst_ptr->getModuleType() == LLM_SIM_BUF::ModuleType_t::VECTOR) {
                auto src_vec = std::dynamic_pointer_cast<LLM_SIM_BUF::VectorAddr_t>(dma_inst->src_ptr);
                auto dst_vec = std::dynamic_pointer_cast<LLM_SIM_BUF::VectorAddr_t>(dma_inst->dst_ptr);
                for (size_t i = 0; i < port_bundle_->count(InstType_t::VECTOR); ++i) {
                    const PortPair_t& vp = (*port_bundle_)(InstType_t::VECTOR, i);
                    auto vb = std::dynamic_pointer_cast<LLM_SIM_BUSY::VectorBusy_t>(vp.local_busy);
                    if (vb) {
                        if (src_vec && vb->isBusy(src_vec)) return true;
                        if (dst_vec && vb->isBusy(dst_vec)) return true;
                    }
                }
            }

            // (c) DMA reads from NoC recv buffer → check NoC dst_addr_ptr conflict.
            // If NoC is still depositing data to that same recv buffer, stall.
            if (dma_inst->src_ptr->getModuleType() == LLM_SIM_BUF::ModuleType_t::NOC) {
                auto src_noc = std::dynamic_pointer_cast<LLM_SIM_BUF::NocAddr_t>(dma_inst->src_ptr);
                if (src_noc && port_bundle_->hasType(InstType_t::NOC)) {
                    for (size_t i = 0; i < port_bundle_->count(InstType_t::NOC); ++i) {
                        const PortPair_t& np = (*port_bundle_)(InstType_t::NOC, i);
                        auto noc_b = std::dynamic_pointer_cast<LLM_SIM_BUSY::NoCBusy_t>(np.local_busy);
                        if (noc_b && noc_b->dst_addr_ptr) {
                            auto dst_noc = std::dynamic_pointer_cast<LLM_SIM_BUF::NocAddr_t>(
                                noc_b->dst_addr_ptr);
                            // Conflict: NoC is writing to the same recv buffer DMA wants to read.
                            if (dst_noc && src_noc->getId() == dst_noc->getId()) return true;
                        }
                    }
                }
            }

            // (d) DMA per-buffer channel conflict (same buffer already in-flight in DMA).
            {
                auto dma_busy = std::dynamic_pointer_cast<LLM_SIM_BUSY::DMABusy_t>(local_busy);
                if (!dma_busy) return local_busy ? local_busy->isBusy() : false;
                return dma_busy->isBusy(dma_inst->src_ptr) ||
                       dma_busy->isBusy(dma_inst->dst_ptr);
            }
        }

        // ── NOC ────────────────────────────────────────────────────────────
        case InstType_t::NOC: {
            auto noc_busy = std::dynamic_pointer_cast<LLM_SIM_BUSY::NoCBusy_t>(local_busy);
            if (!noc_busy) return local_busy ? local_busy->isBusy() : false;

            // (a) Previous NoC send still in flight.
            if (noc_busy->isBusy()) return true;

            // (b) NoC received data (dst_addr_ptr set) and the destination buffer's
            //     owning module is still busy — NoC cannot deposit data yet.
            if (noc_busy->dst_addr_ptr) {
                auto mod = noc_busy->dst_addr_ptr->getModuleType();

                if (mod == LLM_SIM_BUF::ModuleType_t::ARRAY) {
                    for (size_t i = 0; i < port_bundle_->count(InstType_t::ARRAY); ++i) {
                        const PortPair_t& ap = (*port_bundle_)(InstType_t::ARRAY, i);
                        auto ab = std::dynamic_pointer_cast<LLM_SIM_BUSY::ArrayBusy_t>(ap.local_busy);
                        if (ab && ab->busy) return true;
                    }
                } else if (mod == LLM_SIM_BUF::ModuleType_t::VECTOR) {
                    for (size_t i = 0; i < port_bundle_->count(InstType_t::VECTOR); ++i) {
                        const PortPair_t& vp = (*port_bundle_)(InstType_t::VECTOR, i);
                        auto vb = std::dynamic_pointer_cast<LLM_SIM_BUSY::VectorBusy_t>(vp.local_busy);
                        if (vb && vb->busy) return true;
                    }
                }

                // Also stall if DMA is already moving the same destination buffer.
                for (size_t i = 0; i < port_bundle_->count(InstType_t::DMA); ++i) {
                    const PortPair_t& dp = (*port_bundle_)(InstType_t::DMA, i);
                    auto dma_b = std::dynamic_pointer_cast<LLM_SIM_BUSY::DMABusy_t>(dp.local_busy);
                    if (dma_b && dma_b->isBusy(noc_busy->dst_addr_ptr)) return true;
                }
            }
            return false;
        }

        // ── DRAM ───────────────────────────────────────────────────────────
        case InstType_t::DRAM: {
            // (a) Stall if DRAM is already busy (in-buffer or pending request).
            auto dram_busy = std::dynamic_pointer_cast<LLM_SIM_BUSY::DRAMBusy_t>(local_busy);
            if (!dram_busy) return local_busy ? local_busy->isBusy() : false;
            if (dram_busy->busy || dram_busy->isBusy()) return true;

            // (b) Stall if any Array unit is busy.
            // Array output may be needed by DRAM (write-back); must not start a
            // new DRAM transaction while the Array unit is still computing.
            if (port_bundle_->hasType(InstType_t::ARRAY)) {
                for (size_t i = 0; i < port_bundle_->count(InstType_t::ARRAY); ++i) {
                    const PortPair_t& ap = (*port_bundle_)(InstType_t::ARRAY, i);
                    auto ab = std::dynamic_pointer_cast<LLM_SIM_BUSY::ArrayBusy_t>(ap.local_busy);
                    if (ab && ab->busy) return true;
                }
            }
            return false;
        }

        default:
            // Unknown type — conservative: treat as hazard.
            return true;
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// updateLocalBusy
//
// Called immediately after deciding to dispatch `inst` to `pair`.
// Produces a fresh clone so the mutation is isolated from both the actual
// signal object and any other port pair that might share the same pointer.
// ─────────────────────────────────────────────────────────────────────────────
void MainCtrl::updateLocalBusy(const BaseInstPtr_t& inst, PortPair_t& pair) const {
    // If local_busy is still null (very first dispatch before first sync) we
    // cannot clone; the scheduler will simply rely on the full flag of inst_out.
    if (!pair.local_busy) return;

    BaseBusyPtr_t new_busy = pair.local_busy->clone();
    new_busy->busy = true;

    // DMA: also record the new instruction in buf_busy_map so that
    // checkHazard() can detect per-buffer conflicts from the same cycle's
    // later instructions without waiting for the actual signal to update.
    if (inst->getType() == InstType_t::DMA) {
        auto dma_busy = std::dynamic_pointer_cast<LLM_SIM_BUSY::DMABusy_t>(new_busy);
        auto dma_inst = std::dynamic_pointer_cast<LLM_SIM_INST::DMAInst_t>(inst);
        if (dma_busy && dma_inst) {
            dma_busy->buf_busy_map[static_cast<int>(dma_inst->index)] = dma_inst;
        }
    }

    pair.local_busy = std::move(new_busy);
}

// ─────────────────────────────────────────────────────────────────────────────
// run  (SC_THREAD)
//
// Phase 1 — Load: read instruction file and decode every line into inst_queue_.
// Phase 2 — Dispatch: one posedge per cycle; dispatch as many consecutive
//            instructions as possible until a data hazard or end-of-queue.
//
// Strict in-order policy: the first instruction that cannot be dispatched
// (hazard or no free port) stalls the entire cycle — no out-of-order issue.
// ─────────────────────────────────────────────────────────────────────────────
void MainCtrl::run() {
    while (true) {
    if (!execution_requested_) wait(start_event_);
    execution_requested_ = false;
    dispatch_complete_ = false;
    inst_queue_.clear();
    // ── Phase 1: use the controller's predecoded local plan or legacy file ──
    if (plan_phase_requested_) {
        inst_queue_ = planned_programs_.at(requested_plan_phase_);
        plan_phase_requested_ = false;
    } else {
        inst_queue_ = readInstructions(inst_file_path_, false);
    }

    // ── Phase 2: dispatch loop ───────────────────────────────────────────────
    size_t inst_idx = 0;

    while (inst_idx < inst_queue_.size()) {
        wait(); // posedge clock

        // Let unit consumption and Core's busy-state converters settle first.
        for (int delta = 0; delta < 3; ++delta) wait(SC_ZERO_TIME);

        // Refresh all local_busy predictions from the actual port signals.
        // Ports whose inst_out is still full are left unchanged (PortBundle
        // guarantees this so the predicted DMABusy_t::buf_busy_map survives).
        port_bundle_->syncLocalBusy();

        // Track which (type, local_idx) pairs have already been used this
        // cycle so we never send two instructions to the same unit in one tick.
        std::set<std::pair<InstType_t, size_t>> assigned_this_cycle;

        bool stalled = false;

        while (!stalled && inst_idx < inst_queue_.size()) {
            const BaseInstPtr_t& inst = inst_queue_[inst_idx];
            const InstType_t     type = inst->getType();

            if (!port_bundle_->hasType(type)) {
                // No port registered for this instruction type — skip silently.
                ++inst_idx;
                continue;
            }

            size_t  num_ports  = port_bundle_->count(type);
            bool    dispatched = false;

            for (size_t j = 0; j < num_ports; ++j) {
                // Already used this unit this cycle?
                if (assigned_this_cycle.count({type, j})) continue;

                PortPair_t& pair = (*port_bundle_)(type, j);

                // Physical buffer full — try next port unit.
                if (pair.inst_out->full()) continue;

                // Data hazard? — try next port unit.
                if (checkHazard(inst, pair.local_busy)) continue;

                // ── Dispatch ────────────────────────────────────────────────
                pair.inst_out->nb_write(inst);
                updateLocalBusy(inst, pair);
                assigned_this_cycle.insert({type, j});
                ++inst_idx;
                dispatched = true;
                break; // one inst per unit per cycle
            }

            if (!dispatched) {
                // All eligible units for this instruction type are either full
                // or would create a hazard — stall the remaining cycle.
                stalled = true;
            }
        }
    }
    dispatch_complete_ = true;
    }
}

void MainCtrl::loadInstructions(const std::string& path) {
    if (plan_loaded_)
        throw std::logic_error("MainCtrl: an execution plan owns the instruction stream");
    if (!dispatch_complete_ || execution_requested_) {
        SC_REPORT_ERROR("MainCtrl", "Cannot replace instructions during an active phase");
        return;
    }
    inst_file_path_ = path;
}

void MainCtrl::startExecution() {
    if (plan_loaded_)
        throw std::logic_error("MainCtrl: use startNextPlanPhase for a compiled plan");
    if (!dispatch_complete_ || execution_requested_) {
        SC_REPORT_ERROR("MainCtrl", "Cannot start another active phase");
        return;
    }
    execution_requested_ = true;
    dispatch_complete_ = false;
    start_event_.notify(SC_ZERO_TIME);
}

std::vector<BaseInstPtr_t> MainCtrl::readInstructions(const std::string& path, bool strict) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("Cannot open instruction file: " + path);
    std::vector<BaseInstPtr_t> result;
    std::string line;
    size_t line_number = 0;
    while (std::getline(input, line)) {
        ++line_number;
        const auto begin = line.find_first_not_of(" \t\r");
        if (begin == std::string::npos || line[begin] == '#') continue;
        auto inst = decoder_->decode(line);
        if (inst) result.push_back(std::move(inst));
        else if (strict)
            throw std::runtime_error(path + ":" + std::to_string(line_number) + ": invalid planned instruction");
        else SC_REPORT_WARNING("MainCtrl", ("Cannot decode line: " + line).c_str());
    }
    return result;
}

void MainCtrl::loadExecutionPlan(const std::string& path, size_t core_id) {
    if (!dispatch_complete_ || execution_requested_ ||
        (plan_loaded_ && next_plan_phase_ != planPhaseCount()))
        throw std::logic_error("MainCtrl: cannot replace an active instruction stream or unfinished plan");
    auto plan = LLM_SIM_MAINCTRL::readExecutionPlan(path);
    if (core_id >= plan.physical_cores)
        throw std::invalid_argument("MainCtrl: core ID is outside the execution plan");
    std::vector<std::vector<BaseInstPtr_t>> programs(plan.phases.size());
    for (size_t index = 0; index < plan.phases.size(); ++index) {
        for (const auto& [participant, file] : plan.phases[index].files) {
            if (participant != core_id) continue;
            programs[index] = readInstructions(file, true);
            // Validate NoC source IDs against the physical core running them.
            for (const auto& inst : programs[index]) {
                if (inst->getType() == InstType_t::NOC &&
                    std::static_pointer_cast<LLM_SIM_INST::NoCInst_t>(inst)->src_id != static_cast<int>(core_id))
                    throw std::invalid_argument("MainCtrl: planned NoC sender does not match this core");
            }
        }
    }
    // Publish only after all of this core's programs have decoded successfully.
    compiled_plan_ = std::move(plan);
    planned_programs_ = std::move(programs);
    next_plan_phase_ = 0;
    plan_phase_requested_ = false;
    plan_loaded_ = true;
}

void MainCtrl::startNextPlanPhase() {
    if (!plan_loaded_ || next_plan_phase_ >= planned_programs_.size())
        throw std::logic_error("MainCtrl: no next execution-plan phase");
    if (!dispatch_complete_ || execution_requested_)
        throw std::logic_error("MainCtrl: previous phase has not finished dispatching");
    requested_plan_phase_ = next_plan_phase_++;
    plan_phase_requested_ = true;
    execution_requested_ = true;
    dispatch_complete_ = false;
    start_event_.notify(SC_ZERO_TIME);
}

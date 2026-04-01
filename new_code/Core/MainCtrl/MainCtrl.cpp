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
// Returns true when dispatching `inst` to a port whose predicted busy state is
// `local_busy` would create a data hazard (resource conflict on a shared
// buffer).
//
// Rules:
//   ARRAY / VECTOR / NOC / DRAM — simple flag: busy == true → hazard.
//   DMA — per-buffer check: the DMABusy_t::isBusy(addr_ptr) query tests
//         both src and dst against the currently-tracked buf_busy_map so
//         two DMA ops sharing any buffer are detected even within one cycle.
// ─────────────────────────────────────────────────────────────────────────────
bool MainCtrl::checkHazard(const BaseInstPtr_t& inst,
                            const BaseBusyPtr_t& local_busy) const {
    // If local_busy has never been initialised the port is fresh — no hazard.
    if (!local_busy) return false;

    switch (inst->getType()) {
        case InstType_t::ARRAY: {
            // ArrayInst_t does not carry buffer address pointers — the ARRAY
            // module owns its internal IS/OS buffers exclusively.
            // Cast to ArrayBusy_t and query the unit-level busy flag.
            auto array_busy = std::dynamic_pointer_cast<LLM_SIM_BUSY::ArrayBusy_t>(local_busy);
            if (!array_busy) return local_busy->isBusy();
            return array_busy->isBusy();
        }

        case InstType_t::VECTOR: {
            // VectorInst_t does not carry buffer address pointers.
            // Cast to VectorBusy_t and query the unit-level busy flag.
            auto vector_busy = std::dynamic_pointer_cast<LLM_SIM_BUSY::VectorBusy_t>(local_busy);
            if (!vector_busy) return local_busy->isBusy();
            return vector_busy->isBusy();
        }

        case InstType_t::DMA: {
            // DMAInst_t carries src_ptr and dst_ptr (BaseAddrPtr_t).
            // DMABusy_t::isBusy(addr_ptr) walks buf_busy_map and checks
            // module type + buffer type + id, catching per-buffer conflicts
            // even when the overall busy flag is still false (a free DMA
            // channel exists but the target buffer is already in-flight).
            auto dma_busy = std::dynamic_pointer_cast<LLM_SIM_BUSY::DMABusy_t>(local_busy);
            auto dma_inst = std::dynamic_pointer_cast<LLM_SIM_INST::DMAInst_t>(inst);
            if (!dma_busy || !dma_inst) return local_busy->isBusy();
            return dma_busy->isBusy(dma_inst->src_ptr) ||
                   dma_busy->isBusy(dma_inst->dst_ptr);
        }

        case InstType_t::NOC: {
            // NoCInst_t carries src_buf and dst_buf (BaseAddrPtr_t).
            // NocBusy_t::isBusy(addr_ptr) currently delegates to the single
            // busy flag; the addr_ptr argument is present for future per-channel
            // extension without changing the call site.
            auto noc_busy = std::dynamic_pointer_cast<LLM_SIM_BUSY::NocBusy_t>(local_busy);
            auto noc_inst = std::dynamic_pointer_cast<LLM_SIM_INST::NoCInst_t>(inst);
            if (!noc_busy || !noc_inst) return local_busy->isBusy();
            return noc_busy->isBusy(noc_inst->src_buf) ||
                   noc_busy->isBusy(noc_inst->dst_buf);
        }

        case InstType_t::DRAM: {
            // DRAMInst_t does not carry buffer address pointers.
            // DRAMBusy_t::isBusy() treats the whole DRAM as a single shared
            // resource (any access makes the entire DRAM busy).
            auto dram_busy = std::dynamic_pointer_cast<LLM_SIM_BUSY::DRAMBusy_t>(local_busy);
            if (!dram_busy) return local_busy->isBusy();
            return dram_busy->isBusy();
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
    // ── Phase 1: load instructions from file ────────────────────────────────
    {
        std::ifstream ifs(inst_file_path_);
        if (!ifs.is_open()) {
            SC_REPORT_ERROR("MainCtrl", ("Cannot open instruction file: " + inst_file_path_).c_str());
            return;
        }
        std::string line;
        while (std::getline(ifs, line)) {
            // Skip blank lines and comment lines starting with '#'
            if (line.empty() || line[0] == '#') continue;
            BaseInstPtr_t inst = decoder_->decode(line);
            if (inst) {
                inst_queue_.push_back(std::move(inst));
            } else {
                SC_REPORT_WARNING("MainCtrl", ("Cannot decode line: " + line).c_str());
            }
        }
    }

    // ── Phase 2: dispatch loop ───────────────────────────────────────────────
    size_t inst_idx = 0;

    while (inst_idx < inst_queue_.size()) {
        wait(); // posedge clock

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
}

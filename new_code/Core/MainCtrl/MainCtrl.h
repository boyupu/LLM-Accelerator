#ifndef LLM_SIM_MAINCTRL_H
#define LLM_SIM_MAINCTRL_H

#include <fstream>
#include <iostream>
#include <set>
#include <string>
#include <utility>
#include <vector>
#include <systemc.h>

#include "utils/BaseInst.h"
#include "utils/buffer.h"
#include "utils/busyState.h"
#include "Core/MainCtrl/PortBundle.h"
#include "Core/MainCtrl/Decoder/Decoder.h"
#include "Core/MainCtrl/main_ctrl_params.h"
#include "Core/MainCtrl/ExecutionPlan.h"

using namespace LLM_SIM_INST;
using namespace LLM_SIM_BUSY;

class MainCtrl : public sc_module {
public:
    SC_HAS_PROCESS(MainCtrl);

    // The sc_vector ports are sized by the parent (top) module via init().
    // MainCtrl itself does not set their sizes — call init() on each port
    // vector in the parent constructor before elaboration ends.
    MainCtrl(sc_module_name name, std::string inst_file_path);
    bool dispatchComplete() const { return dispatch_complete_; }
    void loadInstructions(const std::string& path);
    void startExecution();

    // Load the compiler's manifest once and predecode this core's local programs.
    // A cluster barrier releases the next phase on every physical core together;
    // MainCtrl owns phase selection, local participation, and instruction dispatch.
    void loadExecutionPlan(const std::string& path, size_t core_id, int noc_node_id = -1);
    void startNextPlanPhase();
    bool hasExecutionPlan() const { return plan_loaded_; }
    size_t nextPlanPhase() const { return next_plan_phase_; }
    size_t planPhaseCount() const { return compiled_plan_.phases.size(); }
    bool planDispatchComplete() const {
        return plan_loaded_ && next_plan_phase_ == planPhaseCount() && dispatch_complete_ && !execution_requested_;
    }
    const LLM_SIM_MAINCTRL::CompiledExecutionPlan& executionPlan() const { return compiled_plan_; }

    // Clock
    sc_in_clk clk;

    // Per-type instruction output ports (unified to BaseInstPtr_t so PortBundle
    // can manage them homogeneously; downstream modules dynamic_cast internally).
    sc_vector<buffer_out<BaseInstPtr_t>> array_inst_out;
    sc_vector<buffer_out<BaseInstPtr_t>> vector_inst_out;
    sc_vector<buffer_out<BaseInstPtr_t>> dma_inst_out;
    sc_vector<buffer_out<BaseInstPtr_t>> noc_inst_out;
    sc_vector<buffer_out<BaseInstPtr_t>> dram_inst_out;

    // Per-type busy-state input ports (one per execution unit).
    sc_vector<sc_in<BaseBusyPtr_t>> array_busy_in;
    sc_vector<sc_in<BaseBusyPtr_t>> vector_busy_in;
    sc_vector<sc_in<BaseBusyPtr_t>> dma_busy_in;
    sc_vector<sc_in<BaseBusyPtr_t>> noc_busy_in;
    sc_vector<sc_in<BaseBusyPtr_t>> dram_busy_in;

private:
    bool dispatch_complete_ = false;
    bool execution_requested_ = true;
    sc_event start_event_;
    std::string             inst_file_path_;
    std::vector<BaseInstPtr_t> inst_queue_;  // flat ordered instruction stream
    PortBundle*             port_bundle_;
    Decoder*                decoder_;
    bool plan_loaded_ = false;
    bool plan_phase_requested_ = false;
    size_t next_plan_phase_ = 0;
    size_t requested_plan_phase_ = 0;
    LLM_SIM_MAINCTRL::CompiledExecutionPlan compiled_plan_;
    std::vector<std::vector<BaseInstPtr_t>> planned_programs_;

    std::vector<BaseInstPtr_t> readInstructions(const std::string& path, bool strict);

    // Scheduling helpers -------------------------------------------------------

    // Returns true if dispatching `inst` to a port whose predicted busy state is
    // `local_busy` would cause a data hazard (resource conflict on a shared buffer).
    bool checkHazard(const BaseInstPtr_t& inst,
                     const BaseBusyPtr_t& local_busy) const;

    // Updates `pair.local_busy` after committing to dispatch `inst` to that port.
    // Sets busy = true and, for DMA instructions, also populates buf_busy_map so
    // subsequent same-cycle DMA instructions can detect per-buffer conflicts.
    void updateLocalBusy(const BaseInstPtr_t& inst, PortPair_t& pair) const;

    // SC_THREAD: loads instruction file, then dispatches instructions each cycle.
    void run();
};

#endif

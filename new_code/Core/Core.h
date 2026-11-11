// Core.h ── Top-level hierarchical module that wires together:
//   MainCtrl  →  ArrayUnit / VectorUnit / DMA / DRAMSim / Router
//
// Connection policy (as per project requirement):
//   sc_in / sc_out        → sc_buffer<T>
//   sc_fifo_in / _out     → sc_fifo<T>      (SystemC built-in)
//   buffer_in / buffer_out→ buffer<T>        (custom 1-element channel)
//   fifo_in               → fifo<T>          (custom FIFO channel)
//
// Because MainCtrl dispatches BaseInstPtr_t while each execution unit
// receives a typed instruction (ArrayInstPtr_t, VectorInstPtr_t, …), Core
// contains lightweight converter SC_THREADs for each instruction path.
// Likewise, each unit reports a typed busy state (ArrayBusyPtr_t …) while
// MainCtrl reads BaseBusyPtr_t, so each busy path also has a converter.
//
// All public channels are exposed so test_core.cpp can observe them without
// additional spy modules.

#ifndef LLM_SIM_CORE_H
#define LLM_SIM_CORE_H

#define SC_INCLUDE_DYNAMIC_PROCESSES
#include <memory>
#include <string>
#include <systemc.h>

#include "Core/MainCtrl/MainCtrl.h"
#include "Core/ArrayUnit/ArrayUnit.h"
#include "Core/VectorUnit/VectorUnit.h"
#include "Core/DMA/DMA.h"
#include "DRAM_sim/DRAMSim.h"
#include "DRAM_sim/DataManager.h"
#include "NoC_sim/Router/Router.h"
#include "Core/MainCtrl/main_ctrl_params.h"
#include "utils/buffer.h"
#include "utils/fifo.h"
#include "utils/Data.h"
#include "utils/busyState.h"
#include "NoC_sim/noc_utils.h"

template <typename T>
class Core : public sc_module {
public:
    SC_HAS_PROCESS(Core);

    Core(sc_module_name name, const std::string& inst_file, int router_id = 0,
         bool bounded_mlp = false, LLM_SIM_DRAM::TimingConfig dram_timing = {});
    ~Core();

    // A physical core can dispatch another instruction phase after the
    // previous phase has drained. Used by the four-core MLP runner.
    void loadInstructions(const std::string& path) { main_ctrl->loadInstructions(path); }
    void startExecution() { main_ctrl->startExecution(); }
    bool dispatchComplete() const { return main_ctrl->dispatchComplete(); }
    void loadExecutionPlan(const std::string& path, size_t core_id, int noc_node_id = -1) {
        main_ctrl->loadExecutionPlan(path, core_id, noc_node_id);
    }
    void startNextPlanPhase() { main_ctrl->startNextPlanPhase(); }
    size_t nextPlanPhase() const { return main_ctrl->nextPlanPhase(); }
    bool planDispatchComplete() const { return main_ctrl->planDispatchComplete(); }

    // ── Clock ──────────────────────────────────────────────────────────────
    sc_in_clk clk;

    // ══════════════════════════════════════════════════════════════════════
    // Public channels – all exposed for test monitoring / spy access
    // ══════════════════════════════════════════════════════════════════════

    // ── Instruction channels: MainCtrl → converter (base-typed) ────────────
    buffer<LLM_SIM_INST::BaseInstPtr_t>    mc_array_inst_ch;  // MainCtrl.array_inst_out[0]
    buffer<LLM_SIM_INST::BaseInstPtr_t>    mc_vec_inst_ch;    // MainCtrl.vector_inst_out[0]
    buffer<LLM_SIM_INST::BaseInstPtr_t>    mc_dma_inst_ch;    // MainCtrl.dma_inst_out[0]
    buffer<LLM_SIM_INST::BaseInstPtr_t>    mc_noc_inst_ch;    // MainCtrl.noc_inst_out[0]
    buffer<LLM_SIM_INST::BaseInstPtr_t>    mc_dram_inst_ch;   // MainCtrl.dram_inst_out[0]

    // ── Instruction channels: converter → execution unit (typed) ───────────
    buffer<LLM_SIM_INST::ArrayInstPtr_t>   array_inst_ch;     // → ArrayUnit.inst_in
    buffer<LLM_SIM_INST::VectorInstPtr_t>  vec_inst_ch;       // → VectorUnit.vector_inst_in
    buffer<LLM_SIM_INST::DMAInstPtr_t>     dma_inst_ch;       // → DMA.inst_in
    buffer<LLM_SIM_INST::NoCInstPtr_t>     noc_inst_ch;       // → Router.noc_inst_in
    buffer<LLM_SIM_DRAM::ReqPtr_t>         dram_inst_ch;      // → DRAMSim.req_port[0]

    // ── DRAM request from ArrayUnit: sc_fifo → converter → buffer ──────────
    sc_fifo<LLM_SIM_DRAM::ReqPtr_t>        array_dram_req_fifo;  // ArrayUnit.dram_req_out
    buffer<LLM_SIM_DRAM::ReqPtr_t>         array_dram_req_ch;    // → DRAMSim.req_port[1]

    // ── Busy state channels: unit → sc_buffer (typed) ──────────────────────
    sc_buffer<LLM_SIM_BUSY::ArrayBusyPtr_t>  array_busy_ch;   // ← ArrayUnit.array_busy
    sc_buffer<LLM_SIM_BUSY::VectorBusyPtr_t> vec_busy_ch;     // ← VectorUnit.vector_busy
    sc_buffer<LLM_SIM_BUSY::DMABusyPtr_t>    dma_busy_ch;     // ← DMA.dma_busy
    sc_buffer<LLM_SIM_BUSY::NoCBusyPtr_t>    noc_busy_ch;     // ← Router.router_busy
    sc_buffer<LLM_SIM_BUSY::DRAMBusyPtr_t>   dram_busy_ch;    // ← DRAMSim.dram_busy_out

    // ── Busy state channels: converter → MainCtrl (base-typed) ────────────
    sc_buffer<LLM_SIM_BUSY::BaseBusyPtr_t>   array_busy_base_ch;  // → MainCtrl.array_busy_in[0]
    sc_buffer<LLM_SIM_BUSY::BaseBusyPtr_t>   vec_busy_base_ch;    // → MainCtrl.vector_busy_in[0]
    sc_buffer<LLM_SIM_BUSY::BaseBusyPtr_t>   dma_busy_base_ch;    // → MainCtrl.dma_busy_in[0]
    sc_buffer<LLM_SIM_BUSY::BaseBusyPtr_t>   noc_busy_base_ch;    // → MainCtrl.noc_busy_in[0]
    sc_buffer<LLM_SIM_BUSY::BaseBusyPtr_t>   dram_busy_base_ch;   // → MainCtrl.dram_busy_in[0]

    // ── Data channels (sc_buffer for sc_in/sc_out) ─────────────────────────
    sc_buffer<LLM_SIM_DATA::DataPtr_t<T>>  array_out_ch;    // ArrayUnit.out_buf_out → DMA.in_bufs[0]
    sc_buffer<LLM_SIM_DATA::DataPtr_t<T>>  array_in_ch;     // DMA.out_bufs[0] → ArrayUnit.in_buf_in
    sc_buffer<LLM_SIM_DATA::DataPtr_t<T>>  vec_out_ch;      // VectorUnit.output_buffer_out → DMA.in_bufs[1]
    sc_buffer<LLM_SIM_DATA::DataPtr_t<T>>  vec_in_ch;       // DMA.out_bufs[1] → VectorUnit.input_buffer_in
    sc_buffer<LLM_SIM_DATA::DataPtr_t<T>>  vec_weight_ch;   // DMA.out_bufs[2] → VectorUnit.weight_buffer_in

    // ── DRAM data FIFOs (sc_fifo for sc_fifo_in/out) ───────────────────────
    sc_fifo<LLM_SIM_DATA::DataPtr_t<T>>    dram_to_dma_fifo;     // DRAMSim.read_port[0] → DMA.dram_read_in
    sc_fifo<LLM_SIM_DATA::DataPtr_t<T>>    dma_to_dram_fifo;     // DMA.dram_write_out → DRAMSim.write_port[0]
    sc_fifo<LLM_SIM_DATA::DataPtr_t<T>>    dram_to_array_fifo;   // DRAMSim.read_port[1] → ArrayUnit.weight_buf_in
    sc_fifo<LLM_SIM_DATA::DataPtr_t<T>>    array_to_dram_fifo;   // ArrayUnit.dram_write_out → DRAMSim.write_port[1]

    // ── NoC data FIFOs ──────────────────────────────────────────────────────
    sc_fifo<LLM_SIM_DATA::DataPtr_t<T>>    dma_to_router_fifo;   // DMA.noc_send_out → Router.send_in_ports
    sc_fifo<LLM_SIM_DATA::DataPtr_t<T>>    router_to_dma_fifo;   // Router.recv_out_ports → DMA.noc_recv_in
    sc_fifo<LLM_SIM_NOC::PacketPtr_t<T>>   packet_out_fifo;      // Router.send_out_packet → test monitoring
    fifo<LLM_SIM_NOC::PacketPtr_t<T>>      packet_in_fifo;       // stub → Router.recv_in_packet (no ext input)

    // ── DataManager (exposed for DRAM value verification) ──────────────────
    DataManager<T>* data_manager;

    // ── Sub-modules (exposed for test access) ──────────────────────────────
    MainCtrl*       main_ctrl;
    ArrayUnit<T>*   array_unit;
    VectorUnit<T>*  vector_unit;
    ::DMA<T>*       dma_unit;   // named dma_unit to avoid clash with InstType_t::DMA enum value
    DRAMSim<T>*     dram_sim;
    Router<T>*      router;

private:
    // ── Instruction converter SC_THREADs ────────────────────────────────────
    // Each reads from the mc_*_inst_ch (BaseInstPtr_t) buffer, dynamic_casts
    // to the appropriate typed pointer, and writes to the *_inst_ch buffer.
    // This guarantees that only the correct inst type is forwarded to each unit,
    // and that the pointed-to instruction object is never modified in transit.
    void array_inst_conv();
    void vec_inst_conv();
    void dma_inst_conv();
    void noc_inst_conv();
    void dram_inst_conv();
    void array_dram_req_conv();  // sc_fifo → buffer bridge for ArrayUnit's DRAM req

    // ── Busy state converter SC_THREADs ─────────────────────────────────────
    // Each wakes on value_changed_event() of the typed sc_buffer, reads the
    // typed pointer, static_pointer_casts to BaseBusyPtr_t, and writes to the
    // corresponding base sc_buffer that MainCtrl reads from.
    void array_busy_conv();
    void vec_busy_conv();
    void dma_busy_conv();
    void noc_busy_conv();
    void dram_busy_conv();
};

#endif // LLM_SIM_CORE_H

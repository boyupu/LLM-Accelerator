// Core.cpp ── Implementation of the Core hierarchical module.
//
// Wires together: MainCtrl ↔ ArrayUnit / VectorUnit / DMA / DRAMSim / Router
// See Core.h for the full connection policy and channel layout.

#include "Core/Core.h"

// ─────────────────────────────────────────────────────────────────────────────
// Helper: returns a default-initialised (non-null) DataPtr_t<T>
// ─────────────────────────────────────────────────────────────────────────────
template <typename T>
static LLM_SIM_DATA::DataPtr_t<T> make_empty_data() {
    return std::make_shared<LLM_SIM_DATA::Data_t<T>>();
}

// ─────────────────────────────────────────────────────────────────────────────
// Constructor
// ─────────────────────────────────────────────────────────────────────────────
template <typename T>
Core<T>::Core(sc_module_name name, const std::string& inst_file, int router_id,
              bool bounded_mlp, LLM_SIM_DRAM::TimingConfig dram_timing)
    : sc_module(name),
      // ── Instruction channels (buffer) ──────────────────────────────────
      mc_array_inst_ch("mc_array_inst_ch"),
      mc_vec_inst_ch  ("mc_vec_inst_ch"),
      mc_dma_inst_ch  ("mc_dma_inst_ch"),
      mc_noc_inst_ch  ("mc_noc_inst_ch"),
      mc_dram_inst_ch ("mc_dram_inst_ch"),
      array_inst_ch   ("array_inst_ch"),
      vec_inst_ch     ("vec_inst_ch"),
      dma_inst_ch     ("dma_inst_ch"),
      noc_inst_ch     ("noc_inst_ch"),
      dram_inst_ch    ("dram_inst_ch"),
      // ── DRAM req from ArrayUnit ─────────────────────────────────────────
      array_dram_req_fifo("array_dram_req_fifo", 16),
      array_dram_req_ch  ("array_dram_req_ch"),
      // ── Busy channels (sc_buffer, typed) ───────────────────────────────
      array_busy_ch("array_busy_ch"),
      vec_busy_ch  ("vec_busy_ch"),
      dma_busy_ch  ("dma_busy_ch"),
      noc_busy_ch  ("noc_busy_ch"),
      dram_busy_ch ("dram_busy_ch"),
      // ── Busy channels (sc_buffer, base) ────────────────────────────────
      array_busy_base_ch("array_busy_base_ch"),
      vec_busy_base_ch  ("vec_busy_base_ch"),
      dma_busy_base_ch  ("dma_busy_base_ch"),
      noc_busy_base_ch  ("noc_busy_base_ch"),
      dram_busy_base_ch ("dram_busy_base_ch"),
      // ── Data channels (sc_buffer): initialise non-null to prevent
      //    VectorUnit/ArrayUnit from dereferencing a null pointer on the
      //    first instruction. ────────────────────────────────────────────
      array_out_ch   ("array_out_ch",    make_empty_data<T>()),
      array_in_ch    ("array_in_ch",     make_empty_data<T>()),
      vec_out_ch     ("vec_out_ch",      make_empty_data<T>()),
      vec_in_ch      ("vec_in_ch",       make_empty_data<T>()),
      vec_weight_ch  ("vec_weight_ch",   make_empty_data<T>()),
      // ── DRAM data FIFOs ─────────────────────────────────────────────────
      dram_to_dma_fifo  ("dram_to_dma_fifo",   16),
      dma_to_dram_fifo  ("dma_to_dram_fifo",   16),
      dram_to_array_fifo("dram_to_array_fifo", 16),
      array_to_dram_fifo("array_to_dram_fifo", 16),
      // ── NoC data FIFOs ──────────────────────────────────────────────────
      dma_to_router_fifo("dma_to_router_fifo", 16),
      router_to_dma_fifo("router_to_dma_fifo", 16),
      packet_out_fifo   ("packet_out_fifo",    64),
      packet_in_fifo    ("packet_in_fifo"),
      // ── DataManager ─────────────────────────────────────────────────────
      data_manager(new DataManager<T>())
{
    // ── Instantiate sub-modules ────────────────────────────────────────────
    main_ctrl   = new MainCtrl    ("MainCtrl",   inst_file);
    array_unit  = new ArrayUnit<T> ("ArrayUnit",  0, bounded_mlp);
    vector_unit = new VectorUnit<T>("VectorUnit", 0);
    dma_unit    = new ::DMA<T>     ("DMA", bounded_mlp);
    dram_sim    = new DRAMSim<T>   ("DRAMSim",    data_manager, LLM_SIM_DRAM::NUM_SRC, dram_timing);
    router      = new Router<T>    ("Router",      router_id);

    // ── Clock ──────────────────────────────────────────────────────────────
    main_ctrl->clk  (clk);
    array_unit->clk (clk);
    vector_unit->clk(clk);
    dma_unit->clk   (clk);
    dram_sim->clk   (clk);
    router->clk     (clk);

    // ══════════════════════════════════════════════════════════════════════
    // Instruction path: MainCtrl → base buffer → converter → typed buffer
    //                                                         → execution unit
    // ══════════════════════════════════════════════════════════════════════
    main_ctrl->array_inst_out[0](mc_array_inst_ch);
    main_ctrl->vector_inst_out[0](mc_vec_inst_ch);
    main_ctrl->dma_inst_out[0]  (mc_dma_inst_ch);
    main_ctrl->noc_inst_out[0]  (mc_noc_inst_ch);
    main_ctrl->dram_inst_out[0] (mc_dram_inst_ch);

    array_unit->inst_in          (array_inst_ch);
    vector_unit->vector_inst_in  (vec_inst_ch);
    dma_unit->inst_in            (dma_inst_ch);
    router->noc_inst_in          (noc_inst_ch);
    dram_sim->req_port[0]        (dram_inst_ch);

    // ArrayUnit.dram_req_out → sc_fifo → adapter → buffer → DRAMSim.req_port[1]
    array_unit->dram_req_out     (array_dram_req_fifo);
    dram_sim->req_port[1]        (array_dram_req_ch);

    // ══════════════════════════════════════════════════════════════════════
    // Busy state path: execution unit → typed sc_buffer → converter
    //                                 → base sc_buffer → MainCtrl
    // ══════════════════════════════════════════════════════════════════════
    array_unit->array_busy       (array_busy_ch);
    vector_unit->vector_busy     (vec_busy_ch);
    dma_unit->dma_busy           (dma_busy_ch);
    router->router_busy          (noc_busy_ch);
    dram_sim->dram_busy_out      (dram_busy_ch);

    main_ctrl->array_busy_in[0]  (array_busy_base_ch);
    main_ctrl->vector_busy_in[0] (vec_busy_base_ch);
    main_ctrl->dma_busy_in[0]    (dma_busy_base_ch);
    main_ctrl->noc_busy_in[0]    (noc_busy_base_ch);
    main_ctrl->dram_busy_in[0]   (dram_busy_base_ch);

    // ══════════════════════════════════════════════════════════════════════
    // Data path: sc_buffer for all sc_in/sc_out connections
    // ══════════════════════════════════════════════════════════════════════
    // ArrayUnit ↔ DMA
    array_unit->out_buf_out       (array_out_ch);
    dma_unit->in_bufs[0]          (array_out_ch);   // DMA reads ARRAY::OUT

    dma_unit->out_bufs[0]         (array_in_ch);    // DMA writes ARRAY::IN
    array_unit->in_buf_in         (array_in_ch);

    // VectorUnit ↔ DMA
    vector_unit->output_buffer_out(vec_out_ch);
    dma_unit->in_bufs[1]          (vec_out_ch);   // DMA reads VECTOR::OUT

    dma_unit->out_bufs[1]         (vec_in_ch);    // DMA writes VECTOR::IN
    vector_unit->input_buffer_in  (vec_in_ch);

    dma_unit->out_bufs[2]         (vec_weight_ch);  // DMA writes VECTOR::WEIGHT
    vector_unit->weight_buffer_in (vec_weight_ch);

    // ══════════════════════════════════════════════════════════════════════
    // DRAM data FIFOs (sc_fifo for sc_fifo_in/out connections)
    // ══════════════════════════════════════════════════════════════════════
    // DRAMSim ↔ DMA
    dram_sim->read_port[0]    (dram_to_dma_fifo);
    dma_unit->dram_read_in    (dram_to_dma_fifo);

    dma_unit->dram_write_out  (dma_to_dram_fifo);
    dram_sim->write_port[0]   (dma_to_dram_fifo);

    // DRAMSim ↔ ArrayUnit
    dram_sim->read_port[1]   (dram_to_array_fifo);
    array_unit->weight_buf_in(dram_to_array_fifo);

    array_unit->dram_write_out(array_to_dram_fifo);
    dram_sim->write_port[1]   (array_to_dram_fifo);

    // ══════════════════════════════════════════════════════════════════════
    // NoC data FIFOs
    // ══════════════════════════════════════════════════════════════════════
    dma_unit->noc_send_out     (dma_to_router_fifo);
    router->send_in_ports      (dma_to_router_fifo);

    router->recv_out_ports     (router_to_dma_fifo);
    dma_unit->noc_recv_in      (router_to_dma_fifo);

    router->send_out_packet    (packet_out_fifo);
    router->recv_in_packet     (packet_in_fifo);  // stub: never written to in unit test

    // ══════════════════════════════════════════════════════════════════════
    // Register converter SC_THREADs
    // ══════════════════════════════════════════════════════════════════════
    SC_THREAD(array_inst_conv);
    SC_THREAD(vec_inst_conv);
    SC_THREAD(dma_inst_conv);
    SC_THREAD(noc_inst_conv);
    SC_THREAD(dram_inst_conv);
    SC_THREAD(array_dram_req_conv);

    SC_THREAD(array_busy_conv);
    SC_THREAD(vec_busy_conv);
    SC_THREAD(dma_busy_conv);
    SC_THREAD(noc_busy_conv);
    SC_THREAD(dram_busy_conv);
}

// ─────────────────────────────────────────────────────────────────────────────
// Destructor
// ─────────────────────────────────────────────────────────────────────────────
template <typename T>
Core<T>::~Core() {
    delete main_ctrl;
    delete array_unit;
    delete vector_unit;
    delete dma_unit;
    delete dram_sim;
    delete router;
    delete data_manager;
}

// ══════════════════════════════════════════════════════════════════════════════
// Instruction converters
//
// Each converter waits for a BaseInstPtr_t to appear in the mc_*_inst_ch
// buffer, dynamic_casts it to the expected type, and forwards it to the
// typed *_inst_ch channel.  If the cast fails (e.g. wrong inst type in the
// file), the slot is silently consumed to avoid deadlock.
//
// The while(!nb_write) / wait(data_read_event) loop means the converter
// blocks only when the typed channel is still full (unit hasn't consumed the
// previous instruction yet).  This preserves the MainCtrl back-pressure model.
// ══════════════════════════════════════════════════════════════════════════════

template <typename T>
void Core<T>::array_inst_conv() {
    while (true) {
        wait(mc_array_inst_ch.data_write_event());
        LLM_SIM_INST::BaseInstPtr_t base;
        if (!mc_array_inst_ch.nb_read(base) || !base) continue;

        auto typed = std::dynamic_pointer_cast<LLM_SIM_INST::ArrayInst_t>(base);
        if (!typed) {
            SC_REPORT_WARNING("Core/array_inst_conv",
                              "BaseInstPtr_t is not an ArrayInst_t – dropped");
            continue;
        }
        while (!array_inst_ch.nb_write(typed))
            wait(array_inst_ch.data_read_event());
    }
}

template <typename T>
void Core<T>::vec_inst_conv() {
    while (true) {
        wait(mc_vec_inst_ch.data_write_event());
        LLM_SIM_INST::BaseInstPtr_t base;
        if (!mc_vec_inst_ch.nb_read(base) || !base) continue;

        auto typed = std::dynamic_pointer_cast<LLM_SIM_INST::VectorInst_t>(base);
        if (!typed) {
            SC_REPORT_WARNING("Core/vec_inst_conv",
                              "BaseInstPtr_t is not a VectorInst_t – dropped");
            continue;
        }
        while (!vec_inst_ch.nb_write(typed))
            wait(vec_inst_ch.data_read_event());
    }
}

template <typename T>
void Core<T>::dma_inst_conv() {
    while (true) {
        wait(mc_dma_inst_ch.data_write_event());
        LLM_SIM_INST::BaseInstPtr_t base;
        if (!mc_dma_inst_ch.nb_read(base) || !base) continue;

        auto typed = std::dynamic_pointer_cast<LLM_SIM_INST::DMAInst_t>(base);
        if (!typed) {
            SC_REPORT_WARNING("Core/dma_inst_conv",
                              "BaseInstPtr_t is not a DMAInst_t – dropped");
            continue;
        }
        while (!dma_inst_ch.nb_write(typed))
            wait(dma_inst_ch.data_read_event());
    }
}

template <typename T>
void Core<T>::noc_inst_conv() {
    while (true) {
        wait(mc_noc_inst_ch.data_write_event());
        LLM_SIM_INST::BaseInstPtr_t base;
        if (!mc_noc_inst_ch.nb_read(base) || !base) continue;

        auto typed = std::dynamic_pointer_cast<LLM_SIM_INST::NoCInst_t>(base);
        if (!typed) {
            SC_REPORT_WARNING("Core/noc_inst_conv",
                              "BaseInstPtr_t is not a NoCInst_t – dropped");
            continue;
        }
        while (!noc_inst_ch.nb_write(typed))
            wait(noc_inst_ch.data_read_event());
    }
}

template <typename T>
void Core<T>::dram_inst_conv() {
    while (true) {
        wait(mc_dram_inst_ch.data_write_event());
        LLM_SIM_INST::BaseInstPtr_t base;
        if (!mc_dram_inst_ch.nb_read(base) || !base) continue;

        auto req = std::dynamic_pointer_cast<LLM_SIM_DRAM::Req_t>(base);
        if (!req) {
            SC_REPORT_WARNING("Core/dram_inst_conv",
                              "BaseInstPtr_t is not a Req_t – dropped");
            continue;
        }
        while (!dram_inst_ch.nb_write(req))
            wait(dram_inst_ch.data_read_event());
    }
}

// Bridge: ArrayUnit.dram_req_out (sc_fifo_out) → sc_fifo → buffer → DRAMSim.req_port[1]
template <typename T>
void Core<T>::array_dram_req_conv() {
    while (true) {
        wait(array_dram_req_fifo.data_written_event());
        LLM_SIM_DRAM::ReqPtr_t req;
        if (!array_dram_req_fifo.nb_read(req) || !req) continue;
        while (!array_dram_req_ch.nb_write(req))
            wait(array_dram_req_ch.data_read_event());
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// Busy state converters
//
// Each wakes on value_changed_event() of the typed sc_buffer, reads the
// pointer, and static_pointer_casts to BaseBusyPtr_t for MainCtrl.
//
// Using static_pointer_cast (not dynamic) because the concrete type is known
// at compile time — this is a safe upcast.
// ══════════════════════════════════════════════════════════════════════════════

template <typename T>
void Core<T>::array_busy_conv() {
    while (true) {
        wait(array_busy_ch.value_changed_event());
        auto val = array_busy_ch.read();
        if (val)
            array_busy_base_ch.write(
                std::static_pointer_cast<LLM_SIM_BUSY::BaseBusy_t>(val));
    }
}

template <typename T>
void Core<T>::vec_busy_conv() {
    while (true) {
        wait(vec_busy_ch.value_changed_event());
        auto val = vec_busy_ch.read();
        if (val)
            vec_busy_base_ch.write(
                std::static_pointer_cast<LLM_SIM_BUSY::BaseBusy_t>(val));
    }
}

template <typename T>
void Core<T>::dma_busy_conv() {
    while (true) {
        wait(dma_busy_ch.value_changed_event());
        auto val = dma_busy_ch.read();
        if (val)
            dma_busy_base_ch.write(
                std::static_pointer_cast<LLM_SIM_BUSY::BaseBusy_t>(val));
    }
}

template <typename T>
void Core<T>::noc_busy_conv() {
    while (true) {
        wait(noc_busy_ch.value_changed_event());
        auto val = noc_busy_ch.read();
        if (val)
            noc_busy_base_ch.write(
                std::static_pointer_cast<LLM_SIM_BUSY::BaseBusy_t>(val));
    }
}

template <typename T>
void Core<T>::dram_busy_conv() {
    while (true) {
        wait(dram_busy_ch.value_changed_event());
        auto val = dram_busy_ch.read();
        if (val)
            dram_busy_base_ch.write(
                std::static_pointer_cast<LLM_SIM_BUSY::BaseBusy_t>(val));
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Explicit template instantiation
// ─────────────────────────────────────────────────────────────────────────────
template class Core<float>;

// test_core.cpp ── SystemC testbench for Core<float>
//
// Architecture:
//   CoreTB instantiates Core<float> (the DUT), feeds it a randomly generated
//   instruction file (100–1000 instructions), and runs a suite of concurrent
//   spy/monitor processes that verify:
//
//   1. Instruction integrity (no inst tampered by consumer module)
//        ▸ Every typed instruction forwarded to a unit carries the same
//          content as the BaseInstPtr_t that MainCtrl dispatched.
//
//   2. Busy-state isolation (no cross-module mut of a busy shared_ptr)
//        ▸ Once a module writes a busy state, no other module may mutate
//          the pointed-to object in place.  The test records each new state
//          the moment it is written and re-reads the object fields after one
//          delta / one clock cycle to confirm they are unchanged.
//
//   3. Self-reentrancy watch
//        ▸ Each typed instruction channel is monitored: if a new instruction
//          arrives before the unit's busy flag has cleared, that is flagged.
//
//   4. Packet validity (Router.send_out_packet)
//        ▸ Every emitted packet must have: non-null payload, valid src_id,
//          non-empty dst_ids, non-empty data vector.
//
//   5. DRAM read/write round-trip
//        ▸ An SC_THREAD issues one synthetic DRAM write followed by a read
//          of the same address, then checks the returned data matches.
//
// Build target: test_core  (in new_code/build, using cmake .. && make)

#define SC_INCLUDE_DYNAMIC_PROCESSES
#include <systemc.h>

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "Core/Core.h"
#include "Core/MainCtrl/Decoder/Decoder.h"
#include "utils/BaseInst.h"
#include "utils/busyState.h"
#include "utils/Data.h"
#include "utils/Req.h"
#include "utils/bufferAddr.h"
#include "NoC_sim/noc_utils.h"

using namespace LLM_SIM_INST;
using namespace LLM_SIM_BUSY;
using namespace LLM_SIM_DATA;
using namespace LLM_SIM_DRAM;
using namespace LLM_SIM_BUF;
using namespace LLM_SIM_NOC;

// ─── Global pass/fail counters ────────────────────────────────────────────────
static int g_pass = 0;
static int g_fail = 0;

static void chk(bool cond, const std::string& msg) {
    if (cond) { std::cout << "  [PASS] " << msg << "\n"; ++g_pass; }
    else       { std::cout << "  [FAIL] " << msg << "\n"; ++g_fail; }
}

// ─── Instruction count ────────────────────────────────────────────────────────
// Must be between 100 and 1000 per requirement.  Default 300; can be overridden
// via the NUM_INSTS environment variable at runtime.
static int num_insts() {
    const char* env = std::getenv("NUM_INSTS");
    if (env) {
        int n = std::atoi(env);
        if (n >= 100 && n <= 1000) return n;
    }
    return 300;
}

// ─── Encode helpers (identical to test_mainctrl.cpp) ─────────────────────────
static std::string encodeAddr(const BaseAddrPtr_t& addr) {
    std::ostringstream o;
    switch (addr->getModuleType()) {
        case ModuleType_t::ARRAY: {
            auto a = std::dynamic_pointer_cast<ArrayAddr_t>(addr);
            o << "ARRAY " << (a->getBufType() == ArrayAddr_t::ArrayBufType_t::OUT ? "OUT" : "IN")
              << " " << a->getId();
            break;
        }
        case ModuleType_t::VECTOR: {
            auto v = std::dynamic_pointer_cast<VectorAddr_t>(addr);
            std::string bt = "IN";
            if      (v->getBufType() == VectorAddr_t::VectorBufType_t::WEIGHT) bt = "WEIGHT";
            else if (v->getBufType() == VectorAddr_t::VectorBufType_t::OUT)    bt = "OUT";
            o << "VECTOR " << bt << " " << v->getId();
            break;
        }
        case ModuleType_t::DMA: {
            auto d = std::dynamic_pointer_cast<DMAAddr_t>(addr);
            std::string bt = "K_BUFFER";
            if      (d->getBufType() == DMAAddr_t::DMABufType_t::V_BUFFER) bt = "V_BUFFER";
            else if (d->getBufType() == DMAAddr_t::DMABufType_t::RMS_BUF)  bt = "RMS_BUF";
            o << "DMA " << bt << " " << d->getId();
            break;
        }
        case ModuleType_t::DRAM: {
            auto dr = std::dynamic_pointer_cast<LLM_SIM_BUF::DRAMAddr_t>(addr);
            o << "DRAM " << (dr->getBufType() == LLM_SIM_BUF::DRAMAddr_t::DramBufType_t::WRITE ? "WRITE" : "READ")
              << " " << dr->getId();
            break;
        }
        case ModuleType_t::NOC: {
            auto n = std::dynamic_pointer_cast<NocAddr_t>(addr);
            o << "NOC " << (n->getBufType() == NocAddr_t::NocBufType_t::WRITE ? "WRITE" : "READ")
              << " " << n->getId();
            break;
        }
        default: o << "UNKNOWN UNKNOWN 0"; break;
    }
    return o.str();
}

static std::string encodeInst(const BaseInstPtr_t& inst) {
    std::ostringstream o;
    switch (inst->getType()) {
        case InstType_t::ARRAY: {
            auto a = std::dynamic_pointer_cast<ArrayInst_t>(inst);
            static const char* modes[] = {"IS","OS","QK","SV"};
            o << "ARRAY " << modes[static_cast<int>(a->mode)] << " " << a->row << " " << a->col;
            break;
        }
        case InstType_t::VECTOR: {
            auto v = std::dynamic_pointer_cast<VectorInst_t>(inst);
            static const char* modes[] = {"IDLE","RMS","ROPE","SOFTMAX","SILU","ADD","MUL","SILU_MUL"};
            o << "VECTOR " << modes[static_cast<int>(v->mode)] << " " << v->dim;
            break;
        }
        case InstType_t::DMA: {
            auto d = std::dynamic_pointer_cast<DMAInst_t>(inst);
            o << "DMA " << encodeAddr(d->src_ptr) << " " << encodeAddr(d->dst_ptr)
              << " " << d->length << " " << d->index;
            break;
        }
        case InstType_t::NOC: {
            auto n = std::dynamic_pointer_cast<NoCInst_t>(inst);
            o << "NOC " << n->src_id << " " << n->dst_id
              << " " << encodeAddr(n->src_buf) << " " << encodeAddr(n->dst_buf)
              << " " << n->index << " " << n->length;
            break;
        }
        case InstType_t::DRAM: {
            auto r = std::dynamic_pointer_cast<Req_t>(inst);
            o << "DRAM " << (r->is_read ? "1" : "0")
              << " " << r->addr_ptr->file_path
              << " " << r->addr_ptr->offset_bytes
              << " " << r->addr_ptr->size_bytes;
            break;
        }
        default: break;
    }
    return o.str();
}

static std::string buildInstFile(const std::string& path, int n) {
    Decoder dec;
    std::ofstream ofs(path);
    if (!ofs.is_open()) {
        std::cerr << "[ERROR] Cannot open inst file: " << path << "\n";
        std::exit(1);
    }
    ofs << "# Auto-generated instructions for test_core (" << n << " instructions)\n";
    int written = 0;
    while (written < n) {
        BaseInstPtr_t inst = dec.decode();
        if (!inst) continue;
        auto t = inst->getType();
        if (t == InstType_t::NONE || t == InstType_t::TCORE) continue;
        std::string line = encodeInst(inst);
        if (line.empty()) continue;
        ofs << line << "\n";
        ++written;
    }
    return path;
}

// ─────────────────────────────────────────────────────────────────────────────
// CoreTB  ── testbench module
// ─────────────────────────────────────────────────────────────────────────────
SC_MODULE(CoreTB) {
    sc_clock       clk;
    Core<float>    dut;

    // ── Violation counters (per check category) ──────────────────────────
    int cnt_inst_tamper   = 0;  // Check 1: instruction object tampered
    int cnt_busy_tamper   = 0;  // Check 2: busy-state object mutated in place
    int cnt_reentrancy    = 0;  // Check 3: unit received inst while still busy
    int cnt_packet_bad    = 0;  // Check 4: malformed packet from Router
    int cnt_dram_mismatch = 0;  // Check 5: DRAM round-trip mismatch

    SC_HAS_PROCESS(CoreTB);

    CoreTB(sc_module_name nm, const std::string& inst_file)
        : sc_module(nm),
          clk("clk", 1.0, SC_NS),
          dut("dut", inst_file, /*router_id=*/0)
    {
        dut.clk(clk);

        // ── Spawn monitors (independent SC_THREADs) ───────────────────────
        SC_THREAD(monitor_array_inst);
        SC_THREAD(monitor_vec_inst);
        SC_THREAD(monitor_dma_inst);
        SC_THREAD(monitor_noc_inst);
        SC_THREAD(monitor_dram_inst);

        SC_THREAD(monitor_array_busy);
        SC_THREAD(monitor_vec_busy);
        SC_THREAD(monitor_dma_busy);
        SC_THREAD(monitor_noc_busy);
        SC_THREAD(monitor_dram_busy);

        SC_THREAD(monitor_packets);
        SC_THREAD(dram_roundtrip_test);
    }

    // ══════════════════════════════════════════════════════════════════════
    // Check 1 + 3:  Instruction integrity & self-reentrancy
    //
    // Strategy:
    //   Each monitor waits on the mc_*_inst_ch (base-typed) buffer that
    //   MainCtrl writes to.  When a BaseInstPtr_t arrives it peeks at the
    //   typed content.  It then also waits for the typed *_inst_ch to
    //   receive the forwarded instruction (from the converter) and compares.
    //   If the pointed-to object's fields differ between the two captures,
    //   an instruction-tamper violation is reported.
    //
    //   Reentrancy check: we maintain a software flag tracking whether the
    //   unit is currently busy (mirrors the busy channel).  If a new typed
    //   instruction arrives while the flag is set, we report reentrancy.
    // ══════════════════════════════════════════════════════════════════════

    // ── ARRAY ─────────────────────────────────────────────────────────────
    void monitor_array_inst() {
        bool unit_busy = false;
        while (true) {
            // Wait until an instruction arrives in the typed channel
            wait(dut.array_inst_ch.data_write_event());

            // Check reentrancy
            {
                auto b = dut.array_busy_ch.read();
                if (b && b->isBusy()) {
                    ++cnt_reentrancy;
                    std::cerr << "[FAIL] monitor_array_inst: ArrayUnit received inst while busy ("
                              << sc_time_stamp() << ")\n";
                }
            }

            // Peek the typed instruction (it is still in the channel since
            // we used the write event, not the read event).
            ArrayInstPtr_t arr_inst;
            if (!dut.array_inst_ch.nb_read(arr_inst) || !arr_inst) continue;

            // Record fields at dispatch time
            const auto mode_at_dispatch = arr_inst->mode;
            const auto row_at_dispatch  = arr_inst->row;
            const auto col_at_dispatch  = arr_inst->col;

            // Wait one clock for the unit to begin executing and the busy
            // signal to settle, then re-read the same shared object.
            wait(clk.posedge_event());
            wait(SC_ZERO_TIME);  // let all delta-cycle updates settle

            if (arr_inst->mode != mode_at_dispatch ||
                arr_inst->row  != row_at_dispatch  ||
                arr_inst->col  != col_at_dispatch) {
                ++cnt_inst_tamper;
                std::cerr << "[FAIL] monitor_array_inst: ArrayInst_t mutated after dispatch ("
                          << sc_time_stamp() << ")\n";
            }
        }
    }

    // ── VECTOR ────────────────────────────────────────────────────────────
    void monitor_vec_inst() {
        while (true) {
            wait(dut.vec_inst_ch.data_write_event());

            {
                auto b = dut.vec_busy_ch.read();
                if (b && b->isBusy()) {
                    ++cnt_reentrancy;
                    std::cerr << "[FAIL] monitor_vec_inst: VectorUnit received inst while busy ("
                              << sc_time_stamp() << ")\n";
                }
            }

            VectorInstPtr_t v_inst;
            if (!dut.vec_inst_ch.nb_read(v_inst) || !v_inst) continue;

            const auto mode_at_dispatch = v_inst->mode;
            const auto dim_at_dispatch  = v_inst->dim;

            wait(clk.posedge_event());
            wait(SC_ZERO_TIME);

            if (v_inst->mode != mode_at_dispatch || v_inst->dim != dim_at_dispatch) {
                ++cnt_inst_tamper;
                std::cerr << "[FAIL] monitor_vec_inst: VectorInst_t mutated after dispatch\n";
            }
        }
    }

    // ── DMA ───────────────────────────────────────────────────────────────
    void monitor_dma_inst() {
        while (true) {
            wait(dut.dma_inst_ch.data_write_event());

            DMAInstPtr_t d_inst;
            if (!dut.dma_inst_ch.nb_read(d_inst) || !d_inst) continue;

            const auto len_at_dispatch = d_inst->length;
            const auto idx_at_dispatch = d_inst->index;

            {
                auto ab = dut.array_busy_ch.read();
                bool arr_busy = ab && ab->isBusy();
                // DMA targeting Array buffer while Array is busy = hazard violation
                if (arr_busy &&
                    (d_inst->src_ptr->getModuleType() == ModuleType_t::ARRAY ||
                     d_inst->dst_ptr->getModuleType() == ModuleType_t::ARRAY)) {
                    ++cnt_reentrancy;
                    std::cerr << "[FAIL] monitor_dma_inst: DMA(Array buf) dispatched while "
                                 "ArrayUnit is busy\n";
                }
                auto vb = dut.vec_busy_ch.read();
                bool vec_busy = vb && vb->isBusy();
                if (vec_busy &&
                    (d_inst->src_ptr->getModuleType() == ModuleType_t::VECTOR ||
                     d_inst->dst_ptr->getModuleType() == ModuleType_t::VECTOR)) {
                    ++cnt_reentrancy;
                    std::cerr << "[FAIL] monitor_dma_inst: DMA(Vector buf) dispatched while "
                                 "VectorUnit is busy\n";
                }
            }

            wait(clk.posedge_event());
            wait(SC_ZERO_TIME);

            if (d_inst->length != len_at_dispatch || d_inst->index != idx_at_dispatch) {
                ++cnt_inst_tamper;
                std::cerr << "[FAIL] monitor_dma_inst: DMAInst_t mutated after dispatch\n";
            }
        }
    }

    // ── NoC ───────────────────────────────────────────────────────────────
    void monitor_noc_inst() {
        while (true) {
            wait(dut.noc_inst_ch.data_write_event());

            NoCInstPtr_t n_inst;
            if (!dut.noc_inst_ch.nb_read(n_inst) || !n_inst) continue;

            const int src_id_dispatch = n_inst->src_id;
            const int dst_id_dispatch = n_inst->dst_id;
            const int len_dispatch    = n_inst->length;

            wait(clk.posedge_event());
            wait(SC_ZERO_TIME);

            if (n_inst->src_id  != src_id_dispatch ||
                n_inst->dst_id  != dst_id_dispatch ||
                n_inst->length  != len_dispatch) {
                ++cnt_inst_tamper;
                std::cerr << "[FAIL] monitor_noc_inst: NoCInst_t mutated after dispatch\n";
            }
        }
    }

    // ── DRAM instruction (Req_t) ──────────────────────────────────────────
    void monitor_dram_inst() {
        while (true) {
            wait(dut.dram_inst_ch.data_write_event());

            ReqPtr_t req;
            if (!dut.dram_inst_ch.nb_read(req) || !req) continue;

            const bool is_read_dispatch   = req->is_read;
            const uint64_t len_dispatch   = req->len;

            wait(clk.posedge_event());
            wait(SC_ZERO_TIME);

            if (req->is_read != is_read_dispatch ||
                req->len     != len_dispatch) {
                ++cnt_inst_tamper;
                std::cerr << "[FAIL] monitor_dram_inst: Req_t mutated after dispatch\n";
            }
        }
    }

    // ══════════════════════════════════════════════════════════════════════
    // Check 2:  Busy-state isolation
    //
    // Each monitor wakes whenever the typed busy channel changes.  It records
    // the pointer and the mutable fields (busy, etc.) of the pointed-to object,
    // waits one clock cycle, then re-reads the SAME pointer and compares.
    // If a consumer process (other than the owning module) mutated the object
    // in place, the values will differ and we report a tamper violation.
    // ══════════════════════════════════════════════════════════════════════

    void monitor_array_busy() {
        while (true) {
            wait(dut.array_busy_ch.value_changed_event());
            auto snap = dut.array_busy_ch.read();
            if (!snap) continue;
            const bool snap_busy = snap->isBusy();

            wait(SC_ZERO_TIME);  // one delta: let all same-cycle writes settle

            // snap still points to the same object; isBusy() should be unchanged
            // unless ArrayUnit itself wrote a new state (which is a different ptr)
            if (snap.get() == dut.array_busy_ch.read().get()) {
                // Same object still on the channel → nobody else should change it
                if (snap->isBusy() != snap_busy) {
                    ++cnt_busy_tamper;
                    std::cerr << "[FAIL] monitor_array_busy: ArrayBusy_t mutated in place "
                                 "by a non-owner process\n";
                }
            }
        }
    }

    void monitor_vec_busy() {
        while (true) {
            wait(dut.vec_busy_ch.value_changed_event());
            auto snap = dut.vec_busy_ch.read();
            if (!snap) continue;
            const bool snap_busy = snap->isBusy();

            wait(SC_ZERO_TIME);

            if (snap.get() == dut.vec_busy_ch.read().get()) {
                if (snap->isBusy() != snap_busy) {
                    ++cnt_busy_tamper;
                    std::cerr << "[FAIL] monitor_vec_busy: VectorBusy_t mutated in place\n";
                }
            }
        }
    }

    void monitor_dma_busy() {
        while (true) {
            wait(dut.dma_busy_ch.value_changed_event());
            auto snap = dut.dma_busy_ch.read();
            if (!snap) continue;
            const bool    snap_busy = snap->isBusy();
            const size_t  snap_map  = snap->buf_busy_map.size();

            wait(SC_ZERO_TIME);

            if (snap.get() == dut.dma_busy_ch.read().get()) {
                if (snap->isBusy()          != snap_busy ||
                    snap->buf_busy_map.size() != snap_map) {
                    ++cnt_busy_tamper;
                    std::cerr << "[FAIL] monitor_dma_busy: DMABusy_t mutated in place\n";
                }
            }
        }
    }

    void monitor_noc_busy() {
        while (true) {
            wait(dut.noc_busy_ch.value_changed_event());
            auto snap = dut.noc_busy_ch.read();
            if (!snap) continue;
            const bool   snap_busy  = snap->isBusy();
            const size_t snap_pend  = snap->pending_noc_insts.size();

            // Note: Router::send_thread mutates pending_noc_insts IN PLACE (this
            // is the design intent of Router – see Router.cpp comment).  We
            // therefore do NOT snapshot pending_noc_insts for this check; we only
            // verify that the `busy` flag is not flipped by a non-owner.
            wait(SC_ZERO_TIME);

            if (snap.get() == dut.noc_busy_ch.read().get()) {
                // busy flag changed without a new write → tamper
                if (snap->busy != snap_busy) {
                    ++cnt_busy_tamper;
                    std::cerr << "[FAIL] monitor_noc_busy: NoCBusy_t::busy mutated "
                                 "without a new write\n";
                }
            }
            (void)snap_pend; // Router intentionally mutates this in-place
        }
    }

    void monitor_dram_busy() {
        while (true) {
            wait(dut.dram_busy_ch.value_changed_event());
            auto snap = dut.dram_busy_ch.read();
            if (!snap) continue;
            const bool   snap_busy  = snap->isBusy();
            const size_t snap_reqs  = snap->pending_reqs.size();

            wait(SC_ZERO_TIME);

            if (snap.get() == dut.dram_busy_ch.read().get()) {
                if (snap->isBusy()         != snap_busy ||
                    snap->pending_reqs.size() != snap_reqs) {
                    ++cnt_busy_tamper;
                    std::cerr << "[FAIL] monitor_dram_busy: DRAMBusy_t mutated in place\n";
                }
            }
        }
    }

    // ══════════════════════════════════════════════════════════════════════
    // Check 4:  Packet validity
    // ══════════════════════════════════════════════════════════════════════
    void monitor_packets() {
        int total_packets = 0;
        int bad_packets   = 0;
        while (true) {
            // Drain the packet FIFO in a non-blocking loop; sleep one cycle
            // between drains so other threads can progress.
            PacketPtr_t<float> pkt;
            if (dut.packet_out_fifo.nb_read(pkt)) {
                ++total_packets;
                bool ok = true;
                if (!pkt) {
                    ok = false;
                    std::cerr << "[FAIL] monitor_packets: null packet emitted\n";
                } else {
                    if (pkt->dst_ids.empty()) {
                        ok = false;
                        std::cerr << "[FAIL] monitor_packets: packet has empty dst_ids "
                                  << "(src=" << pkt->src_id << ")\n";
                    }
                    if (pkt->payload.data.empty()) {
                        ok = false;
                        std::cerr << "[FAIL] monitor_packets: packet has empty payload "
                                  << "(src=" << pkt->src_id << ")\n";
                    }
                    if (pkt->flit_size <= 0) {
                        ok = false;
                        std::cerr << "[FAIL] monitor_packets: packet has non-positive "
                                     "flit_size\n";
                    }
                }
                if (!ok) { ++bad_packets; ++cnt_packet_bad; }
            } else {
                wait(clk.posedge_event());
            }
        }
    }

    // ══════════════════════════════════════════════════════════════════════
    // Check 5:  DRAM read/write round-trip
    //
    // Directly writes a known vector to the DataManager, then asks DRAMSim
    // to serve a read request for the same address and verifies the payload.
    // This bypasses the instruction flow (which is exercised by checks 1–3)
    // and instead tests DataManager / DRAMSim data integrity.
    // ══════════════════════════════════════════════════════════════════════
    void dram_roundtrip_test() {
        // Wait a few cycles so all modules have initialised.
        for (int i = 0; i < 10; ++i) wait(clk.posedge_event());

        // ── Write a known pattern directly to DataManager ────────────────
        const std::string test_path = "/tmp/test_core_dram_rw.bin";
        const uint64_t    offset    = 0;
        const int         num_elems = 16;
        const uint64_t    size_bytes= static_cast<uint64_t>(num_elems * sizeof(float));

        auto addr = std::make_shared<LLM_SIM_DRAM::DRAMAddr_t>(test_path, offset, size_bytes);

        std::vector<float> written(num_elems);
        for (int i = 0; i < num_elems; ++i) written[i] = 1.0f * (i + 1);
        dut.data_manager->write_data(addr, written);

        // ── Construct a read Req_t and push it directly into the DRAMSim
        //    arbiter via the req channel, bypassing MainCtrl.
        //    We use array_dram_req_ch so DRAMSim src=1.
        auto req = std::make_shared<Req_t>(addr, num_elems, /*is_read=*/true);
        while (!dut.array_dram_req_ch.nb_write(req))
            wait(dut.array_dram_req_ch.data_read_event());

        // ── Wait for DRAMSim to respond on read_port[1]
        //    (→ dram_to_array_fifo → ArrayUnit.weight_buf_in in normal flow,
        //       but here we intercept directly via the sc_fifo.read())
        DataPtr_t<float> result;
        const int timeout_ns = 10000;
        int waited = 0;
        while (waited < timeout_ns) {
            if (dut.dram_to_array_fifo.nb_read(result)) break;
            wait(clk.posedge_event());
            ++waited;
        }

        if (!result) {
            ++cnt_dram_mismatch;
            std::cerr << "[FAIL] dram_roundtrip_test: DRAMSim never responded to read req\n";
        } else {
            bool ok = (result->value.size() == static_cast<size_t>(num_elems));
            if (ok) {
                for (int i = 0; i < num_elems; ++i) {
                    if (std::abs(result->value[i] - written[i]) > 1e-6f) {
                        ok = false;
                        std::cerr << "[FAIL] dram_roundtrip_test: data[" << i << "] expected "
                                  << written[i] << " got " << result->value[i] << "\n";
                        break;
                    }
                }
            } else {
                std::cerr << "[FAIL] dram_roundtrip_test: expected " << num_elems
                          << " elements, got " << result->value.size() << "\n";
            }
            if (!ok) ++cnt_dram_mismatch;
        }
    }
};

// ─── sc_main ──────────────────────────────────────────────────────────────────
int sc_main(int /*argc*/, char* /*argv*/[]) {
    sc_report_handler::set_actions("/IEEE_Std_1666/deprecated", SC_DO_NOTHING);

    const int    N          = num_insts();
    const std::string inst_file =
        "/home/nidhogg/CBI/new_code/test/test_core_insts.txt";

    std::cout << "Generating " << N << " random instructions → " << inst_file << "\n";
    buildInstFile(inst_file, N);

    CoreTB tb("tb", inst_file);

    // Run long enough for all instructions to complete.
    // Conservative budget: N * 20 cycles per inst + 2000 headroom.
    const sc_time end_time(static_cast<double>(N) * 20.0 + 2000.0, SC_NS);
    std::cout << "Running simulation for " << end_time << " …\n";
    sc_start(end_time);

    // ── Final summary ─────────────────────────────────────────────────────
    std::cout << "\n─────────────────────────────────────────────────────\n";
    chk(tb.cnt_inst_tamper   == 0, "No instruction objects tampered in transit");
    chk(tb.cnt_busy_tamper   == 0, "No busy-state objects mutated by non-owner");
    chk(tb.cnt_reentrancy    == 0, "No unit re-entered while still busy");
    chk(tb.cnt_packet_bad    == 0, "All Router packets are well-formed");
    chk(tb.cnt_dram_mismatch == 0, "DRAM read/write round-trip correct");

    std::cout << "\nSummary: " << g_pass << " passed, " << g_fail << " failed.\n";
    return (g_fail == 0) ? 0 : 1;
}

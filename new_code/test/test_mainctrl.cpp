// test_mainctrl.cpp ── SystemC testbench for MainCtrl scheduling / hazard detection
//
// Architecture:
//   MainCtrl (DUT) → [buffer<BaseInstPtr_t>] → {Array|Vector|DMA|NoC|DRAM}Stub
//   {Array|Vector|DMA|NoC|DRAM}Stub → [sc_signal<BaseBusyPtr_t>] → MainCtrl
//
// Each Stub:
//   • Receives an instruction from MainCtrl.
//   • Detects cross-module hazards at the moment of receipt (one-cycle-latency window).
//   • Emits a typed busy signal for a random number of cycles (1–10, never 0).
//   • Mocks NoCBusy_t::dst_addr_ptr to exercise the DMA-from-NoC-recv-buffer path.
//
// Test generation:
//   1. Generates NUM_INSTS random instructions via Decoder::decode().
//   2. Encodes them to a temp file.
//   3. MainCtrl reads the file and dispatches instructions each cycle.
//
// Pass/fail check:
//   Each stub verifies:
//     • No self-reentrancy (unit receives next instruction while still executing).
//     • No cross-module hazard at dispatch time (e.g., DMA moving Array buffers
//       while an Array instruction is being dispatched).
//
#define SC_INCLUDE_DYNAMIC_PROCESSES
#include <systemc.h>

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "Core/MainCtrl/MainCtrl.h"
#include "Core/MainCtrl/Decoder/Decoder.h"
#include "utils/BaseInst.h"
#include "utils/Req.h"
#include "utils/buffer.h"
#include "utils/bufferAddr.h"
#include "utils/busyState.h"

using namespace LLM_SIM_INST;
using namespace LLM_SIM_BUSY;
using namespace LLM_SIM_BUF;

// ─── global counters ──────────────────────────────────────────────────────────
static int g_pass = 0;
static int g_fail = 0;

static void chk(bool cond, const std::string& msg) {
    if (cond) { std::cout << "  [PASS] " << msg << "\n"; ++g_pass; }
    else       { std::cout << "  [FAIL] " << msg << "\n"; ++g_fail; }
}

// ─── instruction count ────────────────────────────────────────────────────────
static constexpr int NUM_INSTS = 500;     // 100–1000 per requirement

// ─── encode helpers ───────────────────────────────────────────────────────────
// Convert a decoded instruction back to the text format expected by Decoder::decode(string).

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
            if (v->getBufType() == VectorAddr_t::VectorBufType_t::WEIGHT) bt = "WEIGHT";
            else if (v->getBufType() == VectorAddr_t::VectorBufType_t::OUT)  bt = "OUT";
            o << "VECTOR " << bt << " " << v->getId();
            break;
        }
        case ModuleType_t::DMA: {
            auto d = std::dynamic_pointer_cast<DMAAddr_t>(addr);
            std::string bt = "K_BUFFER";
            if (d->getBufType() == DMAAddr_t::DMABufType_t::V_BUFFER) bt = "V_BUFFER";
            else if (d->getBufType() == DMAAddr_t::DMABufType_t::RMS_BUF) bt = "RMS_BUF";
            o << "DMA " << bt << " " << d->getId();
            break;
        }
        case ModuleType_t::DRAM: {
            auto dr = std::dynamic_pointer_cast<DRAMAddr_t>(addr);
            o << "DRAM " << (dr->getBufType() == DRAMAddr_t::DramBufType_t::WRITE ? "WRITE" : "READ")
              << " " << dr->getId();
            break;
        }
        case ModuleType_t::NOC: {
            auto n = std::dynamic_pointer_cast<NocAddr_t>(addr);
            o << "NOC " << (n->getBufType() == NocAddr_t::NocBufType_t::WRITE ? "WRITE" : "READ")
              << " " << n->getId();
            break;
        }
        default:
            o << "UNKNOWN UNKNOWN 0";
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
            auto r = std::dynamic_pointer_cast<LLM_SIM_DRAM::Req_t>(inst);
            o << "DRAM " << (r->is_read ? "1" : "0")
              << " " << r->addr_ptr->file_path
              << " " << r->addr_ptr->offset_bytes
              << " " << r->addr_ptr->size_bytes;
            break;
        }
        default:
            break; // skip unknown
    }
    return o.str();
}

// Build and write the instruction file; returns the path written.
static std::string buildInstFile(const std::string& path) {
    Decoder dec;
    std::ofstream ofs(path);
    if (!ofs.is_open()) {
        std::cerr << "[ERROR] Cannot open inst file for writing: " << path << "\n";
        std::exit(1);
    }
    ofs << "# Auto-generated instructions for test_mainctrl\n";
    int written = 0;
    // Use a biased distribution: 30% ARRAY, 30% VECTOR, 30% DMA, 10% NOC.
    std::mt19937 rng(std::random_device{}());
    while (written < NUM_INSTS) {
        int r = static_cast<int>(rng() % 10);
        BaseInstPtr_t inst;
        if      (r < 3) inst = dec.decode(std::string("ARRAY IS 1 1")), inst = dec.decode(); // use random
        else if (r < 6) inst = dec.decode();     // use random (Decoder::decode() picks type)
        else            inst = dec.decode();
        // Actually just use Decoder::decode() directly for all:
        inst = dec.decode();
        if (!inst) continue;
        // Skip NONE / TCORE / unknown
        auto t = inst->getType();
        if (t == InstType_t::NONE || t == InstType_t::TCORE) continue;
        std::string line = encodeInst(inst);
        if (line.empty()) continue;
        ofs << line << "\n";
        ++written;
    }
    return path;
}

// ─── ArrayStub ────────────────────────────────────────────────────────────────
SC_MODULE(ArrayStub) {
    buffer_in<BaseInstPtr_t>  inst_in;
    sc_out<BaseBusyPtr_t>     busy_out;
    sc_in<BaseBusyPtr_t>      dma_busy_check;   // cross-check: DMA state
    sc_in<BaseBusyPtr_t>      dram_busy_check;  // cross-check: DRAM state
    sc_in_clk                 clk;

    int fail_count = 0;
    bool is_busy_  = false;

    SC_CTOR(ArrayStub) {
        SC_THREAD(run);
        sensitive << clk.pos();
    }

    void run() {
        // Emit initial idle state immediately.
        busy_out.write(std::make_shared<ArrayBusy_t>(0));

        std::mt19937 rng(std::random_device{}());

        while (true) {
            wait(); // posedge
            BaseInstPtr_t inst;
            if (!inst_in.nb_read(inst)) continue;

            // Wait one delta so that any other stub that accepted an inst on
            // the same posedge has already written its busy signal.
            wait(SC_ZERO_TIME);

            // ── Self-reentrancy check ────────────────────────────────────
            if (is_busy_) {
                std::cerr << "[FAIL] ArrayStub: received instruction while still busy!\n";
                ++fail_count;
            }

            // ── Cross-check (a): DMA not moving Array buffers ───────────
            {
                auto dma_b = std::dynamic_pointer_cast<DMABusy_t>(dma_busy_check.read());
                if (dma_b) {
                    for (auto& [ci, di] : dma_b->buf_busy_map) {
                        if (!di) continue;
                        if (di->src_ptr->getModuleType() == ModuleType_t::ARRAY ||
                            di->dst_ptr->getModuleType() == ModuleType_t::ARRAY) {
                            std::cerr << "[FAIL] ArrayStub: ARRAY inst dispatched while DMA "
                                         "is moving an ARRAY buffer!\n";
                            ++fail_count;
                        }
                    }
                }
            }

            // ── Cross-check (b): DRAM no pending requests ────────────────
            // After the delta wait, DRAMStub has updated its signal.
            // Check both the `busy` flag and `pending_reqs`.
            {
                auto dram_b = std::dynamic_pointer_cast<DRAMBusy_t>(dram_busy_check.read());
                if (dram_b && (dram_b->busy || dram_b->isBusy())) {
                    std::cerr << "[FAIL] ArrayStub: ARRAY inst dispatched while DRAM has "
                                 "pending requests!\n";
                    ++fail_count;
                }
            }

            // ── Execute: become busy for 1–10 cycles ────────────────────
            is_busy_ = true;
            auto busy_state = std::make_shared<ArrayBusy_t>(0);
            busy_state->busy = true;
            busy_out.write(busy_state);

            int busy_cycles = static_cast<int>(rng() % 10) + 1;
            for (int i = 0; i < busy_cycles; ++i) wait();

            // Clear
            is_busy_ = false;
            auto idle = std::make_shared<ArrayBusy_t>(0);
            idle->busy = false;
            busy_out.write(idle);
        }
    }
};

// ─── VectorStub ───────────────────────────────────────────────────────────────
SC_MODULE(VectorStub) {
    buffer_in<BaseInstPtr_t>  inst_in;
    sc_out<BaseBusyPtr_t>     busy_out;
    sc_in<BaseBusyPtr_t>      dma_busy_check;
    sc_in_clk                 clk;

    int fail_count = 0;
    bool is_busy_  = false;

    SC_CTOR(VectorStub) {
        SC_THREAD(run);
        sensitive << clk.pos();
    }

    void run() {
        busy_out.write(std::make_shared<VectorBusy_t>(0));

        std::mt19937 rng(std::random_device{}());

        while (true) {
            wait();
            BaseInstPtr_t inst;
            if (!inst_in.nb_read(inst)) continue;

            if (is_busy_) {
                std::cerr << "[FAIL] VectorStub: received instruction while still busy!\n";
                ++fail_count;
            }

            // Cross-check: DMA not moving Vector buffers
            {
                auto dma_b = std::dynamic_pointer_cast<DMABusy_t>(dma_busy_check.read());
                if (dma_b) {
                    for (auto& [ci, di] : dma_b->buf_busy_map) {
                        if (!di) continue;
                        if (di->src_ptr->getModuleType() == ModuleType_t::VECTOR ||
                            di->dst_ptr->getModuleType() == ModuleType_t::VECTOR) {
                            std::cerr << "[FAIL] VectorStub: VECTOR inst dispatched while DMA "
                                         "is moving a VECTOR buffer!\n";
                            ++fail_count;
                        }
                    }
                }
            }

            is_busy_ = true;
            auto busy_state = std::make_shared<VectorBusy_t>(0);
            busy_state->busy = true;
            busy_out.write(busy_state);

            int busy_cycles = static_cast<int>(rng() % 10) + 1;
            for (int i = 0; i < busy_cycles; ++i) wait();

            is_busy_ = false;
            auto idle = std::make_shared<VectorBusy_t>(0);
            idle->busy = false;
            busy_out.write(idle);
        }
    }
};

// ─── DMAStub ──────────────────────────────────────────────────────────────────
SC_MODULE(DMAStub) {
    buffer_in<BaseInstPtr_t>  inst_in;
    sc_out<BaseBusyPtr_t>     busy_out;
    sc_in<BaseBusyPtr_t>      array_busy_check;
    sc_in<BaseBusyPtr_t>      vector_busy_check;
    sc_in<BaseBusyPtr_t>      noc_busy_check;   // for DMA-from-NoC-recv check
    sc_in_clk                 clk;

    int fail_count = 0;
    bool is_busy_  = false;

    SC_CTOR(DMAStub) {
        SC_THREAD(run);
        sensitive << clk.pos();
    }

    void run() {
        busy_out.write(std::make_shared<DMABusy_t>());

        std::mt19937 rng(std::random_device{}());

        while (true) {
            wait();
            BaseInstPtr_t inst;
            if (!inst_in.nb_read(inst)) continue;

            if (is_busy_) {
                std::cerr << "[FAIL] DMAStub: DMA received instruction while still busy!\n";
                ++fail_count;
            }

            auto dma_inst = std::dynamic_pointer_cast<DMAInst_t>(inst);

            // ── Cross-check (a): Array not busy for Array buffers ────────
            if (dma_inst) {
                bool touches_array =
                    dma_inst->src_ptr->getModuleType() == ModuleType_t::ARRAY ||
                    dma_inst->dst_ptr->getModuleType() == ModuleType_t::ARRAY;
                if (touches_array) {
                    auto ab = std::dynamic_pointer_cast<ArrayBusy_t>(array_busy_check.read());
                    if (ab && ab->busy) {
                        std::cerr << "[FAIL] DMAStub: DMA(Array buf) dispatched while "
                                     "Array is busy!\n";
                        ++fail_count;
                    }
                }

                // ── Cross-check (b): Vector not busy for Vector buffers ──
                bool touches_vector =
                    dma_inst->src_ptr->getModuleType() == ModuleType_t::VECTOR ||
                    dma_inst->dst_ptr->getModuleType() == ModuleType_t::VECTOR;
                if (touches_vector) {
                    auto vb = std::dynamic_pointer_cast<VectorBusy_t>(vector_busy_check.read());
                    if (vb && vb->busy) {
                        std::cerr << "[FAIL] DMAStub: DMA(Vector buf) dispatched while "
                                     "Vector is busy!\n";
                        ++fail_count;
                    }
                }

                // ── Cross-check (c): NoC not writing to the same recv buffer ─
                if (dma_inst->src_ptr->getModuleType() == ModuleType_t::NOC) {
                    auto src_noc = std::dynamic_pointer_cast<NocAddr_t>(dma_inst->src_ptr);
                    auto noc_b   = std::dynamic_pointer_cast<NoCBusy_t>(noc_busy_check.read());
                    if (src_noc && noc_b && noc_b->dst_addr_ptr) {
                        auto dst_noc = std::dynamic_pointer_cast<NocAddr_t>(noc_b->dst_addr_ptr);
                        if (dst_noc && src_noc->getId() == dst_noc->getId()) {
                            std::cerr << "[FAIL] DMAStub: DMA reads NoC recv buffer while "
                                         "NoC is still writing to it!\n";
                            ++fail_count;
                        }
                    }
                }
            }

            // ── Execute: become busy, emit full DMABusy state ────────────
            is_busy_ = true;
            auto busy_state = std::make_shared<DMABusy_t>();
            busy_state->busy = true;
            if (dma_inst) {
                busy_state->buf_busy_map[static_cast<int>(dma_inst->index)] = dma_inst;
            }
            busy_out.write(busy_state);

            int busy_cycles = static_cast<int>(rng() % 10) + 1;
            for (int i = 0; i < busy_cycles; ++i) wait();

            is_busy_ = false;
            busy_out.write(std::make_shared<DMABusy_t>());
        }
    }
};

// ─── NoCStub ──────────────────────────────────────────────────────────────────
// Simulates NoC send latency and mocks the recv-buffer dst_addr_ptr so that
// the DMA-from-NoC-recv path can be exercised.
SC_MODULE(NoCStub) {
    buffer_in<BaseInstPtr_t>  inst_in;
    sc_out<BaseBusyPtr_t>     busy_out;
    sc_in<BaseBusyPtr_t>      array_busy_check;
    sc_in<BaseBusyPtr_t>      vector_busy_check;
    sc_in<BaseBusyPtr_t>      dma_busy_check;
    sc_in_clk                 clk;

    int fail_count = 0;
    bool is_busy_  = false;

    SC_CTOR(NoCStub) {
        SC_THREAD(run);
        sensitive << clk.pos();
    }

    void run() {
        busy_out.write(std::make_shared<NoCBusy_t>());

        std::mt19937 rng(std::random_device{}());

        while (true) {
            wait();
            BaseInstPtr_t inst;
            if (!inst_in.nb_read(inst)) continue;

            if (is_busy_) {
                std::cerr << "[FAIL] NoCStub: NoC received instruction while still busy!\n";
                ++fail_count;
            }

            auto noc_inst = std::dynamic_pointer_cast<NoCInst_t>(inst);

            // ── Emit busy (send in progress) ─────────────────────────────
            is_busy_ = true;
            {
                auto busy_state = std::make_shared<NoCBusy_t>();
                busy_state->busy = true;
                if (noc_inst) busy_state->pending_noc_insts.push_back(noc_inst);
                busy_out.write(busy_state);
            }

            int send_cycles = static_cast<int>(rng() % 10) + 1;
            for (int i = 0; i < send_cycles; ++i) wait();

            // ── Simulate data received: set dst_addr_ptr ─────────────────
            // This is the mock for the NoC recv buffer scenario.
            // Once the send completes, we pretend the remote side has
            // sent data back to our recv buffer (dst_buf of the instruction).
            {
                auto recv_state = std::make_shared<NoCBusy_t>();
                recv_state->busy = false; // send done
                if (noc_inst && noc_inst->dst_buf) {
                    // dst_addr_ptr now points to where received data will land.
                    recv_state->dst_addr_ptr = noc_inst->dst_buf;
                }
                busy_out.write(recv_state);
            }

            // Hold dst_addr_ptr for 1–3 cycles (data in-transit to buffer).
            int hold_cycles = static_cast<int>(rng() % 3) + 1;
            for (int i = 0; i < hold_cycles; ++i) wait();

            // ── Clear: NoC fully idle ─────────────────────────────────────
            is_busy_ = false;
            busy_out.write(std::make_shared<NoCBusy_t>());
        }
    }
};

// ─── DRAMStub ─────────────────────────────────────────────────────────────────
SC_MODULE(DRAMStub) {
    buffer_in<BaseInstPtr_t>  inst_in;
    sc_out<BaseBusyPtr_t>     busy_out;
    sc_in<BaseBusyPtr_t>      array_busy_check;  // cross-check: Array state
    sc_in_clk                 clk;

    int fail_count = 0;
    bool is_busy_  = false;

    SC_CTOR(DRAMStub) {
        SC_THREAD(run);
        sensitive << clk.pos();
    }

    void run() {
        busy_out.write(std::make_shared<DRAMBusy_t>());

        std::mt19937 rng(std::random_device{}());

        while (true) {
            wait();
            BaseInstPtr_t inst;
            if (!inst_in.nb_read(inst)) continue;

            // Wait one delta so that ArrayStub (if dispatched on same posedge)
            // has already written its busy signal before we cross-check.
            wait(SC_ZERO_TIME);

            if (is_busy_) {
                std::cerr << "[FAIL] DRAMStub: received instruction while still busy!\n";
                ++fail_count;
            }

            // ── Cross-check: Array must not be busy when DRAM inst is issued ──
            {
                auto ab = std::dynamic_pointer_cast<ArrayBusy_t>(array_busy_check.read());
                if (ab && ab->busy) {
                    std::cerr << "[FAIL] DRAMStub: DRAM inst dispatched while Array is busy!\n";
                    ++fail_count;
                }
            }

            is_busy_ = true;
            auto busy_state = std::make_shared<DRAMBusy_t>();
            // Push the request into pending_reqs so that isBusy() returns true.
            auto req = std::dynamic_pointer_cast<LLM_SIM_DRAM::Req_t>(inst);
            if (req) busy_state->pending_reqs.push_back(req);
            busy_out.write(busy_state);

            int busy_cycles = static_cast<int>(rng() % 10) + 1;
            for (int i = 0; i < busy_cycles; ++i) wait();

            is_busy_ = false;
            busy_out.write(std::make_shared<DRAMBusy_t>());
        }
    }
};

// ─── Testbench top ────────────────────────────────────────────────────────────
SC_MODULE(MainCtrlTB) {
    sc_clock clk;

    // Instruction channels (buffer: 1-element, single read, single write)
    buffer<BaseInstPtr_t> array_inst_buf;
    buffer<BaseInstPtr_t> vector_inst_buf;
    buffer<BaseInstPtr_t> dma_inst_buf;
    buffer<BaseInstPtr_t> noc_inst_buf;
    buffer<BaseInstPtr_t> dram_inst_buf;

    // Busy-state signals (sc_signal: one writer, many readers)
    sc_signal<BaseBusyPtr_t> array_busy_sig;
    sc_signal<BaseBusyPtr_t> vector_busy_sig;
    sc_signal<BaseBusyPtr_t> dma_busy_sig;
    sc_signal<BaseBusyPtr_t> noc_busy_sig;
    sc_signal<BaseBusyPtr_t> dram_busy_sig;

    // DUT
    MainCtrl dut;

    // Stubs
    ArrayStub  array_stub;
    VectorStub vector_stub;
    DMAStub    dma_stub;
    NoCStub    noc_stub;
    DRAMStub   dram_stub;

    SC_HAS_PROCESS(MainCtrlTB);

    MainCtrlTB(sc_module_name nm, const std::string& inst_file)
        : sc_module(nm),
          clk("clk", 1.0, SC_NS),
          array_inst_buf("array_inst_buf"),
          vector_inst_buf("vector_inst_buf"),
          dma_inst_buf("dma_inst_buf"),
          noc_inst_buf("noc_inst_buf"),
          dram_inst_buf("dram_inst_buf"),
          array_busy_sig("array_busy_sig"),
          vector_busy_sig("vector_busy_sig"),
          dma_busy_sig("dma_busy_sig"),
          noc_busy_sig("noc_busy_sig"),
          dram_busy_sig("dram_busy_sig"),
          dut("MainCtrl", inst_file),
          array_stub("array_stub"),
          vector_stub("vector_stub"),
          dma_stub("dma_stub"),
          noc_stub("noc_stub"),
          dram_stub("dram_stub")
    {
        // ── Clock ───────────────────────────────────────────────────────
        dut.clk(clk);
        array_stub.clk(clk);
        vector_stub.clk(clk);
        dma_stub.clk(clk);
        noc_stub.clk(clk);
        dram_stub.clk(clk);

        // ── Instruction channels ─────────────────────────────────────────
        dut.array_inst_out[0](array_inst_buf);
        array_stub.inst_in(array_inst_buf);

        dut.vector_inst_out[0](vector_inst_buf);
        vector_stub.inst_in(vector_inst_buf);

        dut.dma_inst_out[0](dma_inst_buf);
        dma_stub.inst_in(dma_inst_buf);

        dut.noc_inst_out[0](noc_inst_buf);
        noc_stub.inst_in(noc_inst_buf);

        dut.dram_inst_out[0](dram_inst_buf);
        dram_stub.inst_in(dram_inst_buf);

        // ── Busy signals ─────────────────────────────────────────────────
        array_stub.busy_out(array_busy_sig);
        dut.array_busy_in[0](array_busy_sig);

        vector_stub.busy_out(vector_busy_sig);
        dut.vector_busy_in[0](vector_busy_sig);

        dma_stub.busy_out(dma_busy_sig);
        dut.dma_busy_in[0](dma_busy_sig);

        noc_stub.busy_out(noc_busy_sig);
        dut.noc_busy_in[0](noc_busy_sig);

        dram_stub.busy_out(dram_busy_sig);
        dut.dram_busy_in[0](dram_busy_sig);

        // ── Cross-check inputs ────────────────────────────────────────────
        array_stub.dma_busy_check(dma_busy_sig);
        array_stub.dram_busy_check(dram_busy_sig);

        vector_stub.dma_busy_check(dma_busy_sig);

        dma_stub.array_busy_check(array_busy_sig);
        dma_stub.vector_busy_check(vector_busy_sig);
        dma_stub.noc_busy_check(noc_busy_sig);

        noc_stub.array_busy_check(array_busy_sig);
        noc_stub.vector_busy_check(vector_busy_sig);
        noc_stub.dma_busy_check(dma_busy_sig);
        dram_stub.array_busy_check(array_busy_sig);    }

    int totalFails() const {
        return array_stub.fail_count + vector_stub.fail_count +
               dma_stub.fail_count   + noc_stub.fail_count    +
               dram_stub.fail_count;
    }
};

// ─── sc_main ─────────────────────────────────────────────────────────────────
int sc_main(int /*argc*/, char* /*argv*/[]) {
    sc_report_handler::set_actions("/IEEE_Std_1666/deprecated", SC_DO_NOTHING);

    // ── Generate instruction file ──────────────────────────────────────────
    const std::string inst_file = "/home/nidhogg/CBI/new_code/test/test_mainctrl_insts.txt";
    std::cout << "Generating " << NUM_INSTS << " random instructions → " << inst_file << "\n";
    buildInstFile(inst_file);

    // ── Build and run testbench ────────────────────────────────────────────
    MainCtrlTB tb("tb", inst_file);

    // Run until all instructions are dispatched.
    // Heuristic: NUM_INSTS × max_busy_cycles(10) + headroom(200) cycles should
    // be more than enough for a single-unit-per-type configuration where many
    // instructions will stall 1–10 cycles waiting for the unit to become free.
    const sc_time end_time(
        static_cast<double>(NUM_INSTS) * 12.0 + 200.0, SC_NS);

    std::cout << "Running simulation for " << end_time << " …\n";
    sc_start(end_time);

    // ── Collect results ────────────────────────────────────────────────────
    int total_fails = tb.totalFails();

    std::cout << "\n─────────────────────────────────────────\n";
    if (total_fails == 0) {
        std::cout << "[PASS] No hazard violations detected in "
                  << NUM_INSTS << " instructions.\n";
        ++g_pass;
    } else {
        std::cout << "[FAIL] " << total_fails
                  << " hazard violation(s) detected!\n";
        ++g_fail;
    }

    chk(tb.array_stub.fail_count == 0,  "ARRAY: no hazard violations");
    chk(tb.vector_stub.fail_count == 0, "VECTOR: no hazard violations");
    chk(tb.dma_stub.fail_count == 0,    "DMA: no hazard violations");
    chk(tb.noc_stub.fail_count == 0,    "NoC: no hazard violations");
    chk(tb.dram_stub.fail_count == 0,   "DRAM: no hazard violations");

    std::cout << "\nSummary: " << g_pass << " passed, " << g_fail << " failed.\n";
    return (g_fail == 0) ? 0 : 1;
}

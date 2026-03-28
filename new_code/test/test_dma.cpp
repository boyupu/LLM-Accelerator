// test_dma.cpp ── SystemC testbench for DMA<float>
//
// Port connection policy:
//   sc_vector<sc_in>  / sc_vector<sc_out>  →  sc_buffer<T> per slot
//   sc_out<DMABusyPtr_t>                   →  sc_buffer<DMABusyPtr_t>
//   buffer_in<DMAInstPtr_t>                →  buffer<DMAInstPtr_t>
//
// Note: avoid "using namespace LLM_SIM_INST" — InstType_t is a plain enum
// that brings its DMA enumerator into scope, conflicting with class DMA<T>.

#define SC_INCLUDE_DYNAMIC_PROCESSES
#include <systemc.h>
#include <cmath>
#include <iostream>
#include <memory>
#include <vector>

#include "Core/DMA/DMA.h"
#include "Core/DMA/dma_params.h"
#include "utils/BaseInst.h"
#include "utils/Data.h"
#include "utils/buffer.h"
#include "utils/bufferAddr.h"
#include "utils/busyState.h"

// Careful: do NOT use "using namespace LLM_SIM_INST" — it pollutes DMA name.
using namespace LLM_SIM_DATA;
using namespace LLM_SIM_BUF;
using namespace LLM_SIM_BUSY;

// Aliases for readability
using DataF    = DataPtr_t<float>;
using DMAInstP = LLM_SIM_INST::DMAInstPtr_t;
using DMAInst  = LLM_SIM_INST::DMAInst_t;

// ─── pass/fail counters ───────────────────────────────────────────────────────
static int g_pass = 0, g_fail = 0;
static void chk(bool cond, const std::string& msg) {
    if (cond) { std::cout << "  [PASS] " << msg << "\n"; ++g_pass; }
    else       { std::cout << "  [FAIL] " << msg << "\n"; ++g_fail; }
}

// ─── testbench ────────────────────────────────────────────────────────────────
SC_MODULE(DMATB) {
    sc_clock clk;

    // in_bufs: sc_buffer per slot (DMA reads FROM these)
    //   [0]=ARRAY::OUT  [1]=VECTOR::OUT  [2]=DRAM::READ  [3]=NOC::READ
    sc_buffer<DataF> in_ch0, in_ch1, in_ch2, in_ch3;

    // out_bufs: sc_buffer per slot (DMA writes INTO these)
    //   [0]=ARRAY::IN  [1]=VECTOR::IN  [2]=VECTOR::WEIGHT
    //   [3]=DRAM::WRITE  [4]=NOC::WRITE
    sc_buffer<DataF> out_ch0, out_ch1, out_ch2, out_ch3, out_ch4;

    // dma_busy → sc_buffer
    sc_buffer<DMABusyPtr_t> busy_buf;

    // inst_in → buffer
    buffer<DMAInstP> inst_buf;

    DMA<float> dut;  // global namespace: no conflict now

    SC_HAS_PROCESS(DMATB);

    DMATB(sc_module_name nm)
        : sc_module(nm), clk("clk", 1.0, SC_NS),
          in_ch0("in_ch0"), in_ch1("in_ch1"),
          in_ch2("in_ch2"), in_ch3("in_ch3"),
          out_ch0("out_ch0"), out_ch1("out_ch1"), out_ch2("out_ch2"),
          out_ch3("out_ch3"), out_ch4("out_ch4"),
          busy_buf("busy_buf"), inst_buf("inst_buf"),
          dut("dut")
    {
        dut.clk(clk);

        // bind sc_vector<sc_in> element by element to sc_buffer
        dut.in_bufs[0](in_ch0);
        dut.in_bufs[1](in_ch1);
        dut.in_bufs[2](in_ch2);
        dut.in_bufs[3](in_ch3);

        // bind sc_vector<sc_out> element by element to sc_buffer
        dut.out_bufs[0](out_ch0);
        dut.out_bufs[1](out_ch1);
        dut.out_bufs[2](out_ch2);
        dut.out_bufs[3](out_ch3);
        dut.out_bufs[4](out_ch4);

        dut.dma_busy(busy_buf);
        dut.inst_in(inst_buf);

        SC_THREAD(run_tests);
    }

    // Helper: make a DataPtr_t<float> filled with a value
    static DataF make_data(std::size_t n, float val = 0.f) {
        auto p = std::make_shared<Data_t<float>>();
        p->value.assign(n, val);
        return p;
    }
    static DataF make_iota(std::size_t n, float start = 1.f) {
        auto p = std::make_shared<Data_t<float>>();
        p->value.resize(n);
        for (std::size_t i = 0; i < n; ++i) p->value[i] = start + float(i);
        return p;
    }

    // Wait until DMA has at least one active channel (want_active=true) or is fully idle (false)
    bool wait_active(bool want_active, int timeout_ns = 200000) {
        for (int i = 0; i < timeout_ns; ++i) {
            auto b = busy_buf.read();
            bool active = b && !b->buf_busy_map.empty();
            if (active == want_active) return true;
            wait(1, SC_NS);
        }
        return false;
    }

    bool send_inst(const std::string& label,
                   BaseAddrPtr_t src, BaseAddrPtr_t dst,
                   std::size_t length, std::size_t index = 0) {
        std::cout << "\n── " << label << " (len=" << length << ") ──\n";
        auto inst = std::make_shared<DMAInst>(src, dst, length, index);
        chk(inst_buf.nb_write(inst), label + ": inst written");
        chk(wait_active(true),  label + ": dma_busy HIGH");
        chk(wait_active(false), label + ": dma_busy LOW (done)");
        return true;
    }

    void run_tests() {
        wait(5, SC_NS); // let DUT init (run() writes initial dma_busy)

        const std::size_t N = 8;

        // ── TEST 1: DRAM:READ → ARRAY:IN ─────────────────────────────────────
        {
            in_ch2.write(make_iota(N, 1.f));  // DRAM READ port
            wait(2, SC_NS);

            auto src = std::make_shared<DRAMAddr_t>(0, DRAMAddr_t::DramBufType_t::READ);
            auto dst = std::make_shared<ArrayAddr_t>(0, ArrayAddr_t::ArrayBufType_t::IN);
            send_inst("DRAM:READ -> ARRAY:IN", src, dst, N);

            auto out = out_ch0.read();  // ARRAY IN port
            chk(out != nullptr, "DRAM->ARRAY: output not null");
            if (out) {
                bool ok = ((int)out->value.size() >= (int)N);
                if (ok) for (std::size_t i = 0; i < N; ++i)
                    if (std::abs(out->value[i] - float(i + 1)) > 1e-6f) { ok = false; break; }
                chk(ok, "DRAM->ARRAY: values [1..N] correct");
            }
        }
        wait(2, SC_NS);

        // ── TEST 2: ARRAY:OUT → DMA K_BUFFER ─────────────────────────────────
        {
            in_ch0.write(make_iota(N, 10.f));  // ARRAY OUT port
            wait(2, SC_NS);

            auto src = std::make_shared<ArrayAddr_t>(0, ArrayAddr_t::ArrayBufType_t::OUT);
            auto dst = std::make_shared<DMAAddr_t>(0, DMAAddr_t::DMABufType_t::K_BUFFER);
            send_inst("ARRAY:OUT -> DMA K_BUFFER", src, dst, N);
            chk(true, "ARRAY:OUT->K_BUFFER: no crash");
        }
        wait(2, SC_NS);

        // ── TEST 3: DMA K_BUFFER → VECTOR:IN ─────────────────────────────────
        // K_BUFFER has {10, 11, ..., 17} from Test 2
        {
            auto src = std::make_shared<DMAAddr_t>(0, DMAAddr_t::DMABufType_t::K_BUFFER);
            auto dst = std::make_shared<VectorAddr_t>(0, VectorAddr_t::VectorBufType_t::IN);
            send_inst("DMA K_BUFFER -> VECTOR:IN", src, dst, N);

            auto out = out_ch1.read();  // VECTOR IN port
            chk(out != nullptr, "K_BUFFER->VECTOR: output not null");
            if (out) {
                bool ok = ((int)out->value.size() >= (int)N);
                if (ok) for (std::size_t i = 0; i < N; ++i)
                    if (std::abs(out->value[i] - float(10 + i)) > 1e-6f) { ok = false; break; }
                chk(ok, "K_BUFFER->VECTOR: values {10..17} correct");
            }
        }
        wait(2, SC_NS);

        // ── TEST 4: Parallel channels ─────────────────────────────────────────
        {
            in_ch1.write(make_data(N, 1.f));  // VECTOR OUT
            in_ch3.write(make_data(N, 2.f));  // NOC READ
            wait(2, SC_NS);

            auto inst1 = std::make_shared<DMAInst>(
                std::make_shared<VectorAddr_t>(0, VectorAddr_t::VectorBufType_t::OUT),
                std::make_shared<ArrayAddr_t>(0, ArrayAddr_t::ArrayBufType_t::IN),
                N, 0);
            auto inst2 = std::make_shared<DMAInst>(
                std::make_shared<NocAddr_t>(0, NocAddr_t::NocBufType_t::READ),
                std::make_shared<DRAMAddr_t>(0, DRAMAddr_t::DramBufType_t::WRITE),
                N, 0);

            std::cout << "\n── Parallel channels (NUM_MAX_CHANNEL="
                      << LLM_SIM_DMA::NUM_MAX_CHANNEL << ") ──\n";
            chk(inst_buf.nb_write(inst1), "Parallel: inst1 written");
            wait(2, SC_NS);
            chk(inst_buf.nb_write(inst2), "Parallel: inst2 written");

            chk(wait_active(true),  "Parallel: dma_busy HIGH");
            chk(wait_active(false), "Parallel: dma_busy LOW (both done)");
        }

        std::cout << "\n=== DMA test summary: "
                  << g_pass << " passed, " << g_fail << " failed ===\n";
        sc_stop();
    }
};

int sc_main(int argc, char* argv[]) {
    DMATB tb("tb");
    sc_start();
    return (g_fail == 0) ? 0 : 1;
}

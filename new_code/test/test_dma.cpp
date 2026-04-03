// test_dma.cpp ── SystemC testbench for DMA<float>
//
// Port layout (post DRAM/NoC fifo refactor):
//   in_bufs  [2]:  [0]=ARRAY::OUT , [1]=VECTOR::OUT
//   out_bufs [3]:  [0]=ARRAY::IN  , [1]=VECTOR::IN , [2]=VECTOR::WEIGHT
//   dram_req_out   – sc_fifo_out<ReqPtr_t>            (DUT  → TB  req monitor)
//   dram_read_in   – sc_fifo_in<DataF>                (TB   → DUT simulated DRAM data)
//   dram_write_out – sc_fifo_out<DataF>               (DUT  → TB  write data monitor)
//   noc_recv_in    – sc_fifo_in<DataF>                (TB   → DUT Router delivery)
//   noc_send_out   – sc_fifo_out<DataF>               (DUT  → TB  data to Router)
//   noc_inst_out   – buffer_out<NoCInstPtr_t>         (DUT  → TB  routing instruction)
//
// Avoid "using namespace LLM_SIM_INST" – pollutes "DMA" name.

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
#include "utils/Req.h"
#include "NoC_sim/noc_utils.h"

using namespace LLM_SIM_DATA;
using namespace LLM_SIM_BUF;
using namespace LLM_SIM_BUSY;

using DataF    = DataPtr_t<float>;
using DMAInstP = LLM_SIM_INST::DMAInstPtr_t;
using DMAInst  = LLM_SIM_INST::DMAInst_t;
using NoCInstP = LLM_SIM_INST::NoCInstPtr_t;
using NoCInst  = LLM_SIM_INST::NoCInst_t;

// ─── pass/fail counters ───────────────────────────────────────────────────────
static int g_pass = 0, g_fail = 0;
static void chk(bool cond, const std::string& msg) {
    if (cond) { std::cout << "  [PASS] " << msg << "\n"; ++g_pass; }
    else       { std::cout << "  [FAIL] " << msg << "\n"; ++g_fail; }
}

// ─── testbench ────────────────────────────────────────────────────────────────
SC_MODULE(DMATB) {
    sc_clock clk;

    // in_bufs: [0]=ARRAY::OUT, [1]=VECTOR::OUT
    sc_buffer<DataF> in_ch0, in_ch1;

    // out_bufs: [0]=ARRAY::IN, [1]=VECTOR::IN, [2]=VECTOR::WEIGHT
    sc_buffer<DataF> out_ch0, out_ch1, out_ch2;

    // dma_busy, inst_in
    sc_buffer<DMABusyPtr_t> busy_buf;
    buffer<DMAInstP>        inst_buf;

    // DRAM sc_fifo channels (capacity 16 – prevents dead-lock on small transfers)
    sc_fifo<LLM_SIM_DRAM::ReqPtr_t> dram_req_fifo;   // DUT writes  → TB monitors
    sc_fifo<DataF>                   dram_read_fifo;  // TB writes   → DUT reads
    sc_fifo<DataF>                   dram_write_fifo; // DUT writes  → TB monitors

    // NoC channels
    sc_fifo<DataF>   noc_recv_fifo;  // TB writes   → DUT reads (simulated Router delivery)
    sc_fifo<DataF>   noc_send_fifo;  // DUT writes  → TB reads  (data heading to Router)
    buffer<NoCInstP> noc_inst_buf;   // DUT writes  → TB reads  (routing instruction)

    DMA<float> dut;

    SC_HAS_PROCESS(DMATB);

    DMATB(sc_module_name nm)
        : sc_module(nm), clk("clk", 1.0, SC_NS),
          in_ch0("in_ch0"), in_ch1("in_ch1"),
          out_ch0("out_ch0"), out_ch1("out_ch1"), out_ch2("out_ch2"),
          busy_buf("busy_buf"), inst_buf("inst_buf"),
          dram_req_fifo("dram_req_fifo", 16),
          dram_read_fifo("dram_read_fifo", 16),
          dram_write_fifo("dram_write_fifo", 16),
          noc_recv_fifo("noc_recv_fifo", 16),
          noc_send_fifo("noc_send_fifo", 16),
          noc_inst_buf("noc_inst_buf"),
          dut("dut")
    {
        dut.clk(clk);

        // in_bufs: ARRAY::OUT=0, VECTOR::OUT=1
        dut.in_bufs[0](in_ch0);
        dut.in_bufs[1](in_ch1);

        // out_bufs: ARRAY::IN=0, VECTOR::IN=1, VECTOR::WEIGHT=2
        dut.out_bufs[0](out_ch0);
        dut.out_bufs[1](out_ch1);
        dut.out_bufs[2](out_ch2);

        dut.dma_busy(busy_buf);
        dut.inst_in(inst_buf);

        // DRAM fifo ports
        dut.dram_req_out(dram_req_fifo);
        dut.dram_read_in(dram_read_fifo);
        dut.dram_write_out(dram_write_fifo);

        // NoC fifo + buffer ports
        dut.noc_recv_in(noc_recv_fifo);
        dut.noc_send_out(noc_send_fifo);
        dut.noc_inst_out(noc_inst_buf);

        SC_THREAD(run_tests);
    }

    // ── helpers ──────────────────────────────────────────────────────────────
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

    // Wait until DMA busy state matches want_active (true=busy, false=idle)
    bool wait_active(bool want_active, int timeout_ns = 200000) {
        for (int i = 0; i < timeout_ns; ++i) {
            auto b = busy_buf.read();
            bool active = b && !b->buf_busy_map.empty();
            if (active == want_active) return true;
            wait(1, SC_NS);
        }
        return false;
    }

    // Send a normal (non-DRAM/non-NoC) DMAInst and wait for completion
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
        wait(5, SC_NS); // let DUT initialise

        const std::size_t N = 8;

        // ── TEST 1: ARRAY:OUT → DMA K_BUFFER ─────────────────────────────────
        // Normal TransChannel path (unchanged from original design)
        {
            in_ch0.write(make_iota(N, 10.f));
            wait(2, SC_NS);

            auto src = std::make_shared<ArrayAddr_t>(0, ArrayAddr_t::ArrayBufType_t::OUT);
            auto dst = std::make_shared<DMAAddr_t>(0, DMAAddr_t::DMABufType_t::K_BUFFER);
            send_inst("ARRAY:OUT -> DMA K_BUFFER", src, dst, N);
            chk(true, "ARRAY:OUT->K_BUFFER: no crash");
        }
        wait(2, SC_NS);

        // ── TEST 2: DMA K_BUFFER → VECTOR:IN ─────────────────────────────────
        // K_BUFFER contains {10, 11, …, 17} from Test 1
        {
            auto src = std::make_shared<DMAAddr_t>(0, DMAAddr_t::DMABufType_t::K_BUFFER);
            auto dst = std::make_shared<VectorAddr_t>(0, VectorAddr_t::VectorBufType_t::IN);
            send_inst("DMA K_BUFFER -> VECTOR:IN", src, dst, N);

            auto out = out_ch1.read();
            chk(out != nullptr, "K_BUFFER->VECTOR: output not null");
            if (out) {
                bool ok = ((int)out->value.size() >= (int)N);
                if (ok) for (std::size_t i = 0; i < N; ++i)
                    if (std::abs(out->value[i] - float(10 + i)) > 1e-6f) { ok = false; break; }
                chk(ok, "K_BUFFER->VECTOR: values {10..17} correct");
            }
        }
        wait(2, SC_NS);

        // ── TEST 3: DRAM READ → ARRAY:IN ─────────────────────────────────────
        // Pre-fill dram_read_fifo so dram_thread can immediately satisfy chunks.
        // DUT writes the Req to dram_req_fifo; TB drains it afterwards to verify.
        {
            std::cout << "\n── DRAM READ -> ARRAY:IN (len=" << N << ") ──\n";

            // Simulate DRAMSim delivering the whole payload as one chunk
            dram_read_fifo.write(make_iota(N, 1.f));
            wait(2, SC_NS);

            auto dram_addr = std::make_shared<LLM_SIM_DRAM::DRAMAddr_t>(
                "/dev/null", 0, N * sizeof(float));
            auto req = std::make_shared<LLM_SIM_DRAM::Req_t>(dram_addr, N, /*is_read=*/true);
            auto dst = std::make_shared<ArrayAddr_t>(0, ArrayAddr_t::ArrayBufType_t::IN);
            auto inst = std::make_shared<DMAInst>(req, dst, /*index=*/0);

            chk(inst_buf.nb_write(inst), "DRAM READ: inst written");
            chk(wait_active(true),  "DRAM READ: dma_busy HIGH");
            chk(wait_active(false), "DRAM READ: dma_busy LOW (done)");

            // Verify the Req DUT emitted
            LLM_SIM_DRAM::ReqPtr_t req_out;
            chk(dram_req_fifo.nb_read(req_out), "DRAM READ: req present on dram_req_out");
            if (req_out) {
                chk(req_out->is_read,      "DRAM READ: req.is_read = true");
                chk(req_out->len == N,     "DRAM READ: req.len = N");
            }

            // Verify data reached ARRAY::IN
            auto out = out_ch0.read();
            chk(out != nullptr, "DRAM READ->ARRAY: output not null");
            if (out) {
                bool ok = ((int)out->value.size() >= (int)N);
                if (ok) for (std::size_t i = 0; i < N; ++i)
                    if (std::abs(out->value[i] - float(i + 1)) > 1e-6f) { ok = false; break; }
                chk(ok, "DRAM READ->ARRAY: values {1..N} correct");
            }
        }
        wait(2, SC_NS);

        // ── TEST 4: NoC RECV – noc_recv_in → VECTOR:IN ───────────────────────
        // The Router delivers a DataPtr via noc_recv_in; DMA moves it to dst.
        // Uses DMAInst RECV constructor (src_ptr=nullptr → noc_thread RECV path).
        {
            std::cout << "\n── NoC RECV -> VECTOR:IN (len=" << N << ") ──\n";

            // Pre-fill the simulated Router delivery
            noc_recv_fifo.write(make_iota(N, 20.f));
            wait(2, SC_NS);

            auto noc_src_buf = std::make_shared<NocAddr_t>(1, NocAddr_t::NocBufType_t::READ);
            auto noc_dst_buf = std::make_shared<VectorAddr_t>(0, VectorAddr_t::VectorBufType_t::IN);
            auto noc_inst = std::make_shared<NoCInst>(
                /*src_id=*/1, /*dst_id=*/0,
                noc_src_buf, noc_dst_buf,
                /*index=*/0, /*length=*/static_cast<int>(N));
            noc_inst->cast_type = LLM_SIM_NOC::CastType::UNICAST;

            // DMAInst RECV constructor: src_ptr=nullptr → noc_thread chooses RECV path
            auto inst = std::make_shared<DMAInst>(noc_inst, noc_dst_buf, N, /*index=*/0);

            chk(inst_buf.nb_write(inst), "NoC RECV: inst written");
            chk(wait_active(true),  "NoC RECV: dma_busy HIGH");
            chk(wait_active(false), "NoC RECV: dma_busy LOW (done)");

            auto out = out_ch1.read();
            chk(out != nullptr, "NoC RECV->VECTOR: output not null");
            if (out) {
                bool ok = ((int)out->value.size() >= (int)N);
                if (ok) for (std::size_t i = 0; i < N; ++i)
                    if (std::abs(out->value[i] - float(20 + i)) > 1e-6f) { ok = false; break; }
                chk(ok, "NoC RECV->VECTOR: values {20..27} correct");
            }
        }
        wait(2, SC_NS);

        // ── TEST 5: NoC SEND – ARRAY:OUT → noc_send_out + noc_inst_out ────────
        // Verifies the newly added noc_inst_out port:
        //   • DMA must write the NoCInstPtr  to noc_inst_out  (buffer_out)
        //   • DMA must write the DataPtr     to noc_send_out  (sc_fifo_out)
        // Uses DMAInst SEND constructor (src_ptr != nullptr → noc_thread SEND path).
        {
            std::cout << "\n── NoC SEND ARRAY:OUT -> Router (len=" << N << ") ──\n";

            in_ch0.write(make_iota(N, 30.f));
            wait(2, SC_NS);

            auto noc_src_buf = std::make_shared<ArrayAddr_t>(0, ArrayAddr_t::ArrayBufType_t::OUT);
            auto noc_dst_buf = std::make_shared<NocAddr_t>(1, NocAddr_t::NocBufType_t::WRITE);
            auto noc_inst = std::make_shared<NoCInst>(
                /*src_id=*/0, /*dst_id=*/1,
                noc_src_buf, noc_dst_buf,
                /*index=*/0, /*length=*/static_cast<int>(N));
            noc_inst->cast_type = LLM_SIM_NOC::CastType::UNICAST;

            // DMAInst SEND constructor: src_ptr=ARRAY::OUT, noc_inst_ptr set
            auto inst = std::make_shared<DMAInst>(noc_src_buf, noc_inst, N, /*index=*/0);

            chk(inst_buf.nb_write(inst), "NoC SEND: inst written");
            chk(wait_active(true),  "NoC SEND: dma_busy HIGH");
            chk(wait_active(false), "NoC SEND: dma_busy LOW (done)");

            // ── Verify noc_inst_out ───────────────────────────────────────────
            NoCInstP received_inst;
            chk(noc_inst_buf.nb_read(received_inst),
                "NoC SEND: noc_inst_out has data (NoCInstPtr written)");
            if (received_inst) {
                chk(received_inst->dst_id == 1,
                    "NoC SEND: noc_inst.dst_id = 1");
                chk(received_inst->src_id == 0,
                    "NoC SEND: noc_inst.src_id = 0");
                chk(received_inst->cast_type == LLM_SIM_NOC::CastType::UNICAST,
                    "NoC SEND: noc_inst.cast_type = UNICAST");
                chk(static_cast<std::size_t>(received_inst->length) == N,
                    "NoC SEND: noc_inst.length = N");
            }

            // ── Verify noc_send_out ───────────────────────────────────────────
            DataF sent_data;
            chk(noc_send_fifo.nb_read(sent_data),
                "NoC SEND: noc_send_out has data (DataPtr written)");
            if (sent_data) {
                bool ok = ((int)sent_data->value.size() >= (int)N);
                if (ok) for (std::size_t i = 0; i < N; ++i)
                    if (std::abs(sent_data->value[i] - float(30 + i)) > 1e-6f) { ok = false; break; }
                chk(ok, "NoC SEND: data values {30..37} correct");
            }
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


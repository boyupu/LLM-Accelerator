// test_dma.cpp ── SystemC testbench for DMA<float>
//
// Port layout (simplified DRAM/NoC – data-only fifos, timing modelled inside DMA):
//   in_bufs  [2]:  [0]=ARRAY::OUT , [1]=VECTOR::OUT
//   out_bufs [3]:  [0]=ARRAY::IN  , [1]=VECTOR::IN , [2]=VECTOR::WEIGHT
//   dram_read_in   – sc_fifo_in <DataF>  (TB   → DUT: simulated DRAM read data)
//   dram_write_out – sc_fifo_out<DataF>  (DUT  → TB:  DRAM write payload monitor)
//   noc_recv_in    – sc_fifo_in <DataF>  (TB   → DUT: simulated Router delivery)
//   noc_send_out   – sc_fifo_out<DataF>  (DUT  → TB:  NoC send payload monitor)
//
// Transfer type is inferred from src/dst addr types inside DMA:
//   src=DRAMAddr  → DRAM read  (wait for dram_read_in,  then cal_lat cycles, then move)
//   dst=DRAMAddr  → DRAM write (cal_lat cycles,          then push to dram_write_out)
//   src=NocAddr   → NoC recv   (wait for noc_recv_in,   then cal_lat cycles, then move)
//   dst=NocAddr   → NoC send   (cal_lat cycles,          then push to noc_send_out)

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

using namespace LLM_SIM_DATA;
using namespace LLM_SIM_BUF;
using namespace LLM_SIM_BUSY;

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

    // in_bufs: [0]=ARRAY::OUT, [1]=VECTOR::OUT
    sc_buffer<DataF> in_ch0, in_ch1;

    // out_bufs: [0]=ARRAY::IN, [1]=VECTOR::IN, [2]=VECTOR::WEIGHT
    sc_buffer<DataF> out_ch0, out_ch1, out_ch2;

    // dma_busy, inst_in
    sc_buffer<DMABusyPtr_t> busy_buf;
    buffer<DMAInstP>        inst_buf;

    // DRAM data fifos (cap 16 – prevents dead-lock on small transfers)
    sc_fifo<DataF> dram_read_fifo;  // TB writes  → DUT reads  (simulated DRAM read data)
    sc_fifo<DataF> dram_write_fifo; // DUT writes → TB reads   (DRAM write payload)

    // NoC data fifos
    sc_fifo<DataF> noc_recv_fifo;   // TB writes  → DUT reads  (simulated Router delivery)
    sc_fifo<DataF> noc_send_fifo;   // DUT writes → TB reads   (NoC send payload)

    DMA<float> dut;

    SC_HAS_PROCESS(DMATB);

    DMATB(sc_module_name nm)
        : sc_module(nm), clk("clk", 1.0, SC_NS),
          in_ch0("in_ch0"), in_ch1("in_ch1"),
          out_ch0("out_ch0"), out_ch1("out_ch1"), out_ch2("out_ch2"),
          busy_buf("busy_buf"), inst_buf("inst_buf"),
          dram_read_fifo("dram_read_fifo", 16),
          dram_write_fifo("dram_write_fifo", 16),
          noc_recv_fifo("noc_recv_fifo", 16),
          noc_send_fifo("noc_send_fifo", 16),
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

        // DRAM data ports
        dut.dram_read_in(dram_read_fifo);
        dut.dram_write_out(dram_write_fifo);

        // NoC data ports
        dut.noc_recv_in(noc_recv_fifo);
        dut.noc_send_out(noc_send_fifo);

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

    // Expected latency: overhead + max(ceil(len/RBW), ceil(len/WBW))
    static uint64_t expected_lat(std::size_t len) {
        using namespace LLM_SIM_DMA;
        uint64_t rl = (len + RBW - 1) / RBW;
        uint64_t wl = (len + WBW - 1) / WBW;
        return overhead + std::max(rl, wl);
    }

    // Wait until DMA busy matches want_active; return false on timeout
    bool wait_active(bool want_active, int timeout_ns = 200000) {
        for (int i = 0; i < timeout_ns; ++i) {
            auto b = busy_buf.read();
            bool active = b && !b->buf_busy_map.empty();
            if (active == want_active) return true;
            wait(1, SC_NS);
        }
        return false;
    }

    // Wait for busy_buf to show a DRAM or NoC addr as busy / not busy
    bool wait_addr_busy(BaseAddrPtr_t addr, bool want_busy, int timeout_ns = 200000) {
        for (int i = 0; i < timeout_ns; ++i) {
            auto b = busy_buf.read();
            bool is_busy = b && b->isBusy(addr);
            if (is_busy == want_busy) return true;
            wait(1, SC_NS);
        }
        return false;
    }

    // Send a DMAInst and wait for it to complete (busy HIGH then LOW)
    bool send_and_wait(const std::string& label,
                       BaseAddrPtr_t src, BaseAddrPtr_t dst,
                       std::size_t len, std::size_t idx = 0) {
        std::cout << "\n── " << label << " (len=" << len << ") ──\n";
        auto inst = std::make_shared<DMAInst>(src, dst, len, idx);
        chk(inst_buf.nb_write(inst), label + ": inst written");
        chk(wait_active(true),  label + ": dma_busy HIGH");
        chk(wait_active(false), label + ": dma_busy LOW (done)");
        return true;
    }

    void run_tests() {
        wait(5, SC_NS); // let DUT initialise

        const std::size_t N   = 8;
        const uint64_t    LAT = expected_lat(N); // 5+1 = 6 cycles for N=8,RBW=WBW=8

        // ── TEST 1: ARRAY:OUT → DMA K_BUFFER  (normal transfer) ──────────────
        {
            in_ch0.write(make_iota(N, 10.f));
            wait(2, SC_NS);

            auto src = std::make_shared<ArrayAddr_t>(0, ArrayAddr_t::ArrayBufType_t::OUT);
            auto dst = std::make_shared<DMAAddr_t>(0, DMAAddr_t::DMABufType_t::K_BUFFER);
            send_and_wait("ARRAY:OUT -> DMA K_BUFFER", src, dst, N);
            chk(true, "ARRAY:OUT->K_BUFFER: no crash");
        }
        wait(2, SC_NS);

        // ── TEST 2: DMA K_BUFFER → VECTOR:IN  (normal transfer) ──────────────
        {
            auto src = std::make_shared<DMAAddr_t>(0, DMAAddr_t::DMABufType_t::K_BUFFER);
            auto dst = std::make_shared<VectorAddr_t>(0, VectorAddr_t::VectorBufType_t::IN);
            send_and_wait("DMA K_BUFFER -> VECTOR:IN", src, dst, N);

            auto out = out_ch1.read();
            chk(out != nullptr, "K_BUFFER->VECTOR: output not null");
            if (out) {
                bool ok = (out->value.size() >= N);
                if (ok) for (std::size_t i = 0; i < N; ++i)
                    if (std::abs(out->value[i] - float(10 + i)) > 1e-6f) { ok = false; break; }
                chk(ok, "K_BUFFER->VECTOR: values {10..17} correct");
            }
        }
        wait(2, SC_NS);

        // ── TEST 3: DRAM WRITE – ARRAY:OUT → DRAM ────────────────────────────
        // DMA should:  wait LAT cycles (timer), then push payload to dram_write_out
        // The DRAM buffer (WRITE) must appear busy while the channel is active.
        {
            std::cout << "\n── DRAM WRITE ARRAY:OUT -> DRAM (len=" << N
                      << ", expected_lat=" << LAT << ") ──\n";

            in_ch0.write(make_iota(N, 40.f)); // source data
            wait(2, SC_NS);

            auto src_arr  = std::make_shared<ArrayAddr_t>(0, ArrayAddr_t::ArrayBufType_t::OUT);
            auto dst_dram = std::make_shared<DRAMAddr_t>(0, DRAMAddr_t::DramBufType_t::WRITE);
            auto inst = std::make_shared<DMAInst>(src_arr, dst_dram, N, 0);

            chk(inst_buf.nb_write(inst), "DRAM WRITE: inst written");

            // busy must be raised
            chk(wait_addr_busy(dst_dram, true),  "DRAM WRITE: DRAMAddr(WRITE) busy HIGH");

            // wait for completion
            chk(wait_active(false), "DRAM WRITE: dma_busy LOW (done)");

            // payload must have arrived in dram_write_fifo
            DataF payload;
            chk(dram_write_fifo.nb_read(payload), "DRAM WRITE: payload in dram_write_out");
            if (payload) {
                chk(payload->value.size() == N, "DRAM WRITE: payload size == N");
                bool ok = true;
                for (std::size_t i = 0; i < N; ++i)
                    if (std::abs(payload->value[i] - float(40 + i)) > 1e-6f) { ok = false; break; }
                chk(ok, "DRAM WRITE: payload values {40..47} correct");
            }
        }
        wait(2, SC_NS);

        // ── TEST 4: DRAM READ – DRAM → ARRAY:IN ──────────────────────────────
        // DMA should:  wait for dram_read_in data, then LAT cycles, then move to ARRAY:IN.
        // The DRAM buffer (READ) must appear busy while the channel is active.
        {
            std::cout << "\n── DRAM READ DRAM -> ARRAY:IN (len=" << N
                      << ", expected_lat=" << LAT << ") ──\n";

            auto src_dram = std::make_shared<DRAMAddr_t>(0, DRAMAddr_t::DramBufType_t::READ);
            auto dst_arr  = std::make_shared<ArrayAddr_t>(0, ArrayAddr_t::ArrayBufType_t::IN);
            auto inst = std::make_shared<DMAInst>(src_dram, dst_arr, N, 0);

            chk(inst_buf.nb_write(inst), "DRAM READ: inst written");
            chk(wait_addr_busy(src_dram, true), "DRAM READ: DRAMAddr(READ) busy HIGH");

            // deliver DRAM read data a few cycles later (simulates DRAM latency)
            wait(3, SC_NS);
            dram_read_fifo.write(make_iota(N, 1.f));

            chk(wait_active(false), "DRAM READ: dma_busy LOW (done)");

            auto out = out_ch0.read();
            chk(out != nullptr, "DRAM READ->ARRAY: output not null");
            if (out) {
                chk(out->value.size() == N, "DRAM READ->ARRAY: output size == N");
                bool ok = true;
                for (std::size_t i = 0; i < N; ++i)
                    if (std::abs(out->value[i] - float(i + 1)) > 1e-6f) { ok = false; break; }
                chk(ok, "DRAM READ->ARRAY: values {1..N} correct");
            }
        }
        wait(2, SC_NS);

        // ── TEST 5: NoC SEND – ARRAY:OUT → NoC ───────────────────────────────
        // DMA should:  wait LAT cycles (timer), then push payload to noc_send_out.
        // The NoC buffer (WRITE) must appear busy while the channel is active.
        {
            std::cout << "\n── NoC SEND ARRAY:OUT -> NoC (len=" << N
                      << ", expected_lat=" << LAT << ") ──\n";

            in_ch0.write(make_iota(N, 30.f));
            wait(2, SC_NS);

            auto src_arr = std::make_shared<ArrayAddr_t>(0, ArrayAddr_t::ArrayBufType_t::OUT);
            auto dst_noc = std::make_shared<NocAddr_t>(0, NocAddr_t::NocBufType_t::WRITE);
            auto inst = std::make_shared<DMAInst>(src_arr, dst_noc, N, 0);

            chk(inst_buf.nb_write(inst), "NoC SEND: inst written");
            chk(wait_addr_busy(dst_noc, true),  "NoC SEND: NocAddr(WRITE) busy HIGH");
            chk(wait_active(false), "NoC SEND: dma_busy LOW (done)");

            DataF sent;
            chk(noc_send_fifo.nb_read(sent), "NoC SEND: payload in noc_send_out");
            if (sent) {
                chk(sent->value.size() == N, "NoC SEND: payload size == N");
                bool ok = true;
                for (std::size_t i = 0; i < N; ++i)
                    if (std::abs(sent->value[i] - float(30 + i)) > 1e-6f) { ok = false; break; }
                chk(ok, "NoC SEND: payload values {30..37} correct");
            }
        }
        wait(2, SC_NS);

        // ── TEST 6: NoC RECV – NoC → VECTOR:IN ───────────────────────────────
        // DMA should:  wait for noc_recv_in data, then LAT cycles, then move to VECTOR:IN.
        // The NoC buffer (READ) must appear busy while the channel is active.
        {
            std::cout << "\n── NoC RECV NoC -> VECTOR:IN (len=" << N
                      << ", expected_lat=" << LAT << ") ──\n";

            auto src_noc = std::make_shared<NocAddr_t>(0, NocAddr_t::NocBufType_t::READ);
            auto dst_vec = std::make_shared<VectorAddr_t>(0, VectorAddr_t::VectorBufType_t::IN);
            auto inst = std::make_shared<DMAInst>(src_noc, dst_vec, N, 0);

            chk(inst_buf.nb_write(inst), "NoC RECV: inst written");
            chk(wait_addr_busy(src_noc, true), "NoC RECV: NocAddr(READ) busy HIGH");

            // Router delivers the packet a few cycles later
            wait(3, SC_NS);
            noc_recv_fifo.write(make_iota(N, 20.f));

            chk(wait_active(false), "NoC RECV: dma_busy LOW (done)");

            auto out = out_ch1.read();
            chk(out != nullptr, "NoC RECV->VECTOR: output not null");
            if (out) {
                chk(out->value.size() == N, "NoC RECV->VECTOR: output size == N");
                bool ok = true;
                for (std::size_t i = 0; i < N; ++i)
                    if (std::abs(out->value[i] - float(20 + i)) > 1e-6f) { ok = false; break; }
                chk(ok, "NoC RECV->VECTOR: values {20..27} correct");
            }
        }
        wait(2, SC_NS);

        // ── TEST 7: Two channels in parallel (DRAM WRITE + NoC RECV) ─────────
        // Both should run concurrently and each consume one sem slot.
        {
            std::cout << "\n── Parallel: DRAM WRITE + NoC RECV (len=" << N << ") ──\n";

            in_ch0.write(make_iota(N, 50.f)); // source for DRAM write
            wait(2, SC_NS);

            auto src_arr  = std::make_shared<ArrayAddr_t>(0, ArrayAddr_t::ArrayBufType_t::OUT);
            auto dst_dram = std::make_shared<DRAMAddr_t>(0, DRAMAddr_t::DramBufType_t::WRITE);
            auto inst_dw  = std::make_shared<DMAInst>(src_arr, dst_dram, N, 0);

            auto src_noc  = std::make_shared<NocAddr_t>(0, NocAddr_t::NocBufType_t::READ);
            auto dst_vec  = std::make_shared<VectorAddr_t>(0, VectorAddr_t::VectorBufType_t::IN);
            auto inst_nr  = std::make_shared<DMAInst>(src_noc, dst_vec, N, 0);

            // Dispatch both (NUM_MAX_CHANNEL = 2, so both fit)
            chk(inst_buf.nb_write(inst_dw), "Parallel: DRAM WRITE inst written");
            wait(1, SC_NS); // let DMA consume the first inst slot
            chk(inst_buf.nb_write(inst_nr), "Parallel: NoC RECV  inst written");

            // Deliver NoC data
            wait(2, SC_NS);
            noc_recv_fifo.write(make_iota(N, 60.f));

            // Wait for both to finish
            chk(wait_active(false, 500), "Parallel: both channels done");

            // Check DRAM write payload
            DataF dw_payload;
            chk(dram_write_fifo.nb_read(dw_payload), "Parallel: DRAM write payload present");
            if (dw_payload) {
                bool ok = (dw_payload->value.size() == N);
                if (ok) for (std::size_t i = 0; i < N; ++i)
                    if (std::abs(dw_payload->value[i] - float(50 + i)) > 1e-6f) { ok = false; break; }
                chk(ok, "Parallel: DRAM write values {50..57} correct");
            }

            // Check NoC recv destination
            auto nr_out = out_ch1.read();
            chk(nr_out != nullptr, "Parallel: NoC recv output not null");
            if (nr_out) {
                bool ok = (nr_out->value.size() == N);
                if (ok) for (std::size_t i = 0; i < N; ++i)
                    if (std::abs(nr_out->value[i] - float(60 + i)) > 1e-6f) { ok = false; break; }
                chk(ok, "Parallel: NoC recv values {60..67} correct");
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

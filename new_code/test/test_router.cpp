// test_router.cpp -- SystemC testbench for Router<float>
//
// Port connection policy:
//   sc_fifo_in / sc_fifo_out  →  sc_fifo<T>
//   fifo_in (custom)          →  fifo<T>    (implements fifo_read_if<T>)
//   buffer_in                 →  buffer<T>
//   sc_out                    →  sc_buffer<T>
//
// Tests:
//   0. Idle busy: dst_addr_ptr == nullptr after init
//   1. Send path (send_thread): Data + NoCInst → correctly-formed Packet;
//      pending_noc_insts grows and contains the dispatched NoCInst
//   2. Recv path (recv_thread): Packet → busy (dst_addr_ptr) → Data → idle (nullptr)
//   3. Concurrent: send + receive fire simultaneously in independent threads
//   4. Multiple sequential sends
//   5. Send-side NoCBusy_t tracking: each send appends its NoCInst to
//      pending_noc_insts; isBusy(addr) reflects the count

#define SC_INCLUDE_DYNAMIC_PROCESSES
#include <systemc.h>
#include <iostream>
#include <memory>
#include <vector>
#include <string>

#include "NoC_sim/Router/Router.h"
#include "utils/Data.h"
#include "utils/BaseInst.h"
#include "utils/bufferAddr.h"
#include "utils/busyState.h"
#include "utils/buffer.h"
#include "utils/fifo.h"

// ─── pass / fail counters ──────────────────────────────────────────────────
static int g_pass = 0, g_fail = 0;
static void chk(bool cond, const std::string& msg) {
    if (cond) { std::cout << "  [PASS] " << msg << "\n"; ++g_pass; }
    else       { std::cout << "  [FAIL] " << msg << "\n"; ++g_fail; }
}

// ─── testbench ─────────────────────────────────────────────────────────────
SC_MODULE(RouterTB) {
    sc_clock clk;

    // ── Channels connected to Router ports ────────────────────────────────
    // send_in_ports  (sc_fifo_in)  ← testbench writes here
    sc_fifo<LLM_SIM_DATA::DataPtr_t<float>>     send_in_fifo;
    // send_out_packet (sc_fifo_out) → testbench reads here
    sc_fifo<LLM_SIM_NOC::PacketPtr_t<float>>    send_out_fifo;
    // recv_in_packet  (fifo_in)    ← testbench writes here (custom fifo channel)
    fifo<LLM_SIM_NOC::PacketPtr_t<float>>       recv_in_fifo;
    // recv_out_ports  (sc_fifo_out) → testbench reads here
    sc_fifo<LLM_SIM_DATA::DataPtr_t<float>>     recv_out_fifo;
    // noc_inst_in     (buffer_in)  ← testbench writes here
    buffer<LLM_SIM_INST::NoCInstPtr_t>          inst_buf;
    // router_busy     (sc_out)     → testbench reads here
    sc_buffer<LLM_SIM_BUSY::NoCBusyPtr_t>       busy_buf;

    Router<float> dut;

    SC_HAS_PROCESS(RouterTB);

    RouterTB(sc_module_name nm)
        : sc_module(nm),
          clk("clk", 1.0, SC_NS),
          send_in_fifo("send_in_fifo", 16),
          send_out_fifo("send_out_fifo", 16),
          recv_in_fifo("recv_in_fifo", true, 16),   // limited, depth=16
          recv_out_fifo("recv_out_fifo", 16),
          inst_buf("inst_buf"),
          busy_buf("busy_buf"),
          dut("dut", 1)   // router_id = 1
    {
        dut.clk(clk);
        dut.send_in_ports(send_in_fifo);
        dut.send_out_packet(send_out_fifo);
        dut.recv_in_packet(recv_in_fifo);
        dut.recv_out_ports(recv_out_fifo);
        dut.noc_inst_in(inst_buf);
        dut.router_busy(busy_buf);

        SC_THREAD(run_tests);
    }

    // ── Helpers ───────────────────────────────────────────────────────────
    static LLM_SIM_DATA::DataPtr_t<float> make_data(std::vector<float> v) {
        auto p = std::make_shared<LLM_SIM_DATA::Data_t<float>>();
        p->value = std::move(v);
        p->size_ = {static_cast<int>(p->value.size())};
        return p;
    }

    static LLM_SIM_INST::NoCInstPtr_t make_inst(
        int src_id, int dst_id,
        LLM_SIM_BUF::BaseAddrPtr_t src_buf,
        LLM_SIM_BUF::BaseAddrPtr_t dst_buf,
        int index = 0, int length = 0,
        LLM_SIM_NOC::CastType cast = LLM_SIM_NOC::CastType::UNICAST)
    {
        auto inst = std::make_shared<LLM_SIM_INST::NoCInst_t>(
            src_id, dst_id, src_buf, dst_buf, index, length);
        inst->cast_type = cast;
        return inst;
    }

    static LLM_SIM_NOC::PacketPtr_t<float> make_pkt(
        std::vector<float> payload,
        LLM_SIM_BUF::BaseAddrPtr_t dst_buf,
        int src_id = 7, int dst_id = 1)
    {
        auto pkt = std::make_shared<LLM_SIM_NOC::Packet_t<float>>();
        pkt->src_id               = src_id;
        pkt->dst_ids              = {dst_id};
        pkt->cast_type            = LLM_SIM_NOC::CastType::UNICAST;
        pkt->flit_size            = static_cast<int>(sizeof(float) * payload.size());
        pkt->payload.data         = std::move(payload);
        pkt->payload.dst_addr_ptr = dst_buf;
        return pkt;
    }

    // Poll busy_buf until isBusy() == want (timeout in NS)
    bool wait_busy(bool want, int timeout_ns = 50) {
        for (int i = 0; i < timeout_ns; ++i) {
            auto b = busy_buf.read();
            if (b && b->isBusy() == want) return true;
            wait(1, SC_NS);
        }
        return false;
    }

    // ── Test runner ────────────────────────────────────────────────────────
    void run_tests() {
        wait(5, SC_NS);  // let both DUT threads complete their init

        // ─────────────────────────────────────────────────────────────────
        // Test 0: Idle busy check – recv_thread initialises router_busy with
        //         busy=false and dst_addr_ptr=nullptr before its first wait()
        // ─────────────────────────────────────────────────────────────────
        std::cout << "\n── Test 0: Idle busy state after init ──\n";
        {
            auto b = busy_buf.read();
            chk(b != nullptr,                    "busy_buf non-null after init");
            chk(b && !b->isBusy(),               "router_busy.isBusy() == false");
            chk(b && b->dst_addr_ptr == nullptr, "router_busy.dst_addr_ptr == nullptr");
        }

        // ─────────────────────────────────────────────────────────────────
        // Test 1: Sending path (send_thread)
        // Data + NoCInst  →  Packet with correct fields on send_out_packet
        // send_thread must NOT touch router_busy
        // ─────────────────────────────────────────────────────────────────
        std::cout << "\n── Test 1: Sending path (send_thread) ──\n";
        {
            const int src_id = 1, dst_id = 5;
            auto src_buf = std::make_shared<LLM_SIM_BUF::ArrayAddr_t>(
                0, LLM_SIM_BUF::ArrayAddr_t::ArrayBufType_t::OUT);
            auto dst_buf = std::make_shared<LLM_SIM_BUF::ArrayAddr_t>(
                0, LLM_SIM_BUF::ArrayAddr_t::ArrayBufType_t::IN);
            auto data = make_data({1.f, 2.f, 3.f, 4.f});
            auto inst = make_inst(src_id, dst_id, src_buf, dst_buf, 0, 4);

            chk(inst_buf.nb_write(inst),     "NoCInst written to inst_buf");
            chk(send_in_fifo.nb_write(data), "DataPtr written to send_in_fifo");

            wait(5, SC_NS);

            LLM_SIM_NOC::PacketPtr_t<float> pkt;
            bool got = send_out_fifo.nb_read(pkt);
            chk(got, "Packet present on send_out_fifo");
            if (got && pkt) {
                chk(pkt->src_id == src_id,
                    "src_id = " + std::to_string(pkt->src_id));
                chk(!pkt->dst_ids.empty() && pkt->dst_ids[0] == dst_id,
                    "dst_id = " + std::to_string(pkt->dst_ids.empty() ? -1 : pkt->dst_ids[0]));
                chk(pkt->cast_type == LLM_SIM_NOC::CastType::UNICAST, "cast_type == UNICAST");
                chk(pkt->payload.data == data->value,                  "payload.data matches");
                chk(pkt->flit_size == static_cast<int>(sizeof(float) * 4),
                    "flit_size = " + std::to_string(pkt->flit_size));
                chk(pkt->payload.dst_addr_ptr == dst_buf, "payload.dst_addr_ptr matches inst.dst_buf");
            }
            // send_thread must NOT touch the recv-side fields
            // (busy remains false, dst_addr_ptr remains nullptr), BUT it
            // MUST push the NoCInst into pending_noc_insts.
            {
                auto b = busy_buf.read();
                chk(b && !b->isBusy() && b->dst_addr_ptr == nullptr,
                    "router_busy recv-side stays idle (nullptr) during send-only");
                chk(b && b->num_pending_insts() == 1,
                    "pending_noc_insts size == 1 after first send");
                chk(b && !b->pending_noc_insts.empty() &&
                    b->pending_noc_insts.back() == inst,
                    "pending_noc_insts.back() is the dispatched NoCInst");
            }
        }

        wait(5, SC_NS);

        // ─────────────────────────────────────────────────────────────────
        // Test 2: Receiving path (recv_thread)
        // Packet  →  busy HIGH (dst_addr_ptr set)  →  Data  →  idle (nullptr)
        // ─────────────────────────────────────────────────────────────────
        std::cout << "\n── Test 2: Receiving path (recv_thread) ──\n";
        {
            const std::vector<float> payload = {10.f, 20.f, 30.f};
            auto dst_buf = std::make_shared<LLM_SIM_BUF::VectorAddr_t>(
                0, LLM_SIM_BUF::VectorAddr_t::VectorBufType_t::IN);
            auto pkt = make_pkt(payload, dst_buf);

            chk(recv_in_fifo.nb_write(pkt), "Packet written to recv_in_fifo");

            bool went_high = wait_busy(true, 20);
            chk(went_high, "router_busy went HIGH");
            if (went_high) {
                auto b = busy_buf.read();
                chk(b && b->dst_addr_ptr == dst_buf,
                    "router_busy.dst_addr_ptr matches packet.payload.dst_addr_ptr");
            }

            bool went_low = wait_busy(false, 20);
            chk(went_low, "router_busy went LOW");
            {
                auto b = busy_buf.read();
                chk(b && b->dst_addr_ptr == nullptr,
                    "router_busy.dst_addr_ptr == nullptr after transfer");
            }

            LLM_SIM_DATA::DataPtr_t<float> out;
            bool got = recv_out_fifo.nb_read(out);
            chk(got, "DataPtr present on recv_out_fifo");
            if (got && out)
                chk(out->value == payload, "recv data matches original payload");
        }

        wait(5, SC_NS);

        // ─────────────────────────────────────────────────────────────────
        // Test 3: Concurrent send + receive
        //
        // Submit both send inputs (inst + data) AND a recv packet at once.
        // DUT's two independent threads process them at the same posedge:
        //   send_thread → Packet on send_out_fifo
        //   recv_thread → Data on recv_out_fifo, busy reflects r_dst
        // ─────────────────────────────────────────────────────────────────
        std::cout << "\n── Test 3: Concurrent send + receive ──\n";
        {
            // Send-path inputs
            auto s_src = std::make_shared<LLM_SIM_BUF::ArrayAddr_t>(
                0, LLM_SIM_BUF::ArrayAddr_t::ArrayBufType_t::OUT);
            auto s_dst = std::make_shared<LLM_SIM_BUF::ArrayAddr_t>(
                0, LLM_SIM_BUF::ArrayAddr_t::ArrayBufType_t::IN);
            auto send_data = make_data({5.f, 6.f, 7.f, 8.f});
            auto send_inst = make_inst(1, 3, s_src, s_dst, 0, 4);

            // Recv-path input
            const std::vector<float> recv_payload = {100.f, 200.f, 300.f};
            auto r_dst = std::make_shared<LLM_SIM_BUF::VectorAddr_t>(
                0, LLM_SIM_BUF::VectorAddr_t::VectorBufType_t::WEIGHT);
            auto recv_pkt = make_pkt(recv_payload, r_dst, 4, 1);

            // Submit all simultaneously – both threads fire at the same posedge
            chk(recv_in_fifo.nb_write(recv_pkt),  "Concurrent: recv packet submitted");
            chk(inst_buf.nb_write(send_inst),      "Concurrent: send inst submitted");
            chk(send_in_fifo.nb_write(send_data),  "Concurrent: send data submitted");

            // One clock is enough for send_thread to emit its packet.
            // recv_thread sets busy=true at the same clock.
            wait(3, SC_NS);
            {
                auto b = busy_buf.read();
                // busy is either still HIGH (r_dst) or already cleared (nullptr);
                // it must not carry a stale send-path address
                bool ok = b && (b->dst_addr_ptr == r_dst || b->dst_addr_ptr == nullptr);
                chk(ok, "Concurrent: busy dst_addr_ptr is r_dst or nullptr");
            }

            wait(5, SC_NS);  // ensure recv_thread has also finished

            // Verify send output
            LLM_SIM_NOC::PacketPtr_t<float> out_pkt;
            bool send_ok = send_out_fifo.nb_read(out_pkt);
            chk(send_ok, "Concurrent: send packet produced");
            if (send_ok && out_pkt) {
                chk(out_pkt->src_id == 1,      "Concurrent: send src_id == 1");
                chk(out_pkt->dst_ids[0] == 3,  "Concurrent: send dst_id == 3");
                chk(out_pkt->payload.data == send_data->value, "Concurrent: send payload matches");
            }

            // Verify recv output
            LLM_SIM_DATA::DataPtr_t<float> out_data;
            bool recv_ok = recv_out_fifo.nb_read(out_data);
            chk(recv_ok, "Concurrent: recv data produced");
            if (recv_ok && out_data)
                chk(out_data->value == recv_payload, "Concurrent: recv data matches");

            // Both threads done → busy must be idle again
            {
                auto b = busy_buf.read();
                chk(b && !b->isBusy() && b->dst_addr_ptr == nullptr,
                    "Concurrent: busy idle (nullptr) after both complete");
            }
        }

        wait(5, SC_NS);

        // ─────────────────────────────────────────────────────────────────
        // Test 4: Multiple sequential sends via send_thread
        // noc_inst_in is a single-slot buffer – wait for DUT to consume
        // each (inst+data) before writing the next.
        // ─────────────────────────────────────────────────────────────────
        std::cout << "\n── Test 4: Multiple sequential sends ──\n";
        {
            const int N = 3;
            auto src_buf = std::make_shared<LLM_SIM_BUF::ArrayAddr_t>(
                0, LLM_SIM_BUF::ArrayAddr_t::ArrayBufType_t::OUT);
            auto dst_buf = std::make_shared<LLM_SIM_BUF::ArrayAddr_t>(
                0, LLM_SIM_BUF::ArrayAddr_t::ArrayBufType_t::IN);

            int produced = 0;
            for (int i = 0; i < N; ++i) {
                auto data = make_data({float(i * 10), float(i * 10 + 1)});
                auto inst = make_inst(1, i + 2, src_buf, dst_buf, i, 2);

                chk(inst_buf.nb_write(inst),     "Inst " + std::to_string(i) + " written");
                chk(send_in_fifo.nb_write(data), "Data " + std::to_string(i) + " written");

                wait(5, SC_NS);  // give send_thread one cycle to consume

                LLM_SIM_NOC::PacketPtr_t<float> pkt;
                if (send_out_fifo.nb_read(pkt)) {
                    chk(pkt != nullptr,            "Packet " + std::to_string(i) + " non-null");
                    chk(pkt->src_id == 1,          "Packet " + std::to_string(i) + " src_id == 1");
                    chk(pkt->dst_ids[0] == i + 2,
                        "Packet " + std::to_string(i) + " dst_id == " + std::to_string(i + 2));
                    ++produced;
                } else {
                    chk(false, "Packet " + std::to_string(i) + " missing");
                }
            }
            chk(produced == N,
                std::to_string(produced) + "/" + std::to_string(N) + " packets produced");
        }

        wait(5, SC_NS);

        // ─────────────────────────────────────────────────────────────────
        // Test 5: Send-side NoCBusy_t pending_noc_insts tracking
        //
        // Every successful send must append the dispatched NoCInst to
        // router_busy->pending_noc_insts so that a controlling module can
        // audit which instructions are in flight over the NoC.
        //
        // After Tests 1–4 there are already several entries in
        // pending_noc_insts; take the count as a baseline and verify that
        // each subsequent send increments it by exactly one and that the
        // appended inst pointer matches what was written.
        // ─────────────────────────────────────────────────────────────────
        std::cout << "\n\u2500\u2500 Test 5: Send-side NoCBusy_t pending_noc_insts tracking \u2500\u2500\n";
        {
            auto b0 = busy_buf.read();
            int base = b0 ? b0->num_pending_insts() : 0;
            std::cout << "  (baseline pending count from previous tests: "
                      << base << ")\n";

            auto src_buf5 = std::make_shared<LLM_SIM_BUF::ArrayAddr_t>(
                0, LLM_SIM_BUF::ArrayAddr_t::ArrayBufType_t::OUT);
            auto dst_buf5 = std::make_shared<LLM_SIM_BUF::ArrayAddr_t>(
                0, LLM_SIM_BUF::ArrayAddr_t::ArrayBufType_t::IN);

            // ── First send ───────────────────────────────────────────────
            auto data5a = make_data({11.f, 22.f, 33.f});
            auto inst5a = make_inst(1, 10, src_buf5, dst_buf5, 0, 3);

            chk(inst_buf.nb_write(inst5a), "Test5a: inst written");
            chk(send_in_fifo.nb_write(data5a), "Test5a: data written");
            wait(3, SC_NS);

            {
                auto b = busy_buf.read();
                chk(b && b->num_pending_insts() == base + 1,
                    "Test5a: pending count incremented to " +
                    std::to_string(base + 1));
                chk(b && !b->pending_noc_insts.empty() &&
                    b->pending_noc_insts.back() == inst5a,
                    "Test5a: pending_noc_insts.back() == inst5a");
                chk(b && !b->isBusy(),
                    "Test5a: recv-side busy remains false during send-only");
                chk(b && b->dst_addr_ptr == nullptr,
                    "Test5a: dst_addr_ptr still nullptr during send-only");
            }

            // Drain the send-out packet so FIFO stays clean
            { LLM_SIM_NOC::PacketPtr_t<float> tmp; send_out_fifo.nb_read(tmp); }

            // ── Second send ──────────────────────────────────────────────
            auto data5b = make_data({44.f, 55.f});
            auto inst5b = make_inst(1, 11, src_buf5, dst_buf5, 3, 2);

            chk(inst_buf.nb_write(inst5b), "Test5b: inst written");
            chk(send_in_fifo.nb_write(data5b), "Test5b: data written");
            wait(3, SC_NS);

            {
                auto b = busy_buf.read();
                chk(b && b->num_pending_insts() == base + 2,
                    "Test5b: pending count incremented to " +
                    std::to_string(base + 2));
                chk(b && !b->pending_noc_insts.empty() &&
                    b->pending_noc_insts.back() == inst5b,
                    "Test5b: pending_noc_insts.back() == inst5b");
                // isBusy(addr_ptr) uses num_pending_insts() > 0
                auto any_addr = std::make_shared<LLM_SIM_BUF::ArrayAddr_t>(
                    0, LLM_SIM_BUF::ArrayAddr_t::ArrayBufType_t::IN);
                chk(b && b->isBusy(any_addr),
                    "Test5b: isBusy(addr) == true when pending_noc_insts non-empty");
            }

            // Drain
            { LLM_SIM_NOC::PacketPtr_t<float> tmp; send_out_fifo.nb_read(tmp); }
        }

        // ─────────────────────────────────────────────────────────────────
        // Summary
        // ─────────────────────────────────────────────────────────────────
        std::cout << "\n========================================\n";
        std::cout << "Results: " << g_pass << " passed, " << g_fail << " failed\n";
        std::cout << "========================================\n";
        wait(5, SC_NS);
        sc_stop();
    }
};

int sc_main(int /*argc*/, char** /*argv*/) {
    RouterTB tb("tb");
    sc_start();
    return (g_fail == 0) ? 0 : 1;
}

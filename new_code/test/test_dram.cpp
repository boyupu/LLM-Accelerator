// =============================================================================
// test_dram.cpp
// Tests for DataManager and DRAMSim
//
// Build: cmake .. && make test_dram  (from new_code/build)
// Run:   ./bin/test_dram
//
// DRAM_TEST_DATA_DIR is injected by CMake and points to
// DRAM_sim/DRAM_data/test_dram/.
// =============================================================================

#include <iostream>
#include <vector>
#include <cmath>
#include <memory>
#include <string>
#include <systemc.h>

#include "DRAM_sim/DataManager.h"
#include "DRAM_sim/DRAMSim.h"
#include "DRAM_sim/dram_params.h"
#include "utils/buffer.h"
#include "utils/fifo.h"
#include "utils/Data.h"
#include "utils/Req.h"
#include "utils/busyState.h"

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
#ifndef DRAM_TEST_DATA_DIR
#define DRAM_TEST_DATA_DIR "/home/nidhogg/CBI/new_code/DRAM_sim/DRAM_data/test_dram"
#endif

static const std::string READ_FILE  = std::string(DRAM_TEST_DATA_DIR) + "/read_test.bin";
static const std::string WRITE_FILE = std::string(DRAM_TEST_DATA_DIR) + "/write_test.bin";
static const int         N_ELEMS    = 2048;  // elements per test (2 chunks of DRAM_BUS_WIDTH=1024)

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) \
    do { \
        if (cond) { std::cout << "  [PASS] " << (msg) << "\n"; ++g_pass; } \
        else      { std::cout << "  [FAIL] " << (msg) << "\n"; ++g_fail; } \
    } while(0)

// Return a DRAMAddrPtr_t for a full-file access
static LLM_SIM_DRAM::DRAMAddrPtr_t make_addr(const std::string& path, uint64_t n_elems) {
    return std::make_shared<LLM_SIM_DRAM::DRAMAddr_t>(
        path,
        /*offset_bytes=*/ 0,
        /*size_bytes=*/   n_elems * sizeof(float));
}

// =============================================================================
// TEST 1 – DataManager standalone (pure C++, no SystemC)
// =============================================================================
static void test_data_manager() {
    std::cout << "\n=== Test 1: DataManager standalone ===\n";

    DataManager<float> dm;

    // 1a. Read known data written by the Python script
    auto addr_r = make_addr(READ_FILE, N_ELEMS);
    auto data   = dm.read_data(addr_r);

    CHECK(static_cast<int>(data.size()) == N_ELEMS,
          "read_data returns correct element count");

    bool values_ok = true;
    for (int i = 0; i < N_ELEMS && values_ok; ++i)
        if (std::fabs(data[i] - static_cast<float>(i)) > 1e-5f) values_ok = false;
    CHECK(values_ok, "read_data values match expected (0.0 .. 2047.0)");

    // 1b. Write custom data then read back
    std::vector<float> custom(N_ELEMS);
    for (int i = 0; i < N_ELEMS; ++i) custom[i] = static_cast<float>(i * 2 + 1);

    auto addr_w = make_addr(WRITE_FILE, N_ELEMS);
    dm.write_data(addr_w, custom);

    auto readback = dm.read_data(addr_w);
    CHECK(static_cast<int>(readback.size()) == N_ELEMS,
          "write + read back: correct element count");

    bool wb_ok = true;
    for (int i = 0; i < N_ELEMS && wb_ok; ++i)
        if (std::fabs(readback[i] - custom[i]) > 1e-5f) wb_ok = false;
    CHECK(wb_ok, "write + read back: values match");

    // 1c. Two DataManager instances share the same file (same backing store)
    DataManager<float> dm2;
    auto readback2 = dm2.read_data(addr_w);
    bool shared_ok = (static_cast<int>(readback2.size()) == N_ELEMS);
    for (int i = 0; i < N_ELEMS && shared_ok; ++i)
        if (std::fabs(readback2[i] - custom[i]) > 1e-5f) shared_ok = false;
    CHECK(shared_ok, "second DataManager reads data written by first");
}

// =============================================================================
// TEST 2 & 3 – DRAMSim read / write via SystemC testbench
// =============================================================================

// Number of bus-width chunks needed to transfer N_ELEMS elements (kept for reference)
static constexpr int N_CHUNKS =
    (N_ELEMS + LLM_SIM_DRAM::DRAM_BUS_WIDTH - 1) / LLM_SIM_DRAM::DRAM_BUS_WIDTH;

// Expected total latency: get_dram_latency(5) + N_ELEMS/DRAM_BUS_BANDWIDTH(32) = 37 cycles
static constexpr int EXPECTED_LATENCY = 5 + N_ELEMS / LLM_SIM_DRAM::DRAM_BUS_BANDWIDTH;

SC_MODULE(DRAMSim_Testbench) {
public:
    // ---- channels (owned by testbench) ----
    // Src-0 channels
    buffer<LLM_SIM_DRAM::ReqPtr_t>                  req_buf_0;
    sc_fifo<LLM_SIM_DATA::DataPtr_t<float>>          read_fifo_0;   // DRAMSim → TB
    sc_fifo<LLM_SIM_DATA::DataPtr_t<float>>          write_fifo_0;  // TB → DRAMSim
    // Src-1 channels (priority test)
    buffer<LLM_SIM_DRAM::ReqPtr_t>                  req_buf_1;
    sc_fifo<LLM_SIM_DATA::DataPtr_t<float>>          read_fifo_1;
    sc_fifo<LLM_SIM_DATA::DataPtr_t<float>>          write_fifo_1;
    // Busy state channel
    sc_buffer<LLM_SIM_BUSY::DRAMBusyPtr_t>           dram_busy_buf;

    sc_clock            clk;
    DataManager<float>* dm;
    DRAMSim<float>*     dut;

    // Results collected during simulation
    std::vector<float> read_result;
    bool               read_test_pass;
    bool               write_test_pass;
    bool               priority_read_before_write;
    bool               busy_test_pass;

    SC_HAS_PROCESS(DRAMSim_Testbench);

    DRAMSim_Testbench(sc_module_name name)
        : sc_module(name)
        , req_buf_0 ("req_buf_0")
        , read_fifo_0("read_fifo_0")
        , write_fifo_0("write_fifo_0")
        , req_buf_1 ("req_buf_1")
        , read_fifo_1("read_fifo_1")
        , write_fifo_1("write_fifo_1")
        , dram_busy_buf("dram_busy_buf")
        , clk("clk", 10, SC_NS)
        , read_test_pass(false)
        , write_test_pass(false)
        , priority_read_before_write(false)
        , busy_test_pass(false)
    {
        dm  = new DataManager<float>();
        dut = new DRAMSim<float>("dut", dm, /*num_src=*/2);

        // Bind clock
        dut->clk(clk);
        // Bind src-0 ports
        dut->req_port[0](req_buf_0);
        dut->read_port[0](read_fifo_0);
        dut->write_port[0](write_fifo_0);
        // Bind src-1 ports
        dut->req_port[1](req_buf_1);
        dut->read_port[1](read_fifo_1);
        dut->write_port[1](write_fifo_1);
        dut->dram_busy_out(dram_busy_buf);

        SC_THREAD(test_runner);
    }

private:
    // ------------------------------------------------------------------
    // Helper: build a read ReqPtr_t
    // ------------------------------------------------------------------
    LLM_SIM_DRAM::ReqPtr_t make_read_req(
            const std::string& path, int n_elems, uint64_t tid) {
        auto addr = std::make_shared<LLM_SIM_DRAM::DRAMAddr_t>(
            path, /*offset_bytes=*/0, static_cast<uint64_t>(n_elems) * sizeof(float));
        auto req = std::make_shared<LLM_SIM_DRAM::Req_t>(
            addr, static_cast<uint64_t>(n_elems), /*is_read=*/true);
        req->tid = tid;
        return req;
    }

    // ------------------------------------------------------------------
    // Helper: build a write ReqPtr_t
    // ------------------------------------------------------------------
    LLM_SIM_DRAM::ReqPtr_t make_write_req(
            const std::string& path, int n_elems, uint64_t tid) {
        auto addr = std::make_shared<LLM_SIM_DRAM::DRAMAddr_t>(
            path, /*offset_bytes=*/0, static_cast<uint64_t>(n_elems) * sizeof(float));
        auto req = std::make_shared<LLM_SIM_DRAM::Req_t>(
            addr, static_cast<uint64_t>(n_elems), /*is_read=*/false);
        req->tid = tid;
        return req;
    }

    // ------------------------------------------------------------------
    // Helper: send all data as a single DataPtr_t packet (blocking write)
    // ------------------------------------------------------------------
    void push_all(sc_fifo<LLM_SIM_DATA::DataPtr_t<float>>& ch,
                  const std::vector<float>& data, uint64_t tid) {
        auto dp = std::make_shared<LLM_SIM_DATA::Data_t<float>>();
        dp->id    = tid;
        dp->value = data;
        ch.write(dp);
    }

    // ------------------------------------------------------------------
    // Helper: receive one DataPtr_t packet and return its values (blocking read)
    // ------------------------------------------------------------------
    std::vector<float> collect_all(sc_fifo<LLM_SIM_DATA::DataPtr_t<float>>& ch) {
        LLM_SIM_DATA::DataPtr_t<float> dp;
        ch.read(dp);
        return dp->value;
    }

    // ------------------------------------------------------------------
    // Main test thread
    // ------------------------------------------------------------------
    void test_runner() {
        // Let simulation settle for a couple of cycles before injecting
        wait(clk.posedge_event());
        wait(clk.posedge_event());

        // ================================================================
        // Test 2: DRAMSim READ
        // ================================================================
        // Issue a read request for src-0 (file has floats 0 .. 2047)
        req_buf_0.nb_write(make_read_req(READ_FILE, N_ELEMS, /*tid=*/10));

        // After arbiter processes (at least 2 clock edges), busy should be active
        wait(clk.posedge_event());
        wait(clk.posedge_event());
        {
            auto b = dram_busy_buf.read();
            busy_test_pass = (b && b->isBusy() && b->num_reqs() == 1);
        }

        // Collect all data from read_fifo_0 (blocks until DRAMSim delivers the single packet)
        read_result = collect_all(read_fifo_0);

        // After do_read completes it notifies busy_update_event_; wait one extra delta so
        // busy_writer_thread can run and write the updated state before we sample it.
        wait(clk.posedge_event());
        {
            auto b = dram_busy_buf.read();
            busy_test_pass = busy_test_pass && (b && !b->isBusy() && b->num_reqs() == 0);
        }

        bool size_ok = (static_cast<int>(read_result.size()) == N_ELEMS);
        bool val_ok  = true;
        for (int i = 0; i < static_cast<int>(read_result.size()) && val_ok; ++i)
            if (std::fabs(read_result[i] - static_cast<float>(i)) > 1e-5f) val_ok = false;
        read_test_pass = size_ok && val_ok;

        // ================================================================
        // Test 3: DRAMSim WRITE
        // ================================================================
        // Build write payload: floats 5000, 5001, ..., 5000+N_ELEMS-1
        std::vector<float> write_data(N_ELEMS);
        for (int i = 0; i < N_ELEMS; ++i) write_data[i] = static_cast<float>(5000 + i);

        // Issue write request, then immediately push all data as a single packet
        req_buf_0.nb_write(make_write_req(WRITE_FILE, N_ELEMS, /*tid=*/20));
        push_all(write_fifo_0, write_data, /*tid=*/20);

        // Wait enough cycles: arbiter(1) + base latency(5) + N_ELEMS/BANDWIDTH(32) + margin
        for (int c = 0; c < EXPECTED_LATENCY + 15; ++c) wait(clk.posedge_event());

        // Verify via DataManager: data on disk should match write_data
        auto verify_addr  = make_addr(WRITE_FILE, N_ELEMS);
        auto disk_content = dm->read_data(verify_addr);

        bool w_size_ok = (static_cast<int>(disk_content.size()) == N_ELEMS);
        bool w_val_ok  = true;
        for (int i = 0; i < static_cast<int>(disk_content.size()) && w_val_ok; ++i)
            if (std::fabs(disk_content[i] - write_data[i]) > 1e-5f) w_val_ok = false;
        write_test_pass = w_size_ok && w_val_ok;

        // ================================================================
        // Test 4: Read > Write priority
        // ================================================================
        // At the same cycle, submit a write to src-1 and then a read to src-0.
        // The processor must complete the read first (read_queue_ checked before
        // write_queue_).  We confirm this by checking read_fifo_0 is filled
        // before write_fifo_1 is asked for data.
        //
        // Strategy:
        //   - Issue WRITE on src-1 first (earlier in code order)
        //   - Issue READ  on src-0 right after, same delta cycle
        //   - Feed write_fifo_1 only AFTER we've confirmed read data arrived on
        //     read_fifo_0, proving read was served first.
        //
        // Reset write_test.bin to zeros so the read file is clean
        {
            std::vector<float> zeros(N_ELEMS, 0.0f);
            dm->write_data(make_addr(WRITE_FILE, N_ELEMS), zeros);
        }

        // Enqueue write on src-1 and read on src-0 in same delta step
        req_buf_1.nb_write(make_write_req(WRITE_FILE, N_ELEMS, /*tid=*/30));
        req_buf_0.nb_write(make_read_req (READ_FILE,  N_ELEMS, /*tid=*/31));

        // Collect read result from src-0 — this must arrive before we feed
        // write data to src-1 (if priority is correct).
        std::vector<float> pri_result = collect_all(read_fifo_0);
        bool pri_read_ok = (static_cast<int>(pri_result.size()) == N_ELEMS);
        for (int i = 0; i < static_cast<int>(pri_result.size()) && pri_read_ok; ++i)
            if (std::fabs(pri_result[i] - static_cast<float>(i)) > 1e-5f) pri_read_ok = false;

        // Now feed write data for src-1 (DRAMSim is waiting for it)
        std::vector<float> pri_write(N_ELEMS);
        for (int i = 0; i < N_ELEMS; ++i) pri_write[i] = static_cast<float>(9000 + i);
        push_all(write_fifo_1, pri_write, /*tid=*/30);

        // Wait enough cycles: base latency(5) + N_ELEMS/BANDWIDTH(32) + margin
        for (int c = 0; c < EXPECTED_LATENCY + 15; ++c) wait(clk.posedge_event());

        priority_read_before_write = pri_read_ok;

        sc_stop();
    }
};

// =============================================================================
// sc_main
// =============================================================================
int sc_main(int /*argc*/, char* /*argv*/[]) {
    sc_report_handler::set_actions(SC_WARNING, SC_DO_NOTHING);

    // ------------------------------------------------------------------
    // Test 1: DataManager (pure C++)
    // ------------------------------------------------------------------
    test_data_manager();

    // ------------------------------------------------------------------
    // Tests 2-4: DRAMSim (SystemC simulation)
    // ------------------------------------------------------------------
    std::cout << "\n=== Test 2: DRAMSim READ ===\n";
    std::cout << "=== Test 3: DRAMSim WRITE ===\n";
    std::cout << "=== Test 4: Read > Write priority ===\n";
    std::cout << "(All three run inside one simulation pass)\n";

    DRAMSim_Testbench tb("tb");
    sc_start(); // runs until sc_stop() is called by test_runner

    CHECK(tb.read_test_pass,
          "DRAMSim read: received correct data from read_test.bin");
    CHECK(tb.write_test_pass,
          "DRAMSim write: data committed to write_test.bin via DataManager");
    CHECK(tb.priority_read_before_write,
          "DRAMSim priority: read request served before write request");
    CHECK(tb.busy_test_pass,
          "DRAMSim busy: busy HIGH when pending, LOW after completion");

    // ------------------------------------------------------------------
    // Summary
    // ------------------------------------------------------------------
    std::cout << "\n=== Summary ===\n";
    std::cout << "  Passed: " << g_pass << "\n";
    std::cout << "  Failed: " << g_fail << "\n";

    return (g_fail == 0) ? 0 : 1;
}

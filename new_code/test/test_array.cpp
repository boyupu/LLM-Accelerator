// test_array.cpp ── SystemC testbench for ArrayUnit<float>
//
// What is tested
// ──────────────
// 1. IS  mode  – GEMV via DRAM (single chunk)
// 2. OS  mode  – GEMV via DRAM (single chunk, different input)
// 3. QK  mode  – attention scores via KV buffer
// 4. SV  mode  – attention context via KV buffer
// 5. IS  mode  – GEMV via DRAM (multi-chunk: 72 elements > WEIGHT_BUF_BANDWIDTH=64)
//
// For every test
// ──────────────
// * array_busy / array_out_busy are LOW before instruction injection
// * Both signals go HIGH on the same cycle the instruction is read
// * Both signals go LOW after the operation + overhead cycles complete
// * For DRAM modes: the DRAM Req_t::data.size() equals row*col
// * For KV modes : the DRAM Req_t is still issued (size==row*col) but
//                  no DRAM data is returned; KV data is pre-loaded in kv_fifo
// * Output DataPtr_t has correct size and numerically correct values
//
// Build / run (from new_code/build)
//   cmake .. && make test_array && ./bin/test_array

#include <systemc.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <numeric>
#include <vector>

// Project headers (paths are relative to project root, added as include dirs
// in CMakeLists.txt via ${CMAKE_CURRENT_SOURCE_DIR}/../)
#include "Core/ArrayUnit/ArrayUnit.h"
#include "Core/ArrayUnit/array_params.h"
#include "utils/Data.h"
#include "utils/Req.h"
#include "utils/BaseInst.h"
#include "utils/buffer.h"

using namespace LLM_SIM_INST;
using namespace LLM_SIM_DATA;
using namespace LLM_SIM_DRAM;
using namespace LLM_SIM_ARRAY;

// ─── global pass / fail counters ─────────────────────────────────────────────
static int g_pass = 0;
static int g_fail = 0;

static void chk(bool cond, const std::string& msg) {
    if (cond) { std::cout << "  [PASS] " << msg << "\n"; ++g_pass; }
    else       { std::cout << "  [FAIL] " << msg << "\n"; ++g_fail; }
}

// ─── reference implementations ───────────────────────────────────────────────

// Input/Output Stationary GEMV: y[j] = Σ_i x[i] * W[i*col + j]
static std::vector<float> ref_gemv(int row, int col,
                                    const std::vector<float>& x,
                                    const std::vector<float>& W) {
    std::vector<float> y(col, 0.f);
    for (int i = 0; i < row; ++i)
        for (int j = 0; j < col; ++j)
            y[j] += x[i] * W[i * col + j];
    return y;
}

// QK attention scores: scores[t] = (1/√head_dim) Σ_i Q[i] * K[t*head_dim+i]
static std::vector<float> ref_qk(int head_dim, int num_tok,
                                   const std::vector<float>& Q,
                                   const std::vector<float>& K) {
    const float scale = 1.f / std::sqrt(static_cast<float>(head_dim));
    std::vector<float> s(num_tok);
    for (int t = 0; t < num_tok; ++t) {
        float sum = 0.f;
        for (int i = 0; i < head_dim; ++i)
            sum += Q[i] * K[t * head_dim + i];
        s[t] = sum * scale;
    }
    return s;
}

// SV context: ctx[j] = Σ_t P[t] * V[t*head_dim + j]
static std::vector<float> ref_sv(int num_tok, int head_dim,
                                  const std::vector<float>& P,
                                  const std::vector<float>& V) {
    std::vector<float> ctx(head_dim, 0.f);
    for (int t = 0; t < num_tok; ++t)
        for (int j = 0; j < head_dim; ++j)
            ctx[j] += P[t] * V[t * head_dim + j];
    return ctx;
}

static bool approx_eq(const std::vector<float>& a,
                      const std::vector<float>& b,
                      float eps = 1e-4f) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (std::abs(a[i] - b[i]) > eps) return false;
    return true;
}

static void print_vec(const std::string& label, const std::vector<float>& v) {
    std::cout << "    " << label;
    for (float x : v) std::cout << " " << x;
    std::cout << "\n";
}

// ─── testbench ───────────────────────────────────────────────────────────────
SC_MODULE(ArrayUnitTB) {

    // ── clock ─────────────────────────────────────────────────────────────────
    sc_clock clk;

    // ── channels connected to DUT ports ───────────────────────────────────────
    buffer<ArrayInstPtr_t>       inst_buf;       // → dut.inst_in
    sc_buffer<DataPtr_t<float>>  in_buf;         // → dut.in_buf_in
    sc_buffer<DataPtr_t<float>>  out_buf;        // ← dut.out_buf_out
    sc_fifo<ReqPtr_t<float>>     dram_req_fifo;  // ← dut.dram_req_out  (TB reads)
    sc_fifo<ReqPtr_t<float>>     dram_data_fifo; // → dut.dram_data_in  (TB feeds)
    sc_fifo<DataPtr_t<float>>    kv_fifo;        // → dut.kv_buf_in     (TB feeds)
    sc_signal<bool>              busy_sig;       // ← dut.array_busy
    sc_signal<bool>              out_busy_sig;   // ← dut.array_out_busy

    // ── device under test ─────────────────────────────────────────────────────
    ArrayUnit<float> dut;

    // ── shared state between run_tests and dram_proxy ─────────────────────────
    // Set by run_tests before injecting each instruction:
    bool              use_kv_mode   = false;  // true → KV mode; dram_proxy skips data return
    std::vector<float> dram_resp_data;        // weight data to feed back in non-KV modes
    // Set by dram_proxy after consuming each DRAM request:
    int               last_req_size = -1;

    // ─────────────────────────────────────────────────────────────────────────
    SC_HAS_PROCESS(ArrayUnitTB);

    ArrayUnitTB(sc_module_name nm)
        : sc_module(nm),
          clk("clk", 1.0, SC_NS),
          inst_buf("inst_buf"),
          in_buf("in_buf"),
          out_buf("out_buf"),
          dram_req_fifo("dram_req_fifo", 4),
          dram_data_fifo("dram_data_fifo", 512),
          kv_fifo("kv_fifo", 512),
          busy_sig("busy_sig"),
          out_busy_sig("out_busy_sig"),
          dut("dut")
    {
        // bind DUT ports
        dut.clk(clk);
        dut.inst_in(inst_buf);
        dut.in_buf_in(in_buf);
        dut.out_buf_out(out_buf);
        dut.dram_req_out(dram_req_fifo);
        dut.dram_data_in(dram_data_fifo);
        dut.kv_buf_in(kv_fifo);
        dut.array_busy(busy_sig);
        dut.array_out_busy(out_busy_sig);

        SC_THREAD(run_tests);
        SC_THREAD(dram_proxy);
    }

    // ── DRAM proxy ────────────────────────────────────────────────────────────
    // Consumes every DRAM request the DUT sends.
    // For non-KV modes it feeds the pre-loaded weight data back in BW-sized chunks.
    // For KV modes it consumes the request without returning data (weight arrives
    // via kv_fifo which was pre-loaded by run_tests).
    void dram_proxy() {
        while (true) {
            ReqPtr_t<float> req = dram_req_fifo.read();   // blocking read
            last_req_size = static_cast<int>(req->data.size());

            if (!use_kv_mode) {
                const int bw     = WEIGHT_BUF_BANDWIDTH;
                int       total  = static_cast<int>(dram_resp_data.size());
                int       offset = 0;
                while (offset < total) {
                    int end  = std::min(offset + bw, total);
                    auto rsp = std::make_shared<Req_t<float>>();
                    rsp->is_read = true;
                    rsp->data    = { dram_resp_data.begin() + offset,
                                     dram_resp_data.begin() + end };
                    dram_data_fifo.write(rsp);
                    offset = end;
                }
            }
            // KV mode: request consumed, nothing fed to dram_data_fifo
        }
    }

    // ── polling helpers ───────────────────────────────────────────────────────
    bool wait_busy(bool want, int max_cyc = 2000) {
        for (int i = 0; i < max_cyc; ++i) {
            if (busy_sig.read() == want) return true;
            wait(1, SC_NS);
        }
        return false;
    }

    // ── single-test runner ────────────────────────────────────────────────────
    // Returns the output DataPtr_t read from out_buf, or nullptr on timeout.
    DataPtr_t<float> run_one(const std::string& label,
                              ArrayInst_t::ArrayMode_t mode,
                              int row, int col,
                              const std::vector<float>& input,
                              const std::vector<float>& weight_or_kv,
                              bool is_kv) {
        std::cout << "\n── " << label
                  << "  (row=" << row << ", col=" << col << ") ──\n";

        // ── pre-conditions ────────────────────────────────────────────────────
        chk(!busy_sig.read(),     "array_busy is LOW before instruction");
        chk(!out_busy_sig.read(), "array_out_busy is LOW before instruction");

        // ── configure proxy ───────────────────────────────────────────────────
        use_kv_mode    = is_kv;
        dram_resp_data = is_kv ? std::vector<float>{} : weight_or_kv;

        // ── pre-load KV FIFO when in KV mode ─────────────────────────────────
        // Data is split into WEIGHT_BUF_BANDWIDTH-sized chunks matching how
        // ArrayUnit reads them (one DataPtr_t per chunk).
        if (is_kv) {
            const int bw  = WEIGHT_BUF_BANDWIDTH;
            int total     = static_cast<int>(weight_or_kv.size());
            int offset    = 0;
            while (offset < total) {
                int end   = std::min(offset + bw, total);
                auto chunk = std::make_shared<Data_t<float>>();
                chunk->value = { weight_or_kv.begin() + offset,
                                 weight_or_kv.begin() + end };
                kv_fifo.write(chunk);
                offset = end;
            }
        }

        // ── drive input buffer ────────────────────────────────────────────────
        auto in_ptr   = std::make_shared<Data_t<float>>();
        in_ptr->value = input;
        in_buf.write(in_ptr);
        wait(2, SC_NS);   // let value propagate through delta cycles

        // ── inject instruction ────────────────────────────────────────────────
        auto inst        = std::make_shared<ArrayInst_t>();
        inst->mode       = mode;
        inst->row        = row;
        inst->col        = col;
        inst->access_name = "test_weight";
        bool written = inst_buf.nb_write(inst);
        chk(written, "Instruction successfully written to inst_buf");

        // ── busy signals: wait for HIGH (instruction consumed by DUT) ─────────
        bool got_high = wait_busy(true);
        chk(got_high,                "array_busy pulled HIGH when instruction read");
        chk(out_busy_sig.read(),     "array_out_busy pulled HIGH when instruction read");

        // ── busy signals: wait for LOW (operation + overhead done) ────────────
        bool got_low = wait_busy(false);
        chk(got_low,                 "array_busy pulled LOW after operation");
        chk(!out_busy_sig.read(),    "array_out_busy pulled LOW after operation");

        // ── DRAM request size ─────────────────────────────────────────────────
        // packet_req() sizes req->data to row*col; verify that reaches the proxy.
        const int expected_req_sz = row * col;
        chk(last_req_size == expected_req_sz,
            "DRAM Req_t::data.size() == row*col  ("
            + std::to_string(last_req_size) + " vs "
            + std::to_string(expected_req_sz) + ")");

        // ── output ────────────────────────────────────────────────────────────
        auto out_ptr = out_buf.read();
        chk(out_ptr != nullptr, "Output DataPtr_t is non-null");
        return out_ptr;
    }

    // ── main test thread ──────────────────────────────────────────────────────
    void run_tests() {
        wait(5, SC_NS);   // let DUT complete initialization (busy ← false)

        // ════════════════════════════════════════════════════════════════════
        // TEST 1 – IS (Input Stationary GEMV, data from DRAM, single chunk)
        //   x[4] = {1,2,3,4}
        //   W[4×4] = {1,2,…,16}  (row-major)
        //   y[j]  = Σ_i x[i]·W[i*4+j]  →  {90, 100, 110, 120}
        // ════════════════════════════════════════════════════════════════════
        {
            const int R = 4, C = 4;
            std::vector<float> x(R); std::iota(x.begin(), x.end(), 1.f);
            std::vector<float> W(R * C); std::iota(W.begin(), W.end(), 1.f);
            auto expected = ref_gemv(R, C, x, W);

            auto out = run_one("IS (DRAM, single-chunk)", ArrayInst_t::IS, R, C, x, W, false);
            if (out) {
                chk(static_cast<int>(out->value.size()) == C,
                    "Output length == col");
                bool ok = approx_eq(out->value, expected);
                chk(ok, "IS output values correct");
                if (!ok) { print_vec("expect:", expected); print_vec("got:   ", out->value); }
            }
        }
        wait(2, SC_NS);

        // ════════════════════════════════════════════════════════════════════
        // TEST 2 – OS (Output Stationary GEMV, data from DRAM, single chunk)
        //   Distinct input {2,4,6,8} to differentiate from IS.
        // ════════════════════════════════════════════════════════════════════
        {
            const int R = 4, C = 4;
            std::vector<float> x = {2.f, 4.f, 6.f, 8.f};
            std::vector<float> W(R * C); std::iota(W.begin(), W.end(), 1.f);
            auto expected = ref_gemv(R, C, x, W);

            auto out = run_one("OS (DRAM, single-chunk)", ArrayInst_t::OS, R, C, x, W, false);
            if (out) {
                chk(static_cast<int>(out->value.size()) == C,
                    "Output length == col");
                bool ok = approx_eq(out->value, expected);
                chk(ok, "OS output values correct");
                if (!ok) { print_vec("expect:", expected); print_vec("got:   ", out->value); }
            }
        }
        wait(2, SC_NS);

        // ════════════════════════════════════════════════════════════════════
        // TEST 3 – QK (Attention scores, data from KV buffer)
        //   row = head_dim = 4,  col = num_tokens = 3
        //   Q[4]     = {1,2,3,4}
        //   K[3×4]   = {1,…,12}  (row-major: K[t][i] = t*4+i+1)
        //   scale    = 1/√4 = 0.5
        //   scores   = {15, 35, 55}
        // ════════════════════════════════════════════════════════════════════
        {
            const int HD = 4, NT = 3;
            std::vector<float> Q(HD); std::iota(Q.begin(), Q.end(), 1.f);
            std::vector<float> K(NT * HD); std::iota(K.begin(), K.end(), 1.f);
            auto expected = ref_qk(HD, NT, Q, K);

            auto out = run_one("QK (KV buffer)", ArrayInst_t::QK, HD, NT, Q, K, true);
            if (out) {
                chk(static_cast<int>(out->value.size()) == NT,
                    "Output length == num_tokens");
                bool ok = approx_eq(out->value, expected);
                chk(ok, "QK output values correct");
                if (!ok) { print_vec("expect:", expected); print_vec("got:   ", out->value); }
            }
        }
        wait(2, SC_NS);

        // ════════════════════════════════════════════════════════════════════
        // TEST 4 – SV (Attention context, data from KV buffer)
        //   row = num_tokens = 3,  col = head_dim = 4
        //   P[3]    = {0.2, 0.5, 0.3}
        //   V[3×4]  = {1,…,12}
        //   ctx[j]  = Σ_t P[t]·V[t*4+j]  →  {5.4, 6.4, 7.4, 8.4}
        // ════════════════════════════════════════════════════════════════════
        {
            const int NT = 3, HD = 4;
            std::vector<float> P = {0.2f, 0.5f, 0.3f};
            std::vector<float> V(NT * HD); std::iota(V.begin(), V.end(), 1.f);
            auto expected = ref_sv(NT, HD, P, V);

            auto out = run_one("SV (KV buffer)", ArrayInst_t::SV, NT, HD, P, V, true);
            if (out) {
                chk(static_cast<int>(out->value.size()) == HD,
                    "Output length == head_dim");
                bool ok = approx_eq(out->value, expected);
                chk(ok, "SV output values correct");
                if (!ok) { print_vec("expect:", expected); print_vec("got:   ", out->value); }
            }
        }
        wait(2, SC_NS);

        // ════════════════════════════════════════════════════════════════════
        // TEST 5 – IS multi-chunk DRAM transfer
        //   72 elements > WEIGHT_BUF_BANDWIDTH (64) → dram_proxy sends 2 chunks.
        //   Verifies that ArrayUnit correctly reassembles split DRAM responses.
        // ════════════════════════════════════════════════════════════════════
        {
            const int R = 8, C = 9;   // 72 elements → ceil(72/64) = 2 chunks
            std::vector<float> x(R); std::iota(x.begin(), x.end(), 1.f);
            std::vector<float> W(R * C); std::iota(W.begin(), W.end(), 1.f);
            auto expected = ref_gemv(R, C, x, W);

            auto out = run_one("IS (DRAM, multi-chunk)", ArrayInst_t::IS, R, C, x, W, false);
            if (out) {
                chk(static_cast<int>(out->value.size()) == C,
                    "Output length == col");
                bool ok = approx_eq(out->value, expected);
                chk(ok, "IS multi-chunk output correct");
                if (!ok) { print_vec("expect:", expected); print_vec("got:   ", out->value); }
            }
        }

        // ── summary ──────────────────────────────────────────────────────────
        std::cout << "\n════════════════════════════════════════\n"
                  << "Results: " << g_pass << " PASS, " << g_fail << " FAIL\n"
                  << "════════════════════════════════════════\n";
        sc_stop();
    }
};

// ─── sc_main ─────────────────────────────────────────────────────────────────
int sc_main(int /*argc*/, char* /*argv*/[]) {
    sc_report_handler::set_actions(SC_INFO,    SC_DO_NOTHING);
    sc_report_handler::set_actions(SC_WARNING, SC_DO_NOTHING);
    ArrayUnitTB tb("tb");
    sc_start();
    return (g_fail == 0) ? 0 : 1;
}

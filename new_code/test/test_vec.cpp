// test_vec.cpp ── SystemC testbench for VectorUnit<float>
//
// Port connection policy (as required):
//   sc_in / sc_out  →  sc_buffer<T>
//   buffer_in       →  buffer<T>
//
// Tests: ADD, MUL, RMS, ROPE, SOFTMAX, SILU

#define SC_INCLUDE_DYNAMIC_PROCESSES
#include <systemc.h>
#include <cmath>
#include <iostream>
#include <memory>
#include <vector>

#include "Core/VectorUnit/VectorUnit.h"
#include "Core/VectorUnit/vector_params.h"
#include "utils/BaseInst.h"
#include "utils/Data.h"
#include "utils/buffer.h"
#include "utils/busyState.h"

using namespace LLM_SIM_INST;
using namespace LLM_SIM_DATA;
using namespace LLM_SIM_VEC;
using namespace LLM_SIM_BUSY;

// ─── pass/fail counters ───────────────────────────────────────────────────────
static int g_pass = 0, g_fail = 0;
static void chk(bool cond, const std::string& msg) {
    if (cond) { std::cout << "  [PASS] " << msg << "\n"; ++g_pass; }
    else       { std::cout << "  [FAIL] " << msg << "\n"; ++g_fail; }
}

// ─── testbench ────────────────────────────────────────────────────────────────
SC_MODULE(VecUnitTB) {
    sc_clock clk;

    // sc_in / sc_out → sc_buffer
    sc_buffer<DataPtr_t<float>>  in_buf;      // → dut.input_buffer_in
    sc_buffer<DataPtr_t<float>>  weight_buf;  // → dut.weight_buffer_in
    sc_buffer<DataPtr_t<float>>  out_buf;     // ← dut.output_buffer_out
    sc_buffer<VectorBusyPtr_t>   busy_buf;    // ← dut.vector_busy

    // buffer_in port → buffer
    buffer<VectorInstPtr_t>      inst_buf;    // → dut.vector_inst_in

    VectorUnit<float> dut;

    // ── factory helpers ───────────────────────────────────────────────────────
    static DataPtr_t<float> make_data(std::vector<float> v) {
        auto p = std::make_shared<Data_t<float>>();
        p->value = std::move(v);
        return p;
    }
    // Initial value for out_buf — prevents null-deref on DUT's first read
    static DataPtr_t<float> make_zero() {
        auto p = std::make_shared<Data_t<float>>();
        p->value.assign(VEC_SIZE, 0.f);
        return p;
    }

    SC_HAS_PROCESS(VecUnitTB);

    VecUnitTB(sc_module_name nm)
        : sc_module(nm), clk("clk", 1.0, SC_NS),
          in_buf("in_buf"), weight_buf("weight_buf"),
          out_buf("out_buf", make_zero()),  // non-null initial value
          busy_buf("busy_buf"),
          inst_buf("inst_buf"),
          dut("dut", 0)  // id = 0
    {
        dut.clk(clk);
        dut.input_buffer_in(in_buf);
        dut.weight_buffer_in(weight_buf);
        dut.output_buffer_out(out_buf);
        dut.vector_busy(busy_buf);
        dut.vector_inst_in(inst_buf);

        SC_THREAD(run_tests);
    }

    // Wait until busy_buf holds a ptr where isBusy() == want
    bool wait_busy(bool want, int timeout_ns = 5000000) {
        for (int i = 0; i < timeout_ns; ++i) {
            auto b = busy_buf.read();
            if (b && b->isBusy() == want) return true;
            wait(1, SC_NS);
        }
        return false;
    }

    DataPtr_t<float> run_one(const std::string& label,
                              VectorInst_t::VectorMode_t mode,
                              std::vector<float> input,
                              std::vector<float> weight) {
        std::cout << "\n── " << label << " ──\n";

        in_buf.write(make_data(std::move(input)));
        weight_buf.write(make_data(std::move(weight)));
        wait(2, SC_NS);

        // VectorInst_t(mode, dim) — explicit constructor
        auto inst = std::make_shared<VectorInst_t>(mode, VEC_SIZE);
        chk(inst_buf.nb_write(inst), "Instruction written to inst_buf");

        chk(wait_busy(true),  label + ": vector_busy HIGH after inst");
        chk(wait_busy(false), label + ": vector_busy LOW after completion");

        auto result = out_buf.read();
        chk(result != nullptr, label + ": output DataPtr not null");
        return result;
    }

    void run_tests() {
        wait(5, SC_NS); // let DUT init

        // ── TEST 1: ADD ───────────────────────────────────────────────────────
        {
            std::vector<float> in(VEC_SIZE), wt(VEC_SIZE);
            for (int i = 0; i < VEC_SIZE; ++i) { in[i] = float(i); wt[i] = float(VEC_SIZE - i); }
            auto res = run_one("ADD", VectorInst_t::ADD, in, wt);
            if (res) {
                chk((int)res->value.size() == VEC_SIZE, "ADD: output length == VEC_SIZE");
                bool ok = true;
                for (int i = 0; i < VEC_SIZE; ++i)
                    if (std::abs(res->value[i] - float(VEC_SIZE)) > 1e-4f) { ok = false; break; }
                chk(ok, "ADD: every element == VEC_SIZE");
            }
        }
        wait(2, SC_NS);

        // ── TEST 2: MUL ───────────────────────────────────────────────────────
        {
            std::vector<float> in(VEC_SIZE), wt(VEC_SIZE, 2.f);
            for (int i = 0; i < VEC_SIZE; ++i) in[i] = float(i + 1);
            auto res = run_one("MUL", VectorInst_t::MUL, in, wt);
            if (res) {
                chk((int)res->value.size() == VEC_SIZE, "MUL: output length == VEC_SIZE");
                bool ok = true;
                for (int i = 0; i < VEC_SIZE; ++i)
                    if (std::abs(res->value[i] - float((i+1)*2)) > 1e-4f) { ok = false; break; }
                chk(ok, "MUL: every element == (i+1)*2");
            }
        }
        wait(2, SC_NS);

        // ── TEST 3: RMS ───────────────────────────────────────────────────────
        {
            std::vector<float> in(VEC_SIZE), wt(VEC_SIZE, 1.f);
            float sq = 0.f;
            for (int i = 0; i < VEC_SIZE; ++i) { in[i] = float(i % 10 + 1); sq += in[i]*in[i]; }
            float rms = std::sqrt(sq / float(VEC_SIZE));
            auto res = run_one("RMS", VectorInst_t::RMS, in, wt);
            if (res) {
                chk((int)res->value.size() == VEC_SIZE, "RMS: output length == VEC_SIZE");
                bool ok = true;
                const float eps = 1e-5f;
                for (int i = 0; i < VEC_SIZE; ++i) {
                    float ev = (in[i] * wt[i]) / (rms + eps);
                    if (std::abs(res->value[i] - ev) > 1e-3f) { ok = false; break; }
                }
                chk(ok, "RMS: normalized values correct");
            }
        }
        wait(2, SC_NS);

        // ── TEST 4: ROPE ──────────────────────────────────────────────────────
        // Rotate (1, 0) by 90°: cos=0, sin=1 → result (0, 1)
        {
            std::vector<float> in(VEC_SIZE, 0.f), wt(VEC_SIZE, 0.f);
            for (int k = 0; k < VEC_SIZE / 2; ++k) {
                in[2*k] = 1.f;  in[2*k+1] = 0.f;
                wt[2*k] = 0.f;  wt[2*k+1] = 1.f;
            }
            auto res = run_one("ROPE", VectorInst_t::ROPE, in, wt);
            if (res) {
                chk((int)res->value.size() == VEC_SIZE, "ROPE: output length == VEC_SIZE");
                bool ok = true;
                for (int k = 0; k < VEC_SIZE / 2 && ok; ++k) {
                    if (std::abs(res->value[2*k]   - 0.f) > 1e-4f) ok = false;
                    if (std::abs(res->value[2*k+1] - 1.f) > 1e-4f) ok = false;
                }
                chk(ok, "ROPE: 90deg rotation of (1,0) gives (0,1)");
            }
        }
        wait(2, SC_NS);

        // ── TEST 5: SOFTMAX (all-zero → uniform 1/N) ─────────────────────────
        {
            std::vector<float> in(VEC_SIZE, 0.f), wt(VEC_SIZE, 0.f);
            auto res = run_one("SOFTMAX", VectorInst_t::SOFTMAX, in, wt);
            if (res) {
                chk((int)res->value.size() == VEC_SIZE, "SOFTMAX: output length == VEC_SIZE");
                float expected = 1.f / float(VEC_SIZE);
                float sum = 0.f;
                bool ok = true;
                for (int i = 0; i < VEC_SIZE; ++i) {
                    sum += res->value[i];
                    if (std::abs(res->value[i] - expected) > 1e-5f) ok = false;
                }
                chk(ok, "SOFTMAX: every element == 1/VEC_SIZE");
                chk(std::abs(sum - 1.f) < 1e-3f, "SOFTMAX: sums to 1.0");
            }
        }
        wait(2, SC_NS);

        // ── TEST 6: SILU ──────────────────────────────────────────────────────
        // silu(x) = x * sigmoid(x); test with pattern {10, 0, -10, ...}
        {
            std::vector<float> in(VEC_SIZE, 0.f), wt(VEC_SIZE, 0.f);
            for (int i = 0; i < VEC_SIZE; ++i) {
                if      (i % 3 == 0) in[i] =  10.f;
                else if (i % 3 == 1) in[i] =   0.f;
                else                 in[i] = -10.f;
            }
            auto res = run_one("SILU", VectorInst_t::SILU, in, wt);
            if (res) {
                chk((int)res->value.size() == VEC_SIZE, "SILU: output length == VEC_SIZE");
                bool ok = true;
                for (int i = 0; i < VEC_SIZE && ok; ++i) {
                    float x = in[i];
                    float ev = x / (1.f + std::exp(-x));
                    if (std::abs(res->value[i] - ev) > 1e-3f) ok = false;
                }
                chk(ok, "SILU: silu(x) = x*sigmoid(x) correct");
            }
        }

        std::cout << "\n=== VectorUnit test summary: "
                  << g_pass << " passed, " << g_fail << " failed ===\n";
        sc_stop();
    }
};

int sc_main(int argc, char* argv[]) {
    VecUnitTB tb("tb");
    sc_start();
    return (g_fail == 0) ? 0 : 1;
}

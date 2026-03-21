// test_vec.cpp ── SystemC testbench for VectorUnit<float>
//
// Channels:
//   in_buf / weight_buf / out_buf  →  sc_buffer<DataPtr_t<float>>   (sc_in / sc_out)
//   inst_buf                       →  buffer<VectorInstPtr_t>        (buffer_in)
//
// VectorUnit and VectorOp are compiled into core_lib (explicit template
// instantiations in their .cpp files), so no .cpp includes are needed here.
//
// Build / run (from new_code/build):
//   cmake .. && make test_vec && ./bin/test_vec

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

using namespace LLM_SIM_INST;
using namespace LLM_SIM_DATA;
using namespace LLM_SIM_VEC;

// ─── pass / fail tracking ────────────────────────────────────────────────────
static int g_pass = 0;
static int g_fail = 0;

static void chk(bool cond, const std::string& msg) {
    if (cond) { std::cout << "  [PASS] " << msg << "\n"; ++g_pass; }
    else       { std::cout << "  [FAIL] " << msg << "\n"; ++g_fail; }
}

// ─── testbench ───────────────────────────────────────────────────────────────
SC_MODULE(VecUnitTB) {

    sc_clock clk;

    // sc_buffer<DataPtr_t<float>> binds to sc_in / sc_out in VectorUnit.
    // out_buf is constructed with an initial VEC_SIZE-zero DataPtr so that
    // VectorUnit's first "*output_buffer_out.read()" never dereferences null.
    sc_buffer<DataPtr_t<float>> in_buf;
    sc_buffer<DataPtr_t<float>> weight_buf;
    sc_buffer<DataPtr_t<float>> out_buf;

    // Instruction channel: buffer_in<VectorInstPtr_t> in VectorUnit
    buffer<VectorInstPtr_t> inst_buf;

    sc_signal<bool> busy_sig;

    VectorUnit<float> dut;

    // ── factory helpers ───────────────────────────────────────────────────────
    static DataPtr_t<float> make_data(std::vector<float> v) {
        auto p = std::make_shared<Data_t<float>>();
        p->value = std::move(v);
        return p;
    }

    // Initialiser for out_buf: VEC_SIZE zeros prevent null-deref on first read.
    static DataPtr_t<float> make_zero() {
        auto p = std::make_shared<Data_t<float>>();
        p->value.assign(VEC_SIZE, 0.f);
        return p;
    }

    SC_HAS_PROCESS(VecUnitTB);

    VecUnitTB(sc_module_name nm)
        : sc_module(nm),
          clk("clk", 1.0, SC_NS),
          in_buf("in_buf"),
          weight_buf("weight_buf"),
          out_buf("out_buf", make_zero()),   // ← initial value, no null-deref
          inst_buf("inst_buf"),
          busy_sig("busy_sig"),
          dut("dut")
    {
        dut.clk(clk);
        dut.input_buffer_in(in_buf);
        dut.weight_buffer_in(weight_buf);
        dut.output_buffer_out(out_buf);
        dut.vector_inst_in(inst_buf);
        dut.vector_busy(busy_sig);

        SC_THREAD(run_tests);
    }

    // ── helpers ───────────────────────────────────────────────────────────────
    bool wait_busy(bool want, int max_ns = 500000) {
        for (int i = 0; i < max_ns; ++i) {
            if (busy_sig.read() == want) return true;
            wait(1, SC_NS);
        }
        return false;
    }

    // Drive inputs, issue instruction, wait for completion, return output.
    DataPtr_t<float> run_one(const std::string&          label,
                              VectorInst_t::VectorMode_t  mode,
                              std::vector<float>          input,
                              std::vector<float>          weight) {
        std::cout << "\n── " << label << " ──\n";

        in_buf.write(make_data(std::move(input)));
        weight_buf.write(make_data(std::move(weight)));
        wait(2, SC_NS);   // let sc_buffer values propagate

        auto inst  = std::make_shared<VectorInst_t>();
        inst->mode = mode;
        inst->dim  = VEC_SIZE;
        chk(inst_buf.nb_write(inst), "Instruction written to inst_buf");

        chk(wait_busy(true),  "vector_busy pulled HIGH when instruction read");
        chk(wait_busy(false), "vector_busy pulled LOW after operation completes");

        auto result = out_buf.read();
        chk(result != nullptr, "Output DataPtr_t is non-null");
        return result;
    }

    // ── main test thread ──────────────────────────────────────────────────────
    void run_tests() {
        wait(5, SC_NS);   // let DUT initialise (first clock edges pass idly)

        // ════════════════════════════════════════════════════════════════════
        // TEST 1 – ADD:  y[i] = i + (VEC_SIZE − i)  →  every element == VEC_SIZE
        // ════════════════════════════════════════════════════════════════════
        {
            std::vector<float> in(VEC_SIZE), wt(VEC_SIZE);
            for (int i = 0; i < VEC_SIZE; ++i) {
                in[i] = float(i);
                wt[i] = float(VEC_SIZE - i);
            }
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

        // ════════════════════════════════════════════════════════════════════
        // TEST 2 – MUL:  y[i] = (i+1) * 2
        // ════════════════════════════════════════════════════════════════════
        {
            std::vector<float> in(VEC_SIZE), wt(VEC_SIZE, 2.f);
            for (int i = 0; i < VEC_SIZE; ++i) in[i] = float(i + 1);
            auto res = run_one("MUL", VectorInst_t::MUL, in, wt);
            if (res) {
                chk((int)res->value.size() == VEC_SIZE, "MUL: output length == VEC_SIZE");
                bool ok = true;
                for (int i = 0; i < VEC_SIZE; ++i)
                    if (std::abs(res->value[i] - float((i + 1) * 2)) > 1e-4f) { ok = false; break; }
                chk(ok, "MUL: every element == (i+1)*2");
            }
        }
        wait(2, SC_NS);

        // ════════════════════════════════════════════════════════════════════
        // TEST 3 – RMS:  input[i] = (i%10)+1,  weight[i] = 1
        //   out[i] = (input[i] * weight[i]) / (rms + 1e-5)
        // ════════════════════════════════════════════════════════════════════
        {
            std::vector<float> in(VEC_SIZE), wt(VEC_SIZE, 1.f);
            float sq = 0.f;
            for (int i = 0; i < VEC_SIZE; ++i) {
                in[i] = float(i % 10 + 1);
                sq += in[i] * in[i];
            }
            float rms = std::sqrt(sq / float(VEC_SIZE));
            const float eps = 1e-5f;
            auto res = run_one("RMS", VectorInst_t::RMS, in, wt);
            if (res) {
                chk((int)res->value.size() == VEC_SIZE, "RMS: output length == VEC_SIZE");
                bool ok = true;
                for (int i = 0; i < VEC_SIZE; ++i) {
                    float ev = (in[i] * wt[i]) / (rms + eps);
                    if (std::abs(res->value[i] - ev) > 1e-3f) { ok = false; break; }
                }
                chk(ok, "RMS: normalized values correct");
            }
        }
        wait(2, SC_NS);

        // ════════════════════════════════════════════════════════════════════
        // TEST 4 – ROPE:  rotate each pair (1, 0) by 90°  →  result (0, 1)
        //   weight[2k] = cos = 0,  weight[2k+1] = sin = 1
        //   y0 = a*cos − b*sin = 1*0 − 0*1 = 0
        //   y1 = a*sin + b*cos = 1*1 + 0*0 = 1
        // ════════════════════════════════════════════════════════════════════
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
                chk(ok, "ROPE: 90° rotation of (1,0) gives (0,1)");
            }
        }
        wait(2, SC_NS);

        // ════════════════════════════════════════════════════════════════════
        // TEST 5 – SOFTMAX:  all-zero input  →  uniform 1/VEC_SIZE
        // ════════════════════════════════════════════════════════════════════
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
                chk(std::abs(sum - 1.f) < 1e-3f, "SOFTMAX: output sums to 1.0");
            }
        }
        wait(2, SC_NS);

        // ════════════════════════════════════════════════════════════════════
        // TEST 6 – SILU:  silu(x) = x * sigmoid(x)
        //   pattern: {10, 0, -10, 10, 0, -10, …}
        // ════════════════════════════════════════════════════════════════════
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
                    float sig = 1.f / (1.f + std::exp(-in[i]));
                    if (std::abs(res->value[i] - in[i] * sig) > 1e-3f) ok = false;
                }
                chk(ok, "SILU: x * sigmoid(x) correct");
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
    VecUnitTB tb("tb");
    sc_start();
    return (g_fail == 0) ? 0 : 1;
}


// test_array.cpp ── SystemC testbench for ArrayUnit<float>
//
// Port connection policy (as required):
//   sc_in / sc_out  →  sc_buffer<T>
//   sc_fifo_in / sc_fifo_out  →  sc_fifo<T>
//   buffer_in  →  buffer<T>
//
// Tests:
//   1. IS GEMV 4×4 (single DRAM chunk)
//   2. OS GEMV 4×4 (single DRAM chunk)
//   3. QK attention scores (head_dim=4, num_tokens=3)
//   4. SV attention context (num_tokens=3, head_dim=4)

#define SC_INCLUDE_DYNAMIC_PROCESSES
#include <systemc.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <numeric>
#include <vector>
#include <limits>
#include "utils/bfloat16.h"
#include "Core/MainCtrl/Decoder/ArrayDec/ArrayDec.h"

#include "Core/ArrayUnit/ArrayUnit.h"
#include "Core/ArrayUnit/array_params.h"
#include "utils/BaseInst.h"
#include "utils/Data.h"
#include "utils/Req.h"
#include "utils/buffer.h"
#include "utils/busyState.h"

using namespace LLM_SIM_INST;
using namespace LLM_SIM_DATA;
using namespace LLM_SIM_DRAM;
using namespace LLM_SIM_ARRAY;
using namespace LLM_SIM_BUSY;

// ─── pass/fail counters ───────────────────────────────────────────────────────
static int g_pass = 0, g_fail = 0;
static void chk(bool cond, const std::string& msg) {
    if (cond) { std::cout << "  [PASS] " << msg << "\n"; ++g_pass; }
    else       { std::cout << "  [FAIL] " << msg << "\n"; ++g_fail; }
}

// ─── reference GEMV: y[j] = Σ_i in[i] * W[i*col+j] ──────────────────────────
static std::vector<float> ref_gemv(int row, int col,
    const std::vector<float>& x, const std::vector<float>& W) {
    std::vector<float> y(col, 0.f);
    for (int i = 0; i < row; ++i)
        for (int j = 0; j < col; ++j)
            y[j] += x[i] * W[i * col + j];
    return y;
}

// ─── reference QK: scores[t] = (1/√head_dim) Σ_i Q[i]*K[t*head_dim+i] ───────
static std::vector<float> ref_qk(int head_dim, int num_tok,
    const std::vector<float>& Q, const std::vector<float>& K) {
    const float scale = 1.f / std::sqrt(float(head_dim));
    std::vector<float> s(num_tok);
    for (int t = 0; t < num_tok; ++t) {
        float sum = 0.f;
        for (int i = 0; i < head_dim; ++i) sum += Q[i] * K[t * head_dim + i];
        s[t] = sum * scale;
    }
    return s;
}

// ─── reference SV: ctx[j] = Σ_t P[t]*V[t*head_dim+j] ────────────────────────
static std::vector<float> ref_sv(int num_tok, int head_dim,
    const std::vector<float>& P, const std::vector<float>& V) {
    std::vector<float> ctx(head_dim, 0.f);
    for (int t = 0; t < num_tok; ++t)
        for (int j = 0; j < head_dim; ++j)
            ctx[j] += P[t] * V[t * head_dim + j];
    return ctx;
}

static bool approx_eq(const std::vector<float>& a, const std::vector<float>& b,
                      float eps = 1e-4f) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (std::abs(a[i] - b[i]) > eps) return false;
    return true;
}

// ─── testbench ────────────────────────────────────────────────────────────────
SC_MODULE(ArrayUnitTB) {
    sc_clock clk;

    // sc_in / sc_out → sc_buffer
    sc_buffer<DataPtr_t<float>>  in_buf;       // → dut.in_buf_in
    sc_buffer<DataPtr_t<float>>  out_buf;      // ← dut.out_buf_out
    sc_buffer<ArrayBusyPtr_t>    busy_buf;     // ← dut.array_busy

    // sc_fifo ports → sc_fifo
    sc_fifo<DataPtr_t<float>>    weight_fifo;    // → dut.weight_buf_in
    sc_fifo<ReqPtr_t>            dram_req_fifo;    // ← dut.dram_req_out
    sc_fifo<DataPtr_t<float>>    dram_write_fifo;  // ← dut.dram_write_out (unused in this test)

    // buffer_in port → buffer
    buffer<ArrayInstPtr_t>       inst_buf;     // → dut.inst_in

    ArrayUnit<float> dut;

    std::vector<float> weight_to_send; // set by run_tests, consumed by dram_proxy

    SC_HAS_PROCESS(ArrayUnitTB);

    ArrayUnitTB(sc_module_name nm)
        : sc_module(nm), clk("clk", 1.0, SC_NS),
          in_buf("in_buf"), out_buf("out_buf"), busy_buf("busy_buf"),
          weight_fifo("weight_fifo", 16), dram_req_fifo("dram_req_fifo", 8),
          dram_write_fifo("dram_write_fifo", 8),
          inst_buf("inst_buf"),
          dut("dut", 0)  // id = 0
    {
        dut.clk(clk);
        dut.in_buf_in(in_buf);
        dut.out_buf_out(out_buf);
        dut.array_busy(busy_buf);
        dut.weight_buf_in(weight_fifo);
        dut.dram_req_out(dram_req_fifo);
        dut.dram_write_out(dram_write_fifo);
        dut.inst_in(inst_buf);

        SC_THREAD(dram_proxy);
        SC_THREAD(run_tests);
    }

    // DRAM proxy: consume request, feed all weights as a single packet
    void dram_proxy() {
        while (true) {
            const auto req = dram_req_fifo.read(); // consume request (blocking)
            auto chunk = std::make_shared<Data_t<float>>();
            if (req->bf16) {
                for (float value : weight_to_send) chunk->packed_bf16.push_back(LLM_SIM_NUMERIC::to_bfloat16(value));
            } else chunk->value = weight_to_send;
            weight_fifo.write(chunk);
        }
    }

    // Wait until busy_buf holds a ptr where isBusy() == want
    bool wait_busy(bool want, int timeout_ns = 100000) {
        for (int i = 0; i < timeout_ns; ++i) {
            auto b = busy_buf.read();
            if (b && b->isBusy() == want) return true;
            wait(1, SC_NS);
        }
        return false;
    }

    DataPtr_t<float> run_one(const std::string& label,
                              ArrayInst_t::ArrayMode_t mode,
                              int row, int col,
                              const std::vector<float>& input,
                              const std::vector<float>& weight, bool bf16 = false) {
        std::cout << "\n── " << label << " (row=" << row << " col=" << col << ") ──\n";

        weight_to_send = weight;

        auto in_ptr = std::make_shared<Data_t<float>>();
        in_ptr->value = input;
        in_buf.write(in_ptr);
        wait(2, SC_NS);

        // ArrayInst_t(mode, row, col, req_ptr) – req_ptr is used to fetch weight data
        auto addr = std::make_shared<LLM_SIM_DRAM::DRAMAddr_t>(
            "tbweight", /*offset_bytes=*/0,
            static_cast<uint64_t>(row * col) * (bf16 ? 2 : sizeof(float)));
        auto req = std::make_shared<LLM_SIM_DRAM::Req_t>(
            addr, static_cast<uint64_t>(row * col), /*is_read=*/true, bf16);
        auto inst = std::make_shared<ArrayInst_t>(mode, row, col, req, ArrayInst_t::WeightAction_t::FETCH_AND_COMPUTE, bf16);
        const auto cycles_before = dut.computeCycles();
        const auto macs_before = dut.macOperations();
        const auto converted_before = dut.bf16ConvertCycles();
        chk(inst_buf.nb_write(inst), "Instruction written to inst_buf");

        chk(wait_busy(true),  label + ": array_busy HIGH after inst");
        chk(wait_busy(false), label + ": array_busy LOW after completion");
        chk(dut.computeCycles() - cycles_before == compute_cycles(row, col, mode == ArrayInst_t::QK),
            label + ": modeled compute cycle count");
        chk(dut.macOperations() - macs_before == static_cast<uint64_t>(row) * col,
            label + ": exact MAC count");
        if (bf16) chk(dut.bf16ConvertCycles() - converted_before == bf16_convert_cycles(row), label + ": conversion cycles");

        auto out = out_buf.read();
        chk(out != nullptr, label + ": output DataPtr not null");
        return out;
    }

    void run_tests() {
        wait(5, SC_NS); // let DUT init

        // ── TEST 1: IS GEMV 4×4 ───────────────────────────────────────────────
        {
            const int R = 4, C = 4;
            std::vector<float> x(R), W(R*C);
            std::iota(x.begin(), x.end(), 1.f);
            std::iota(W.begin(), W.end(), 1.f);
            auto out = run_one("IS GEMV 4x4", ArrayInst_t::IS, R, C, x, W);
            if (out) {
                auto ref = ref_gemv(R, C, x, W);
                chk((int)out->value.size() == C, "IS: output size == col");
                chk(approx_eq(out->value, ref), "IS: values correct");
            }
        }
        wait(2, SC_NS);

        // ── TEST 2: OS GEMV 4×4 ───────────────────────────────────────────────
        {
            const int R = 4, C = 4;
            std::vector<float> x = {2.f, 4.f, 6.f, 8.f};
            std::vector<float> W(R*C, 1.f);
            auto out = run_one("OS GEMV 4x4", ArrayInst_t::OS, R, C, x, W);
            if (out) {
                auto ref = ref_gemv(R, C, x, W);
                chk((int)out->value.size() == C, "OS: output size == col");
                chk(approx_eq(out->value, ref), "OS: values correct");
            }
        }
        wait(2, SC_NS);

        // ── TEST 3: QK scores (head_dim=4, num_tokens=3) ─────────────────────
        {
            const int HD = 4, NT = 3;
            std::vector<float> Q(HD), K(NT*HD);
            std::iota(Q.begin(), Q.end(), 1.f);
            std::iota(K.begin(), K.end(), 1.f);
            auto out = run_one("QK attention", ArrayInst_t::QK, HD, NT, Q, K);
            if (out) {
                auto ref = ref_qk(HD, NT, Q, K);
                chk((int)out->value.size() == NT, "QK: output size == num_tokens");
                chk(approx_eq(out->value, ref), "QK: values correct");
            }
        }
        wait(2, SC_NS);

        // ── TEST 4: SV context (num_tokens=3, head_dim=4) ────────────────────
        {
            const int NT = 3, HD = 4;
            std::vector<float> P(NT, 1.f/NT), V(NT*HD);
            std::iota(V.begin(), V.end(), 1.f);
            auto out = run_one("SV attention", ArrayInst_t::SV, NT, HD, P, V);
            if (out) {
                auto ref = ref_sv(NT, HD, P, V);
                chk((int)out->value.size() == HD, "SV: output size == head_dim");
                chk(approx_eq(out->value, ref), "SV: values correct");
            }
        }

        {
            const int rows = 3, cols = 10;
            std::vector<float> x = {1.f, -2.f, 0.5f}, weights(rows * cols);
            std::iota(weights.begin(), weights.end(), -10.f);
            auto out = run_one("IS partial second tile", ArrayInst_t::IS, rows, cols, x, weights);
            chk(out && approx_eq(out->value, ref_gemv(rows, cols, x, weights)), "Partial tile values correct");
        }
        using namespace LLM_SIM_NUMERIC;
        chk(to_bfloat16(1.00390625f) == 0x3f80 && to_bfloat16(1.01171875f) == 0x3f82 &&
            to_bfloat16(-1.00390625f) == 0xbf80, "BF16 ties-to-even for both signs");
        chk(to_bfloat16(-0.0f) == 0x8000 && to_bfloat16(std::ldexp(1.f, -133)) == 1 &&
            to_bfloat16(std::ldexp(1.f, -134)) == 0, "BF16 signed zero and subnormal rounding");
        chk(to_bfloat16(std::numeric_limits<float>::infinity()) == 0x7f80 &&
            std::isnan(from_bfloat16(to_bfloat16(std::numeric_limits<float>::quiet_NaN()))) &&
            std::isinf(from_bfloat16(to_bfloat16(std::numeric_limits<float>::max()))), "BF16 infinity, NaN and overflow");
        {
            const std::vector<float> x = {1.00390625f, -1.01171875f, 0.5f};
            std::vector<float> w(30);
            for (size_t i = 0; i < w.size(); ++i) w[i] = (static_cast<int>(i) - 10) * 0.137f;
            const auto result = run_one("BF16 partial tile", ArrayInst_t::IS, 3, 10, x, w, true);
            auto qx = x, qw = w;
            for (auto& value : qx) value = from_bfloat16(to_bfloat16(value));
            for (auto& value : qw) value = from_bfloat16(to_bfloat16(value));
            chk(result && approx_eq(result->value, ref_gemv(3, 10, qx, qw)), "BF16 operands, FP32 results");
            const auto accumulated = run_one("BF16 FP32 accumulator", ArrayInst_t::IS, 3, 1,
                {1, 1, 1}, {256, 1, -256}, true);
            chk(accumulated && accumulated->value[0] == 1.f, "FP32 accumulation retains small term lost by BF16 accumulation");
        }
        {
            ArrayDec decoder;
            const auto load = std::dynamic_pointer_cast<ArrayInst_t>(decoder.decode("ARRAY LOAD_BF16 128 64 tbweight 0 16384"));
            const auto reuse = std::dynamic_pointer_cast<ArrayInst_t>(decoder.decode("ARRAY IS_BF16 128 64 REUSE"));
            chk(load && load->bf16 && load->req_ptr->bf16 && reuse && reuse->bf16, "Packed BF16 LOAD/REUSE decoding");
            weight_to_send.assign(8192, 0.5f);
            const auto reads = dut.weightReadRequests(), bytes = dut.weightReadBytes();
            chk(inst_buf.nb_write(load) && wait_busy(true) && wait_busy(false), "Load full 16 KiB BF16 resident bank");
            chk(dut.residentWeightElements() == 8192 && dut.residentWeightBytes() == 16384, "8192 BF16 weights fit unchanged bank bytes");
            for (float input_value : {1.f, 2.f}) {
                auto input = std::make_shared<Data_t<float>>(); input->value.assign(128, input_value);
                in_buf.write(input); wait(2, SC_NS);
                chk(inst_buf.nb_write(reuse) && wait_busy(true) && wait_busy(false), "BF16 resident reuse completes");
                const auto result = out_buf.read();
                chk(result && std::all_of(result->value.begin(), result->value.end(),
                    [input_value](float value) { return value == 64.f * input_value; }), "BF16 reuse result");
            }
            chk(dut.weightReadRequests() == reads + 1 && dut.weightReadBytes() == bytes + 16384, "Reuse avoids repeated BF16 reads");
            bool rejected = false;
            try { decoder.decode("ARRAY LOAD_BF16 128 64 tbweight 0 32768"); }
            catch (const std::invalid_argument&) { rejected = true; }
            chk(rejected, "BF16 decoder rejects FP32-sized packed weight request");
            bool helper_rejected = false;
            try { ArrayOp<float>().execute(reuse, Data_t<float>(), Data_t<float>()); }
            catch (const std::invalid_argument&) { helper_rejected = true; }
            chk(helper_rejected, "Legacy FP32 helper rejects BF16 instead of silently using FP32 math");
        }
        std::cout << "\n=== ArrayUnit test summary: "
                  << g_pass << " passed, " << g_fail << " failed ===\n";
        sc_stop();
    }
};

int sc_main(int argc, char* argv[]) {
    ArrayUnitTB tb("tb");
    sc_start();
    return (g_fail == 0) ? 0 : 1;
}

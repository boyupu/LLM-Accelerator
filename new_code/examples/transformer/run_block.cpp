#include <systemc.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <vector>
#include "Core/Core.h"

using Values = std::vector<float>;
static Values load(const std::string& name) {
    std::ifstream file(name, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("Cannot open " + name);
    const auto bytes = file.tellg();
    if (bytes <= 0 || bytes % sizeof(float)) throw std::runtime_error("Invalid tensor: " + name);
    Values values(static_cast<size_t>(bytes) / sizeof(float));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(values.data()), bytes)) throw std::runtime_error("Cannot read " + name);
    return values;
}
static void save(const std::string& name, const Values& values) {
    std::ofstream file(name, std::ios::binary);
    file.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
    if (!file) throw std::runtime_error("Cannot write " + name);
}
static double error(const Values& a, const Values& b) {
    if (a.size() != b.size()) throw std::runtime_error("Tensor shape mismatch");
    double result = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) throw std::runtime_error("Nonfinite tensor value");
        result = std::max(result, static_cast<double>(std::abs(a[i] - b[i])));
    }
    return result;
}

struct Block {
    static constexpr int d = 32, hidden = 64, tokens = 16;
    std::map<std::string, Values> tensors, stages, expected;
    Values keys, values;
    Block() {
        for (const std::string name : {"input", "gamma1", "gamma2", "wq", "wk", "wv", "wo",
                                      "wgate", "wup", "wdown", "rope", "k_initial", "v_initial"})
            tensors[name] = load(name + ".bin");
        for (const std::string name : {"input", "gamma1", "gamma2", "rope"})
            if (tensors.at(name).size() != d) throw std::runtime_error("Invalid " + name);
        for (const std::string name : {"wq", "wk", "wv", "wo"})
            if (tensors.at(name).size() != d * d) throw std::runtime_error("Invalid " + name);
        for (const std::string name : {"wgate", "wup", "wdown"})
            if (tensors.at(name).size() != d * hidden) throw std::runtime_error("Invalid " + name);
        if (tensors.at("k_initial").size() != tokens * d || tensors.at("v_initial").size() != tokens * d)
            throw std::runtime_error("Invalid initial KV cache");
        std::ifstream manifest("stages.txt");
        std::string name; size_t length;
        while (manifest >> name >> length) {
            expected[name] = load("expected_" + name + ".bin");
            if (expected.at(name).size() != length) throw std::runtime_error("Invalid expected stage");
            stages[name].resize(length);
        }
        if (stages.size() != 18) throw std::runtime_error("Expected 18 block stages");
        keys.resize(tokens * d); values.resize(tokens * d);
    }
    void linear(const Values& input, const std::string& weight, Values& output) {
        std::fill(output.begin(), output.end(), 0.0f);
        const auto& w = tensors.at(weight);
        for (size_t row = 0; row < input.size(); ++row)
            for (size_t col = 0; col < output.size(); ++col)
                output[col] += input[row] * w[row * output.size() + col];
    }
    void rms(const Values& input, const std::string& gamma, Values& output) {
        float sum = 0;
        for (float value : input) sum += value * value;
        const float denom = std::sqrt(sum / input.size()) + 1e-5f;
        for (size_t i = 0; i < input.size(); ++i) output[i] = input[i] * tensors.at(gamma)[i] / denom;
    }
    void rope(const Values& input, Values& output) {
        const auto& w = tensors.at("rope");
        for (int i = 0; i < d; i += 2) {
            output[i] = input[i] * w[i] - input[i + 1] * w[i + 1];
            output[i + 1] = input[i] * w[i + 1] + input[i + 1] * w[i];
        }
    }
    #if defined(__GNUC__) || defined(__clang__)
    __attribute__((noinline))
    #endif
    void run() {
        auto& s = stages;
        rms(tensors.at("input"), "gamma1", s.at("norm1"));
        linear(s.at("norm1"), "wq", s.at("qraw"));
        linear(s.at("norm1"), "wk", s.at("kraw"));
        linear(s.at("norm1"), "wv", s.at("v"));
        rope(s.at("qraw"), s.at("q")); rope(s.at("kraw"), s.at("k"));
        std::copy(tensors.at("k_initial").begin(), tensors.at("k_initial").end(), keys.begin());
        std::copy(tensors.at("v_initial").begin(), tensors.at("v_initial").end(), values.begin());
        std::copy(s.at("k").begin(), s.at("k").end(), keys.end() - d);
        std::copy(s.at("v").begin(), s.at("v").end(), values.end() - d);
        const auto& q = s.at("q");
        auto& scores = s.at("scores"); auto& probs = s.at("probs"); auto& context = s.at("context");
        for (int token = 0; token < tokens; ++token) {
            float sum = 0;
            for (int c = 0; c < d; ++c) sum += q[c] * keys[token * d + c];
            scores[token] = sum * (1.0f / std::sqrt(static_cast<float>(d)));
        }
        float maximum = *std::max_element(scores.begin(), scores.end()), denom = 0;
        for (int token = 0; token < tokens; ++token) {
            probs[token] = std::exp(scores[token] - maximum);
            denom += probs[token];
        }
        for (auto& value : probs) value /= denom;
        std::fill(context.begin(), context.end(), 0.0f);
        for (int token = 0; token < tokens; ++token)
            for (int c = 0; c < d; ++c) context[c] += probs[token] * values[token * d + c];
        linear(s.at("context"), "wo", s.at("projection"));
        auto& residual = s.at("residual1"); const auto& input = tensors.at("input");
        const auto& projection = s.at("projection");
        for (int c = 0; c < d; ++c) residual[c] = input[c] + projection[c];
        rms(s.at("residual1"), "gamma2", s.at("norm2"));
        linear(s.at("norm2"), "wgate", s.at("gate")); linear(s.at("norm2"), "wup", s.at("up"));
        const auto& gate = s.at("gate"); const auto& up = s.at("up");
        auto& silu = s.at("silu"); auto& gated = s.at("gated");
        for (int c = 0; c < hidden; ++c) {
            float x = gate[c];
            const float ex = std::exp(x >= 0 ? -x : x);
            silu[c] = x * (x >= 0 ? 1.0f / (1.0f + ex) : ex / (1.0f + ex));
            gated[c] = silu[c] * up[c];
        }
        linear(s.at("gated"), "wdown", s.at("ffn"));
        auto& output = s.at("output"); const auto& ffn = s.at("ffn");
        for (int c = 0; c < d; ++c) output[c] = residual[c] + ffn[c];
    }
};

static bool idle(const Core<float>& c) {
    return c.main_ctrl->dispatchComplete() && c.array_busy_ch.read() && c.vec_busy_ch.read() &&
        c.dma_busy_ch.read() && c.dram_busy_ch.read() && !c.array_busy_ch.read()->isBusy() &&
        !c.vec_busy_ch.read()->isBusy() && c.dma_busy_ch.read()->buf_busy_map.empty() &&
        !c.dram_busy_ch.read()->isBusy() && c.mc_array_inst_ch.empty() && c.mc_vec_inst_ch.empty() &&
        c.mc_dma_inst_ch.empty() && c.mc_dram_inst_ch.empty() && c.array_inst_ch.empty() &&
        c.vec_inst_ch.empty() && c.dma_inst_ch.empty() && c.dram_inst_ch.empty() &&
        c.array_dram_req_ch.empty() && c.array_dram_req_fifo.num_available() == 0 &&
        c.dram_to_dma_fifo.num_available() == 0 && c.dma_to_dram_fifo.num_available() == 0 &&
        c.dram_to_array_fifo.num_available() == 0;
}

int sc_main(int argc, char* argv[]) {
    try {
        std::filesystem::current_path(std::filesystem::absolute(argc > 1 ? argv[1] : BLOCK_MODEL_DIR));
        Block cpu; cpu.run();
        for (const auto& [name, expected] : cpu.expected)
            if (error(cpu.stages.at(name), expected) > 1e-5) throw std::runtime_error("CPU stage mismatch: " + name);
        using Clock = std::chrono::steady_clock;
        volatile float sink = 0;
        for (int i = 0; i < 20; ++i) { cpu.run(); sink = cpu.stages.at("output")[0]; }
        Values times;
        for (int batch = 0; batch < 7; ++batch) {
            const auto start = Clock::now();
            for (int i = 0; i < 1000; ++i) { cpu.run(); sink = cpu.stages.at("output")[0]; }
            times.push_back(std::chrono::duration<double, std::nano>(Clock::now() - start).count() / 1000);
        }
        (void)sink; std::sort(times.begin(), times.end());
        for (const auto& [name, expected] : cpu.expected)
            save("state_" + name + ".bin", Values(expected.size(), std::numeric_limits<float>::quiet_NaN()));
        save("kcache.bin", cpu.tensors.at("k_initial")); save("vcache.bin", cpu.tensors.at("v_initial"));
        std::vector<std::string> array_names, vector_names;
        std::ifstream operations("operations.txt");
        std::string unit, name;
        while (operations >> unit >> name) (unit == "Array" ? array_names : vector_names).push_back(name);
        if (array_names.size() + vector_names.size() != cpu.stages.size()) throw std::runtime_error("Missing operation metadata");
        std::map<std::string, size_t> stage_cycles;
        LLM_SIM_DATA::DataPtr_t<float> last_array, last_vector;
        size_t array_index = 0, vector_index = 0, array_start = 0, vector_start = 0;
        bool prior_array_busy = false, prior_vector_busy = false;
        sc_clock clk("clk", 1, SC_NS); Core<float> core("core", "instructions.txt"); core.clk(clk);
        size_t array_busy = 0, vector_busy = 0, dma_busy = 0, dram_busy = 0;
        int quiet = 0;
        const auto start = Clock::now();
        for (int cycle = 0; cycle < 30000 && quiet < 5; ++cycle) {
            sc_start(1, SC_NS);
            const bool ab = core.array_busy_ch.read() && core.array_busy_ch.read()->isBusy();
            const bool vb = core.vec_busy_ch.read() && core.vec_busy_ch.read()->isBusy();
            if (ab && !prior_array_busy) array_start = cycle;
            if (vb && !prior_vector_busy) vector_start = cycle;
            const auto ao = core.array_out_ch.read(), vo = core.vec_out_ch.read();
            if (ao && !ao->value.empty() && ao != last_array) {
                stage_cycles[array_names.at(array_index++)] = cycle - array_start;
                last_array = ao;
            }
            if (vo && !vo->value.empty() && vo != last_vector) {
                stage_cycles[vector_names.at(vector_index++)] = cycle - vector_start;
                last_vector = vo;
            }
            prior_array_busy = ab; prior_vector_busy = vb;
            array_busy += ab;
            vector_busy += vb;
            dma_busy += core.dma_busy_ch.read() && !core.dma_busy_ch.read()->buf_busy_map.empty();
            dram_busy += core.dram_busy_ch.read() && core.dram_busy_ch.read()->isBusy();
            quiet = idle(core) ? quiet + 1 : 0;
        }
        if (quiet < 5) throw std::runtime_error("Block timed out");
        if (stage_cycles.size() != cpu.stages.size()) throw std::runtime_error("Not all stage timings observed");
        const double host_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        double max_error = 0;
        std::ostringstream report;
        for (const auto& [name, expected] : cpu.expected) {
            const double e = error(load("state_" + name + ".bin"), expected);
            max_error = std::max(max_error, e);
            report << name << " max error: " << e << "; unit cycles: " << stage_cycles.at(name) << '\n';
        }
        max_error = std::max(max_error, error(load("kcache.bin"), load("expected_kcache.bin")));
        max_error = std::max(max_error, error(load("vcache.bin"), load("expected_vcache.bin")));
        size_t reads, writes, instructions;
        std::ifstream traffic("traffic.txt");
        if (!(traffic >> reads >> writes >> instructions)) throw std::runtime_error("Missing traffic metadata");
        const double modeled_ns = sc_time_stamp().to_seconds() * 1e9;
        const bool pass = max_error <= 1e-5;
        report << std::fixed << std::setprecision(3)
               << "Single-head decode block: width 32, SwiGLU hidden 64, cached tokens 16\n"
               << "CPU measured block time: " << times[3] / 1000 << " us\n"
               << "Accelerator modeled time (1 GHz): " << modeled_ns / 1000 << " us\n"
               << "Simulator host time: " << host_ms << " ms\n"
               << "Sampled busy cycles: Array=" << array_busy << ", Vector=" << vector_busy
               << ", DMA=" << dma_busy << ", DRAM=" << dram_busy << '\n'
               << "DRAM read bytes=" << reads << ", write bytes=" << writes << ", instructions=" << instructions << '\n'
               << (pass ? "TRANSFORMER BLOCK PASS\n" : "TRANSFORMER BLOCK FAIL\n")
               << "CPU: ordinary C++ with stage bookkeeping, resident tensors, 7x1000 iterations; not optimized BLAS.\n"
               << "Existing RMS convention: sqrt(mean(x*x)) + eps; not standard epsilon-inside-sqrt RMSNorm.\n"
               << "Single step; 15 synthetic already-rotated cached tokens. No multi-head/GQA/prefill/full-model inference.\n"
               << "Array uses a finite-lane model; intermediates spill to DRAM. No hardware speedup established.\n"
               << "Busy counters are cycle samples and may overlap; they are not additive stage times.\n";
        std::cout << report.str();
        std::ofstream comparison("comparison.txt"); comparison << report.str();
        std::ofstream stage_report("stage_times.csv");
        stage_report << "stage,unit,unit_cycles\n";
        for (const auto& name : array_names) stage_report << name << ",Array," << stage_cycles.at(name) << '\n';
        for (const auto& name : vector_names) stage_report << name << ",Vector," << stage_cycles.at(name) << '\n';
        std::ofstream metrics("comparison.json");
        metrics << std::setprecision(17) << "{\n  \"cpu_ns\": " << times[3]
                << ",\n  \"modeled_ns\": " << modeled_ns << ",\n  \"array_busy_cycles\": " << array_busy
                << ",\n  \"vector_busy_cycles\": " << vector_busy << ",\n  \"dma_busy_cycles\": " << dma_busy
                << ",\n  \"dram_busy_cycles\": " << dram_busy << ",\n  \"dram_read_bytes\": " << reads
                << ",\n  \"dram_write_bytes\": " << writes << ",\n  \"max_abs_error\": " << max_error
                << ",\n  \"pass\": " << (pass ? "true" : "false") << "\n}\n";
        if (!metrics || !comparison || !stage_report) throw std::runtime_error("Cannot save reports");
        return pass ? 0 : 1;
    } catch (const std::exception& e) { std::cerr << "BLOCK ERROR: " << e.what() << '\n'; return 1; }
}

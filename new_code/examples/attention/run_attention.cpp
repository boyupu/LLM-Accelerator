#include <systemc.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <vector>
#include "Core/Core.h"

static std::vector<float> load(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("Cannot open " + path + "; run attention generate.py first");
    const auto bytes = file.tellg();
    if (bytes <= 0 || bytes % sizeof(float)) throw std::runtime_error("Invalid float32 file: " + path);
    std::vector<float> values(static_cast<size_t>(bytes) / sizeof(float));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(values.data()), bytes)) throw std::runtime_error("Cannot read " + path);
    return values;
}

static void save(const std::string& path, const std::vector<float>& values) {
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
    if (!file) throw std::runtime_error("Cannot write " + path);
}

struct Attention {
    int tokens, dim;
    std::vector<float> q, k, v, scores, probs, context;
    Attention() {
        std::ifstream config("config.txt");
        if (!(config >> tokens >> dim) || tokens < 1 || dim < 1 ||
            tokens > LLM_SIM_VEC::VEC_SIZE || dim > LLM_SIM_VEC::VEC_SIZE)
            throw std::runtime_error("Tokens and head dimension must fit VectorUnit capacity; larger sizes need tiling");
        q = load("q.bin"); k = load("k.bin"); v = load("v.bin");
        if (q.size() != static_cast<size_t>(dim) || k.size() != static_cast<size_t>(tokens * dim) || k.size() != v.size())
            throw std::runtime_error("Q/K/V tensor shape mismatch");
        scores.resize(tokens); probs.resize(tokens); context.resize(dim);
    }

    #if defined(__GNUC__) || defined(__clang__)
    __attribute__((noinline))
    #elif defined(_MSC_VER)
    __declspec(noinline)
    #endif
    void run() {
        const float scale = 1.0f / std::sqrt(static_cast<float>(dim));
        for (int token = 0; token < tokens; ++token) {
            float sum = 0;
            for (int channel = 0; channel < dim; ++channel) sum += q[channel] * k[token * dim + channel];
            scores[token] = sum * scale;
        }
        const float maximum = *std::max_element(scores.begin(), scores.end());
        float denom = 0;
        for (int token = 0; token < tokens; ++token) {
            probs[token] = std::exp(scores[token] - maximum);
            denom += probs[token];
        }
        for (auto& value : probs) value /= denom;
        std::fill(context.begin(), context.end(), 0.0f);
        for (int token = 0; token < tokens; ++token)
            for (int channel = 0; channel < dim; ++channel)
                context[channel] += probs[token] * v[token * dim + channel];
    }
};

static double benchmark(Attention& cpu, size_t warmup, size_t repetitions) {
    using Clock = std::chrono::steady_clock;
    volatile float sink = 0;
    for (size_t i = 0; i < warmup; ++i) { cpu.run(); sink = cpu.context[0]; }
    std::vector<double> samples;
    for (int batch = 0; batch < 7; ++batch) {
        const auto start = Clock::now();
        for (size_t i = 0; i < repetitions; ++i) { cpu.run(); sink = cpu.context[0]; }
        samples.push_back(std::chrono::duration<double, std::nano>(Clock::now() - start).count() / repetitions);
    }
    (void)sink;
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

static bool idle(const Core<float>& core) {
    auto array = core.array_busy_ch.read(); auto vec = core.vec_busy_ch.read();
    auto dma = core.dma_busy_ch.read(); auto dram = core.dram_busy_ch.read();
    return core.main_ctrl->dispatchComplete() && array && vec && dma && dram &&
        !array->isBusy() && !vec->isBusy() && dma->buf_busy_map.empty() && !dram->isBusy() &&
        core.mc_array_inst_ch.empty() && core.mc_vec_inst_ch.empty() &&
        core.mc_dma_inst_ch.empty() && core.mc_dram_inst_ch.empty() &&
        core.array_inst_ch.empty() && core.vec_inst_ch.empty() && core.dma_inst_ch.empty() &&
        core.dram_inst_ch.empty() && core.array_dram_req_ch.empty() &&
        core.array_dram_req_fifo.num_available() == 0 && core.dram_to_dma_fifo.num_available() == 0 &&
        core.dma_to_dram_fifo.num_available() == 0 && core.dram_to_array_fifo.num_available() == 0;
}

static double error(const std::vector<float>& actual, const std::vector<float>& expected) {
    if (actual.size() != expected.size()) throw std::runtime_error("Attention output shape mismatch");
    double result = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        if (!std::isfinite(actual[i]) || !std::isfinite(expected[i])) throw std::runtime_error("Nonfinite attention output");
        result = std::max(result, static_cast<double>(std::abs(actual[i] - expected[i])));
    }
    return result;
}

int sc_main(int argc, char* argv[]) {
    try {
        std::filesystem::current_path(std::filesystem::absolute(argc > 1 ? argv[1] : ATTENTION_EXAMPLE_DIR));
        Attention cpu;
        cpu.run();
        const auto reference_scores = load("expected_scores.bin"), reference_probs = load("expected_probs.bin"),
                   reference_context = load("expected.bin");
        const double cpu_errors[] = {error(cpu.scores, reference_scores), error(cpu.probs, reference_probs),
                                     error(cpu.context, reference_context)};
        const size_t macs = 2ULL * cpu.tokens * cpu.dim;
        const size_t warmup = std::clamp<size_t>(1000000 / macs, 2, 1000);
        const size_t repetitions = std::clamp<size_t>(10000000 / macs, 1, 10000);
        const double cpu_ns = benchmark(cpu, warmup, repetitions);
        save("output.bin", std::vector<float>(cpu.dim, std::numeric_limits<float>::quiet_NaN()));
        sc_clock clk("clk", 1, SC_NS);
        Core<float> core("core", "instructions.txt"); core.clk(clk);
        std::vector<float> scores, probs;
        LLM_SIM_DATA::DataPtr_t<float> last_array;
        int array_outputs = 0, quiet = 0;
        const auto start = std::chrono::steady_clock::now();
        const size_t compute_budget = LLM_SIM_ARRAY::compute_cycles(cpu.dim, cpu.tokens, true)
            + LLM_SIM_ARRAY::compute_cycles(cpu.tokens, cpu.dim);
        const size_t limit = 10000 + 2 * (compute_budget + macs / LLM_SIM_DRAM::DRAM_BUS_BANDWIDTH);
        for (size_t cycle = 0; cycle < limit && quiet < 5; ++cycle) {
            sc_start(1, SC_NS);
            const auto array = core.array_out_ch.read();
            if (array && !array->value.empty() && array != last_array) {
                if (array_outputs++ == 0) scores = array->value;
                last_array = array;
            }
            const auto vector = core.vec_out_ch.read();
            if (vector && !vector->value.empty()) probs = vector->value;
            quiet = idle(core) ? quiet + 1 : 0;
        }
        if (quiet < 5 || array_outputs != 2) throw std::runtime_error("Attention did not complete both Array operations");
        const double host_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        const double modeled_ns = sc_time_stamp().to_seconds() * 1e9;
        const double sim_errors[] = {error(scores, reference_scores), error(probs, reference_probs),
                                     error(load("output.bin"), reference_context)};
        const double probability_sum = std::accumulate(probs.begin(), probs.end(), 0.0);
        bool pass = std::abs(probability_sum - 1) <= 1e-5 &&
                    std::all_of(probs.begin(), probs.end(), [](float value) { return value >= 0; });
        const char* stages[] = {"QK scores", "Softmax probabilities", "SV context"};
        std::ostringstream report;
        report << "Single-query, single-head attention: " << cpu.tokens << " cached tokens, head_dim " << cpu.dim << '\n'
               << "scores = Q K^T / sqrt(head_dim); P = softmax(scores); context = P V\n";
        for (int stage = 0; stage < 3; ++stage) {
            pass = pass && cpu_errors[stage] <= 1e-5 && sim_errors[stage] <= 1e-5;
            report << stages[stage] << ": CPU max error=" << cpu_errors[stage]
                   << ", simulator max error=" << sim_errors[stage] << '\n';
        }
        report << std::fixed << std::setprecision(3)
               << "CPU measured attention time: " << cpu_ns / 1000 << " us\n"
               << "Accelerator modeled time (assumed 1 GHz): " << modeled_ns / 1000 << " us\n"
               << "Simulator host wall time: " << host_ms << " ms\n"
               << "CPU benchmark: " << warmup << " warmup, 7 batches of " << repetitions << ", median batch-average\n"
               << "Softmax probability sum: " << probability_sum << '\n'
               << (pass ? "ATTENTION PASS\n" : "ATTENTION FAIL\n")
               << "Precomputed Q/K/V; no projection, RoPE, mask, residual, normalization or MLP.\n"
               << "All cached tokens are valid for this query; no future tokens.\n"
               << "CPU: single-thread float32 C++, resident tensors, no file I/O or allocations.\n"
               << "Modeled accelerator includes Q/K/V reads, DMA, compute, output write and drain.\n"
               << "Placeholder latency models; no validated hardware speedup.\n";
        std::cout << report.str();
        std::ofstream comparison("comparison.txt"); comparison << report.str();
        std::ofstream metrics("comparison.json");
        metrics << std::setprecision(17)
                << "{\n  \"queries\": 1,\n  \"heads\": 1,\n  \"tokens\": " << cpu.tokens
                << ",\n  \"head_dim\": " << cpu.dim << ",\n"
                << "  \"macs\": " << macs << ",\n  \"warmup\": " << warmup
                << ",\n  \"repetitions_per_batch\": " << repetitions << ",\n"
                << "  \"softmax_modeled_cycles\": "
                << ((cpu.tokens + LLM_SIM_VEC::PROCESS_CHUNK - 1) / LLM_SIM_VEC::PROCESS_CHUNK)
                    * LLM_SIM_VEC::SOFTMAX_LATENCY + LLM_SIM_VEC::SOFTMAX_OVERHEAD << ",\n"
                << "  \"cpu_ns\": " << cpu_ns << ",\n  \"modeled_ns\": " << modeled_ns << ",\n"
                << "  \"simulator_host_ms\": " << host_ms << ",\n"
                << "  \"cpu_max_abs_error\": " << *std::max_element(cpu_errors, cpu_errors + 3) << ",\n"
                << "  \"simulator_max_abs_error\": " << *std::max_element(sim_errors, sim_errors + 3) << ",\n"
                << "  \"probability_sum\": " << probability_sum << ",\n  \"pass\": " << (pass ? "true" : "false") << "\n}\n";
        if (!comparison || !metrics) throw std::runtime_error("Cannot write attention reports");
        return pass ? 0 : 1;
    } catch (const std::exception& exception) {
        std::cerr << "ATTENTION ERROR: " << exception.what() << '\n'; return 1;
    }
}

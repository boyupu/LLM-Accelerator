#include <systemc.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <vector>
#include "Core/Core.h"

using Clock = std::chrono::steady_clock;

static std::vector<float> load(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("Cannot open " + path + "; run CNN generate.py first");
    const auto bytes = file.tellg();
    if (bytes <= 0 || bytes % sizeof(float)) throw std::runtime_error("Invalid float32 tensor: " + path);
    std::vector<float> values(static_cast<size_t>(bytes) / sizeof(float));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(values.data()), bytes))
        throw std::runtime_error("Cannot read " + path);
    return values;
}

struct Conv {
    int h, w, cin, cout, k, stride, padding, oh, ow, rows;
    std::vector<float> input, weight, bias, output, patches;
    Conv() {
        std::ifstream config("config.txt");
        if (!(config >> h >> w >> cin >> cout >> k >> stride >> padding) ||
            h != 64 || w != 64 || cin != 3 || cout != 16 || k != 3 || stride != 1 || padding != 1)
            throw std::runtime_error("This runner expects 64x64x3, kernel 3, 16 channels, stride 1, padding 1");
        oh = (h + 2 * padding - k) / stride + 1;
        ow = (w + 2 * padding - k) / stride + 1;
        rows = k * k * cin;
        input = load("input.bin"); weight = load("weight.bin"); bias = load("bias.bin");
        if (input.size() != static_cast<size_t>(h * w * cin) ||
            weight.size() != static_cast<size_t>(rows * cout) || bias.size() != static_cast<size_t>(cout))
            throw std::runtime_error("Convolution tensor shape mismatch");
        output.resize(oh * ow * cout);
        patches.resize(oh * ow * rows);
    }

    // Direct convolution from the original image: no precomputed im2col input.
    void direct() {
        std::fill(output.begin(), output.end(), 0.0f);
        for (int y = 0; y < oh; ++y) for (int x = 0; x < ow; ++x) {
            float* dst = output.data() + (y * ow + x) * cout;
            for (int ky = 0; ky < k; ++ky) for (int kx = 0; kx < k; ++kx) {
                const int iy = y * stride + ky - padding, ix = x * stride + kx - padding;
                if (iy < 0 || iy >= h || ix < 0 || ix >= w) continue;
                for (int c = 0; c < cin; ++c) {
                    const float value = input[(iy * w + ix) * cin + c];
                    const float* weights = weight.data() + ((ky * k + kx) * cin + c) * cout;
                    for (int o = 0; o < cout; ++o) dst[o] += value * weights[o];
                }
            }
            for (int o = 0; o < cout; ++o) dst[o] += bias[o];
        }
    }

    void im2col() {
        size_t index = 0;
        for (int y = 0; y < oh; ++y) for (int x = 0; x < ow; ++x)
            for (int ky = 0; ky < k; ++ky) for (int kx = 0; kx < k; ++kx) {
                const int iy = y * stride + ky - padding, ix = x * stride + kx - padding;
                for (int c = 0; c < cin; ++c)
                    patches[index++] = iy >= 0 && iy < h && ix >= 0 && ix < w
                        ? input[(iy * w + ix) * cin + c] : 0.0f;
            }
    }
};

template <typename Function>
static double benchmark(Function operation, const std::vector<float>& values) {
    volatile float sink = 0;
    for (int warmup = 0; warmup < 2; ++warmup) { operation(); sink = values[values.size() / 2]; }
    std::vector<double> batches;
    constexpr int repetitions = 8;
    for (int batch = 0; batch < 7; ++batch) {
        const auto start = Clock::now();
        for (int i = 0; i < repetitions; ++i) { operation(); sink = values[values.size() / 2]; }
        batches.push_back(std::chrono::duration<double, std::nano>(Clock::now() - start).count() / repetitions);
    }
    (void)sink;
    std::sort(batches.begin(), batches.end());
    return batches[batches.size() / 2];
}

static bool idle(const Core<float>& core) {
    auto array = core.array_busy_ch.read(); auto vec = core.vec_busy_ch.read();
    auto dma = core.dma_busy_ch.read(); auto dram = core.dram_busy_ch.read();
    return core.main_ctrl->dispatchComplete() && array && vec && dma && dram &&
        !array->isBusy() && !vec->isBusy() && dma->buf_busy_map.empty() && !dram->isBusy() &&
        core.mc_array_inst_ch.empty() && core.mc_vec_inst_ch.empty() &&
        core.mc_dma_inst_ch.empty() && core.mc_dram_inst_ch.empty() &&
        core.array_inst_ch.empty() && core.vec_inst_ch.empty() &&
        core.dma_inst_ch.empty() && core.dram_inst_ch.empty() &&
        core.array_dram_req_ch.empty() && core.array_dram_req_fifo.num_available() == 0 &&
        core.dram_to_dma_fifo.num_available() == 0 && core.dma_to_dram_fifo.num_available() == 0 &&
        core.dram_to_array_fifo.num_available() == 0;
}

static double max_error(const std::vector<float>& actual, const std::vector<float>& expected) {
    if (actual.size() != expected.size()) throw std::runtime_error("Output size mismatch");
    double error = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        if (!std::isfinite(actual[i]) || !std::isfinite(expected[i]))
            throw std::runtime_error("Nonfinite output at index " + std::to_string(i));
        error = std::max(error, static_cast<double>(std::abs(actual[i] - expected[i])));
    }
    return error;
}

int sc_main(int argc, char* argv[]) {
    try {
        const auto folder = std::filesystem::absolute(argc > 1 ? argv[1] : CNN_EXAMPLE_DIR);
        std::filesystem::current_path(folder);
        Conv cpu;
        const auto expected = load("expected.bin");
        cpu.direct();
        const double cpu_error = max_error(cpu.output, expected);
        cpu.im2col();
        if (cpu.patches != load("patches.bin")) throw std::runtime_error("CPU im2col differs from exported patches");
        const double cpu_ns = benchmark([&] { cpu.direct(); }, cpu.output);
        const double prepare_ns = benchmark([&] { cpu.im2col(); }, cpu.patches);
        std::vector<float> sentinel(expected.size(), std::numeric_limits<float>::quiet_NaN());
        std::ofstream file("output.bin", std::ios::binary);
        file.write(reinterpret_cast<const char*>(sentinel.data()), sentinel.size() * sizeof(float));
        if (!file) throw std::runtime_error("Cannot initialize output.bin");
        file.close();
        sc_clock clk("clk", 1, SC_NS);
        Core<float> core("core", "instructions.txt"); core.clk(clk);
        const auto start = Clock::now();
        int quiet = 0;
        const size_t limit = static_cast<size_t>(cpu.oh * cpu.ow) * 200 + 10000;
        for (size_t cycle = 0; cycle < limit && quiet < 5; ++cycle) {
            sc_start(1, SC_NS);
            quiet = idle(core) ? quiet + 1 : 0;
        }
        if (quiet < 5) throw std::runtime_error("Convolution simulation timed out");
        const double host_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        const double modeled_ns = sc_time_stamp().to_seconds() * 1e9;
        const double simulator_error = max_error(load("output.bin"), expected);
        const bool pass = cpu_error <= 1e-5 && simulator_error <= 1e-5;
        std::ostringstream report;
        report << std::fixed << std::setprecision(3)
               << "Conv2D + bias: 64x64x3 -> 64x64x16, kernel 3, stride 1, zero padding 1\n"
               << "Layout: NHWC; kernel [ky,kx,input_channel,output_channel]; no activation\n"
               << "CPU direct convolution (resident tensors): " << cpu_ns / 1000 << " us\n"
               << "CPU im2col preparation only: " << prepare_ns / 1000 << " us\n"
               << "Accelerator modeled time (assumed 1 GHz): " << modeled_ns / 1000 << " us\n"
               << "Simulator host wall time: " << host_ms << " ms\n"
               << "Benchmark: 2 warmup, 7 batches of 8 inferences, median batch-average\n"
               << "Output check: " << (pass ? "CNN PASS" : "CNN FAIL") << "; 65536 values, absolute tolerance 1e-5\n"
               << "Weights are reread for every patch; im2col is software preprocessing.\n"
               << "Modeled time excludes CPU im2col preparation; file I/O excluded from CPU timing.\n"
               << "Finite-lane Array model; spatial tiling/capacity not fully modeled; no hardware speedup established.\n";
        std::cout << report.str() << std::scientific
                  << "CPU max error: " << cpu_error << "; simulator max error: " << simulator_error << '\n';
        std::ofstream comparison("comparison.txt"); comparison << report.str();
        std::ofstream metrics("comparison.json");
        metrics << std::setprecision(17)
                << "{\n  \"cpu_direct_ns\": " << cpu_ns << ",\n"
                << "  \"cpu_im2col_ns\": " << prepare_ns << ",\n"
                << "  \"modeled_ns\": " << modeled_ns << ",\n"
                << "  \"simulator_host_ms\": " << host_ms << ",\n"
                << "  \"output_elements\": 65536,\n  \"dense_macs\": 1769472,\n"
                << "  \"parameters\": 448,\n  \"instructions\": 28674,\n"
                << "  \"patches_bytes\": 442368,\n  \"weight_read_bytes\": 7077888,\n"
                << "  \"cpu_max_abs_error\": " << cpu_error << ",\n"
                << "  \"simulator_max_abs_error\": " << simulator_error << ",\n"
                << "  \"pass\": " << (pass ? "true" : "false") << "\n}\n";
        if (!comparison || !metrics) throw std::runtime_error("Cannot save comparison reports");
        return pass ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "CNN ERROR: " << error.what() << '\n'; return 1;
    }
}

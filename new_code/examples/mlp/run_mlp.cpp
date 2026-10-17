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

static std::vector<float> load(const std::string& path) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) throw std::runtime_error("Cannot open " + path + "; run generate.py first");
    const auto bytes = stream.tellg();
    if (bytes <= 0 || bytes % sizeof(float) != 0)
        throw std::runtime_error("Invalid float32 file: " + path);
    std::vector<float> values(static_cast<size_t>(bytes) / sizeof(float));
    stream.seekg(0);
    if (!stream.read(reinterpret_cast<char*>(values.data()), bytes))
        throw std::runtime_error("Cannot read " + path);
    return values;
}

struct CpuLayer {
    size_t rows, cols;
    bool silu;
    std::vector<float> weight, bias, output;
};

// Preallocate intermediates; the timed path includes no file I/O or allocation.
class CpuMlp {
public:
    std::vector<float> input = load("input.bin");
    std::vector<CpuLayer> layers;

    CpuMlp() {
        std::ifstream manifest("cpu_model.txt");
        if (!manifest) throw std::runtime_error("Run generate.py to create cpu_model.txt");
        std::string line;
        size_t dim = input.size();
        while (std::getline(manifest, line)) {
            std::istringstream fields(line);
            size_t rows, cols;
            std::string activation, weight_path, bias_path, extra;
            if (!(fields >> rows >> cols >> activation >> weight_path >> bias_path) ||
                (fields >> extra) || rows != dim || cols == 0 ||
                (activation != "silu" && activation != "none"))
                throw std::runtime_error("Invalid CPU layer description");
            auto weight = load(weight_path);
            auto bias = load(bias_path);
            if (weight.size() / cols != rows || weight.size() % cols || bias.size() != cols)
                throw std::runtime_error("CPU tensor shape mismatch");
            layers.push_back({rows, cols, activation == "silu", std::move(weight),
                              std::move(bias), std::vector<float>(cols)});
            dim = cols;
        }
        if (layers.empty()) throw std::runtime_error("CPU model has no layers");
    }

    #if defined(__GNUC__) || defined(__clang__)
    __attribute__((noinline))
    #elif defined(_MSC_VER)
    __declspec(noinline)
    #endif
    const std::vector<float>& infer() {
        const auto* values = &input;
        for (auto& layer : layers) {
            std::fill(layer.output.begin(), layer.output.end(), 0.0f);
            for (size_t row = 0; row < layer.rows; ++row)
                for (size_t col = 0; col < layer.cols; ++col)
                    layer.output[col] += (*values)[row] * layer.weight[row * layer.cols + col];
            for (size_t col = 0; col < layer.cols; ++col) {
                float value = layer.output[col] + layer.bias[col];
                if (layer.silu) {
                    const float exp_value = std::exp(value >= 0 ? -value : value);
                    const float sigmoid = value >= 0 ? 1.0f / (1.0f + exp_value)
                                                     : exp_value / (1.0f + exp_value);
                    value *= sigmoid;
                }
                layer.output[col] = value;
            }
            values = &layer.output;
        }
        return *values;
    }
};

struct CpuTiming {
    double ns;
    size_t repetitions, warmup;
};

static CpuTiming benchmark(CpuMlp& cpu, size_t macs) {
    using Clock = std::chrono::steady_clock;
    volatile float sink = 0;
    const size_t warmup = std::clamp<size_t>(1000000 / macs, 2, 1000);
    for (size_t i = 0; i < warmup; ++i) sink = cpu.infer()[0];
    std::vector<double> samples;
    const size_t repetitions = std::clamp<size_t>(10000000 / macs, 1, 100000);
    for (int batch = 0; batch < 7; ++batch) {
        const auto start = Clock::now();
        for (size_t i = 0; i < repetitions; ++i) sink = cpu.infer()[0];
        const double elapsed = std::chrono::duration<double, std::nano>(Clock::now() - start).count();
        samples.push_back(elapsed / repetitions);
    }
    (void)sink;
    std::sort(samples.begin(), samples.end());
    return {samples[samples.size() / 2], repetitions, warmup};
}

static bool idle(const Core<float>& core) {
    auto array = core.array_busy_ch.read();
    auto vec = core.vec_busy_ch.read();
    auto dma = core.dma_busy_ch.read();
    auto dram = core.dram_busy_ch.read();
    return core.main_ctrl->dispatchComplete() && array && vec && dma && dram &&
        !array->isBusy() && !vec->isBusy() && dma->buf_busy_map.empty() &&
        !dram->isBusy() &&
        core.mc_array_inst_ch.empty() && core.mc_vec_inst_ch.empty() &&
        core.mc_dma_inst_ch.empty() && core.mc_dram_inst_ch.empty() &&
        core.array_inst_ch.empty() && core.vec_inst_ch.empty() &&
        core.dma_inst_ch.empty() && core.dram_inst_ch.empty() &&
        core.array_dram_req_ch.empty() && core.array_dram_req_fifo.num_available() == 0 &&
        core.dram_to_dma_fifo.num_available() == 0 && core.dma_to_dram_fifo.num_available() == 0 &&
        core.dram_to_array_fifo.num_available() == 0;
}

int sc_main(int argc, char* argv[]) {
    try {
        const bool fair = argc > 2 && std::string(argv[2]) == "--bounded";
        if (argc > 2 && !fair)
            throw std::runtime_error("Usage: run_mlp [model_dir] [--bounded [report_dir]]");
        const auto folder = std::filesystem::absolute(argc > 1 ? argv[1] : MLP_EXAMPLE_DIR);
        const auto bounded_report_dir = std::filesystem::absolute(
            argc > 3 ? argv[3] : (folder / "bounded_run"));
        std::filesystem::current_path(folder);
        const auto expected = load("expected.bin");
        CpuMlp cpu;
        const auto cpu_result = cpu.infer();
        size_t macs = 0, parameters = 0;
        std::ostringstream dimensions;
        dimensions << cpu.input.size();
        for (const auto& layer : cpu.layers) {
            macs += layer.weight.size();
            parameters += layer.weight.size() + layer.bias.size();
            dimensions << " -> " << layer.cols;
        }
        const auto cpu_timing = benchmark(cpu, macs);
        // A sentinel prevents an old successful output from hiding a missing write-back.
        std::vector<float> sentinel(expected.size(), std::numeric_limits<float>::quiet_NaN());
        std::ofstream output("output.bin", std::ios::binary);
        output.write(reinterpret_cast<const char*>(sentinel.data()), sentinel.size() * sizeof(float));
        if (!output) throw std::runtime_error("Cannot initialize output.bin");
        output.close();

        sc_clock clk("clk", 1, SC_NS);
        LLM_SIM_DRAM::TimingConfig timing;
        if (fair) {
            timing.comparable_memory = true;
            timing.base_cycles = 50; // gem5 SimpleMemory latency 50 ns at 1 GHz
        }
        Core<float> core("core", "instructions.txt", 0, fair, timing);
        core.clk(clk);
        const auto host_start = std::chrono::steady_clock::now();
        size_t compute_budget = 0;
        for (const auto& layer : cpu.layers)
            compute_budget += LLM_SIM_ARRAY::compute_cycles(layer.rows, layer.cols);
        const size_t max_cycles = fair
            ? 100000 + 4 * compute_budget + 2 * parameters * sizeof(float)
            : 10000 + 2 * (compute_budget + macs / LLM_SIM_DRAM::DRAM_BUS_BANDWIDTH);
        const size_t forwards = fair ? 5 : 1;
        std::vector<double> forward_ns;
        for (size_t forward = 0; forward < forwards; ++forward) {
            if (forward) core.startExecution();
            const double phase_start = sc_time_stamp().to_seconds() * 1e9;
            int quiet_cycles = 0;
            for (size_t cycle = 0; cycle < max_cycles && quiet_cycles < 5; ++cycle) {
                sc_start(1, SC_NS);
                quiet_cycles = idle(core) ? quiet_cycles + 1 : 0;
            }
            if (quiet_cycles < 5)
                throw std::runtime_error("MLP timed out after " + std::to_string(max_cycles) + " cycles");
            forward_ns.push_back(sc_time_stamp().to_seconds() * 1e9 - phase_start);
        }
        const double simulator_host_ns = std::chrono::duration<double, std::nano>(
            std::chrono::steady_clock::now() - host_start).count();
        const auto actual = load("output.bin");
        bool pass = actual.size() == expected.size() && cpu_result.size() == expected.size();
        double simulator_max_error = 0, cpu_max_error = 0;
        std::cout << std::fixed << std::setprecision(7);
        for (size_t i = 0; i < expected.size(); ++i) {
            const float got = i < actual.size() ? actual[i] : sentinel[i];
            const float error = std::abs(got - expected[i]);
            const float cpu_got = i < cpu_result.size() ? cpu_result[i] : sentinel[i];
            pass = pass && std::isfinite(got) && error <= 1e-5f;
            pass = pass && std::isfinite(cpu_got) && std::abs(cpu_got - expected[i]) <= 1e-5f;
            simulator_max_error = std::max(simulator_max_error, static_cast<double>(error));
            cpu_max_error = std::max(cpu_max_error, static_cast<double>(std::abs(cpu_got - expected[i])));
            std::cout << "output[" << i << "]: simulator=" << got
                      << " CPU=" << cpu_got << " reference=" << expected[i] << " error=" << error << '\n';
        }
        if (fair) {
            const double steady_ns = (forward_ns[2] + forward_ns[3] + forward_ns[4]) / 3.0;
            std::filesystem::create_directories(bounded_report_dir);
            std::ostringstream summary;
            summary << std::fixed << std::setprecision(3)
                    << "Model: " << dimensions.str() << '\n'
                    << "Comparison profile: 1 core, 1 GHz, repeated batch-1 forward\n"
                    << "Accelerator: 16 KiB tiled weight bank, 4 KiB input/output scratch, "
                    << "8 FP32 MAC lanes\n"
                    << "External memory on both models: 50 ns base latency, 25.6 GiB/s\n"
                    << "Accelerator: 2 warmup + 3 measured forwards; mean measured: "
                    << steady_ns << " ns; first forward: " << forward_ns[0] << " ns\n"
                    << "Weight requests total: " << core.array_unit->weightReadRequests()
                    << "; peak bank occupancy: " << core.array_unit->peakWeightBankBytes()
                    << " bytes; bank fill cycles total: "
                    << core.array_unit->weightBankFillCycles() << '\n'
                    << "Output: " << (pass ? "PASS" : "FAIL") << " (absolute tolerance 1e-5)\n"
                    << "The gem5 CPU baseline is illustrative and does not represent a named chip. "
                    << "Architecture, cache capacity, and software execution differ.\n";
            std::cout << '\n' << summary.str();
            std::ofstream txt(bounded_report_dir / "comparison.txt");
            txt << summary.str();
            std::ofstream json(bounded_report_dir / "comparison.json");
            json << std::setprecision(17)
                 << "{\n  \"profile\": \"bounded-mlp-steady\",\n"
                 << "  \"dimensions\": \"" << dimensions.str() << "\",\n"
                 << "  \"physical_cores\": 1,\n  \"assumed_clock_ns\": 1,\n"
                 << "  \"weight_bank_bytes\": 16384,\n"
                 << "  \"input_scratch_bytes\": 4096,\n"
                 << "  \"output_scratch_bytes\": 4096,\n"
                 << "  \"mac_lanes\": " << LLM_SIM_ARRAY::MAC_LANES << ",\n"
                 << "  \"memory_latency\": \"50ns\",\n"
                 << "  \"memory_bandwidth\": \"25.6GiB/s\",\n"
                 << "  \"warmup_iterations\": 2,\n  \"roi_iterations\": 3,\n"
                 << "  \"cold_ns\": " << forward_ns[0] << ",\n"
                 << "  \"measured_forwards_ns\": [" << forward_ns[2] << ", "
                 << forward_ns[3] << ", " << forward_ns[4] << "],\n"
                 << "  \"modeled_ns\": " << steady_ns << ",\n"
                 << "  \"weight_read_requests_total\": " << core.array_unit->weightReadRequests() << ",\n"
                 << "  \"weight_read_bytes_total\": " << core.array_unit->weightReadBytes() << ",\n"
                 << "  \"weight_bank_fill_cycles_total\": " << core.array_unit->weightBankFillCycles() << ",\n"
                 << "  \"peak_weight_bank_bytes\": " << core.array_unit->peakWeightBankBytes() << ",\n"
                 << "  \"mac_operations_total\": " << core.array_unit->macOperations() << ",\n"
                 << "  \"simulator_max_abs_error\": " << simulator_max_error << ",\n"
                 << "  \"pass\": " << (pass ? "true" : "false") << "\n}\n";
            if (!txt || !json) throw std::runtime_error("Cannot write bounded comparison report");
            return pass ? 0 : 1;
        }
        std::cout << "Simulation time (1 ns clock): " << sc_time_stamp() << '\n';
        std::cout << (pass ? "MLP PASS\n" : "MLP FAIL\n");
        std::ostringstream report;
        report << std::fixed << std::setprecision(2)
               << "Model: " << dimensions.str() << '\n'
               << "Parameters: " << parameters << "; dense MACs per inference: " << macs << '\n'
               << "CPU baseline: single-thread C++ float32, resident weights, batch size 1\n"
               << "CPU median batch-average inference time: " << cpu_timing.ns << " ns\n"
               << "Benchmark: " << cpu_timing.warmup << " warmup, 7 batches of "
               << cpu_timing.repetitions << " inferences; includes output sink\n"
               << "Accelerator modeled time (assumed 1 ns clock, includes drain): "
               << sc_time_stamp().to_seconds() * 1e9 << " ns\n"
               << "Simulator host wall time (one run, includes instruction/tensor file I/O): "
               << simulator_host_ns / 1e6 << " ms\n"
               << "CPU and simulator outputs: " << (pass ? "PASS" : "FAIL") << " (absolute tolerance 1e-5)\n"
               << "No hardware speedup is established: finite-lane Array/DRAM models are uncalibrated.\n"
               << "CPU excludes file I/O; modeled accelerator includes DMA/DRAM transfers.\n"
               << "CPU baseline is not an optimized BLAS/PyTorch benchmark.\n";
        std::cout << '\n' << report.str();
        std::ofstream comparison("comparison.txt");
        comparison << report.str();
        if (!comparison) throw std::runtime_error("Cannot write comparison.txt");
        std::ofstream metrics("comparison.json");
        metrics << std::setprecision(17)
                << "{\n  \"dimensions\": \"" << dimensions.str() << "\",\n"
                << "  \"parameters\": " << parameters << ",\n"
                << "  \"macs\": " << macs << ",\n"
                << "  \"cpu_ns\": " << cpu_timing.ns << ",\n"
                << "  \"modeled_ns\": " << sc_time_stamp().to_seconds() * 1e9 << ",\n"
                << "  \"simulator_host_ms\": " << simulator_host_ns / 1e6 << ",\n"
                << "  \"warmup\": " << cpu_timing.warmup << ",\n"
                << "  \"repetitions_per_batch\": " << cpu_timing.repetitions << ",\n"
                << "  \"batches\": 7,\n  \"assumed_clock_ns\": 1,\n"
                << "  \"simulator_max_abs_error\": " << simulator_max_error << ",\n"
                << "  \"cpu_max_abs_error\": " << cpu_max_error << ",\n"
                << "  \"pass\": " << (pass ? "true" : "false") << "\n}\n";
        if (!metrics) throw std::runtime_error("Cannot write comparison.json");
        return pass ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "MLP ERROR: " << error.what() << '\n';
        return 1;
    }
}

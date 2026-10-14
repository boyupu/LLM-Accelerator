#include <systemc.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#include "Core/Core.h"

static std::vector<float> load(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f || f.tellg() <= 0 || f.tellg() % sizeof(float)) throw std::runtime_error("Invalid tensor: " + path);
    const auto bytes = f.tellg();
    std::vector<float> v(static_cast<size_t>(bytes) / sizeof(float));
    f.seekg(0);
    if (!f.read(reinterpret_cast<char*>(v.data()), bytes)) throw std::runtime_error("Cannot read tensor");
    return v;
}

static bool idle(const Core<float>& c) {
    return c.main_ctrl->dispatchComplete() && c.array_busy_ch.read() && c.vec_busy_ch.read() &&
        c.dma_busy_ch.read() && c.dram_busy_ch.read() && !c.array_busy_ch.read()->isBusy() &&
        !c.vec_busy_ch.read()->isBusy() && c.dma_busy_ch.read()->buf_busy_map.empty() &&
        !c.dram_busy_ch.read()->isBusy() && c.mc_array_inst_ch.empty() && c.mc_dma_inst_ch.empty() &&
        c.mc_dram_inst_ch.empty() && c.array_inst_ch.empty() && c.dma_inst_ch.empty() &&
        c.dram_inst_ch.empty() && c.array_dram_req_ch.empty() && c.array_dram_req_fifo.num_available() == 0 &&
        c.dram_to_dma_fifo.num_available() == 0 && c.dma_to_dram_fifo.num_available() == 0 &&
        c.dram_to_array_fifo.num_available() == 0;
}

int sc_main(int argc, char* argv[]) {
    const std::string mode = argc > 1 ? argv[1] : "resident";
    const std::map<std::string, std::string> failures = {
        {"missing", "REUSE requires a prior LOAD"}, {"shape", "REUSE shape does not match"},
        {"overflow", "LOAD exceeds resident weight capacity"}, {"invalidated", "REUSE requires a prior LOAD"}};
    try {
        if (mode != "baseline" && mode != "resident" && mode != "replacement" && !failures.count(mode))
            throw std::runtime_error("Unknown experiment mode");
        std::filesystem::current_path(std::filesystem::absolute(argc > 2 ? argv[2] : REUSE_MODEL_DIR));
        const auto expected = load(mode == "replacement" ? "expected_replacement.bin" : "expected.bin");
        if (!failures.count(mode)) {
            std::vector<float> sentinel(expected.size(), std::numeric_limits<float>::quiet_NaN());
            std::ofstream f(mode + "_output.bin", std::ios::binary);
            f.write(reinterpret_cast<const char*>(sentinel.data()), sentinel.size() * sizeof(float));
            if (!f) throw std::runtime_error("Cannot initialize output");
        }
        sc_clock clk("clk", 1, SC_NS); Core<float> core("core", mode + ".txt"); core.clk(clk);
        int quiet = 0;
        for (int cycle = 0; cycle < 10000 && quiet < 5; ++cycle) {
            sc_start(1, SC_NS);
            quiet = idle(core) ? quiet + 1 : 0;
        }
        if (failures.count(mode)) throw std::runtime_error("Expected error was not raised");
        if (quiet < 5) throw std::runtime_error("Experiment timed out");
        const auto actual = load(mode + "_output.bin");
        if (actual.size() != expected.size()) throw std::runtime_error("Incorrect output length");
        double error = 0;
        for (size_t i = 0; i < actual.size(); ++i) {
            if (!std::isfinite(actual[i])) throw std::runtime_error("Missing output");
            error = std::max(error, static_cast<double>(std::abs(actual[i] - expected[i])));
        }
        const uint64_t reads = core.array_unit->weightReadRequests();
        const uint64_t reused = core.array_unit->reuseComputations();
        const uint64_t expected_reads = mode == "baseline" ? 8 : mode == "resident" ? 1 : 2;
        const uint64_t expected_reused = mode == "baseline" ? 0 : mode == "resident" ? 8 : 9;
        if (error > 1e-5 || reads != expected_reads || reused != expected_reused ||
            core.array_unit->weightReadBytes() != expected_reads * 12288 ||
            (mode != "baseline" && core.array_unit->residentWeightElements() != 3072))
            throw std::runtime_error("Result/counter verification failed");
        const double ns = sc_time_stamp().to_seconds() * 1e9;
        std::ofstream result(mode + "_comparison.json");
        result << "{\"mode\":\"" << mode << "\",\"modeled_ns\":" << ns
               << ",\"weight_read_requests\":" << reads << ",\"weight_read_bytes\":"
               << core.array_unit->weightReadBytes() << ",\"reuse_computations\":" << reused
               << ",\"max_abs_error\":" << error << ",\"pass\":true}\n";
        if (!result) throw std::runtime_error("Cannot save metrics");
        std::cout << mode << " PASS: modeled " << ns << " ns, weight reads " << reads
                  << ", bytes " << core.array_unit->weightReadBytes() << ", reuse " << reused << '\n';
        return 0;
    } catch (const std::exception& e) {
        const auto expected = failures.find(mode);
        if (expected != failures.end() && std::string(e.what()).find(expected->second) != std::string::npos) {
            std::cout << mode << " expected-error PASS\n"; return 0;
        }
        std::cerr << "WEIGHT REUSE ERROR: " << e.what() << '\n'; return 1;
    }
}

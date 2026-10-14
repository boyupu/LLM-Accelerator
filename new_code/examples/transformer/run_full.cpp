#include <systemc.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#include <cstring>
#include "Core/Core.h"
#include "utils/simulation_clock.h"
#include "Core/MainCtrl/Decoder/VectorDec/VectorDec.h"

#include "cpu_model.h"

static bool idle(const Core<float>& c) {
    return c.main_ctrl->dispatchComplete() && c.array_busy_ch.read() && c.vec_busy_ch.read() &&
        c.dma_busy_ch.read() && c.dram_busy_ch.read() && !c.array_busy_ch.read()->isBusy() && !c.vec_busy_ch.read()->isBusy() &&
        c.dma_busy_ch.read()->buf_busy_map.empty() && !c.dram_busy_ch.read()->isBusy() && c.mc_array_inst_ch.empty() &&
        c.mc_vec_inst_ch.empty() && c.mc_dma_inst_ch.empty() && c.mc_dram_inst_ch.empty() && c.array_inst_ch.empty() &&
        c.vec_inst_ch.empty() && c.dma_inst_ch.empty() && c.dram_inst_ch.empty() && c.array_dram_req_ch.empty() &&
        c.array_dram_req_fifo.num_available() == 0 && c.dram_to_dma_fifo.num_available() == 0 &&
        c.dma_to_dram_fifo.num_available() == 0 && c.dram_to_array_fifo.num_available() == 0;
}

static void append_history(const std::string& row, const std::string& architecture = {}) {
    const auto now = std::chrono::system_clock::now() + std::chrono::hours(8);
    const auto time = std::chrono::system_clock::to_time_t(now);
    std::tm taipei{};
#ifdef _WIN32
    if (gmtime_s(&taipei, &time)) throw std::runtime_error("Cannot format history timestamp");
#else
    if (!gmtime_r(&time, &taipei)) throw std::runtime_error("Cannot format history timestamp");
#endif
    std::ofstream history(FULL_HISTORY_PATH, std::ios::app);
    if (!history) throw std::runtime_error("Cannot append history.txt");
    if (history.tellp() == 0)
        history << "# Full Transformer: 2 layers, 4 heads, width 32, FFN 64, 4 prompt tokens.\n"
                << "# CPU is a graph executor; accelerator time is modeled at 1 GHz, not hardware measurement.\n"
                << "timestamp_taipei\tmode\tmac_lanes\tcpu_graph_us\tmodeled_us\tcompute_cycles\tweight_reads\tweight_bytes\treused\tmax_abs_error\tstatus\n";
    if (!architecture.empty()) history << "# " << architecture << '\n';
    history << std::put_time(&taipei, "%Y-%m-%dT%H:%M:%S") << "+08:00\t" << row << '\n';
    history.flush();
    if (!history) throw std::runtime_error("Cannot write history.txt");
}

int sc_main(int argc, char* argv[]) {
    const std::string mode = argc > 1 ? argv[1] : "resident";
    bool history_ready = false;
    try {
        const bool mixed_bf16 = mode == "bf16";
        const bool fused = mode == "fused" || mixed_bf16;
        if (mode != "resident" && mode != "baseline" && !fused) throw std::runtime_error("Use resident, baseline, fused or bf16 mode");
        std::filesystem::current_path(std::filesystem::absolute(argc > 2 ? argv[2] :
            (mixed_bf16 ? std::string(FULL_MODEL_DIR) + "_bf16" : std::string(FULL_MODEL_DIR))));
        history_ready = true;
        VectorDec decoder; VectorOp<float> vector_op;
        auto norm = std::dynamic_pointer_cast<LLM_SIM_INST::VectorInst_t>(decoder.decode("VECTOR RMS_NORM 2"));
        if (!norm || !norm->standard_rms) throw std::runtime_error("RMS_NORM decoding failed");
        auto zero = vector_op.execute(*norm, {0, 0}, {1, 1}, {0, 0}).first;
        auto unit = vector_op.execute(*norm, {1, -1}, {1, 1}, {0, 0}).first;
        if (zero != Values({0, 0}) || std::abs(unit[0] - 1 / std::sqrt(1 + 1e-5f)) > 1e-7)
            throw std::runtime_error("Standard RMSNorm edge check failed");
        CpuModel cpu; cpu.run(); double cpu_error = 0;
        if (std::any_of(cpu.graph.begin(), cpu.graph.end(), [](const Op& op) { return op.mode == "LINEAR_BF16"; }) != mixed_bf16)
            throw std::runtime_error("Precision mode does not match model graph");
        std::set<std::string> elided;
        uint64_t expected_fused_calls = 0, expected_fused_cycles = 0, expected_fused_elements = 0;
        if (fused) {
            // Derive exactly which internal tensors disappear from the independent graph.
            // A SiLU result may be elided only when the following MUL is its sole consumer.
            for (size_t i = 0; i + 1 < cpu.graph.size(); ++i) {
                const auto& a = cpu.graph[i]; const auto& b = cpu.graph[i + 1];
                if (a.mode != "SILU" || b.mode != "MUL" || b.a != a.dst) continue;
                size_t consumers = 0;
                for (const auto& op : cpu.graph) consumers += (op.a == a.dst) + (op.b == a.dst);
                size_t producers = 0;
                for (const auto& op : cpu.graph) producers += op.dst == a.dst;
                if (consumers != producers || a.args.at(2) != b.args.at(0) || a.args.at(3) != b.args.at(3))
                    throw std::runtime_error("Unsafe SiLU intermediate fusion");
                elided.insert(a.dst);
                ++expected_fused_calls;
                expected_fused_elements += a.args.at(3);
                expected_fused_cycles += LLM_SIM_VEC::silu_mul_cycles(a.args.at(3));
            }
            std::ifstream manifest("fused_elided.txt"); std::set<std::string> declared; std::string name;
            if (!manifest) throw std::runtime_error("Missing fused intermediate manifest");
            while (manifest >> name) declared.insert(name);
            if (declared != elided || expected_fused_calls != 8) throw std::runtime_error("Fused graph/manifest mismatch");
        }
        for (const auto& [name, expected] : cpu.reference) cpu_error = std::max(cpu_error, max_error(cpu.tensors.at(name), expected));
        if (cpu_error > 1e-5) throw std::runtime_error("CPU reference mismatch");
        const auto original_logits = cpu.tensors.at("logits"), embedding = cpu.tensors.at("embedding");
        for (int i = 11 * 32; i < 12 * 32; ++i) cpu.tensors.at("embedding")[i] += 0.5f;
        cpu.run();
        if (!std::equal(original_logits.begin(), original_logits.begin() + 3 * 32, cpu.tensors.at("logits").begin()))
            throw std::runtime_error("Causal attention leaked a future token");
        cpu.tensors.at("embedding") = embedding;
        cpu.run();
        using Clock = std::chrono::steady_clock;
        volatile float sink = 0;
        for (int i = 0; i < 3; ++i) { cpu.run(); sink = cpu.tensors.at("logits")[0]; }
        std::vector<double> samples;
        for (int batch = 0; batch < 7; ++batch) {
            const auto start = Clock::now();
            for (int i = 0; i < 20; ++i) { cpu.run(); sink = cpu.tensors.at("logits")[0]; }
            samples.push_back(std::chrono::duration<double, std::nano>(Clock::now() - start).count() / 20);
        }
        (void)sink; std::sort(samples.begin(), samples.end());
        for (const auto& [name, expected] : cpu.reference)
            save("state_" + name + ".bin", Values(expected.size(), std::numeric_limits<float>::quiet_NaN()));
        const sc_time clock_period(static_cast<double>(simulation_clock::kClockPeriodPs), SC_PS);
        sc_clock clk("clk", clock_period);
        Core<float> core("core", fused ? "fused.txt" : (mode == "resident" ? "instructions.txt" : "baseline.txt")); core.clk(clk);
        int quiet = 0; const auto start = Clock::now();
        for (int cycle = 0; cycle < 200000 && quiet < 5; ++cycle) {
            sc_start(clock_period); quiet = idle(core) ? quiet + 1 : 0;
        }
        if (quiet < 5) throw std::runtime_error("Full Transformer timed out");
        const double host_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        double sim_error = 0;
        for (const auto& [name, expected] : cpu.reference) {
            if (elided.count(name)) {
                const auto intermediate = load("state_" + name + ".bin");
                if (!std::all_of(intermediate.begin(), intermediate.end(), [](float x) { return std::isnan(x); }))
                    throw std::runtime_error("Fused SiLU intermediate unexpectedly written");
                continue;
            }
            sim_error = std::max(sim_error, max_error(load("state_" + name + ".bin"), expected));
        }
        const auto probs = load("state_next_probs.bin");
        const size_t predicted = std::max_element(probs.begin(), probs.end()) - probs.begin();
        const auto& cpu_probs = cpu.tensors.at("next_probs");
        const size_t cpu_predicted = std::max_element(cpu_probs.begin(), cpu_probs.end()) - cpu_probs.begin();
        const bool counters_ok = mode != "baseline" ? core.array_unit->reuseComputations() == 44 && core.array_unit->weightReadRequests() == 75
                                                    : core.array_unit->reuseComputations() == 0 && core.array_unit->weightReadRequests() == 108;
        uint64_t expected_macs = 0, expected_cycles = 0;
        uint64_t expected_bf16_calls = 0, expected_bf16_macs = 0, expected_convert_cycles = 0, expected_convert_elements = 0;
        uint64_t expected_rms_cycles = 0, expected_rms_calls = 0;
        uint64_t expected_softmax_cycles = 0, expected_softmax_calls = 0, expected_exp_elements = 0;
        for (const auto& op : cpu.graph) {
            if (op.mode == "RMS_NORM") {
                expected_rms_cycles += LLM_SIM_VEC::rms_cycles(op.args.at(3));
                ++expected_rms_calls;
            }
            if (op.mode == "SOFTMAX") {
                expected_softmax_cycles += LLM_SIM_VEC::softmax_cycles(op.args.at(3));
                expected_exp_elements += op.args.at(3);
                ++expected_softmax_calls;
            }
            uint64_t rows = 0, cols = 0;
            if (op.mode == "LINEAR" || op.mode == "LINEAR_BF16") { rows = op.args.at(2); cols = op.args.at(3); }
            else if (op.mode == "QK") { rows = op.args.at(2); cols = op.args.at(1); }
            else if (op.mode == "SV") { rows = op.args.at(0); cols = op.args.at(1); }
            if (rows) {
                if (op.mode == "LINEAR_BF16") {
                    ++expected_bf16_calls;
                    expected_bf16_macs += rows * cols;
                    expected_convert_elements += rows;
                    expected_convert_cycles += LLM_SIM_ARRAY::bf16_convert_cycles(rows);
                }
                expected_macs += rows * cols;
                expected_cycles += LLM_SIM_ARRAY::compute_cycles(rows, cols, op.mode == "QK");
            }
        }
        const bool pass = sim_error <= 1e-5 && predicted == cpu_predicted && counters_ok &&
            core.array_unit->macOperations() == expected_macs && core.array_unit->computeCycles() == expected_cycles &&
            core.vector_unit->rmsCycles() == expected_rms_cycles && core.vector_unit->rmsCalls() == expected_rms_calls &&
            core.vector_unit->softmaxCycles() == expected_softmax_cycles &&
            core.vector_unit->softmaxCalls() == expected_softmax_calls &&
            core.vector_unit->softmaxExpElements() == expected_exp_elements &&
            core.vector_unit->siluMulCalls() == expected_fused_calls &&
            core.vector_unit->siluMulCycles() == expected_fused_cycles &&
            core.vector_unit->siluMulElements() == expected_fused_elements;
        const bool precision_pass = core.array_unit->bf16Computations() == expected_bf16_calls &&
            core.array_unit->bf16MacOperations() == expected_bf16_macs &&
            core.array_unit->bf16ConvertCycles() == expected_convert_cycles &&
            core.array_unit->bf16ConvertElements() == expected_convert_elements &&
            core.array_unit->weightReadBytes() == (mixed_bf16 ? 50176U : (mode == "baseline" ? 349184U : 91136U));
        const bool all_pass = pass && precision_pass;
        const double modeled_ns = sc_time_stamp().to_seconds() * 1e9;
        std::ostringstream report;
        report << "Complete tiny decoder: 2 layers, 4 heads, width 32, SwiGLU hidden 64, vocabulary 32\n"
               << "Input token IDs: [3,7,2,11]; causal prefill; random weights, not trained\n"
               << "Checked tensors: " << cpu.reference.size() - elided.size() << "; CPU max error=" << cpu_error << "; simulator max error=" << sim_error << '\n'
               << "Next greedy token ID: " << predicted << " (CPU agrees)\n" << std::fixed << std::setprecision(3)
               << "CPU C++ graph execution: " << samples[3] / 1000 << " us\n"
               << "Accelerator modeled time: " << modeled_ns / 1000 << " us\n"
               << "Simulator host time: " << host_ms << " ms\n"
               << "Weight reads=" << core.array_unit->weightReadRequests() << ", bytes=" << core.array_unit->weightReadBytes()
               << ", resident computations=" << core.array_unit->reuseComputations() << '\n'
               << "Standard RMSNorm and causal future-token perturbation checks PASS\n"
               << (all_pass ? "FULL TRANSFORMER PASS\n" : "FULL TRANSFORMER FAIL\n")
               << "CPU uses an unoptimized graph executor, resident tensors; excludes file I/O.\n"
               << "Model includes embedding, RoPE, multi-head causal attention, both residuals, SwiGLU, final norm, LM head.\n"
               << "Greedy token selection is host postprocessing; no tokenizer, training or generation loop.\n"
               << "Array MAC lanes=" << LLM_SIM_ARRAY::MAC_LANES << ", compute cycles=" << core.array_unit->computeCycles()
               << ", MAC operations=" << core.array_unit->macOperations() << '\n'
               << "RMS pipeline lanes=" << LLM_SIM_VEC::RMS_LANES << ", calls=" << core.vector_unit->rmsCalls()
                << ", cycles=" << core.vector_unit->rmsCycles() << '\n'
                << "Softmax pipeline exp lanes=" << LLM_SIM_VEC::SOFTMAX_EXP_LANES
                << ", calls=" << core.vector_unit->softmaxCalls() << ", cycles=" << core.vector_unit->softmaxCycles() << '\n'
               << "Fused SiLU/MUL calls=" << core.vector_unit->siluMulCalls() << ", cycles=" << core.vector_unit->siluMulCycles()
               << ", intermediate DRAM bytes avoided=" << 2 * sizeof(float) * expected_fused_elements << '\n'
               << "Precision=" << (mixed_bf16 ? "BF16 projections, FP32 accumulation and other ops" : "FP32")
               << "; BF16 calls=" << core.array_unit->bf16Computations() << "; conversion cycles=" << core.array_unit->bf16ConvertCycles() << '\n'
               << "Activation DRAM/DMA remains FP32; BF16 weight packets/bank are packed 16-bit.\n"
               << "CPU reference timing includes software BF16 conversions when enabled.\n"
               << "Modeled time assumes 1 GHz; finite-lane compute and memory models are not hardware calibrated.\n";
        std::cout << report.str();
        std::ofstream txt(mode + "_comparison.txt"); txt << report.str();
        std::ofstream metrics(mode + "_comparison.json");
        metrics << std::setprecision(17) << "{\"mode\":\"" << mode << "\",\"cpu_ns\":" << samples[3]
                << ",\"modeled_ns\":" << modeled_ns << ",\"weight_read_requests\":" << core.array_unit->weightReadRequests()
                << ",\"weight_read_bytes\":" << core.array_unit->weightReadBytes() << ",\"reuse_computations\":" << core.array_unit->reuseComputations()
                << ",\"mac_lanes\":" << LLM_SIM_ARRAY::MAC_LANES << ",\"compute_cycles\":" << core.array_unit->computeCycles()
                << ",\"mac_operations\":" << core.array_unit->macOperations()
                << ",\"active_mac_cycles\":" << core.array_unit->activeMacCycles()
                << ",\"output_tiles\":" << core.array_unit->outputTiles()
                << ",\"rms_lanes\":" << LLM_SIM_VEC::RMS_LANES << ",\"rms_calls\":" << core.vector_unit->rmsCalls()
                << ",\"rms_cycles\":" << core.vector_unit->rmsCycles()
                << ",\"softmax_exp_lanes\":" << LLM_SIM_VEC::SOFTMAX_EXP_LANES
                << ",\"softmax_exp_pipeline_cycles\":" << LLM_SIM_VEC::SOFTMAX_EXP_PIPELINE_CYCLES
                << ",\"softmax_calls\":" << core.vector_unit->softmaxCalls()
                << ",\"softmax_cycles\":" << core.vector_unit->softmaxCycles()
                << ",\"softmax_exp_elements\":" << core.vector_unit->softmaxExpElements()
                << ",\"silu_mul_calls\":" << core.vector_unit->siluMulCalls()
                << ",\"silu_mul_cycles\":" << core.vector_unit->siluMulCycles()
                << ",\"silu_mul_elements\":" << core.vector_unit->siluMulElements()
                << ",\"silu_mul_lanes\":" << LLM_SIM_VEC::SILU_MUL_LANES
                << ",\"intermediate_dram_bytes_avoided\":" << 2 * sizeof(float) * expected_fused_elements
                << ",\"checked_tensors\":" << cpu.reference.size() - elided.size() << ",\"max_abs_error\":" << sim_error
                << ",\"bf16_calls\":" << core.array_unit->bf16Computations()
                << ",\"bf16_mac_operations\":" << core.array_unit->bf16MacOperations()
                << ",\"bf16_convert_cycles\":" << core.array_unit->bf16ConvertCycles()
                << ",\"bf16_convert_elements\":" << core.array_unit->bf16ConvertElements()
                << ",\"predicted_token\":" << predicted << ",\"pass\":" << (all_pass ? "true" : "false") << "}\n";
        if (!txt || !metrics) throw std::runtime_error("Cannot save model reports");
        save(mode + "_logits.bin", load("state_logits.bin"));
        std::ostringstream entry;
        entry << mode << '\t' << LLM_SIM_ARRAY::MAC_LANES << '\t' << std::fixed << std::setprecision(3)
              << samples[3] / 1000 << '\t' << modeled_ns / 1000 << '\t' << core.array_unit->computeCycles()
              << '\t' << core.array_unit->weightReadRequests() << '\t' << core.array_unit->weightReadBytes()
              << '\t' << core.array_unit->reuseComputations() << '\t' << std::scientific << std::setprecision(6)
              << sim_error << '\t' << (all_pass ? "PASS" : "FAIL");
        append_history(entry.str(), "rms_engine=streaming_tree rms_lanes=" + std::to_string(LLM_SIM_VEC::RMS_LANES)
                       + " rms_calls=" + std::to_string(core.vector_unit->rmsCalls())
                       + " rms_cycles=" + std::to_string(core.vector_unit->rmsCycles())
                       + " rms_inverse_cycles=" + std::to_string(LLM_SIM_VEC::RMS_INVERSE_CYCLES)
                       + " softmax_engine=streaming_tree softmax_exp_lanes=" + std::to_string(LLM_SIM_VEC::SOFTMAX_EXP_LANES)
                       + " softmax_exp_latency=" + std::to_string(LLM_SIM_VEC::SOFTMAX_EXP_PIPELINE_CYCLES)
                       + " softmax_calls=" + std::to_string(core.vector_unit->softmaxCalls())
                       + " softmax_cycles=" + std::to_string(core.vector_unit->softmaxCycles())
                       + " silu_mul_lanes=" + std::to_string(LLM_SIM_VEC::SILU_MUL_LANES)
                       + " silu_mul_calls=" + std::to_string(core.vector_unit->siluMulCalls())
                       + " silu_mul_cycles=" + std::to_string(core.vector_unit->siluMulCycles())
                       + " intermediate_dram_bytes_avoided=" + std::to_string(2 * sizeof(float) * expected_fused_elements)
                       + " projection_precision=" + (mixed_bf16 ? "BF16" : "FP32")
                       + " bf16_calls=" + std::to_string(core.array_unit->bf16Computations())
                       + " bf16_conversion_cycles=" + std::to_string(core.array_unit->bf16ConvertCycles()));
        return all_pass ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "FULL TRANSFORMER ERROR: " << e.what() << '\n';
        if (history_ready) {
            try {
                append_history(mode + "\t" + std::to_string(LLM_SIM_ARRAY::MAC_LANES)
                               + "\tNA\tNA\tNA\tNA\tNA\tNA\tNA\tERROR");
            } catch (const std::exception& history_error) {
                std::cerr << "HISTORY ERROR: " << history_error.what() << '\n';
            }
        }
        return 1;
    }
}

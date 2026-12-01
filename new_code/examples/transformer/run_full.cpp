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
#include <memory>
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

static std::vector<std::string> compile_stages(const CpuModel& model, const std::vector<int>& split,
                                               const std::string& prefix) {
    size_t layers = 0;
    while (model.reference.count("l" + std::to_string(layers) + "_output")) ++layers;
    size_t total = 0;
    for (int count : split) total += count;
    if (total != layers) throw std::runtime_error("Block split must cover every logical Transformer block");

    std::ifstream input("baseline.txt");
    if (!input) throw std::runtime_error("Missing baseline.txt");
    std::vector<std::string> lines;
    std::map<std::string, size_t> last_write;
    std::string line;
    while (std::getline(input, line)) {
        lines.push_back(line);
        std::istringstream fields(line);
        std::string unit, operation, tensor;
        if (fields >> unit >> operation >> tensor && unit == "DRAM" && operation == "0")
            last_write[tensor] = lines.size();
    }
    std::vector<std::string> programs;
    size_t begin = 0, layer = 0;
    for (size_t stage = 0; stage < split.size(); ++stage) {
        layer += split[stage];
        const auto boundary = last_write.find("state_l" + std::to_string(layer - 1) + "_output.bin");
        if (boundary == last_write.end() || boundary->second <= begin)
            throw std::runtime_error("Missing or out-of-order Transformer block output store");
        const size_t end = stage + 1 == split.size() ? lines.size() : boundary->second;
        programs.push_back(prefix + "_stage" + std::to_string(stage) + ".txt");
        std::ofstream output(programs.back());
        for (size_t i = begin; i < end; ++i) output << lines[i] << '\n';
        if (!output) throw std::runtime_error("Cannot write Transformer stage program");
        begin = end;
    }
    return programs;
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
        if (std::filesystem::exists("tiled_projections.txt"))
            throw std::runtime_error("Tiled projections require run.py --mode qkv (bounded Array execution)");
        int physical_cores = 1;
        std::vector<int> block_split;
        history_ready = true;
        for (int i = 3; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--no-history") history_ready = false;
            else if (arg == "--cores" && i + 1 < argc) {
                const std::string count = argv[++i];
                if (count != "1" && count != "2" && count != "4")
                    throw std::runtime_error("--cores must be 1, 2 or 4");
                physical_cores = std::stoi(count);
            } else if (arg == "--block-split" && i + 1 < argc && block_split.empty()) {
                const std::string counts = argv[++i];
                if (counts.empty() || counts.back() == ',') throw std::runtime_error("Invalid block split");
                std::istringstream list(counts);
                std::string count;
                while (std::getline(list, count, ',')) {
                    if (count.empty() || count.find_first_not_of("0123456789") != std::string::npos ||
                        std::stoi(count) <= 0) throw std::runtime_error("Invalid block split");
                    block_split.push_back(std::stoi(count));
                }
            } else throw std::runtime_error("Usage: run_full_transformer MODE MODEL_DIR [--no-history] [--cores 1|2|4] [--block-split N,...]");
        }
        if (physical_cores > 1) history_ready = false;
        const bool lab03 = std::filesystem::exists("lab03_reference.txt");
        // Wider trained-model logits accumulate FP32 rounding differences
        // across the Python, C++ and PyTorch implementations.
        const double tolerance = lab03 ? 1e-4 : 1e-5;
        if (lab03 && mode != "baseline")
            throw std::runtime_error("Lab03 requires FP32 baseline mode");
        if (lab03) history_ready = false;
        auto report_prefix = mode + (physical_cores > 1 ?
            "_" + std::to_string(physical_cores) + "core" : "");
        size_t generation_steps = 0;
        if (std::filesystem::exists("generation.txt")) {
            std::ifstream manifest("generation.txt");
            if (!(manifest >> generation_steps) || !generation_steps || generation_steps > 2048 || mode != "baseline")
                throw std::runtime_error("Generation requires a valid manifest and FP32 baseline mode");
            history_ready = false;
        }
        if (!block_split.empty()) {
            if (mode != "baseline" || generation_steps || physical_cores == 1 ||
                block_split.size() != static_cast<size_t>(physical_cores))
                throw std::runtime_error("Block split requires FP32 baseline prefill and one group per core");
            report_prefix += "_blocks";
            for (int count : block_split) report_prefix += "_" + std::to_string(count);
        }
        VectorDec decoder; VectorOp<float> vector_op;
        auto norm = std::dynamic_pointer_cast<LLM_SIM_INST::VectorInst_t>(decoder.decode("VECTOR RMS_NORM 2"));
        if (!norm || !norm->standard_rms) throw std::runtime_error("RMS_NORM decoding failed");
        auto zero = vector_op.execute(*norm, {0, 0}, {1, 1}, {0, 0}).first;
        auto unit = vector_op.execute(*norm, {1, -1}, {1, 1}, {0, 0}).first;
        if (zero != Values({0, 0}) || std::abs(unit[0] - 1 / std::sqrt(1 + 1e-5f)) > 1e-7)
            throw std::runtime_error("Standard RMSNorm edge check failed");
        CpuModel cpu; cpu.run(); double cpu_error = 0;
        const auto stage_programs = block_split.empty() ? std::vector<std::string>{} :
            compile_stages(cpu, block_split, report_prefix);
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
            if (declared != elided || !expected_fused_calls) throw std::runtime_error("Fused graph/manifest mismatch");
        }
        for (const auto& [name, expected] : cpu.reference) cpu_error = std::max(cpu_error, max_error(cpu.tensors.at(name), expected));
        if (cpu_error > tolerance)
            throw std::runtime_error("CPU reference mismatch: max absolute error " + std::to_string(cpu_error));
        const auto last_lookup = std::find_if(cpu.graph.rbegin(), cpu.graph.rend(), [](const Op& op) {
            return op.mode == "COPY" && op.a == "embedding" && op.dst == "embedding_out";
        });
        if (last_lookup == cpu.graph.rend()) throw std::runtime_error("Missing prompt embedding lookup");
        const size_t width = last_lookup->args.at(2);
        if (!width) throw std::runtime_error("Empty embedding width");
        const size_t prefix_tokens = last_lookup->args.at(1) / width;
        const size_t vocab = lab03 ? cpu.tensors.at("logits").size() / (prefix_tokens + 1) :
            cpu.tensors.at("next_probs").size();
        if (!vocab || (lab03 && cpu.tensors.at("logits").size() != vocab * (prefix_tokens + 1)))
            throw std::runtime_error("Invalid logits dimensions");
        if (prefix_tokens) {
            const auto original_logits = cpu.tensors.at("logits");
            const auto original = *last_lookup;
            const auto& embedding = cpu.tensors.at("embedding");
            const auto offset = original.args.at(0);
            // Change only the last position, even when the token ID repeats.
            auto& perturbation = cpu.tensors["__future_embedding"];
            for (size_t i = 0; i < width; ++i) perturbation.push_back(embedding.at(offset + i) + 0.5f);
            last_lookup->a = "__future_embedding";
            last_lookup->args[0] = 0;
            cpu.run();
            if (!std::equal(original_logits.begin(), original_logits.begin() + prefix_tokens * vocab,
                            cpu.tensors.at("logits").begin()))
                throw std::runtime_error("Causal attention leaked a future token");
            *last_lookup = original;
            cpu.tensors.erase("__future_embedding");
            cpu.run();
        }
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
        const auto program = [](size_t step) { return "baseline_phase_" + std::to_string(step) + ".txt"; };
        Core<float> core("core", !stage_programs.empty() ? stage_programs.front() :
                         generation_steps ? program(0) :
                         (fused ? "fused.txt" : (mode == "resident" ? "instructions.txt" : "baseline.txt")));
        core.clk(clk);
        std::vector<std::unique_ptr<Core<float>>> extra_cores;
        if (physical_cores > 1) {
            const std::string idle_program = "transformer_idle.txt";
            {
                std::ofstream idle_file(idle_program);
                idle_file << "# Idle core: no instructions\n";
                if (!idle_file) throw std::runtime_error("Cannot write idle core program");
            }
            for (int i = 1; i < physical_cores; ++i) {
                const auto name = "core_" + std::to_string(i);
                extra_cores.push_back(std::make_unique<Core<float>>(name.c_str(), idle_program, i));
                extra_cores.back()->clk(clk);
            }
        }
        std::vector<size_t> generated_tokens;
        const auto start = Clock::now();
        std::vector<double> stage_times;
        for (size_t step = 0; step < std::max({size_t{1}, generation_steps, stage_programs.size()}); ++step) {
            const auto stage_start = sc_time_stamp();
            if (step) {
                if (!stage_programs.empty()) {
                    auto& next = *extra_cores.at(step - 1);
                    next.loadInstructions(stage_programs.at(step));
                    next.startExecution();
                } else {
                    const auto& embedding = cpu.tensors.at("embedding");
                    const auto offset = generated_tokens.back() * width;
                    save("state_decode_input_" + std::to_string(step) + ".bin",
                         Values(embedding.begin() + offset, embedding.begin() + offset + width));
                    core.loadInstructions(program(step));
                    core.startExecution();
                }
            }
            int quiet = 0;
            for (int cycle = 0; cycle < (lab03 ? 2000000 : 200000) && quiet < 5; ++cycle) {
                sc_start(clock_period);
                const bool all_idle = idle(core) && std::all_of(extra_cores.begin(), extra_cores.end(),
                    [](const auto& other) { return idle(*other); });
                quiet = all_idle ? quiet + 1 : 0;
            }
            if (quiet < 5) throw std::runtime_error("Transformer phase " + std::to_string(step) + " timed out");
            if (!stage_programs.empty())
                stage_times.push_back((sc_time_stamp() - stage_start).to_seconds() * 1e9);
            if (generation_steps) {
                const auto logits = load("state_logits.bin");
                const auto& reference = cpu.reference.at("logits");
                const size_t offset = (prefix_tokens + step) * vocab;
                if (offset + vocab > logits.size() || logits.size() != reference.size())
                    throw std::runtime_error("Generation logits shape mismatch");
                const Values row(logits.begin() + offset, logits.begin() + offset + vocab);
                const Values expected(reference.begin() + offset, reference.begin() + offset + vocab);
                const auto token = std::max_element(row.begin(), row.end()) - row.begin();
                if (max_error(row, expected) > 1e-5 ||
                    token != std::max_element(expected.begin(), expected.end()) - expected.begin())
                    throw std::runtime_error("Greedy decode mismatch at output " + std::to_string(step));
                generated_tokens.push_back(token);
            }
        }
        const double host_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        const auto array_count = [&](auto getter) {
            auto sum = (core.array_unit->*getter)();
            for (const auto& other : extra_cores) sum += (other->array_unit->*getter)();
            return sum;
        };
        const auto vector_count = [&](auto getter) {
            auto sum = (core.vector_unit->*getter)();
            for (const auto& other : extra_cores) sum += (other->vector_unit->*getter)();
            return sum;
        };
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
        const auto logits = load("state_logits.bin");
        const auto probs = lab03 ? Values{} : load("state_next_probs.bin");
        const size_t predicted = generation_steps ? generated_tokens.back() : lab03 ?
            std::max_element(logits.end() - vocab, logits.end()) - (logits.end() - vocab) :
            std::max_element(probs.begin(), probs.end()) - probs.begin();
        const auto& cpu_probs = lab03 ? probs : cpu.tensors.at("next_probs");
        const auto& cpu_logits = cpu.tensors.at("logits");
        const size_t cpu_predicted = generation_steps || lab03 ?
            std::max_element(cpu_logits.end() - vocab, cpu_logits.end()) - (cpu_logits.end() - vocab) :
            std::max_element(cpu_probs.begin(), cpu_probs.end()) - cpu_probs.begin();
        uint64_t expected_reuse = 0, expected_reads = 0, expected_read_bytes = 0;
        std::set<std::string> projection_weights;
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
                const bool projection = op.mode == "LINEAR" || op.mode == "LINEAR_BF16";
                const bool reuse = projection && mode != "baseline";
                if (reuse) ++expected_reuse;
                if (!reuse || projection_weights.insert(op.b).second) {
                    ++expected_reads;
                    expected_read_bytes += rows * cols * (op.mode == "LINEAR_BF16" ? 2 : 4);
                }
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
        const bool pass = sim_error <= tolerance && predicted == cpu_predicted &&
            array_count(&ArrayUnit<float>::reuseComputations) == expected_reuse &&
            array_count(&ArrayUnit<float>::weightReadRequests) == expected_reads &&
            array_count(&ArrayUnit<float>::macOperations) == expected_macs && array_count(&ArrayUnit<float>::computeCycles) == expected_cycles &&
            vector_count(&VectorUnit<float>::rmsCycles) == expected_rms_cycles && vector_count(&VectorUnit<float>::rmsCalls) == expected_rms_calls &&
            vector_count(&VectorUnit<float>::softmaxCycles) == expected_softmax_cycles &&
            vector_count(&VectorUnit<float>::softmaxCalls) == expected_softmax_calls &&
            vector_count(&VectorUnit<float>::softmaxExpElements) == expected_exp_elements &&
            vector_count(&VectorUnit<float>::siluMulCalls) == expected_fused_calls &&
            vector_count(&VectorUnit<float>::siluMulCycles) == expected_fused_cycles &&
            vector_count(&VectorUnit<float>::siluMulElements) == expected_fused_elements;
        const bool precision_pass = core.array_unit->bf16Computations() == expected_bf16_calls &&
            core.array_unit->bf16MacOperations() == expected_bf16_macs &&
            core.array_unit->bf16ConvertCycles() == expected_convert_cycles &&
            core.array_unit->bf16ConvertElements() == expected_convert_elements &&
            array_count(&ArrayUnit<float>::weightReadBytes) == expected_read_bytes;
        double pytorch_error = 0;
        if (lab03) {
            std::ifstream manifest("lab03_reference.txt");
            std::string name;
            bool checked_logits = false;
            while (manifest >> name) {
                cpu.reference.at(name); // Require an output declared in the compiled graph.
                pytorch_error = std::max(pytorch_error,
                    max_error(load("state_" + name + ".bin"), load("pytorch_" + name + ".bin")));
                checked_logits |= name == "logits";
            }
            if (!checked_logits) throw std::runtime_error("Missing Lab03 PyTorch logits reference");
        }
        const bool all_pass = pass && precision_pass && (!lab03 || pytorch_error <= tolerance);
        const double modeled_ns = sc_time_stamp().to_seconds() * 1e9;
        std::ostringstream report;
        report << "Decoder-only Transformer: " << prefix_tokens + 1 << " prompt tokens, width "
               << width << ", vocabulary " << vocab
               << (generation_steps ? "; causal prefill and cached decode\n" : "; causal prefill\n")
               << "Checked tensors: " << cpu.reference.size() - elided.size() << "; CPU max error=" << cpu_error << "; simulator max error=" << sim_error << '\n'
               << "Last greedy token ID: " << predicted
               << (predicted == cpu_predicted ? " (CPU agrees)\n" : " (CPU mismatch)\n")
               << std::fixed << std::setprecision(3)
               << "CPU C++ graph execution: " << samples[3] / 1000 << " us\n"
               << "Accelerator modeled time: " << modeled_ns / 1000 << " us\n"
               << "Simulator host time: " << host_ms << " ms\n"
               << "Weight reads=" << array_count(&ArrayUnit<float>::weightReadRequests) << ", bytes=" << array_count(&ArrayUnit<float>::weightReadBytes)
               << ", resident computations=" << array_count(&ArrayUnit<float>::reuseComputations) << '\n'
               << "Standard RMSNorm check PASS; CPU causal perturbation "
               << (prefix_tokens ? "PASS" : "not applicable to one token") << '\n'
               << (all_pass ? "FULL TRANSFORMER PASS\n" : "FULL TRANSFORMER FAIL\n")
               << "CPU uses an unoptimized graph executor, resident tensors; excludes file I/O.\n"
               << "Model includes embedding, RoPE, multi-head causal attention, both residuals, SwiGLU, final norm, LM head.\n"
               << (generation_steps ? "Host selects each token from SystemC logits; decode reuses DRAM K/V tensors.\n"
                                    : "Greedy token selection is host postprocessing; prefill only.\n")
               << "Array MAC lanes=" << LLM_SIM_ARRAY::MAC_LANES << ", compute cycles=" << array_count(&ArrayUnit<float>::computeCycles)
               << ", MAC operations=" << array_count(&ArrayUnit<float>::macOperations) << '\n'
               << "RMS pipeline lanes=" << LLM_SIM_VEC::RMS_LANES << ", calls=" << vector_count(&VectorUnit<float>::rmsCalls)
                << ", cycles=" << vector_count(&VectorUnit<float>::rmsCycles) << '\n'
                << "Softmax pipeline exp lanes=" << LLM_SIM_VEC::SOFTMAX_EXP_LANES
                << ", calls=" << vector_count(&VectorUnit<float>::softmaxCalls) << ", cycles=" << vector_count(&VectorUnit<float>::softmaxCycles) << '\n'
               << "Fused SiLU/MUL calls=" << vector_count(&VectorUnit<float>::siluMulCalls) << ", cycles=" << vector_count(&VectorUnit<float>::siluMulCycles)
               << ", intermediate DRAM bytes avoided=" << 2 * sizeof(float) * expected_fused_elements << '\n'
               << "Precision=" << (mixed_bf16 ? "BF16 projections, FP32 accumulation and other ops" : "FP32")
               << "; BF16 calls=" << core.array_unit->bf16Computations() << "; conversion cycles=" << core.array_unit->bf16ConvertCycles() << '\n'
               << "Activation DRAM/DMA remains FP32; BF16 weight packets/bank are packed 16-bit.\n"
               << "CPU reference timing includes software BF16 conversions when enabled.\n"
               << "Modeled time assumes 1 GHz; finite-lane compute and memory models are not hardware calibrated.\n";
        std::ostringstream tokens_json;
        tokens_json << '[';
        for (size_t i = 0; i < generated_tokens.size(); ++i)
            tokens_json << (i ? "," : "") << generated_tokens[i];
        tokens_json << ']';
        const auto active_cores = block_split.empty() ? 1 : block_split.size();
        report << "Physical cores: " << physical_cores << "; active cores: " << active_cores << '\n';
        for (size_t i = 0; i < stage_times.size(); ++i)
            report << "Core " << i << ": " << block_split[i] << " blocks, " << stage_times[i] << " ns\n";
        if (lab03) report << "Lab03 PyTorch block/logit max abs error: " << std::scientific << pytorch_error << '\n';
        if (generation_steps) report << "Generated token IDs: " << tokens_json.str() << '\n';
        std::cout << report.str();
        std::ofstream txt(report_prefix + "_comparison.txt"); txt << report.str();
        std::ofstream metrics(report_prefix + "_comparison.json");
        metrics << std::setprecision(17) << "{\"mode\":\"" << mode << "\",\"cpu_ns\":" << samples[3]
                << ",\"physical_cores\":" << physical_cores << ",\"active_cores\":" << active_cores
                << ",\"modeled_ns\":" << modeled_ns << ",\"weight_read_requests\":" << array_count(&ArrayUnit<float>::weightReadRequests)
                << ",\"weight_read_bytes\":" << array_count(&ArrayUnit<float>::weightReadBytes) << ",\"reuse_computations\":" << array_count(&ArrayUnit<float>::reuseComputations)
                << ",\"mac_lanes\":" << LLM_SIM_ARRAY::MAC_LANES << ",\"compute_cycles\":" << array_count(&ArrayUnit<float>::computeCycles)
                << ",\"mac_operations\":" << array_count(&ArrayUnit<float>::macOperations)
                << ",\"active_mac_cycles\":" << array_count(&ArrayUnit<float>::activeMacCycles)
                << ",\"output_tiles\":" << array_count(&ArrayUnit<float>::outputTiles)
                << ",\"rms_lanes\":" << LLM_SIM_VEC::RMS_LANES << ",\"rms_calls\":" << vector_count(&VectorUnit<float>::rmsCalls)
                << ",\"rms_cycles\":" << vector_count(&VectorUnit<float>::rmsCycles)
                << ",\"softmax_exp_lanes\":" << LLM_SIM_VEC::SOFTMAX_EXP_LANES
                << ",\"softmax_exp_pipeline_cycles\":" << LLM_SIM_VEC::SOFTMAX_EXP_PIPELINE_CYCLES
                << ",\"softmax_calls\":" << vector_count(&VectorUnit<float>::softmaxCalls)
                << ",\"softmax_cycles\":" << vector_count(&VectorUnit<float>::softmaxCycles)
                << ",\"softmax_exp_elements\":" << vector_count(&VectorUnit<float>::softmaxExpElements)
                << ",\"silu_mul_calls\":" << vector_count(&VectorUnit<float>::siluMulCalls)
                << ",\"silu_mul_cycles\":" << vector_count(&VectorUnit<float>::siluMulCycles)
                << ",\"silu_mul_elements\":" << vector_count(&VectorUnit<float>::siluMulElements)
                << ",\"silu_mul_lanes\":" << LLM_SIM_VEC::SILU_MUL_LANES
                << ",\"intermediate_dram_bytes_avoided\":" << 2 * sizeof(float) * expected_fused_elements
                << ",\"checked_tensors\":" << cpu.reference.size() - elided.size() << ",\"max_abs_error\":" << sim_error
                << ",\"bf16_calls\":" << core.array_unit->bf16Computations()
                << ",\"bf16_mac_operations\":" << core.array_unit->bf16MacOperations()
                << ",\"bf16_convert_cycles\":" << core.array_unit->bf16ConvertCycles()
                << ",\"bf16_convert_elements\":" << core.array_unit->bf16ConvertElements()
                << ",\"predicted_token\":" << predicted << ",\"generated_tokens\":" << tokens_json.str();
        if (lab03) metrics << ",\"pytorch_max_abs_error\":" << pytorch_error;
        if (!block_split.empty()) {
            metrics << ",\"handoff\":\"dram\",\"stages\":[";
            for (size_t i = 0; i < block_split.size(); ++i)
                metrics << (i ? "," : "") << "{\"core\":" << i << ",\"blocks\":" << block_split[i]
                        << ",\"modeled_ns\":" << stage_times[i] << '}';
            metrics << ']';
        }
        metrics
                << ",\"pass\":" << (all_pass ? "true" : "false") << "}\n";
        if (!txt || !metrics) throw std::runtime_error("Cannot save model reports");
        save(report_prefix + "_logits.bin", load("state_logits.bin"));
        std::ostringstream entry;
        entry << mode << '\t' << LLM_SIM_ARRAY::MAC_LANES << '\t' << std::fixed << std::setprecision(3)
              << samples[3] / 1000 << '\t' << modeled_ns / 1000 << '\t' << array_count(&ArrayUnit<float>::computeCycles)
              << '\t' << array_count(&ArrayUnit<float>::weightReadRequests) << '\t' << array_count(&ArrayUnit<float>::weightReadBytes)
              << '\t' << array_count(&ArrayUnit<float>::reuseComputations) << '\t' << std::scientific << std::setprecision(6)
              << sim_error << '\t' << (all_pass ? "PASS" : "FAIL");
        if (history_ready) append_history(entry.str(), "rms_engine=streaming_tree rms_lanes=" + std::to_string(LLM_SIM_VEC::RMS_LANES)
                       + " rms_calls=" + std::to_string(vector_count(&VectorUnit<float>::rmsCalls))
                       + " rms_cycles=" + std::to_string(vector_count(&VectorUnit<float>::rmsCycles))
                       + " rms_inverse_cycles=" + std::to_string(LLM_SIM_VEC::RMS_INVERSE_CYCLES)
                       + " softmax_engine=streaming_tree softmax_exp_lanes=" + std::to_string(LLM_SIM_VEC::SOFTMAX_EXP_LANES)
                       + " softmax_exp_latency=" + std::to_string(LLM_SIM_VEC::SOFTMAX_EXP_PIPELINE_CYCLES)
                       + " softmax_calls=" + std::to_string(vector_count(&VectorUnit<float>::softmaxCalls))
                       + " softmax_cycles=" + std::to_string(vector_count(&VectorUnit<float>::softmaxCycles))
                       + " silu_mul_lanes=" + std::to_string(LLM_SIM_VEC::SILU_MUL_LANES)
                       + " silu_mul_calls=" + std::to_string(vector_count(&VectorUnit<float>::siluMulCalls))
                       + " silu_mul_cycles=" + std::to_string(vector_count(&VectorUnit<float>::siluMulCycles))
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

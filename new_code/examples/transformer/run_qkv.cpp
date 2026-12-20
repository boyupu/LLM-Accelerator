// Run the original QKV plan or extend it through one block's causal Attention.
#include <systemc.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <numeric>
#include <limits>
#include "Core/Core.h"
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

int sc_main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::runtime_error("Usage: run_qkv MODEL_PLAN_DIRECTORY");
        std::filesystem::current_path(std::filesystem::absolute(argv[1]));
        int count, block, width, tokens;
        std::ifstream manifest("qkv_plan.txt");
        if (!(manifest >> count >> block >> width >> tokens) || (count != 1 && count != 2 && count != 4) ||
            block < 0 || width <= 0 || tokens <= 0 || width % count)
            throw std::runtime_error("Invalid QKV plan");
        std::string transfer = "legacy"; // Four-field manifests use the original gather schedule.
        manifest >> transfer;
        if (transfer != "direct" && transfer != "legacy") throw std::runtime_error("Invalid QKV transfer mode");
        const bool partition_attention = std::filesystem::exists("attention_plan.txt");
        std::string attention_partition, qkv_schedule = "token-major";
        int heads = 0, attention_cores = 0;
        if (partition_attention) {
            std::ifstream attention_manifest("attention_plan.txt");
            if (!(attention_manifest >> attention_partition >> heads >> attention_cores) || heads < count || heads % count ||
                width % heads || (width / heads) % 2 || transfer != "direct" ||
                (attention_cores != 1 && attention_cores != 2 && attention_cores != 4) ||
                (attention_partition == "queries" ? attention_cores < count : attention_cores != count) ||
                (attention_partition != "qkv-only" && attention_partition != "heads" &&
                 attention_partition != "queries" && attention_partition != "heads-direct"))
                throw std::runtime_error("Invalid Attention plan");
            if (attention_manifest >> qkv_schedule) {
                std::string extra;
                if ((qkv_schedule != "token-major" && qkv_schedule != "reuse4") || (attention_manifest >> extra))
                    throw std::runtime_error("Invalid QKV schedule");
            }
        }
        const bool direct_heads = attention_partition == "heads-direct";
        const int dim = partition_attention ? width / heads : 0;
        const auto prefix = "l" + std::to_string(block) + "_";
        const auto head_tensor = [&](char kind, int head) {
            return std::string(kind == 'v' ? "state_" : "raw_") + prefix + kind + "h" + std::to_string(head) + ".bin";
        };
        const bool tiled = std::filesystem::exists("tiled_projections.txt");
        CpuModel reference; reference.run();
        for (const auto& [name, values] : reference.reference) {
            if (max_error(values, reference.tensors.at(name)) > 1e-5) throw std::runtime_error("CPU reference mismatch");
            save("state_" + name + ".bin", Values(values.size(), std::numeric_limits<float>::quiet_NaN()));
        }
        if (direct_heads)
            for (int head = 0; head < heads; ++head)
                for (char kind : {'q', 'k'})
                    save(head_tensor(kind, head), Values(tokens * dim, std::numeric_limits<float>::quiet_NaN()));
        for (int i = 0; transfer == "legacy" && i < count; ++i)
            save("qkv_core" + std::to_string(i) + ".bin", Values(tokens * 3 * width / count,
                 std::numeric_limits<float>::quiet_NaN()));
        sc_clock clk("clk", 1, SC_NS);
        LLM_SIM_DRAM::TimingConfig timing;
        timing.comparable_memory = true;
        timing.base_cycles = 50;
        timing.bytes_per_cycle = 25.6;
        timing.shared_bandwidth = std::make_shared<LLM_SIM_DRAM::SharedBandwidth>(25.6, sc_time(1, SC_NS));
        std::vector<std::unique_ptr<Core<float>>> cores;
        // Always the same four-core platform; unused cores are idle in the control.
        for (int i = 0; i < 4; ++i) {
            // Large projections use the shared MLP row-tiling engine. Attention
            // remains bounded by one bank; DMA checks the same scratch limits.
            cores.push_back(std::make_unique<Core<float>>(("core" + std::to_string(i)).c_str(), "idle.txt", i, tiled, timing));
            cores.back()->clk(clk);
        }
        auto drain = [&]() {
            int quiet = 0;
            for (int cycle = 0; cycle < 100000000 && quiet < 5; ++cycle) {
                sc_start(1, SC_NS);
                const bool done = std::all_of(cores.begin(), cores.end(), [](const auto& c) { return idle(*c); });
                quiet = done ? quiet + 1 : 0;
            }
            if (quiet < 5) throw std::runtime_error("QKV phase timeout");
        };
        drain(); // Finish startup before loading any work.
        std::vector<double> times;
        std::vector<uint64_t> bytes;
        std::vector<uint64_t> requests;
        double shard_error = 0;
        uint64_t qkv_weight_reads = 0, qkv_weight_bytes = 0;
        std::vector<uint64_t> qkv_macs, attention_macs;
        std::vector<std::string> phases = {"prefix", "qkv", "gather"};
        if (partition_attention) phases.insert(phases.end(), {"rope", "attention"});
        phases.push_back("suffix");
        for (const auto& phase : phases) {
            const auto start = sc_time_stamp();
            const auto byte_start = timing.shared_bandwidth->bytes();
            const auto request_start = timing.shared_bandwidth->requests();
            std::vector<uint64_t> before;
            for (const auto& c : cores) before.push_back(c->array_unit->macOperations());
            if (phase == "qkv") {
                for (const auto& c : cores) {
                    qkv_weight_reads += c->array_unit->weightReadRequests();
                    qkv_weight_bytes += c->array_unit->weightReadBytes();
                }
            }
            const bool parallel = phase == "qkv" || phase == "rope" || phase == "attention";
            const int participants = phase == "attention" && attention_partition != "qkv-only"
                ? attention_cores : (phase == "qkv" || phase == "rope") ? count : 1;
            for (int i = 0; i < participants; ++i) {
                const auto file = phase + (parallel ? "_core" + std::to_string(i) : "") + ".txt";
                cores[i]->loadInstructions(file);
                cores[i]->startExecution();
            }
            drain(); // No clock advances between the start calls above.
            times.push_back((sc_time_stamp() - start).to_seconds() * 1e9);
            bytes.push_back(timing.shared_bandwidth->bytes() - byte_start);
            requests.push_back(timing.shared_bandwidth->requests() - request_start);
            if (phase == "attention") {
                for (int i = 0; i < 4; ++i)
                    attention_macs.push_back(cores[i]->array_unit->macOperations() - before[i]);
                const uint64_t expected_macs = uint64_t(width) * tokens * (tokens + 1);
                if (std::accumulate(attention_macs.begin(), attention_macs.end(), uint64_t{0}) != expected_macs)
                    throw std::runtime_error("Total Attention work mismatch");
            }
            if (phase == "qkv") {
                uint64_t reads = 0, weight_bytes = 0;
                for (const auto& c : cores) {
                    reads += c->array_unit->weightReadRequests();
                    weight_bytes += c->array_unit->weightReadBytes();
                }
                qkv_weight_reads = reads - qkv_weight_reads;
                qkv_weight_bytes = weight_bytes - qkv_weight_bytes;
                if (qkv_schedule == "reuse4") {
                    const size_t cols = 3 * width / count;
                    const size_t tile_rows = LLM_SIM_ARRAY::RESIDENT_WEIGHT_BYTES / (cols * sizeof(float));
                    const uint64_t batches = (tokens + 3) / 4;
                    if (tile_rows == 0 || qkv_weight_reads != batches * count * ((width + tile_rows - 1) / tile_rows) ||
                        qkv_weight_bytes != batches * 3 * width * width * sizeof(float))
                        throw std::runtime_error("QKV reuse did not load each weight tile once per batch");
                }
                const auto& expected = reference.reference.at(prefix + "qkv");
                const int span = width / count;
                // Verification only: no model data is written or rearranged on the host.
                const auto full = transfer == "direct" && !direct_heads ? load("state_" + prefix + "qkv.bin") : Values{};
                std::vector<Values> direct_shards;
                if (direct_heads)
                    for (char kind : {'q', 'k', 'v'})
                        for (int head = 0; head < heads; ++head)
                            direct_shards.push_back(load(head_tensor(kind, head)));
                for (int i = 0; i < count; ++i) {
                    Values shard, actual;
                    for (int t = 0; t < tokens; ++t)
                        for (int part = 0; part < 3; ++part)
                            for (int c = 0; c < span; ++c) {
                                shard.push_back(expected.at(t * 3 * width + part * width + i * span + c));
                                const int col = i * span + c;
                                if (direct_heads)
                                    actual.push_back(direct_shards.at(part * heads + col / dim).at(t * dim + col % dim));
                                else if (transfer == "direct") actual.push_back(full.at(t * 3 * width + part * width + col));
                            }
                    if (transfer == "legacy") actual = load(count == 1 ? "state_" + prefix + "qkv.bin" :
                        "qkv_core" + std::to_string(i) + ".bin");
                    shard_error = std::max(shard_error, max_error(actual, shard));
                }
                for (int i = 0; i < 4; ++i) {
                    qkv_macs.push_back(cores[i]->array_unit->macOperations() - before[i]);
                    const uint64_t expected_macs = i < count ? uint64_t(tokens) * width * (3 * width / count) : 0;
                    if (qkv_macs.back() != expected_macs) throw std::runtime_error("Per-core QKV work mismatch");
                }
            }
        }
        double error = shard_error;
        std::map<std::string, int> context_offsets;
        if (direct_heads)
            for (int head = 0; head < heads; ++head)
                for (int token = 0; token < tokens; ++token)
                    context_offsets.emplace(prefix + "h" + std::to_string(head) + "t" + std::to_string(token) + "_context",
                                            token * width + head * dim);
        const auto concat = direct_heads ? load("state_" + prefix + "concat.bin") : Values{};
        for (const auto& [name, expected] : reference.reference) {
            if (direct_heads && name == prefix + "qkv") continue; // Checked per head before RoPE.
            const auto context = context_offsets.find(name);
            if (context == context_offsets.end()) {
                error = std::max(error, max_error(load("state_" + name + ".bin"), expected));
            } else {
                const auto offset = context->second;
                if (offset + dim > concat.size()) throw std::runtime_error("Invalid context tensor size");
                error = std::max(error, max_error(Values(concat.begin() + offset, concat.begin() + offset + dim), expected));
            }
        }
        const bool pass = error <= 1e-5 && shard_error <= 1e-5;
        const double total = std::accumulate(times.begin(), times.end(), 0.0);
        std::ofstream out("qkv_comparison.json");
        out << std::setprecision(17) << "{\"pass\":" << (pass ? "true" : "false")
            << ",\"physical_cores\":4,\"qkv_cores\":" << count << ",\"block\":" << block
            << ",\"qkv_schedule\":\"" << qkv_schedule << "\",\"qkv_weight_reads\":" << qkv_weight_reads
            << ",\"qkv_weight_bytes\":" << qkv_weight_bytes
            << ",\"transfer_mode\":\"" << transfer << "\""
            << ",\"dram_profile\":\"shared-bandwidth-v1\",\"clock_period_ps\":1000"
            << ",\"memory_profile\":\"" << (tiled ? "bounded-transformer-v1" : "compiler-bounded-transformer") << "\""
            << ",\"modeled_ns\":" << total << ",\"max_abs_error\":" << error
            << ",\"shard_max_abs_error\":" << shard_error << ",\"checked_tensors\":" << reference.reference.size()
            << ",\"dram_GB_per_s\":25.6,\"dram_base_cycles\":50,\"dram_queue_wait_cycles\":"
            << timing.shared_bandwidth->queuedCycles();
        if (partition_attention) {
            out << ",\"attention_partition\":\"" << attention_partition << "\",\"heads\":" << heads
                << ",\"attention_cores\":" << (attention_partition == "qkv-only" ? 1 : attention_cores)
                << ",\"a_ns\":" << std::accumulate(times.begin() + 1, times.end() - 1, 0.0)
                << ",\"attention_macs_per_core\":[";
            for (size_t i = 0; i < attention_macs.size(); ++i) out << (i ? "," : "") << attention_macs[i];
            out << ']';
        }
        out << ",\"phases\":[";
        for (size_t i = 0; i < phases.size(); ++i) out << (i ? "," : "") << "{\"name\":\"" << phases[i]
            << "\",\"ns\":" << times[i] << ",\"dram_bytes\":" << bytes[i]
            << ",\"dram_requests\":" << requests[i] << '}';
        out << "],\"qkv_macs_per_core\":[";
        for (int i = 0; i < 4; ++i) out << (i ? "," : "") << qkv_macs[i];
        out << "],\"core_memory\":[";
        for (int i = 0; i < 4; ++i) {
            const auto& a = *cores[i]->array_unit;
            if (tiled && (a.peakWeightBankBytes() > 16384 || a.peakInputScratchBytes() > 4096 || a.peakOutputScratchBytes() > 4096))
                throw std::runtime_error("Transformer exceeded bounded Array capacity");
            out << (i ? "," : "") << "{\"core\":" << i
                << ",\"peak_weight_bank_bytes\":" << a.peakWeightBankBytes()
                << ",\"peak_input_scratch_bytes\":" << a.peakInputScratchBytes()
                << ",\"peak_output_scratch_bytes\":" << a.peakOutputScratchBytes()
                << ",\"weight_read_requests\":" << a.weightReadRequests() << '}';
        }
        out << "]}\n";
        if (!out) throw std::runtime_error("Cannot save QKV report");
        std::cout << "QKV " << count << " core: " << (pass ? "PASS" : "FAIL") << "; full model " << total
                  << " ns; QKV " << times[1] << " ns; gather " << times[2] << " ns; max error " << error << '\n';
        return pass ? 0 : 1;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}

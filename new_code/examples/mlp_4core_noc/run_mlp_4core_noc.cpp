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
#include <string>
#include <vector>

#include "Core/Core.h"
#include "NoC_sim/NoC_sim.h"

static constexpr size_t NUM_CORES = 4;
static_assert(LLM_SIM_NOC::NODE_NUM >= NUM_CORES,
              "The NoC must have a node for each core");


// ============================================================
// Load float32 binary
// ============================================================

static std::vector<float> load(const std::string& path)
{
    std::ifstream stream(path, std::ios::binary | std::ios::ate);

    if (!stream)
        throw std::runtime_error("Cannot open " + path);

    const auto bytes = stream.tellg();

    if (bytes <= 0 || bytes % sizeof(float) != 0)
        throw std::runtime_error("Invalid float32 file: " + path);

    std::vector<float> values(
        static_cast<size_t>(bytes) / sizeof(float)
    );

    stream.seekg(0);

    if (!stream.read(
            reinterpret_cast<char*>(values.data()),
            bytes))
    {
        throw std::runtime_error("Cannot read " + path);
    }

    return values;
}


// ============================================================
// CPU reference
// ============================================================

struct CpuLayer
{
    size_t rows;
    size_t cols;
    bool silu;

    std::vector<float> weight;
    std::vector<float> bias;
    std::vector<float> output;
};


class CpuMlp
{
public:
    std::vector<float> input = load("input.bin");
    std::vector<CpuLayer> layers;

    CpuMlp()
    {
        std::ifstream manifest("cpu_model.txt");

        if (!manifest)
            throw std::runtime_error(
                "Cannot open cpu_model.txt; run generate_4core_noc.py first"
            );

        std::string line;
        size_t dim = input.size();

        while (std::getline(manifest, line))
        {
            if (line.empty())
                continue;

            std::istringstream fields(line);

            size_t rows;
            size_t cols;

            std::string activation;
            std::string weight_path;
            std::string bias_path;
            std::string extra;

            if (!(fields
                    >> rows
                    >> cols
                    >> activation
                    >> weight_path
                    >> bias_path)
                ||
                (fields >> extra)
                ||
                rows != dim
                ||
                cols == 0
                ||
                (activation != "silu"
                 && activation != "none"))
            {
                throw std::runtime_error(
                    "Invalid CPU layer description"
                );
            }

            auto weight = load(weight_path);
            auto bias = load(bias_path);

            if (weight.size() / cols != rows
                ||
                weight.size() % cols
                ||
                bias.size() != cols)
            {
                throw std::runtime_error(
                    "CPU tensor shape mismatch"
                );
            }

            layers.push_back({
                rows,
                cols,
                activation == "silu",
                std::move(weight),
                std::move(bias),
                std::vector<float>(cols)
            });

            dim = cols;
        }

        if (layers.empty())
            throw std::runtime_error(
                "CPU model has no layers"
            );
    }


#if defined(__GNUC__) || defined(__clang__)
    __attribute__((noinline))
#elif defined(_MSC_VER)
    __declspec(noinline)
#endif

    const std::vector<float>& infer()
    {
        const auto* values = &input;

        for (auto& layer : layers)
        {
            std::fill(
                layer.output.begin(),
                layer.output.end(),
                0.0f
            );

            for (size_t row = 0;
                 row < layer.rows;
                 ++row)
            {
                for (size_t col = 0;
                     col < layer.cols;
                     ++col)
                {
                    layer.output[col] +=
                        (*values)[row]
                        *
                        layer.weight[
                            row * layer.cols + col
                        ];
                }
            }

            for (size_t col = 0;
                 col < layer.cols;
                 ++col)
            {
                float value =
                    layer.output[col]
                    +
                    layer.bias[col];

                if (layer.silu)
                {
                    const float exp_value =
                        std::exp(
                            value >= 0
                                ? -value
                                : value
                        );

                    const float sigmoid =
                        value >= 0
                            ? 1.0f /
                              (1.0f + exp_value)
                            : exp_value /
                              (1.0f + exp_value);

                    value *= sigmoid;
                }

                layer.output[col] = value;
            }

            values = &layer.output;
        }

        return *values;
    }
};


// ============================================================
// CPU timing
// ============================================================

struct CpuTiming
{
    double ns;
    size_t repetitions;
    size_t warmup;
};


static CpuTiming benchmark(
    CpuMlp& cpu,
    size_t macs)
{
    using Clock = std::chrono::steady_clock;

    volatile float sink = 0;

    const size_t safe_macs =
        std::max<size_t>(macs, 1);

    const size_t warmup =
        std::clamp<size_t>(
            1000000 / safe_macs,
            2,
            1000
        );

    for (size_t i = 0; i < warmup; ++i)
        sink = cpu.infer()[0];

    std::vector<double> samples;

    const size_t repetitions =
        std::clamp<size_t>(
            10000000 / safe_macs,
            1,
            100000
        );

    for (int batch = 0; batch < 7; ++batch)
    {
        const auto start = Clock::now();

        for (size_t i = 0;
             i < repetitions;
             ++i)
        {
            sink = cpu.infer()[0];
        }

        const double elapsed =
            std::chrono::duration<double, std::nano>(
                Clock::now() - start
            ).count();

        samples.push_back(
            elapsed / repetitions
        );
    }

    (void)sink;

    std::sort(
        samples.begin(),
        samples.end()
    );

    return {
        samples[samples.size() / 2],
        repetitions,
        warmup
    };
}


// ============================================================
// Output partition
//
// Must match generate_4core_noc.py.
// ============================================================

static std::vector<
    std::pair<size_t, size_t>
> getCoreRanges(size_t cols)
{
    const size_t base =
        cols / NUM_CORES;

    const size_t remainder =
        cols % NUM_CORES;

    std::vector<
        std::pair<size_t, size_t>
    > ranges;

    size_t start = 0;

    for (size_t core = 0;
         core < NUM_CORES;
         ++core)
    {
        const size_t size =
            base
            +
            (core < remainder ? 1 : 0);

        const size_t end =
            start + size;

        ranges.push_back({
            start,
            end
        });

        start = end;
    }

    return ranges;
}


// ============================================================
// Core idle
//
// Check local execution plus Router and packet channels.
// ============================================================

static bool idle(const Core<float>& core)
{
    auto array =
        core.array_busy_ch.read();

    auto vec =
        core.vec_busy_ch.read();

    auto dma =
        core.dma_busy_ch.read();

    auto dram =
        core.dram_busy_ch.read();

    return
        core.dispatchComplete()
        &&
        array
        &&
        vec
        &&
        dma
        &&
        dram
        &&
        !array->isBusy()
        &&
        !vec->isBusy()
        &&
        dma->buf_busy_map.empty()
        &&
        !dram->isBusy()
        &&
        core.mc_array_inst_ch.empty()
        &&
        core.mc_vec_inst_ch.empty()
        &&
        core.mc_dma_inst_ch.empty()
        &&
        core.mc_dram_inst_ch.empty()
        &&
        core.array_inst_ch.empty()
        &&
        core.vec_inst_ch.empty()
        &&
        core.dma_inst_ch.empty()
        &&
        core.dram_inst_ch.empty()
        &&
        core.array_dram_req_ch.empty()
        &&
        core.array_dram_req_fifo.num_available() == 0
        &&
        core.dram_to_dma_fifo.num_available() == 0
        &&
        core.dma_to_dram_fifo.num_available() == 0
        &&
        core.dram_to_array_fifo.num_available() == 0
        && core.array_to_dram_fifo.num_available() == 0
        && core.noc_busy_ch.read()
        && !core.noc_busy_ch.read()->isBusy()
        && core.mc_noc_inst_ch.empty()
        && core.noc_inst_ch.empty()
        && core.dma_to_router_fifo.num_available() == 0
        && core.router_to_dma_fifo.num_available() == 0
        && core.packet_out_fifo.num_available() == 0
        && core.packet_in_fifo.empty();
}


// ============================================================
// Wait until all ACTIVE cores are fully idle
// ============================================================

static void waitForActiveCores(
    const std::vector<Core<float>*>& cores,
    const std::vector<bool>& active,
    size_t max_cycles,
    size_t layer_number,
    const NoCSim<float>& noc)
{
    int quiet_cycles = 0;

    for (size_t cycle = 0;
         cycle < max_cycles
         && quiet_cycles < 5;
         ++cycle)
    {
        sc_start(1, SC_NS);

        bool all_idle = noc.idle();

        for (size_t core = 0;
             core < NUM_CORES;
             ++core)
        {
            if (!active[core])
                continue;

            if (!idle(*cores[core]))
            {
                all_idle = false;
                break;
            }
        }

        quiet_cycles =
            all_idle
                ? quiet_cycles + 1
                : 0;
    }

    if (quiet_cycles < 5)
    {
        throw std::runtime_error(
            "Layer "
            +
            std::to_string(layer_number)
            +
            " timed out after "
            +
            std::to_string(max_cycles)
            +
            " cycles"
        );
    }
}


#include "PlannedExecution.h"

// ============================================================
// Remove old outputs
// ============================================================

static void removeOldOutputs(
    size_t number_of_layers)
{
    std::error_code ec;

    for (size_t layer = 1;
         layer <= number_of_layers;
         ++layer)
    {
        for (size_t core = 0;
             core < NUM_CORES;
             ++core)
        {
            std::filesystem::remove(
                "layer"
                +
                std::to_string(layer)
                +
                "_core"
                +
                std::to_string(core)
                +
                "_output.bin",
                ec
            );

            ec.clear();
        }

        std::filesystem::remove(
            "merged_layer"
            +
            std::to_string(layer)
            +
            ".bin",
            ec
        );

        ec.clear();
    }

    std::filesystem::remove(
        "output_4core.bin",
        ec
    );
}


// ============================================================
// Main
// ============================================================

int sc_main(int argc, char* argv[])
{
    try
    {
        // ----------------------------------------------------
        // Select model directory
        // ----------------------------------------------------

        const auto folder =
            std::filesystem::absolute(
                argc > 1
                    ? argv[1]
                    : MLP_EXAMPLE_DIR
            );

        std::filesystem::current_path(
            folder
        );
        std::filesystem::remove("comparison_4core.json");


        // ----------------------------------------------------
        // Reference + CPU model
        // ----------------------------------------------------

        const auto expected =
            load("expected.bin");

        CpuMlp cpu;

        const auto cpu_result =
            cpu.infer();

        const size_t number_of_layers =
            cpu.layers.size();

        const auto execution_plan = loadExecutionPlan(cpu.layers);
        const bool planned = execution_plan.enabled;

        size_t macs = 0;
        size_t parameters = 0;

        std::ostringstream dimensions;

        dimensions << cpu.input.size();

        for (const auto& layer : cpu.layers)
        {
            macs += layer.weight.size();

            parameters +=
                layer.weight.size()
                +
                layer.bias.size();

            dimensions
                << " -> "
                << layer.cols;
        }

        const auto cpu_timing =
            benchmark(cpu, macs);


        std::cout
            << "\n========================================\n"
            << (planned ? "4-Core MLP Simulator (Compiled Partition Plan)\n"
                        : "4-Core MLP Simulator (NoC Gather + Broadcast)\n")
            << "Model: "
            << dimensions.str()
            << "\nLayers: "
            << number_of_layers
            << "\n========================================\n";


        // ----------------------------------------------------
        // Remove stale output files
        // ----------------------------------------------------




        // ====================================================
        // Determine Layer 1 active cores
        // ====================================================

        std::vector<std::string> first_instruction(NUM_CORES, "plan_idle.txt");

        if (!planned) {
        const auto first_ranges =
            getCoreRanges(
                cpu.layers[0].cols
            );

        std::vector<bool>
            first_active(
                NUM_CORES,
                false
            );

        for (size_t core = 0;
             core < NUM_CORES;
             ++core)
        {
            first_active[core] =
                first_ranges[core].second
                >
                first_ranges[core].first;
        }


        // ----------------------------------------------------
        // Layer 1 instruction paths
        //
        // A Core needs an initial instruction file.
        // ----------------------------------------------------

        for (size_t core = 0;
             core < NUM_CORES;
             ++core)
        {
            if (first_active[core])
            {
                first_instruction[core] =
                    "layer1_core"
                    +
                    std::to_string(core)
                    +
                    ".txt";
            }
            else
            {
                // An empty program lets an unused physical core remain idle.
                const std::string filename = "legacy_idle.txt";
                std::ofstream idle_program(filename);
                idle_program << "# Idle physical core\n";
                if (!idle_program) throw std::runtime_error("Cannot write idle program");
                first_instruction[core] = filename;
            }
        }
        }


        // ====================================================
        // Create exactly FOUR physical cores
        //
        // These are reused for every layer.
        // ====================================================

        sc_clock clk(
            "clk",
            1,
            SC_NS
        );

        Core<float> core0(
            "core0",
            first_instruction[0],
            0, true
        );

        Core<float> core1(
            "core1",
            first_instruction[1],
            1, true
        );

        Core<float> core2(
            "core2",
            first_instruction[2],
            2, true
        );

        Core<float> core3(
            "core3",
            first_instruction[3],
            3, true
        );

        core0.clk(clk);
        core1.clk(clk);
        core2.clk(clk);
        core3.clk(clk);


        std::vector<Core<float>*> cores = {
            &core0,
            &core1,
            &core2,
            &core3
        };

        // Core i uses mesh node i, matching its Router ID above.
        // On the existing 8x8 mesh these are four nodes in the first row.
        // Unused nodes still need channels for SystemC port elaboration;
        // no traffic is injected into those nodes.
        using PacketPtr = LLM_SIM_NOC::PacketPtr_t<float>;
        constexpr size_t unused_nodes = LLM_SIM_NOC::NODE_NUM - NUM_CORES;
        sc_vector<sc_fifo<PacketPtr>> unused_packet_inputs(
            "unused_packet_inputs", unused_nodes);
        sc_vector<fifo<PacketPtr>> unused_packet_outputs(
            "unused_packet_outputs", unused_nodes);

        NoCSim<float> noc("noc");
        noc.clk(clk);

        for (size_t node = 0; node < LLM_SIM_NOC::NODE_NUM; ++node) {
            if (node < NUM_CORES) {
                // Router -> sc_fifo -> NoCSim -> custom fifo -> Router.
                noc.in_ports[node](cores[node]->packet_out_fifo);
                noc.out_fifos[node](cores[node]->packet_in_fifo);
            } else {
                noc.in_ports[node](unused_packet_inputs[node - NUM_CORES]);
                noc.out_fifos[node](unused_packet_outputs[node - NUM_CORES]);
            }
        }

        std::cout
            << "NoC connected: Core 0..3 -> mesh nodes 0..3; "
            << LLM_SIM_NOC::NODE_NUM << " nodes, shared 1 ns clock.\n"
            << (planned ? "Compiled phase schedule enabled.\n"
                        : "Sequential NoC Gather and unicast Broadcast enabled.\n");

        // Check all phase files before starting simulation or removing outputs.
        // Filenames follow the generator contract documented in gather_plan.json.
        if (!planned) for (size_t layer = 1; layer <= number_of_layers; ++layer) {
            const auto ranges = getCoreRanges(cpu.layers[layer - 1].cols);
            const std::string prefix = "layer" + std::to_string(layer);
            std::vector<std::string> files = {
                prefix + "_gather_local_core0.txt"
            };
            for (size_t core = 0; core < NUM_CORES; ++core) {
                if (ranges[core].first == ranges[core].second) continue;
                files.push_back(prefix + "_core" + std::to_string(core) + ".txt");
                if (core == 0) continue;
                const auto stem = prefix + "_gather_from_core" + std::to_string(core);
                files.push_back(stem + "_send.txt");
                files.push_back(stem + "_recv.txt");
            }
            if (layer == number_of_layers) {
                files.push_back(prefix + "_gather_export_core0.txt");
            } else {
                files.push_back(prefix + "_broadcast_local_core0.txt");
                const auto next_ranges = getCoreRanges(cpu.layers[layer].cols);
                for (size_t dst = 1; dst < NUM_CORES; ++dst) {
                    if (next_ranges[dst].first == next_ranges[dst].second) continue;
                    const auto stem = prefix + "_broadcast_to_core" + std::to_string(dst);
                    files.push_back(stem + "_send.txt");
                    files.push_back(stem + "_recv.txt");
                }
            }
            for (const auto& file : files) {
                if (!std::ifstream(file))
                    throw std::runtime_error("Missing instruction file " + file +
                        "; run generate_4core_noc.py --output <model-directory>");
            }
        }
        removeOldOutputs(number_of_layers);

        // ----------------------------------------------------
        // Timing
        // ----------------------------------------------------

        const auto host_start =
            std::chrono::steady_clock::now();

        const sc_time simulation_start =
            sc_time_stamp();

        std::vector<double>
            layer_times_ns;
        std::vector<double> gather_times_ns;
        std::vector<double> export_times_ns;
        std::vector<double> broadcast_times_ns;
        std::vector<PhaseTiming> phase_timings;


        // ====================================================
        // Execute every layer
        // ====================================================

        if (planned) {
            phase_timings = executePlan(execution_plan, cores, noc, layer_times_ns,
                gather_times_ns, broadcast_times_ns, export_times_ns);
        } else {
        for (size_t layer_index = 0;
             layer_index < number_of_layers;
             ++layer_index)
        {
            const size_t layer_number =
                layer_index + 1;

            const auto& layer =
                cpu.layers[layer_index];

            const auto ranges =
                getCoreRanges(
                    layer.cols
                );

            std::vector<bool>
                active(
                    NUM_CORES,
                    false
                );

            size_t active_count = 0;

            for (size_t core = 0;
                 core < NUM_CORES;
                 ++core)
            {
                active[core] =
                    ranges[core].second
                    >
                    ranges[core].first;

                if (active[core])
                    ++active_count;
            }


            std::cout
                << "\n----------------------------------------\n"
                << "Layer "
                << layer_number
                << ": "
                << layer.rows
                << " -> "
                << layer.cols
                << "\n";


            for (size_t core = 0;
                 core < NUM_CORES;
                 ++core)
            {
                if (active[core])
                {
                    std::cout
                        << "  Core "
                        << core
                        << ": output["
                        << ranges[core].first
                        << ":"
                        << ranges[core].second
                        << "]\n";
                }
                else
                {
                    std::cout
                        << "  Core "
                        << core
                        << ": idle\n";
                }
            }


            // =================================================
            // Layer 2+:
            // reload instructions into the SAME physical cores
            // =================================================

            if (layer_number > 1)
            {
                for (size_t core = 0;
                     core < NUM_CORES;
                     ++core)
                {
                    if (!active[core])
                        continue;

                    const std::string
                        instruction_file =
                            "layer"
                            +
                            std::to_string(
                                layer_number
                            )
                            +
                            "_core"
                            +
                            std::to_string(core)
                            +
                            ".txt";

                    cores[core]->
                        loadInstructions(
                            instruction_file
                        );
                }


                // Start all active cores only after every
                // instruction path has been loaded.
                for (size_t core = 0;
                     core < NUM_CORES;
                     ++core)
                {
                    if (active[core])
                    {
                        cores[core]->
                            startExecution();
                    }
                }
            }


            // -------------------------------------------------
            // Layer 1 starts automatically from constructor.
            // Layer 2+ were started immediately above.
            // -------------------------------------------------

            const sc_time layer_start =
                sc_time_stamp();


            // Estimate timeout from this layer's work.
            const size_t layer_macs =
                layer.rows
                *
                layer.cols;

            const size_t max_cycles =
                10000
                +
                2
                *
                layer_macs
                /
                LLM_SIM_DRAM::
                    DRAM_BUS_BANDWIDTH;


            waitForActiveCores(
                cores,
                active,
                max_cycles,
                layer_number,
                noc
            );


            const sc_time gather_start = sc_time_stamp();
            // Load every participant before starting either endpoint. A receiver
            // may wait for data; waiting for it before starting its sender deadlocks.
            auto run_phase = [&](const std::vector<std::pair<size_t, std::string>>& files) {
                std::vector<bool> participating(NUM_CORES, false);
                for (const auto& [core, file] : files) {
                    cores[core]->loadInstructions(file);
                    participating[core] = true;
                }
                for (const auto& [core, file] : files)
                    cores[core]->startExecution();
                try {
                    waitForActiveCores(cores, participating,
                        10000 + 64 * layer.cols, layer_number, noc);
                } catch (const std::exception& error) {
                    throw std::runtime_error(files.front().second + ": " + error.what());
                }
            };

            const std::string prefix = "layer" + std::to_string(layer_number);
            run_phase({{0, prefix + "_gather_local_core0.txt"}});
            for (size_t source = 1; source < NUM_CORES; ++source) {
                if (!active[source]) continue;
                const auto stem = prefix + "_gather_from_core" + std::to_string(source);
                run_phase({{0, stem + "_recv.txt"}, {source, stem + "_send.txt"}});
            }
            const sc_time gather_end = sc_time_stamp();

            if (layer_number < number_of_layers) {
                run_phase({{0, prefix + "_broadcast_local_core0.txt"}});
                const auto next_ranges = getCoreRanges(cpu.layers[layer_number].cols);
                for (size_t dst = 1; dst < NUM_CORES; ++dst) {
                    if (next_ranges[dst].first == next_ranges[dst].second) continue;
                    const auto stem = prefix + "_broadcast_to_core" + std::to_string(dst);
                    run_phase({{0, stem + "_send.txt"}, {dst, stem + "_recv.txt"}});
                }
            } else {
                // Only the final result leaves the accelerator through DRAM.
                run_phase({{0, prefix + "_gather_export_core0.txt"}});
            }
            const sc_time layer_end = sc_time_stamp();
            const auto ns = [](sc_time elapsed) { return elapsed.to_seconds() * 1e9; };
            layer_times_ns.push_back(ns(layer_end - layer_start));
            gather_times_ns.push_back(ns(gather_end - gather_start));
            broadcast_times_ns.push_back(layer_number < number_of_layers ? ns(layer_end - gather_end) : 0);
            export_times_ns.push_back(layer_number == number_of_layers ? ns(layer_end - gather_end) : 0);
            std::cout << "Layer " << layer_number
                      << " complete: " << layer_times_ns.back() << " ns; Gather: "
                      << gather_times_ns.back() << " ns; Broadcast: "
                      << broadcast_times_ns.back() << " ns; DRAM export: "
                      << export_times_ns.back() << " ns\n";

        }
        }


        // ====================================================
        // Total timing
        // ====================================================

        const sc_time simulation_end =
            sc_time_stamp();

        const double modeled_ns =
            (
                simulation_end
                -
                simulation_start
            ).to_seconds()
            *
            1e9;


        const double simulator_host_ns =
            std::chrono::duration<
                double,
                std::nano
            >(
                std::chrono::
                    steady_clock::now()
                -
                host_start
            ).count();


        // ====================================================
        // Compare final result
        // ====================================================

        const auto actual =
            load("output_4core.bin");


        bool pass =
            actual.size()
                == expected.size()
            &&
            cpu_result.size()
                == expected.size();


        double simulator_max_error = 0.0;
        double cpu_max_error = 0.0;


        std::cout
            << "\n========================================\n"
            << "Final Output Comparison\n"
            << "========================================\n";


        std::cout
            << std::fixed
            << std::setprecision(7);


        const size_t compare_count =
            std::max(
                actual.size(),
                expected.size()
            );


        for (size_t i = 0;
             i < compare_count;
             ++i)
        {
            const float reference =
                i < expected.size()
                    ? expected[i]
                    : std::numeric_limits<
                          float
                      >::quiet_NaN();


            const float got =
                i < actual.size()
                    ? actual[i]
                    : std::numeric_limits<
                          float
                      >::quiet_NaN();


            const float cpu_got =
                i < cpu_result.size()
                    ? cpu_result[i]
                    : std::numeric_limits<
                          float
                      >::quiet_NaN();


            const float simulator_error =
                std::abs(
                    got - reference
                );


            const float cpu_error =
                std::abs(
                    cpu_got - reference
                );


            if (
                !std::isfinite(got)
                ||
                simulator_error > 1e-5f
            )
            {
                pass = false;
            }


            if (
                !std::isfinite(cpu_got)
                ||
                cpu_error > 1e-5f
            )
            {
                pass = false;
            }


            simulator_max_error =
                std::max(
                    simulator_max_error,
                    static_cast<double>(
                        simulator_error
                    )
                );


            cpu_max_error =
                std::max(
                    cpu_max_error,
                    static_cast<double>(
                        cpu_error
                    )
                );


            std::cout
                << "output["
                << i
                << "]: 4-core="
                << got
                << " CPU="
                << cpu_got
                << " reference="
                << reference
                << " error="
                << simulator_error
                << '\n';
        }


        // ====================================================
        // Report
        // ====================================================

        std::ostringstream report;
        report << "Array memory per core: " << LLM_SIM_ARRAY::RESIDENT_WEIGHT_BYTES
               << " B weight bank, " << LLM_SIM_ARRAY::MLP_INPUT_SCRATCH_BYTES
               << " B input scratch, " << LLM_SIM_ARRAY::MLP_OUTPUT_SCRATCH_BYTES
               << " B output scratch; oversized weights use row tiles.\n"
               << "DRAM timing remains legacy and independent per core.\n";

        report
            << std::fixed
            << std::setprecision(2)

            << "Model: "
            << dimensions.str()
            << '\n'

            << "Layers: "
            << number_of_layers
            << '\n'

            << "Physical cores: 4\n"

            << "Parameters: "
            << parameters
            << "; dense MACs per inference: "
            << macs
            << '\n'

            << "CPU baseline: single-thread C++ "
               "float32, resident weights, batch size 1\n"

            << "CPU median batch-average inference time: "
            << cpu_timing.ns
            << " ns\n";


        for (size_t i = 0;
             i < layer_times_ns.size();
             ++i)
        {
            double reduction_ns = 0;
            if (planned) {
                report << "Layer " << i + 1 << " strategy: " << execution_plan.strategies[i] << '\n';
                for (const auto& timing : phase_timings)
                    if (timing.layer == i + 1 && timing.kind == "reduction") reduction_ns += timing.ns;
            }
            report
                << "Layer "
                << i + 1
                << " modeled time: "
                << layer_times_ns[i]
                << " ns (Gather " << gather_times_ns[i]
                << (planned ? " ns, Reshard " : " ns, Broadcast ") << broadcast_times_ns[i]
                << " ns, DRAM export " << export_times_ns[i] << " ns";
            if (planned) report << ", Reduction " << reduction_ns << " ns";
            report << ")\n";
        }


        report
            << "4-core modeled time: "
            << modeled_ns
            << " ns\n"

            << "Simulator host wall time: "
            << simulator_host_ns / 1e6
            << " ms\n"

            << "CPU and simulator outputs: "
            << (
                pass
                    ? "PASS"
                    : "FAIL"
            )
            << " (absolute tolerance 1e-5)\n"

            << (planned ? "Execution: partition_plan.json lowered to execution_plan.txt; static phases use existing instructions.\n"
                          "Each MainCtrl loads its local plan once and dispatches the next phase on a cluster barrier.\n"
                          "Input shards are reduced before bias and activation; compatible output/input shards stay local.\n"
                        : "Merge: sequential NoC Gather into Core 0 DMA K_BUFFER.\n"
                          "Next-layer handoff: sequential unicast Broadcast through NoC.\n")
            << "Gather/Broadcast times include DMA, Router, NoC and completion polling; "
               "these are not isolated network latencies. Existing NoC service parameters "
               "are preserved and not physically calibrated.\n"

            << "No hardware speedup is established: "
               "Array/DRAM use placeholder latencies.\n";


        std::cout
            << "\n========================================\n"
            << (pass
                    ? "4-Core MLP PASS\n"
                    : "4-Core MLP FAIL\n")
            << "========================================\n\n"
            << report.str();


        // ====================================================
        // comparison_4core.txt
        // ====================================================

        std::ofstream comparison(
            "comparison_4core.txt"
        );

        comparison
            << report.str();

        if (!comparison)
        {
            throw std::runtime_error(
                "Cannot write comparison_4core.txt"
            );
        }


        // ====================================================
        // comparison_4core.json
        // ====================================================

        std::ofstream metrics(
            "comparison_4core.json"
        );

        metrics << std::setprecision(17) << "{\n";
        writePlanMetrics(metrics, execution_plan, phase_timings);
        metrics << "  \"memory_profile\": \"bounded-array-v2\",\n"
                << "  \"weight_bank_bytes_per_core\": " << LLM_SIM_ARRAY::RESIDENT_WEIGHT_BYTES << ",\n"
                << "  \"input_scratch_bytes_per_core\": " << LLM_SIM_ARRAY::MLP_INPUT_SCRATCH_BYTES << ",\n"
                << "  \"output_scratch_bytes_per_core\": " << LLM_SIM_ARRAY::MLP_OUTPUT_SCRATCH_BYTES << ",\n"
                << "  \"dram_profile\": \"legacy-independent-per-core\",\n"
                << "  \"core_memory\": [";
        for (size_t index = 0; index < cores.size(); ++index) {
            if (index) metrics << ',';
            const auto* array = cores[index]->array_unit;
            metrics << "{\"core\":" << index
                    << ",\"peak_weight_bank_bytes\":" << array->peakWeightBankBytes()
                    << ",\"peak_input_scratch_bytes\":" << array->peakInputScratchBytes()
                    << ",\"peak_output_scratch_bytes\":" << array->peakOutputScratchBytes()
                    << ",\"weight_read_requests\":" << array->weightReadRequests()
                    << ",\"weight_read_bytes\":" << array->weightReadBytes()
                    << ",\"weight_bank_fill_cycles\":" << array->weightBankFillCycles() << '}';
        }
        metrics << "],\n";
        metrics
            << std::setprecision(17)

            << "  \"dimensions\": \""
            << dimensions.str()
            << "\",\n"

            << "  \"layers\": "
            << number_of_layers
            << ",\n"

            << "  \"physical_cores\": 4,\n"

            << "  \"parameters\": "
            << parameters
            << ",\n"

            << "  \"macs\": "
            << macs
            << ",\n"

            << "  \"cpu_ns\": "
            << cpu_timing.ns
            << ",\n"

            << "  \"modeled_ns\": "
            << modeled_ns
            << ",\n"

            << "  \"simulator_host_ms\": "
            << simulator_host_ns / 1e6
            << ",\n"

            << "  \"simulator_max_abs_error\": "
            << simulator_max_error
            << ",\n"

            << "  \"cpu_max_abs_error\": "
            << cpu_max_error
            << ",\n"

            << "  \"merge_mode\": \""
            << (planned ? "compiled_partition_plan" : "noc_gather_unicast_broadcast")
            << "\",\n"

            << "  \"pass\": "
            << (
                pass
                    ? "true"
                    : "false"
            )

            << "\n}\n";


        if (!metrics)
        {
            throw std::runtime_error(
                "Cannot write comparison_4core.json"
            );
        }


        return pass ? 0 : 1;
    }

    catch (const std::exception& error)
    {
        std::cerr
            << "4-Core MLP ERROR: "
            << error.what()
            << '\n';

        return 1;
    }
}

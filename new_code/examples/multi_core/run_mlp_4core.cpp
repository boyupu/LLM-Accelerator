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

static constexpr size_t NUM_CORES = 4;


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
// Save float32 binary
// ============================================================

static void save(
    const std::string& path,
    const std::vector<float>& values)
{
    std::ofstream stream(
        path,
        std::ios::binary | std::ios::trunc
    );

    if (!stream)
        throw std::runtime_error("Cannot create " + path);

    stream.write(
        reinterpret_cast<const char*>(values.data()),
        values.size() * sizeof(float)
    );

    if (!stream)
        throw std::runtime_error("Cannot write " + path);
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
                "Cannot open cpu_model.txt; run generate_4core.py first"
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
// Must match generate_4core.py.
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
// Keep the same full-idle definition as original run_mlp.cpp.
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
        core.dram_to_array_fifo.num_available() == 0;
}


// ============================================================
// Wait until all ACTIVE cores are fully idle
// ============================================================

static void waitForActiveCores(
    const std::vector<Core<float>*>& cores,
    const std::vector<bool>& active,
    size_t max_cycles,
    size_t layer_number)
{
    int quiet_cycles = 0;

    for (size_t cycle = 0;
         cycle < max_cycles
         && quiet_cycles < 5;
         ++cycle)
    {
        sc_start(1, SC_NS);

        bool all_idle = true;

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
            << "Generic 4-Core MLP Simulator\n"
            << "Model: "
            << dimensions.str()
            << "\nLayers: "
            << number_of_layers
            << "\n========================================\n";


        // ----------------------------------------------------
        // Remove stale output files
        // ----------------------------------------------------

        removeOldOutputs(
            number_of_layers
        );


        // ====================================================
        // Determine Layer 1 active cores
        // ====================================================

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

        std::vector<std::string>
            first_instruction(
                NUM_CORES
            );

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
                /*
                 * This case only occurs when the first layer
                 * has fewer than four outputs.
                 *
                 * We still need a valid initial program for
                 * every physical Core.
                 *
                 * For our current target models such as
                 * 4->8->2 and
                 * 1024->512->256->128->20,
                 * all four cores are active in Layer 1.
                 */
                throw std::runtime_error(
                    "Generic runner currently requires "
                    "at least 4 outputs in the first layer"
                );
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
            0
        );

        Core<float> core1(
            "core1",
            first_instruction[1],
            1
        );

        Core<float> core2(
            "core2",
            first_instruction[2],
            2
        );

        Core<float> core3(
            "core3",
            first_instruction[3],
            3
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


        // ----------------------------------------------------
        // Timing
        // ----------------------------------------------------

        const auto host_start =
            std::chrono::steady_clock::now();

        const sc_time simulation_start =
            sc_time_stamp();

        std::vector<double>
            layer_times_ns;


        // ====================================================
        // Execute every layer
        // ====================================================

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
                layer_number
            );


            const sc_time layer_end =
                sc_time_stamp();

            const double layer_ns =
                (
                    layer_end
                    -
                    layer_start
                ).to_seconds()
                *
                1e9;

            layer_times_ns.push_back(
                layer_ns
            );


            std::cout
                << "Layer "
                << layer_number
                << " complete: "
                << layer_ns
                << " ns\n";


            // =================================================
            // Merge this layer's partial outputs
            // =================================================

            std::vector<float>
                merged;

            merged.reserve(
                layer.cols
            );


            for (size_t core = 0;
                 core < NUM_CORES;
                 ++core)
            {
                if (!active[core])
                    continue;

                const std::string
                    output_file =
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
                        "_output.bin";


                const auto part =
                    load(output_file);


                const size_t expected_size =
                    ranges[core].second
                    -
                    ranges[core].first;


                if (part.size()
                    != expected_size)
                {
                    throw std::runtime_error(
                        output_file
                        +
                        " contains "
                        +
                        std::to_string(
                            part.size()
                        )
                        +
                        " floats; expected "
                        +
                        std::to_string(
                            expected_size
                        )
                    );
                }


                merged.insert(
                    merged.end(),
                    part.begin(),
                    part.end()
                );
            }


            if (merged.size()
                != layer.cols)
            {
                throw std::runtime_error(
                    "Layer "
                    +
                    std::to_string(
                        layer_number
                    )
                    +
                    " merged output size mismatch"
                );
            }


            // -------------------------------------------------
            // Intermediate layer:
            //
            // merged_layerN.bin becomes input to Layer N+1.
            // -------------------------------------------------

            if (layer_number
                < number_of_layers)
            {
                const std::string
                    merged_file =
                        "merged_layer"
                        +
                        std::to_string(
                            layer_number
                        )
                        +
                        ".bin";

                save(
                    merged_file,
                    merged
                );

                std::cout
                    << "Merged output -> "
                    << merged_file
                    << '\n';
            }

            // -------------------------------------------------
            // Final layer
            // -------------------------------------------------

            else
            {
                save(
                    "output_4core.bin",
                    merged
                );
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
            report
                << "Layer "
                << i + 1
                << " modeled time: "
                << layer_times_ns[i]
                << " ns\n";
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

            << "Intermediate layer merge is currently "
               "performed by the host runner and has "
               "zero modeled NoC latency.\n"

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

        metrics
            << std::setprecision(17)

            << "{\n"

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

            << "  \"merge_mode\": "
               "\"host_file_merge\",\n"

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


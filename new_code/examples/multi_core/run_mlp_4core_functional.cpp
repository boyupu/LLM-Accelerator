
//---------------------------------------------------------------------------
// functional 4-Core MLP Test
//---------------------------------------------------------------------------

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

constexpr int NUM_CORES = 4;
constexpr float TOLERANCE = 1e-5f;


// ============================================================
// Load float32 binary file
// ============================================================
std::vector<float> load_binary(const fs::path& path)
{
    std::ifstream file(path, std::ios::binary);

    if (!file.is_open()) {
        throw std::runtime_error(
            "Cannot open file: " + path.string()
        );
    }

    file.seekg(0, std::ios::end);
    std::streamsize bytes = file.tellg();
    file.seekg(0, std::ios::beg);

    if (bytes < 0 || bytes % sizeof(float) != 0) {
        throw std::runtime_error(
            "Invalid float32 binary file: " + path.string()
        );
    }

    std::vector<float> data(
        static_cast<size_t>(bytes) / sizeof(float)
    );

    if (!data.empty()) {
        file.read(
            reinterpret_cast<char*>(data.data()),
            bytes
        );
    }

    if (!file) {
        throw std::runtime_error(
            "Failed to read file: " + path.string()
        );
    }

    return data;
}


// ============================================================
// SiLU activation
//
// SiLU(x) = x / (1 + exp(-x))
// ============================================================
float silu(float x)
{
    return x / (1.0f + std::exp(-x));
}


// ============================================================
// Functional Core
//
// This function represents the mathematical work of ONE core.
//
// input  : [input_size]
// weight : [input_size x output_size]
// bias   : [output_size]
//
// output = input * weight + bias
//
// If use_silu == true:
//
// output = SiLU(input * weight + bias)
//
// NOTE:
// This is NOT a SystemC hardware core.
// It only verifies the mathematical result.
// ============================================================
std::vector<float> functional_core(
    const std::vector<float>& input,
    const std::vector<float>& weight,
    const std::vector<float>& bias,
    size_t input_size,
    size_t output_size,
    bool use_silu)
{
    if (input.size() != input_size) {
        throw std::runtime_error(
            "functional_core: input size mismatch"
        );
    }

    if (weight.size() != input_size * output_size) {
        throw std::runtime_error(
            "functional_core: weight size mismatch"
        );
    }

    if (bias.size() != output_size) {
        throw std::runtime_error(
            "functional_core: bias size mismatch"
        );
    }

    std::vector<float> output(output_size, 0.0f);

    // Matrix multiplication:
    //
    // output[j] =
    //     sum(input[i] * weight[i][j]) + bias[j]
    //
    // Weight layout is row-major:
    //
    // weight[i * output_size + j]
    //
    for (size_t j = 0; j < output_size; ++j) {

        float sum = bias[j];

        for (size_t i = 0; i < input_size; ++i) {

            sum += input[i] *
                   weight[i * output_size + j];
        }

        if (use_silu) {
            sum = silu(sum);
        }

        output[j] = sum;
    }

    return output;
}


// ============================================================
// Append src to dst
//
// Example:
//
// dst = [a0, a1]
// src = [a2, a3]
//
// result:
//
// dst = [a0, a1, a2, a3]
// ============================================================
void concatenate(
    std::vector<float>& dst,
    const std::vector<float>& src)
{
    dst.insert(dst.end(), src.begin(), src.end());
}


// ============================================================
// Print vector
// ============================================================
void print_vector(
    const std::string& name,
    const std::vector<float>& values)
{
    std::cout << name << " = [";

    for (size_t i = 0; i < values.size(); ++i) {

        std::cout
            << std::fixed
            << std::setprecision(8)
            << values[i];

        if (i + 1 < values.size()) {
            std::cout << ", ";
        }
    }

    std::cout << "]\n";
}


// ============================================================
// Main
// ============================================================
int main(int argc, char** argv)
{
    try {

        // ----------------------------------------------------
        // Model directory
        //
        // Usage:
        //
        // ./run_mlp_4core
        //
        // or
        //
        // ./run_mlp_4core examples/multi_core
        // ----------------------------------------------------

        fs::path folder;

        if (argc >= 2) {
            folder = fs::absolute(argv[1]);
        }
        else {
            folder = fs::current_path() /
                     "examples" /
                     "multi_core";
        }

        std::cout
            << "========================================\n"
            << " Functional 4-Core MLP Test\n"
            << "========================================\n\n";

        std::cout
            << "Model folder: "
            << folder
            << "\n\n";


        // ====================================================
        // Load input
        // ====================================================

        std::vector<float> input =
            load_binary(folder / "input.bin");

        std::cout
            << "Input size: "
            << input.size()
            << "\n";

        print_vector("Input", input);

        std::cout << "\n";


        // ====================================================
        // Layer 1
        //
        // 4 -> 8
        //
        // Core 0 : output [0:2]
        // Core 1 : output [2:4]
        // Core 2 : output [4:6]
        // Core 3 : output [6:8]
        //
        // Each core:
        //
        // input = 4
        // output = 2
        //
        // SiLU is enabled.
        // ====================================================

        std::cout
            << "----------------------------------------\n"
            << " Layer 1: 4 -> 8\n"
            << "----------------------------------------\n";

        const size_t layer1_input_size = 4;
        const size_t layer1_output_per_core = 2;

        std::vector<float> layer1_merged;


        for (int core = 0; core < NUM_CORES; ++core) {

            std::string weight_name =
                "weight1_core" +
                std::to_string(core) +
                ".bin";

            std::string bias_name =
                "bias1_core" +
                std::to_string(core) +
                ".bin";


            std::vector<float> weight =
                load_binary(folder / weight_name);

            std::vector<float> bias =
                load_binary(folder / bias_name);


            std::cout
                << "\nCore "
                << core
                << ":\n";

            std::cout
                << "  Weight: "
                << layer1_input_size
                << " x "
                << layer1_output_per_core
                << "\n";

            std::cout
                << "  Bias: "
                << bias.size()
                << "\n";


            std::vector<float> core_output =
                functional_core(
                    input,
                    weight,
                    bias,
                    layer1_input_size,
                    layer1_output_per_core,
                    true       // Layer 1 uses SiLU
                );


            print_vector(
                "  Output",
                core_output
            );


            // Merge:
            //
            // Core0 output
            // + Core1 output
            // + Core2 output
            // + Core3 output
            //
            concatenate(
                layer1_merged,
                core_output
            );
        }


        // Layer 1 merged output should contain 8 values

        if (layer1_merged.size() != 8) {
            throw std::runtime_error(
                "Layer 1 merge failed: expected 8 values"
            );
        }


        std::cout
            << "\nLayer 1 Merge:\n";

        print_vector(
            "Merged Layer 1",
            layer1_merged
        );

        std::cout
            << "Merged size: "
            << layer1_merged.size()
            << "\n\n";


        // ====================================================
        // Layer 2
        //
        // 8 -> 2
        //
        // Core 0 : output [0]
        // Core 1 : output [1]
        // Core 2 : idle
        // Core 3 : idle
        //
        // No SiLU on final layer.
        // ====================================================

        std::cout
            << "----------------------------------------\n"
            << " Layer 2: 8 -> 2\n"
            << "----------------------------------------\n";


        const size_t layer2_input_size = 8;
        const size_t layer2_output_per_active_core = 1;

        std::vector<float> final_output;


        // Only Core 0 and Core 1 have work
        for (int core = 0; core < 2; ++core) {

            std::string weight_name =
                "weight2_core" +
                std::to_string(core) +
                ".bin";

            std::string bias_name =
                "bias2_core" +
                std::to_string(core) +
                ".bin";


            std::vector<float> weight =
                load_binary(folder / weight_name);

            std::vector<float> bias =
                load_binary(folder / bias_name);


            std::cout
                << "\nCore "
                << core
                << ":\n";

            std::cout
                << "  Weight: "
                << layer2_input_size
                << " x "
                << layer2_output_per_active_core
                << "\n";

            std::cout
                << "  Bias: "
                << bias.size()
                << "\n";


            std::vector<float> core_output =
                functional_core(
                    layer1_merged,
                    weight,
                    bias,
                    layer2_input_size,
                    layer2_output_per_active_core,
                    false      // Final layer: NO SiLU
                );


            print_vector(
                "  Output",
                core_output
            );


            concatenate(
                final_output,
                core_output
            );
        }


        // Core 2 and Core 3 are idle
        std::cout
            << "\nCore 2: idle\n"
            << "Core 3: idle\n";


        if (final_output.size() != 2) {
            throw std::runtime_error(
                "Layer 2 merge failed: expected 2 values"
            );
        }


        std::cout
            << "\nFinal Merge:\n";

        print_vector(
            "4-Core Output",
            final_output
        );


        // ====================================================
        // Load CPU expected result
        // ====================================================

        std::vector<float> expected =
            load_binary(folder / "expected.bin");


        if (expected.size() != final_output.size()) {
            throw std::runtime_error(
                "Expected output size mismatch"
            );
        }


        std::cout
            << "\n----------------------------------------\n"
            << " Comparison\n"
            << "----------------------------------------\n";

        print_vector(
            "Expected     ",
            expected
        );

        print_vector(
            "4-Core Result",
            final_output
        );


        // ====================================================
        // Compare
        // ====================================================

        float max_error = 0.0f;

        bool pass = true;


        std::cout << "\nPer-element error:\n";

        for (size_t i = 0; i < expected.size(); ++i) {

            float error =
                std::fabs(
                    expected[i] -
                    final_output[i]
                );

            max_error =
                std::max(
                    max_error,
                    error
                );


            std::cout
                << "  [" << i << "] "
                << std::scientific
                << std::setprecision(8)
                << error
                << "\n";


            if (error > TOLERANCE) {
                pass = false;
            }
        }


        // ====================================================
        // Final result
        // ====================================================

        std::cout
            << "\n========================================\n";

        std::cout
            << "Max error: "
            << std::scientific
            << std::setprecision(8)
            << max_error
            << "\n";

        std::cout
            << "Tolerance: "
            << TOLERANCE
            << "\n\n";


        if (pass) {

            std::cout
                << "4-Core Functional Test: PASS\n";

        }
        else {

            std::cout
                << "4-Core Functional Test: FAIL\n";

        }


        std::cout
            << "========================================\n";


        return pass ? 0 : 1;
    }

    catch (const std::exception& e) {

        std::cerr
            << "\nERROR: "
            << e.what()
            << "\n";

        return 1;
    }
}




#include <gem5/m5ops.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static std::vector<float> read_f32(const fs::path& file) {
    std::ifstream in(file, std::ios::binary | std::ios::ate);
    if (!in || in.tellg() <= 0 || in.tellg() % sizeof(float) != 0)
        throw std::runtime_error("Invalid tensor: " + file.string());
    const auto bytes = in.tellg();
    std::vector<float> values(static_cast<size_t>(bytes) / sizeof(float));
    in.seekg(0);
    if (!in.read(reinterpret_cast<char*>(values.data()), bytes))
        throw std::runtime_error("Cannot read: " + file.string());
    return values;
}

struct Layer {
    size_t rows, cols;
    bool silu;
    std::vector<float> weight, bias, output;
};

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static const std::vector<float>& forward(const std::vector<float>& input,
                                         std::vector<Layer>& layers) {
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

static size_t parse_count(const char* text, const char* label, bool allow_zero) {
    const std::string value(text);
    if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos)
        throw std::runtime_error(std::string("Invalid ") + label + ": " + value);
    const size_t count = std::stoull(value);
    if ((!allow_zero && count == 0) || count > 100000)
        throw std::runtime_error(std::string(label) + " must be between " +
                                 (allow_zero ? "0" : "1") + " and 100000");
    return count;
}

int main(int argc, char* argv[]) {
    if (argc < 2 || argc > 6 || argc % 2 != 0) {
        std::cerr << "Usage: mlp_cpu MODEL_DIRECTORY [--warmup N] [--iterations N]\n";
        return 2;
    }
    try {
        size_t warmup = 0, iterations = 1;
        for (int i = 2; i < argc; i += 2) {
            const std::string option(argv[i]);
            if (option == "--warmup") warmup = parse_count(argv[i + 1], "warmup", true);
            else if (option == "--iterations") iterations = parse_count(argv[i + 1], "iterations", false);
            else throw std::runtime_error("Unknown option: " + option);
        }
        const fs::path folder = fs::absolute(argv[1]);
        const auto input = read_f32(folder / "input.bin");
        const auto expected = read_f32(folder / "expected.bin");
        std::ifstream manifest(folder / "cpu_model.txt");
        if (!manifest) throw std::runtime_error("Cannot open cpu_model.txt");
        std::vector<Layer> layers;
        std::string line;
        size_t dim = input.size();
        while (std::getline(manifest, line)) {
            if (line.empty()) continue;
            std::istringstream fields(line);
            size_t rows, cols;
            std::string activation, weight_file, bias_file, extra;
            if (!(fields >> rows >> cols >> activation >> weight_file >> bias_file) ||
                (fields >> extra) || rows != dim || cols == 0 ||
                (activation != "silu" && activation != "none"))
                throw std::runtime_error("Invalid CPU layer description");
            Layer layer{rows, cols, activation == "silu",
                        read_f32(folder / weight_file), read_f32(folder / bias_file),
                        std::vector<float>(cols)};
            if (layer.weight.size() != rows * cols || layer.bias.size() != cols)
                throw std::runtime_error("CPU tensor shape mismatch");
            layers.push_back(std::move(layer));
            dim = cols;
        }
        if (layers.empty() || dim != expected.size())
            throw std::runtime_error("Missing layers or output shape mismatch");

        // Model loading and warmup are outside the measured forward-pass ROI.
        volatile float sink = 0.0f;
        for (size_t i = 0; i < warmup; ++i) sink = forward(input, layers)[0];
        m5_work_begin(0, 0);
        for (size_t i = 0; i < iterations; ++i) sink = forward(input, layers)[0];
        m5_work_end(0, 0);

        double max_error = 0;
        const auto& output = layers.back().output;
        for (size_t i = 0; i < output.size(); ++i)
            max_error = std::max(max_error, static_cast<double>(std::abs(output[i] - expected[i])));
        const bool pass = std::all_of(output.begin(), output.end(),
                                      [](float x) { return std::isfinite(x); }) && max_error <= 1e-5;
        std::cout << "MLP CPU " << (pass ? "PASS" : "FAIL")
                  << "; max_abs_error=" << max_error
                  << "; warmup=" << warmup << "; iterations=" << iterations << '\n';
        (void)sink;
        return pass ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "MLP CPU workload failed: " << error.what() << '\n';
        return 1;
    }
}

#ifndef LLM_SIM_MLP_REFERENCE_H
#define LLM_SIM_MLP_REFERENCE_H

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace LLM_SIM_MLP {

inline std::vector<float> load(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() <= 0 || file.tellg() % sizeof(float))
        throw std::runtime_error("Invalid MLP tensor: " + path.string());
    const auto bytes = file.tellg();
    std::vector<float> data(static_cast<size_t>(bytes) / sizeof(float));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(data.data()), bytes))
        throw std::runtime_error("Cannot read MLP tensor: " + path.string());
    return data;
}

struct CpuLayer {
    size_t rows, cols;
    bool silu;
    std::vector<float> weight, bias, output;
};

// Inputs and intermediates use sample-major [batch, features] layout. No
// allocations or file I/O occur in infer(); each sample preserves FP32 order.
class CpuMlp {
public:
    size_t batch_size = 1;
    std::vector<float> input;
    std::vector<CpuLayer> layers;

    explicit CpuMlp(const std::filesystem::path& folder = ".") : input(load(folder / "input.bin")) {
        std::ifstream manifest(folder / "cpu_model.txt");
        if (!manifest) throw std::runtime_error("Cannot open cpu_model.txt; generate the model first");
        size_t dim = 0;
        std::string line;
        while (std::getline(manifest, line)) {
            if (line.empty()) continue;
            std::istringstream fields(line);
            size_t rows = 0, cols = 0;
            std::string activation, weight_path, bias_path, extra;
            if (!(fields >> rows >> cols >> activation >> weight_path >> bias_path) ||
                (fields >> extra) || rows == 0 || cols == 0 ||
                (!layers.empty() && rows != dim) || (activation != "silu" && activation != "none"))
                throw std::runtime_error("Invalid CPU layer description");
            if (layers.empty()) {
                if (input.size() % rows) throw std::runtime_error("Invalid batched input shape");
                batch_size = input.size() / rows;
            }
            auto weight = load(folder / weight_path), bias = load(folder / bias_path);
            if (weight.size() / cols != rows || weight.size() % cols || bias.size() != cols)
                throw std::runtime_error("CPU tensor shape mismatch");
            layers.push_back({rows, cols, activation == "silu", std::move(weight),
                              std::move(bias), std::vector<float>(batch_size * cols)});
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
        return infer_samples(0, batch_size);
    }

    // Concurrent callers own disjoint sample ranges across every layer.
    // Weights are shared read-only; no allocation or whole-vector clearing.
    const std::vector<float>& infer_samples(size_t begin, size_t end) {
        const auto* values = &input;
        for (auto& layer : layers) {
            std::fill(layer.output.begin() + begin * layer.cols,
                      layer.output.begin() + end * layer.cols, 0.0f);
            for (size_t sample = begin; sample < end; ++sample) {
                float* output = layer.output.data() + sample * layer.cols;
                const float* source = values->data() + sample * layer.rows;
                for (size_t row = 0; row < layer.rows; ++row)
                    for (size_t col = 0; col < layer.cols; ++col)
                        output[col] += source[row] * layer.weight[row * layer.cols + col];
                for (size_t col = 0; col < layer.cols; ++col) {
                    float value = output[col] + layer.bias[col];
                    if (layer.silu) {
                        const float exp_value = std::exp(value >= 0 ? -value : value);
                        value *= value >= 0 ? 1.0f / (1.0f + exp_value) : exp_value / (1.0f + exp_value);
                    }
                    output[col] = value;
                }
            }
            values = &layer.output;
        }
        return *values;
    }
};
} // namespace LLM_SIM_MLP
#endif

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using Values = std::vector<float>;
// CPU reference conversion is independent of the Core conversion helper.
static float reference_bf16(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, 4);
    uint32_t upper = bits >> 16, lower = bits & 0xffffU;
    if ((bits & 0x7fffffffU) > 0x7f800000U) upper |= 0x40U;
    else if (lower > 0x8000U || (lower == 0x8000U && (upper & 1U))) ++upper;
    bits = upper << 16;
    std::memcpy(&value, &bits, 4);
    return value;
}
static Values load(const std::string& name) {
    std::ifstream f(name, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot open " + name + "; run generate_full.py first");
    const auto bytes = f.tellg();
    if (bytes <= 0 || bytes % sizeof(float)) throw std::runtime_error("Invalid tensor " + name);
    Values v(static_cast<size_t>(bytes) / sizeof(float)); f.seekg(0);
    if (!f.read(reinterpret_cast<char*>(v.data()), bytes)) throw std::runtime_error("Cannot read " + name);
    return v;
}
static void save(const std::string& name, const Values& v) {
    std::ofstream f(name, std::ios::binary);
    f.write(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(float));
    if (!f) throw std::runtime_error("Cannot write " + name);
}
static double max_error(const Values& a, const Values& b) {
    if (a.size() != b.size()) throw std::runtime_error("Tensor size mismatch");
    double e = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) throw std::runtime_error("Nonfinite output");
        e = std::max(e, static_cast<double>(std::abs(a[i] - b[i])));
    }
    return e;
}

struct Op {
    std::string mode, a, b, dst;
    std::vector<int> args;
};
struct CpuModel {
    std::map<std::string, Values> tensors, reference;
    std::vector<Op> graph;
    explicit CpuModel(const std::string& model_dir = ".") {
        const std::string prefix = model_dir + "/";
        for (const std::string manifest : {"tensors.txt", "outputs.txt"}) {
            std::ifstream file(prefix + manifest); std::string name; size_t length;
            if (!file) throw std::runtime_error("Missing manifest");
            while (file >> name >> length) {
                if (manifest == "tensors.txt") tensors[name] = load(prefix + name + ".bin");
                else { reference[name] = load(prefix + "expected_" + name + ".bin"); tensors[name].resize(length); }
                if (tensors.at(name).size() != length || !length) throw std::runtime_error("Invalid tensor shape");
            }
        }
        std::ifstream file(prefix + "graph.txt"); std::string line;
        while (std::getline(file, line)) {
            std::istringstream stream(line); Op op; int n;
            if (!(stream >> op.mode >> op.a >> op.b >> op.dst)) throw std::runtime_error("Invalid graph operation");
            while (stream >> n) { if (n < 0) throw std::runtime_error("Negative graph index"); op.args.push_back(n); }
            graph.push_back(std::move(op));
        }
        if (graph.empty() || reference.empty()) throw std::runtime_error("Empty model");
    }
    #if defined(__GNUC__) || defined(__clang__)
    __attribute__((noinline))
    #endif
    void run() {
        for (const auto& op : graph) {
            const auto& x = tensors.at(op.a); auto& y = tensors.at(op.dst); const auto& p = op.args;
            if (op.mode == "COPY") {
                std::copy_n(x.begin() + p.at(0), p.at(2), y.begin() + p.at(1));
            } else if (op.mode == "LINEAR" || op.mode == "LINEAR_BF16") {
                const auto& w = tensors.at(op.b); const int ao = p.at(0), yo = p.at(1), rows = p.at(2), cols = p.at(3);
                std::fill_n(y.begin() + yo, cols, 0.0f);
                for (int row = 0; row < rows; ++row)
                    for (int col = 0; col < cols; ++col) {
                        const float a = op.mode == "LINEAR_BF16" ? reference_bf16(x[ao + row]) : x[ao + row];
                        const float b = op.mode == "LINEAR_BF16" ? reference_bf16(w[row * cols + col]) : w[row * cols + col];
                        const float product = a * b;
                        y[yo + col] += product;
                    }
            } else if (op.mode == "QK") {
                const auto& k = tensors.at(op.b); const int ao = p.at(0), tokens = p.at(1), dim = p.at(2);
                for (int t = 0; t < tokens; ++t) {
                    float sum = 0;
                    for (int c = 0; c < dim; ++c) sum += x[ao + c] * k[t * dim + c];
                    y[t] = sum * (1.0f / std::sqrt(static_cast<float>(dim)));
                }
            } else if (op.mode == "SV") {
                const auto& v = tensors.at(op.b); const int tokens = p.at(0), dim = p.at(1);
                std::fill_n(y.begin(), dim, 0.0f);
                for (int t = 0; t < tokens; ++t)
                    for (int c = 0; c < dim; ++c) y[c] += x[t] * v[t * dim + c];
            } else {
                const int ao = p.at(0), bo = p.at(1), yo = p.at(2), n = p.at(3);
                const Values* w = op.b == "-" ? nullptr : &tensors.at(op.b);
                if (op.mode == "RMS_NORM") {
                    float sum = 0;
                    for (int i = 0; i < n; ++i) sum += x[ao + i] * x[ao + i];
                    const float denom = std::sqrt(sum / n + 1e-5f);
                    for (int i = 0; i < n; ++i) y[yo + i] = x[ao + i] * (*w)[bo + i] / denom;
                } else if (op.mode == "ROPE") {
                    for (int i = 0; i < n; i += 2) {
                        const float a = x[ao + i], b = x[ao + i + 1], c = (*w)[bo + i], s = (*w)[bo + i + 1];
                        y[yo + i] = a * c - b * s; y[yo + i + 1] = a * s + b * c;
                    }
                } else if (op.mode == "SOFTMAX") {
                    const float maximum = *std::max_element(x.begin() + ao, x.begin() + ao + n);
                    float sum = 0;
                    for (int i = 0; i < n; ++i) { y[yo + i] = std::exp(x[ao + i] - maximum); sum += y[yo + i]; }
                    for (int i = 0; i < n; ++i) y[yo + i] /= sum;
                } else if (op.mode == "SILU") {
                    for (int i = 0; i < n; ++i) {
                        float a = x[ao + i], ex = std::exp(a >= 0 ? -a : a);
                        y[yo + i] = a * (a >= 0 ? 1.0f / (1.0f + ex) : ex / (1.0f + ex));
                    }
                } else if (op.mode == "ADD" || op.mode == "MUL") {
                    for (int i = 0; i < n; ++i) y[yo + i] = op.mode == "ADD" ? x[ao + i] + (*w)[bo + i] : x[ao + i] * (*w)[bo + i];
                } else throw std::runtime_error("Unknown CPU graph operation");
            }
        }
    }
};

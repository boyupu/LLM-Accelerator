#include <gem5/m5ops.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <pthread.h>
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

#include "../../new_code/utils/mlp_reference.h"

// Persistent workers keep thread creation/join outside the measured ROI.
// The main thread is worker 0; start/completion barriers remain in the ROI.
class BatchWorkers {
    struct Worker { BatchWorkers* pool; size_t id; };
    LLM_SIM_MLP::CpuMlp& cpu;
    size_t count;
    bool stopping = false;
    pthread_barrier_t ready{}, start{}, done{};
    std::vector<pthread_t> threads;
    std::vector<Worker> workers;

    static void check(int result) {
        if (result) throw std::runtime_error("pthread operation failed: " + std::to_string(result));
    }
    void compute(size_t id) {
        cpu.infer_samples(cpu.batch_size * id / count, cpu.batch_size * (id + 1) / count);
    }
    static void* run(void* argument) {
        auto& worker = *static_cast<Worker*>(argument);
        auto& pool = *worker.pool;
        pthread_barrier_wait(&pool.ready);
        for (;;) {
            pthread_barrier_wait(&pool.start);
            if (pool.stopping) break;
            pool.compute(worker.id);
            pthread_barrier_wait(&pool.done);
        }
        return nullptr;
    }
public:
    BatchWorkers(LLM_SIM_MLP::CpuMlp& model, size_t worker_count)
        : cpu(model), count(worker_count), threads(count - 1), workers(count - 1) {
        if (count == 1) return;
        check(pthread_barrier_init(&ready, nullptr, count));
        check(pthread_barrier_init(&start, nullptr, count));
        check(pthread_barrier_init(&done, nullptr, count));
        for (size_t i = 1; i < count; ++i) {
            workers[i - 1] = {this, i};
            check(pthread_create(&threads[i - 1], nullptr, run, &workers[i - 1]));
        }
        pthread_barrier_wait(&ready);
    }
    const std::vector<float>& infer() {
        if (count == 1) return cpu.infer();
        pthread_barrier_wait(&start);
        compute(0);
        pthread_barrier_wait(&done);
        return cpu.layers.back().output;
    }
    ~BatchWorkers() {
        if (count == 1) return;
        stopping = true;
        pthread_barrier_wait(&start);
        for (auto thread : threads) pthread_join(thread, nullptr);
        pthread_barrier_destroy(&ready);
        pthread_barrier_destroy(&start);
        pthread_barrier_destroy(&done);
    }
};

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
    if (argc < 2 || argc > 8 || argc % 2 != 0) {
        std::cerr << "Usage: mlp_cpu MODEL_DIRECTORY [--warmup N] [--iterations N] [--threads 1|4]\n";
        return 2;
    }
    try {
        size_t warmup = 0, iterations = 1, thread_count = 1;
        for (int i = 2; i < argc; i += 2) {
            const std::string option(argv[i]);
            if (option == "--warmup") warmup = parse_count(argv[i + 1], "warmup", true);
            else if (option == "--iterations") iterations = parse_count(argv[i + 1], "iterations", false);
            else if (option == "--threads") thread_count = parse_count(argv[i + 1], "threads", false);
            else throw std::runtime_error("Unknown option: " + option);
        }
        if (thread_count != 1 && thread_count != 4)
            throw std::runtime_error("threads must be 1 or 4");
        const fs::path folder = fs::absolute(argv[1]);
        LLM_SIM_MLP::CpuMlp cpu(folder);
        const auto expected = read_f32(folder / "expected.bin");
        if (expected.size() != cpu.batch_size * cpu.layers.back().cols)
            throw std::runtime_error("Batched output shape mismatch");
        BatchWorkers workers(cpu, thread_count);

        // Model loading and warmup are outside the measured forward-pass ROI.
        volatile float sink = 0.0f;
        for (size_t i = 0; i < warmup; ++i) sink = workers.infer()[0];
        m5_work_begin(0, 0);
        for (size_t i = 0; i < iterations; ++i) sink = workers.infer()[0];
        m5_work_end(0, 0);

        double max_error = 0;
        const auto& output = cpu.layers.back().output;
        for (size_t i = 0; i < output.size(); ++i)
            max_error = std::max(max_error, static_cast<double>(std::abs(output[i] - expected[i])));
        const bool pass = std::all_of(output.begin(), output.end(),
                                      [](float x) { return std::isfinite(x); }) && max_error <= 1e-5;
        std::cout << "MLP CPU " << (pass ? "PASS" : "FAIL")
                  << "; max_abs_error=" << max_error
                  << "; batch_size=" << cpu.batch_size << "; threads=" << thread_count
                  << "; warmup=" << warmup << "; iterations=" << iterations << '\n';
        (void)sink;
        return pass ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "MLP CPU workload failed: " << error.what() << '\n';
        return 1;
    }
}

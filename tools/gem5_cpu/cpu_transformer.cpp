#include "cpu_model.h"
#include <gem5/m5ops.h>

#include <iomanip>
#include <iostream>

int main(int argc, char* argv[]) {
    if (argc != 2) {
        std::cerr << "Usage: transformer_cpu MODEL_DIRECTORY\n";
        return 2;
    }
    try {
        // Loading files, checking outputs, and printing are outside the measured ROI.
        CpuModel cpu(argv[1]);
        m5_work_begin(0, 0);
        cpu.run();
        m5_work_end(0, 0);

        double error = 0;
        for (const auto& [name, expected] : cpu.reference)
            error = std::max(error, max_error(cpu.tensors.at(name), expected));
        const auto& probabilities = cpu.tensors.at("next_probs");
        const auto predicted = std::max_element(probabilities.begin(), probabilities.end()) - probabilities.begin();
        std::cout << "Transformer forward PASS; max_abs_error=" << std::setprecision(9) << error
                  << "; predicted_token=" << predicted << '\n';
        return error <= 1e-5 ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "Transformer CPU workload failed: " << e.what() << '\n';
        return 1;
    }
}

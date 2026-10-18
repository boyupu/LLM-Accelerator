#ifndef LLM_SIM_EXECUTION_PLAN_H
#define LLM_SIM_EXECUTION_PLAN_H

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "Core/ArrayUnit/array_params.h"

namespace LLM_SIM_MAINCTRL {

struct CompiledPlanLayer {
    size_t rows;
    size_t cols;
    std::string strategy;
};

struct CompiledPlanPhase {
    size_t layer;
    std::string kind;
    size_t timeout;
    std::vector<std::pair<size_t, std::string>> files;
};

struct CompiledExecutionPlan {
    bool bounded_mlp = false;
    size_t physical_cores = 0;
    std::vector<CompiledPlanLayer> layers;
    std::vector<CompiledPlanPhase> phases;
};

// Shared manifest format for MainCtrl and simulator-side validation/monitoring.
// Program paths are resolved relative to the manifest, not the caller's cwd.
inline CompiledExecutionPlan readExecutionPlan(const std::string& path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("Cannot open execution plan: " + path);
    const auto directory = std::filesystem::absolute(path).parent_path();
    CompiledExecutionPlan plan;
    std::string tag, extra, line;
    size_t version = 0, count = 0;
    if (!std::getline(input, line)) throw std::runtime_error("Empty execution plan");
    std::istringstream header(line);
    if (!(header >> tag >> version >> plan.physical_cores >> count) ||
        tag != "MLP_PLAN" || (version != 1 && version != 2) || plan.physical_cores == 0 || count == 0 ||
        (header >> extra)) throw std::runtime_error("Invalid execution plan header");
    if (version == 2) {
        size_t weight = 0, input_bytes = 0, output_bytes = 0;
        if (!std::getline(input, line)) throw std::runtime_error("Missing bounded MLP memory limits");
        std::istringstream limits(line);
        if (!(limits >> tag >> weight >> input_bytes >> output_bytes) || tag != "MEMORY" ||
            weight != LLM_SIM_ARRAY::RESIDENT_WEIGHT_BYTES ||
            input_bytes != LLM_SIM_ARRAY::MLP_INPUT_SCRATCH_BYTES ||
            output_bytes != LLM_SIM_ARRAY::MLP_OUTPUT_SCRATCH_BYTES || (limits >> extra))
            throw std::runtime_error("Execution plan memory limits do not match the runtime hardware");
        plan.bounded_mlp = true;
    }
    for (size_t index = 0; index < count; ++index) {
        CompiledPlanLayer layer{};
        size_t number = 0;
        if (!std::getline(input, line)) throw std::runtime_error("Missing plan layer");
        std::istringstream fields(line);
        if (!(fields >> tag >> number >> layer.rows >> layer.cols >> layer.strategy) ||
            tag != "LAYER" || number != index + 1 || layer.rows == 0 || layer.cols == 0 ||
            (index && plan.layers.back().cols != layer.rows) ||
            (layer.strategy != "single" && layer.strategy != "output2" && layer.strategy != "output4" &&
             layer.strategy != "input2" && layer.strategy != "input4") || (fields >> extra))
            throw std::runtime_error("Invalid execution plan layer");
        plan.layers.push_back(std::move(layer));
    }
    size_t previous_layer = 1;
    std::vector<bool> has_compute(count, false);
    while (std::getline(input, line)) {
        if (line.empty()) continue;
        std::istringstream fields(line);
        CompiledPlanPhase phase{};
        size_t participants = 0;
        if (!(fields >> tag >> phase.layer >> phase.kind >> phase.timeout >> participants) ||
            tag != "PHASE" || phase.layer < previous_layer || phase.layer > count ||
            phase.timeout == 0 || participants == 0 || participants > plan.physical_cores ||
            (phase.kind != "input" && phase.kind != "compute" && phase.kind != "reduction" &&
             phase.kind != "postprocess" && phase.kind != "reshard" &&
             phase.kind != "gather" && phase.kind != "export"))
            throw std::runtime_error("Invalid execution phase");
        std::set<size_t> seen;
        for (size_t part = 0; part < participants; ++part) {
            size_t core = 0;
            std::string file;
            if (!(fields >> core >> file) || core >= plan.physical_cores || !seen.insert(core).second)
                throw std::runtime_error("Invalid execution phase participant");
            const auto program = (directory / file).lexically_normal();
            if (!std::ifstream(program)) throw std::runtime_error("Missing phase program: " + program.string());
            phase.files.emplace_back(core, program.string());
        }
        if (fields >> extra) throw std::runtime_error("Unexpected execution phase fields");
        if (phase.kind == "compute") has_compute[phase.layer - 1] = true;
        previous_layer = phase.layer;
        plan.phases.push_back(std::move(phase));
    }
    if (plan.phases.empty() || plan.phases.back().kind != "export" ||
        plan.phases.back().layer != count ||
        std::find(has_compute.begin(), has_compute.end(), false) != has_compute.end())
        throw std::runtime_error("Incomplete execution plan");
    return plan;
}

} // namespace LLM_SIM_MAINCTRL

#endif

// Included after the existing runner's CPU model and completion-barrier helpers.
#ifndef MLP_PLANNED_EXECUTION_H
#define MLP_PLANNED_EXECUTION_H

#include "Core/MainCtrl/ExecutionPlan.h"

using PlannedPhase = LLM_SIM_MAINCTRL::CompiledPlanPhase;

struct ExecutionPlan {
    bool enabled = false;
    size_t batch_size = 1;
    std::vector<std::string> strategies;
    std::vector<PlannedPhase> phases;
    std::string manifest_path;
};

static ExecutionPlan loadExecutionPlan(const std::vector<CpuLayer>& layers, size_t batch_size) {
    ExecutionPlan plan;
    if (!std::filesystem::exists("execution_plan.txt")) {
        if (std::filesystem::exists("partition_plan.json"))
            throw std::runtime_error("Incomplete partition compilation; regenerate execution_plan.txt");
        return plan;
    }
    auto compiled = LLM_SIM_MAINCTRL::readExecutionPlan("execution_plan.txt");
    if (!compiled.bounded_mlp)
        throw std::runtime_error("Legacy unbounded MLP plan; regenerate it with compile_plan.py before running");
    if (compiled.physical_cores != NUM_CORES || compiled.logical_layers != layers.size() ||
        compiled.batch_size != batch_size)
        throw std::runtime_error("Execution plan does not match the physical cores/model");
    for (size_t index = 0; index < compiled.layers.size(); ++index) {
        if (compiled.layers[index].rows != layers[index % layers.size()].rows ||
            compiled.layers[index].cols != layers[index % layers.size()].cols)
            throw std::runtime_error("Execution plan does not match the CPU model");
        if (index < layers.size()) plan.strategies.push_back(compiled.layers[index].strategy);
    }
    plan.batch_size = batch_size;
    if (!std::ifstream("plan_idle.txt")) throw std::runtime_error("Missing plan_idle.txt");
    plan.phases = std::move(compiled.phases);
    plan.manifest_path = std::filesystem::absolute("execution_plan.txt").string();
    plan.enabled = true;
    return plan;
}

struct PhaseTiming {
    size_t layer;
    std::string kind;
    double ns;
    size_t sample;
};

static std::vector<PhaseTiming> executePlan(
    const ExecutionPlan& plan, const std::vector<Core<float>*>& cores,
    const NoCSim<float>& noc, const std::array<int, NUM_CORES>& core_to_node,
    std::vector<double>& layer_times,
    std::vector<double>& gather_times, std::vector<double>& reshard_times,
    std::vector<double>& export_times) {
    const auto count = plan.strategies.size();
    layer_times.assign(count, 0);
    gather_times.assign(count, 0);
    reshard_times.assign(count, 0);
    export_times.assign(count, 0);
    waitForActiveCores(cores, std::vector<bool>(NUM_CORES, true), 10000, 1, noc);
    // Each controller reads the manifest once and selects/decodes its own files.
    for (size_t core = 0; core < NUM_CORES; ++core)
        cores[core]->loadExecutionPlan(plan.manifest_path, core, core_to_node[core]);
    std::vector<PhaseTiming> timings;
    for (size_t index = 0; index < plan.phases.size(); ++index) {
        const auto& phase = plan.phases[index];
        for (const auto* core : cores)
            if (core->nextPlanPhase() != index)
                throw std::runtime_error("MainCtrl execution-plan cursors are not synchronized");
        const auto begin = sc_time_stamp();
        // Release a cluster barrier. Controllers select their next local phase;
        // inactive cores advance with an empty program. Start both NoC endpoints.
        for (auto* core : cores) core->startNextPlanPhase();
        try {
            waitForActiveCores(cores, std::vector<bool>(NUM_CORES, true), phase.timeout, phase.layer, noc);
        } catch (const std::exception& error) {
            throw std::runtime_error(phase.files.front().second + ": " + error.what());
        }
        const double elapsed = (sc_time_stamp() - begin).to_seconds() * 1e9;
        const size_t layer_index = (phase.layer - 1) % count;
        layer_times[layer_index] += elapsed;
        if (phase.kind == "gather") gather_times[layer_index] += elapsed;
        if (phase.kind == "reshard" || phase.kind == "broadcast") reshard_times[layer_index] += elapsed;
        if (phase.kind == "export") export_times[layer_index] += elapsed;
        timings.push_back({layer_index + 1, phase.kind, elapsed, (phase.layer - 1) / count});
        std::cout << "Plan layer " << phase.layer << " [" << phase.kind << "]: " << elapsed << " ns\n";
    }
    for (const auto* core : cores)
        if (!core->planDispatchComplete()) throw std::runtime_error("MainCtrl did not complete the plan");
    return timings;
}

static void writePlanMetrics(std::ostream& stream, const ExecutionPlan& plan,
                             const std::vector<PhaseTiming>& timings) {
    if (!plan.enabled) return;
    stream << "  \"partition_plan\": \"partition_plan.json\",\n"
              "  \"plan_executor\": \"MainCtrl\",\n  \"strategies\": [";
    for (size_t i = 0; i < plan.strategies.size(); ++i) {
        if (i) stream << ", ";
        stream << '"' << plan.strategies[i] << '"';
    }
    stream << "],\n  \"phase_timings\": [";
    for (size_t i = 0; i < timings.size(); ++i) {
        if (i) stream << ',';
        const auto& timing = timings[i];
        stream << "\n    {\"sample\": " << timing.sample << ", \"layer\": " << timing.layer << ", \"kind\": \"" << timing.kind
               << "\", \"ns\": " << timing.ns << '}';
    }
    stream << "\n  ],\n";
}

#endif

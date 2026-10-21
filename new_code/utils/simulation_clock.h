#pragma once

// Shared by the full Transformer accelerator and tools/gem5_cpu/run_cpu.py.
// 1000 ps per cycle = 1 GHz. Rebuild the accelerator after changing this value.
namespace simulation_clock {
constexpr unsigned long long kClockPeriodPs = 1000;
}

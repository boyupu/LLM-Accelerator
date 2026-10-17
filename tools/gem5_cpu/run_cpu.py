"""One-core gem5 SE configuration. Installation smoke test, not calibrated silicon."""
import argparse
import atexit
import json
import math
import re
from pathlib import Path

import m5
from m5.objects import (
    AddrRange, Cache, L2XBar, Process, Root, SEWorkload, SimpleMemory,
    SrcClockDomain, System, SystemXBar, VoltageDomain,
    X86MinorCPU, X86O3CPU,
)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--binary", type=Path, required=True, help="Statically linked Linux x86-64 executable")
clock_header = Path(__file__).resolve().parents[2] / "new_code/utils/simulation_clock.h"
clock_match = re.search(r"kClockPeriodPs\s*=\s*(\d+)\s*;", clock_header.read_text())
if not clock_match or int(clock_match[1]) <= 0:
    raise ValueError(f"Invalid shared clock in {clock_header}")
clock_period_ps = int(clock_match[1])
shared_clock = f"{clock_period_ps}ps"
parser.add_argument("--clock", default=shared_clock,
                    help="Must equal the accelerator clock; default reads simulation_clock.h")
parser.add_argument("--cpu", choices=("o3", "minor"), default="o3")
parser.add_argument("--roi", action="store_true", help="Measure between guest m5_work_begin/end markers")
parser.add_argument("--roi-iterations", type=int, default=1,
                    help="Number of identical operations inside the ROI, for per-operation results")
parser.add_argument("--warmup-iterations", type=int, default=0,
                    help="Operations executed by the guest before the ROI, recorded as metadata")
parser.add_argument("--benchmark-profile", default="single-forward")
parser.add_argument("--l2-size", default="none",
                    help="Optional shared L2 cache size, e.g. 2MiB; default preserves the legacy no-L2 model")
parser.add_argument("--l2-latency", type=int, default=8,
                    help="L2 tag/data latency in CPU cycles when L2 is enabled")
parser.add_argument("--memory-latency", default="50ns")
parser.add_argument("--memory-bandwidth", default="25.6GiB/s")
parser.add_argument("--max-ticks", type=int, default=1_000_000_000_000)
parser.add_argument("workload_args", nargs=argparse.REMAINDER)
args = parser.parse_args()
if args.roi_iterations < 1 or (args.roi_iterations != 1 and not args.roi):
    parser.error("--roi-iterations requires --roi and a positive count")
if args.warmup_iterations < 0:
    parser.error("--warmup-iterations cannot be negative")
if args.l2_latency < 1:
    parser.error("--l2-latency must be positive")
from m5.util.convert import anyToLatency
requested_period_ps = anyToLatency(args.clock) * 1e12
if not math.isfinite(requested_period_ps) or abs(requested_period_ps - clock_period_ps) > 1e-6:
    parser.error(f"CPU clock must match accelerator: {shared_clock}. Change simulation_clock.h and rebuild accelerator to change both.")
binary = args.binary.resolve()
if not binary.is_file():
    parser.error(f"Executable does not exist: {binary}")

system = System()
system.exit_on_work_items = args.roi
system.clk_domain = SrcClockDomain(clock=shared_clock, voltage_domain=VoltageDomain())
system.mem_mode = "timing"
system.mem_ranges = [AddrRange("512MiB")]
system.cache_line_size = 64
system.cpu = (X86O3CPU if args.cpu == "o3" else X86MinorCPU)(numThreads=1)
system.membus = SystemXBar()

# Explicit educational configuration: separate 32 KiB L1 I/D, no L2.
def l1_cache():
    return Cache(size="32KiB", assoc=2, tag_latency=2, data_latency=2,
                 response_latency=2, mshrs=4, tgts_per_mshr=8)

system.cpu.icache = l1_cache()
system.cpu.dcache = l1_cache()
system.cpu.icache.cpu_side = system.cpu.icache_port
system.cpu.dcache.cpu_side = system.cpu.dcache_port
if args.l2_size.lower() == "none":
    system.cpu.icache.mem_side = system.membus.cpu_side_ports
    system.cpu.dcache.mem_side = system.membus.cpu_side_ports
else:
    system.l2bus = L2XBar()
    system.cpu.icache.mem_side = system.l2bus.cpu_side_ports
    system.cpu.dcache.mem_side = system.l2bus.cpu_side_ports
    system.l2 = Cache(size=args.l2_size, assoc=8,
                      tag_latency=args.l2_latency, data_latency=args.l2_latency,
                      response_latency=1, mshrs=16, tgts_per_mshr=8)
    system.l2.cpu_side = system.l2bus.mem_side_ports
    system.l2.mem_side = system.membus.cpu_side_ports
system.cpu.createInterruptController()
system.cpu.interrupts[0].pio = system.membus.mem_side_ports
system.cpu.interrupts[0].int_requestor = system.membus.cpu_side_ports
system.cpu.interrupts[0].int_responder = system.membus.mem_side_ports
system.system_port = system.membus.cpu_side_ports
system.memory = SimpleMemory(range=system.mem_ranges[0], latency=args.memory_latency,
                             bandwidth=args.memory_bandwidth)
system.memory.port = system.membus.mem_side_ports
system.workload = SEWorkload.init_compatible(str(binary))
workload_args = args.workload_args
if workload_args and workload_args[0] == "--":
    workload_args = workload_args[1:]
process = Process(cmd=[str(binary), *workload_args])
system.cpu.workload = process
system.cpu.createThreads()
root = Root(full_system=False, system=system)
m5.instantiate()
roi_start_tick = None
roi_end_tick = None
remaining_ticks = args.max_ticks
while remaining_ticks > 0:
    before = int(m5.curTick())
    event = m5.simulate(remaining_ticks)
    remaining_ticks -= int(m5.curTick()) - before
    cause = event.getCause()
    if args.roi and cause == "workbegin":
        if roi_start_tick is not None:
            raise RuntimeError("Unexpected second ROI start")
        roi_start_tick = int(m5.curTick())
        m5.stats.reset()
    elif args.roi and cause == "workend":
        if roi_start_tick is None or roi_end_tick is not None:
            raise RuntimeError("ROI end without one matching start")
        roi_end_tick = int(m5.curTick())
        m5.stats.dump()
        atexit.unregister(m5.stats.dump)
    elif cause == "exiting with last active thread context":
        break
    else:
        raise RuntimeError(f"Unexpected simulation exit: {cause}")
else:
    raise RuntimeError("Simulation exhausted max ticks")

if args.roi and (roi_start_tick is None or roi_end_tick is None):
    raise RuntimeError("Workload exited without complete ROI markers")
if not args.roi:
    m5.stats.dump()
    atexit.unregister(m5.stats.dump)

tick_hz = int(m5.ticks.fromSeconds(1.0))
clock_period_ticks = tick_hz * clock_period_ps // 1_000_000_000_000
if tick_hz * clock_period_ps % 1_000_000_000_000 or clock_period_ticks <= 0:
    raise RuntimeError("Clock period is not representable in gem5 ticks")
roi_ticks = roi_end_tick - roi_start_tick if args.roi else None

record = dict(cpu_model=args.cpu, cores=1, threads=1, clock=shared_clock,
              clock_period_ps=clock_period_ps, clock_hz=1e12 / clock_period_ps,
              clock_source=str(clock_header),
              l1i="32KiB", l1d="32KiB", l2=args.l2_size,
              l2_latency_cycles=args.l2_latency if args.l2_size.lower() != "none" else None,
              memory_model="SimpleMemory",
              memory_latency=args.memory_latency, memory_bandwidth=args.memory_bandwidth,
              executable=str(binary), exit_cause=event.getCause(),
              exit_code=event.getCode(), final_tick=int(m5.curTick()),
              benchmark_scope="m5_work_begin/end ROI" if args.roi else "whole process, including startup",
              roi_start_tick=roi_start_tick, roi_end_tick=roi_end_tick,
              roi_ticks=roi_ticks,
              roi_cycles=roi_ticks / clock_period_ticks if args.roi else None,
              roi_time_us=roi_ticks / tick_hz * 1e6 if args.roi else None,
              benchmark_profile=args.benchmark_profile,
              warmup_iterations=args.warmup_iterations,
              roi_iterations=args.roi_iterations if args.roi else None,
              cycles_per_iteration=roi_ticks / clock_period_ticks / args.roi_iterations if args.roi else None,
              time_per_iteration_us=roi_ticks / tick_hz * 1e6 / args.roi_iterations if args.roi else None,
              calibrated_hardware=False)
outdir = Path(m5.options.outdir)
outdir.mkdir(parents=True, exist_ok=True)
(outdir / "run_metadata.json").write_text(json.dumps(record, indent=2) + "\n")
print(f"Exit cause: {event.getCause()}; code={event.getCode()}; tick={m5.curTick()}")
if args.roi:
    print(f"Forward ROI: {record['roi_cycles']:,.0f} cycles, {record['roi_time_us']:.3f} us")
if event.getCause() != "exiting with last active thread context":
    raise RuntimeError("Workload did not exit normally")
if event.getCode():
    raise RuntimeError(f"Workload exit status {event.getCode()}")

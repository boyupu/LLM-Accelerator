"""One/four-core gem5 SE configuration, not calibrated silicon."""
import argparse
import atexit
import json
import math
import re
import sys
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
                    help="Clock override for legacy; must equal the accelerator")
parser.add_argument("--clock-mode", choices=("matched", "base"),
                    help="Desktop defaults to 3.2GHz base; matched is a same-clock control")
parser.add_argument("--platform", choices=("legacy", "desktop-haswell"), default="legacy",
                    help="Legacy baseline or Haswell desktop reference topology")
parser.add_argument("--cpu", choices=("o3", "minor"), default="o3")
parser.add_argument("--cores", type=int, choices=(1, 4), default=1,
                    help="Physical CPU cores; a threaded guest is required to use extra cores")
parser.add_argument("--roi", action="store_true", help="Measure between guest m5_work_begin/end markers")
parser.add_argument("--roi-iterations", type=int, default=1,
                    help="Number of identical operations inside the ROI, for per-operation results")
parser.add_argument("--warmup-iterations", type=int, default=0,
                    help="Operations executed by the guest before the ROI, recorded as metadata")
parser.add_argument("--benchmark-profile", default="single-forward")
parser.add_argument("--l2-size",
                    help="Optional shared L2 cache size, e.g. 2MiB; default preserves the legacy no-L2 model")
parser.add_argument("--l2-latency", type=int, default=8,
                    help="L2 tag/data latency in CPU cycles when L2 is enabled")
parser.add_argument("--memory-latency")
parser.add_argument("--memory-bandwidth")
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
desktop = args.platform == "desktop-haswell"
args.clock_mode = args.clock_mode or ("base" if desktop else "matched")
if desktop:
    if args.cpu != "o3":
        parser.error("desktop-haswell requires --cpu o3; use --platform legacy for minor")
    if any(value is not None for value in (args.l2_size, args.memory_latency, args.memory_bandwidth)):
        parser.error("desktop-haswell fixes private L2 and DDR3; memory/L2 overrides require --platform legacy")
    if "--clock" in sys.argv or any(value.startswith("--clock=") for value in sys.argv):
        parser.error("desktop-haswell uses --clock-mode matched|base; omit --clock")
    # 0.25 ps ticks represent the 312.5 ps core period exactly.
    m5.ticks.setGlobalFrequency("4THz")
    cpu_clock = "3.2GHz" if args.clock_mode == "base" else shared_clock
else:
    if args.clock_mode != "matched":
        parser.error("legacy only supports --clock-mode matched")
    cpu_clock = args.clock
    args.l2_size = args.l2_size or "none"
    args.memory_latency = args.memory_latency or "50ns"
    args.memory_bandwidth = args.memory_bandwidth or "25.6GiB/s"
requested_period_ps = anyToLatency(cpu_clock) * 1e12
if not math.isfinite(requested_period_ps) or requested_period_ps <= 0:
    parser.error("Invalid CPU clock")
if not desktop and abs(requested_period_ps - clock_period_ps) > 1e-6:
    parser.error(f"Legacy CPU clock must match accelerator: {shared_clock}")
clock_period_ps = requested_period_ps
binary = args.binary.resolve()
if not binary.is_file():
    parser.error(f"Executable does not exist: {binary}")

system = System()
system.exit_on_work_items = args.roi
system.clk_domain = SrcClockDomain(clock="2GHz" if desktop else cpu_clock,
                                   voltage_domain=VoltageDomain())
system.cpu_clk_domain = SrcClockDomain(clock=cpu_clock, voltage_domain=VoltageDomain())
system.mem_mode = "timing"
system.mem_ranges = [AddrRange("16GiB" if desktop else "512MiB")]
system.cache_line_size = 64
cpu_class = X86O3CPU if args.cpu == "o3" else X86MinorCPU
# Keep the original single-core SimObject/statistics names for existing runs.
system.cpu = (cpu_class(numThreads=1) if args.cores == 1 else
              [cpu_class(cpu_id=index, numThreads=1) for index in range(args.cores)])
cpus = [system.cpu] if args.cores == 1 else system.cpu
for core in cpus:
    core.clk_domain = system.cpu_clk_domain
system.membus = SystemXBar()

# Private L1 I/D per core, optional shared L2, and one shared memory bandwidth.
def l1_cache():
    return Cache(size="32KiB", assoc=2, tag_latency=2, data_latency=2,
                 response_latency=2, mshrs=4, tgts_per_mshr=8)

if desktop:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import desktop_haswell
    desktop_haswell.configure(system, cpus)
elif args.l2_size.lower() != "none":
    system.l2bus = L2XBar()
    system.l2 = Cache(size=args.l2_size, assoc=8,
                      tag_latency=args.l2_latency, data_latency=args.l2_latency,
                      response_latency=1, mshrs=16, tgts_per_mshr=8)
    system.l2.cpu_side = system.l2bus.mem_side_ports
    system.l2.mem_side = system.membus.cpu_side_ports
for core in cpus:
    if not desktop:
        core.icache = l1_cache()
        core.dcache = l1_cache()
        core.icache.cpu_side = core.icache_port
        core.dcache.cpu_side = core.dcache_port
        cache_bus = system.membus if args.l2_size.lower() == "none" else system.l2bus
        core.icache.mem_side = cache_bus.cpu_side_ports
        core.dcache.mem_side = cache_bus.cpu_side_ports
    core.createInterruptController()
    core.interrupts[0].pio = system.membus.mem_side_ports
    core.interrupts[0].int_requestor = system.membus.cpu_side_ports
    core.interrupts[0].int_responder = system.membus.mem_side_ports
system.system_port = system.membus.cpu_side_ports
if not desktop:
    system.memory = SimpleMemory(range=system.mem_ranges[0], latency=args.memory_latency,
                                 bandwidth=args.memory_bandwidth)
    system.memory.port = system.membus.mem_side_ports
system.workload = SEWorkload.init_compatible(str(binary))
workload_args = args.workload_args
if workload_args and workload_args[0] == "--":
    workload_args = workload_args[1:]
process = Process(cmd=[str(binary), *workload_args])
# One process/address space. pthread clone activates the initially idle cores.
for core in cpus:
    core.workload = process
    core.createThreads()
root = Root(full_system=False, system=system)
m5.instantiate()
print(f"[gem5] 開始模擬：{args.cores} core，{cpu_clock}。" +
      (f"先載入模型並暖機 {args.warmup_iterations} 次，再量測 {args.roi_iterations} 次。"
       if args.roi else "量測整個程序。"), flush=True)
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
        print("[gem5] 載入與暖機完成，開始正式量測（ROI）。", flush=True)
    elif args.roi and cause == "workend":
        if roi_start_tick is None or roi_end_tick is not None:
            raise RuntimeError("ROI end without one matching start")
        roi_end_tick = int(m5.curTick())
        m5.stats.dump()
        atexit.unregister(m5.stats.dump)
        print("[gem5] 正式量測完成，等待輸出驗證與程序結束。", flush=True)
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
period_ticks_float = tick_hz * clock_period_ps / 1e12
clock_period_ticks = round(period_ticks_float)
if abs(period_ticks_float - clock_period_ticks) > 1e-6 or clock_period_ticks <= 0:
    raise RuntimeError("Clock period is not representable in gem5 ticks")
roi_ticks = roi_end_tick - roi_start_tick if args.roi else None

record = dict(cpu_model=args.cpu, cores=args.cores, threads=args.cores,
              threads_per_core=1, clock=cpu_clock, platform=args.platform,
              clock_mode=args.clock_mode,
              clock_period_ps=clock_period_ps, clock_hz=1e12 / clock_period_ps,
              clock_source=str(clock_header),
              l1i="32KiB", l1d="32KiB", l2=args.l2_size,
              cache_topology="private L1I/L1D per core; shared L2 if enabled",
              memory_sharing="one SimpleMemory shared by all cores",
              l2_latency_cycles=args.l2_latency if not desktop and args.l2_size.lower() != "none" else None,
              memory_model="SimpleMemory",
              memory_latency=args.memory_latency, memory_bandwidth=args.memory_bandwidth,
              executable=str(binary), exit_cause=event.getCause(),
              exit_code=event.getCode(), final_tick=int(m5.curTick()),
              benchmark_scope="m5_work_begin/end ROI" if args.roi else "whole process, including startup",
              roi_start_tick=roi_start_tick, roi_end_tick=roi_end_tick,
              roi_ticks=roi_ticks,
              roi_cycles=roi_ticks / clock_period_ticks if args.roi else None,
              cycle_scope="elapsed clock cycles, not summed core cycles",
              roi_time_us=roi_ticks / tick_hz * 1e6 if args.roi else None,
              benchmark_profile=args.benchmark_profile,
              warmup_iterations=args.warmup_iterations,
              roi_iterations=args.roi_iterations if args.roi else None,
              cycles_per_iteration=roi_ticks / clock_period_ticks / args.roi_iterations if args.roi else None,
              time_per_iteration_us=roi_ticks / tick_hz * 1e6 / args.roi_iterations if args.roi else None,
              calibrated_hardware=False)
if desktop:
    record.update(desktop_haswell.metadata())
    record["l2_latency_cycles"] = None
    record["clock_source"] = (str(clock_header) if args.clock_mode == "matched" else
                               "desktop-haswell fixed 3.2GHz base clock, turbo disabled")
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

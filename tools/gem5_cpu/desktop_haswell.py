"""Haswell desktop reference topology, not a calibrated i5-4570 replica.

Documented capacities/queues are separated from gem5 timing assumptions in
README.md. No Intel port model, uop cache, turbo or power model is supplied.
"""
from m5.objects import AddrRange, Cache, IQUnit, L2XBar, MemCtrl
from gem5.components.memory.dram_interfaces.ddr3 import DDR3_1600_8x8


REFERENCE_URL = "https://www.intel.com/content/www/us/en/products/sku/75043/intel-core-i54570-processor-6m-cache-up-to-3-60-ghz/specifications.html"
MANUAL_URL = "https://cdrdv2-public.intel.com/821614/356477-Optimization-Reference-Manual-V2-050.pdf"
CORE_PARAMETERS = dict(fetchWidth=4, decodeWidth=4, renameWidth=4,
                       dispatchWidth=4, issueWidth=8, wbWidth=8, commitWidth=4,
                       numROBEntries=192, LQEntries=72, SQEntries=42)


def configure(system, cpus):
    """Private L1/L2, coherent shared L3, two DDR3 channels for all cores."""
    system.l3bus = L2XBar(width=32)
    system.l3 = Cache(size="6MiB", assoc=12, tag_latency=12, data_latency=12,
                      response_latency=12, mshrs=32, tgts_per_mshr=16)
    system.l3.cpu_side = system.l3bus.mem_side_ports
    system.l3.mem_side = system.membus.cpu_side_ports
    for core in cpus:
        for name, value in CORE_PARAMETERS.items():
            setattr(core, name, value)
        core.instQueues = [IQUnit(numEntries=60)]
        core.icache = Cache(size="32KiB", assoc=8, tag_latency=2, data_latency=2,
                            response_latency=2, mshrs=4, tgts_per_mshr=8)
        core.dcache = Cache(size="32KiB", assoc=8, tag_latency=2, data_latency=2,
                            response_latency=2, mshrs=10, tgts_per_mshr=8)
        core.l2bus = L2XBar(width=32)
        core.l2 = Cache(size="256KiB", assoc=8, tag_latency=6, data_latency=6,
                        response_latency=6, mshrs=16, tgts_per_mshr=8)
        core.icache.cpu_side = core.icache_port
        core.dcache.cpu_side = core.dcache_port
        core.icache.mem_side = core.l2bus.cpu_side_ports
        core.dcache.mem_side = core.l2bus.cpu_side_ports
        core.l2.cpu_side = core.l2bus.mem_side_ports
        core.l2.mem_side = system.l3bus.cpu_side_ports

    # 2 channels x 2 ranks x 8 devices x 512 MiB = 16 GiB total.
    # Cache-line interleaving is an explicit approximation, not Intel's hash.
    system.mem_ctrls = [MemCtrl() for _ in range(2)]
    for index, controller in enumerate(system.mem_ctrls):
        controller.dram = DDR3_1600_8x8(addr_mapping="RoRaBaCoCh")
        controller.dram.range = AddrRange(0, size="16GiB", intlvHighBit=6,
                                         xorHighBit=0, intlvBits=1, intlvMatch=index)
        controller.port = system.membus.mem_side_ports


def metadata():
    return dict(reference_cpu="Intel Core i5-4570 (Haswell), topology reference only",
                reference_sources=[REFERENCE_URL, MANUAL_URL],
                clock_source="desktop-haswell preset: fixed base frequency, turbo disabled",
                uncore_clock="2GHz", l1i="32KiB", l1d="32KiB", l1_assoc=8,
                l2="256KiB", l2_sharing="private per core", l2_assoc=8,
                l3="6MiB", l3_sharing="shared by all cores", l3_assoc=12,
                cache_topology="private L1I/L1D and L2 per core; shared L3",
                cache_timing_assumptions=dict(l1_tag_data_response=[2, 2, 2],
                                              l2_tag_data_response=[6, 6, 6],
                                              l3_tag_data_response=[12, 12, 12]),
                core_parameters={**CORE_PARAMETERS, "instruction_queue_entries": 60},
                memory_model="MemCtrl + DDR3_1600_8x8", memory_size="16GiB",
                memory_channels=2, memory_latency=None, memory_bandwidth=None,
                memory_peak_bandwidth_bytes_per_second=25_600_000_000,
                memory_sharing="two DDR3 channels shared by all cores",
                channel_interleaving_bytes=64,
                dram_timing=dict(tCK_ns=1.25, tCL_ns=13.75, tRCD_ns=13.75,
                                 tRP_ns=13.75, tRAS_ns=35, tRFC_ns=260, tREFI_us=7.8),
                limitations=["gem5 default functional-unit pool and branch predictor",
                             "gem5 x86 micro-ops differ from Intel micro-ops",
                             "cache/MSHR/bus/uncore timings are modeling assumptions",
                             "no Intel uop cache, hardware prefetching, turbo or DVFS",
                             "classic coherent crossbars, not Intel's ring/hash/inclusivity",
                             "SE syscall emulation, no operating-system scheduler",
                             "not calibrated against physical hardware"])

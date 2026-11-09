# NoC timing contract

Core clocks and DMA/Array/Vector timing parameters are unchanged. NoCSim counts
edges of its already bound clock; all NoCLat inputs and reservations use cycles,
independent of SystemC time resolution or absolute simulation time.

The original integer service formula is preserved:

```
S = FLIT_CYCLE + (max(1, flit_size) - 1) / LANES
start = max(arrival, last_reserved_finish)
finish = start + S
next_arrival = finish + FLIT_CYCLE
```

OutEntry.ready_at is the absolute service start cycle; remaining is a fixed
service duration, not a countdown. Entries reserve [start, start + remaining)
and expire at or before the current cycle. New reservations append after the
latest reserved finish: this is conservative FIFO reservation, not gap-filling
or a flit-level pipeline model. XY hops identify the sending router's output.
Shared prefixes of one XY multicast packet reuse the same reservation.

Destination latencies returned by NoCLat are relative to the launch cycle.
NoCSim retains the existing input-capture/next-edge-launch sequencing and
per-cycle destination countdown. An 8-unit packet needs 6 transport cycles for
one hop (S=3, link=3); the timing test observes 8 cycles including capture and
launch. Ejection FIFO backpressure retains the transaction and retries without
recalculating its route or service reservations.

The packet field flit_size is still filled with bytes by Router. LANES and
FLIT_CYCLE retain their original values; their intended physical interpretation
needs confirmation before changing the formula. Endpoint serialization and
source arbitration are also unchanged. DMA/Router send-FIFO retry behavior is
outside this correction; only NoCSim ejection retry is corrected here.

Build and validate from the repository root:

```
cmake --build new_code/build --target test_noc_timing run_mlp_4core_noc test_noc -j 4
new_code/build/bin/test_noc_timing 1
new_code/build/bin/test_noc_timing 7
new_code/build/bin/test_noc all
python3 new_code/examples/mlp_4core_noc/test_gather.py
```

The 7 ns clock is confined to the standalone test; it does not change the MLP
runner clock. Tests cover exact hop timing, packet size, late injection,
shared-port contention, disjoint ports, multicast reservation deduplication,
reverse XY routes, clock scaling and bounded output FIFO retry.

# Gather and Broadcast instruction phases

Run `python3 new_code/examples/mlp_4core_noc/generate_4core_noc.py` from the
repository root, or specify `--output <model-directory>`.

The generator writes `gather_plan.json` and separate instruction files for
each layer. The production runner now executes the phases using their fixed filenames
and the partition ranges (it does not parse JSON). No host concatenation is used.

Execution order:

1. Finish the layer's compute programs on every active core. Vector OUT holds
   each core's final output, including bias and any activation.
2. Load and execute `layerN_gather_local_core0.txt` on Core 0. Wait for DMA
   completion.
3. For each remote phase in `gather_plan.json`, load the listed receiver and
   sender programs, then start both cores. Wait for the receiver DMA to finish
   writing before advancing to the next phase. Dispatch completion alone is
   insufficient. Do not wait for the receiver to finish before starting sender.
4. Core 0's `DMA K_BUFFER 0` contains the complete output in the first
   `output_length` elements. Subsequent Broadcast or final-output DMA must use
   this length, since the buffer may retain a tail from a larger previous layer.

5. For intermediate layers, execute `layerN_broadcast_local_core0.txt`
   to copy K_BUFFER to local Array IN, then each active destination's
   `layerN_broadcast_to_coreK_send.txt` and `_recv.txt` together. Wait for each
   receiver DMA to finish. The destination set follows the NEXT layer's output
   partition, so previously idle cores can participate. `broadcast_plan.json`
   describes these phases; the runner uses the matching fixed filenames.
6. Load and start the next layer's compute programs only after Broadcast
   completes. They use Array IN directly, without activation DRAM reads.
7. For the final layer only, execute `layerN_gather_export_core0.txt` to write
   `output_4core.bin` through Core 0 DMA/DRAM. No intermediate activation file
   or per-core output file is read or written by the new generated programs.

Broadcast uses sequential unicast packets, not a single multicast packet.
For example, to send eight floats from Core 0 to Core 2:

```text
# Core 0 sender
DMA DMA K_BUFFER 0 NOC WRITE 0 8 0
NOC 0 2 NOC WRITE 0 ARRAY IN 0 0 8
# Core 2 receiver
DMA NOC READ 0 ARRAY IN 0 8 0
```

Regenerate model instructions after updating the generator. Old phase files
may remain in reused directories, but the runner executes only the phases
required by the current layer dimensions.

Core IDs map to NoC node IDs 0 through 3. Empty output partitions generate no
phase. Regenerate instructions with this generator before running; the runner
checks required phase files before simulation. The existing runner requires
at least four outputs in the first layer.

For an eight-element output, Core 1 contributes two elements at offset 2:

```text
# layer1_gather_from_core1_send.txt (Core 1)
DMA VECTOR OUT 0 NOC WRITE 0 2 0
NOC 1 0 VECTOR OUT 0 NOC READ 0 0 2

# layer1_gather_from_core1_recv.txt (Core 0)
DMA NOC READ 0 DMA K_BUFFER 0 2 2
```

DMA operands end with `length index`; NOC operands end with `index length`.
Lengths are float elements here. The sender reads its local output at offset
zero, while the receiver places it at its global output offset. The NOC target
is the receiving endpoint; the receive DMA specifies the scratch destination.

There is no new GATHER opcode. These phases use the existing DMA, Router and
NoCSim path. Remote phases are sequential because DMA's receive FIFO does not
match payloads by sender or transaction ID. NoC uses cycle-based output-port reservations with the original service
formula. Physical calibration of the service parameters remains separate.


Build and run from the repository root:

```sh
cmake --build new_code/build --target run_mlp_4core_noc -j 4
python3 new_code/examples/mlp_4core_noc/generate_4core_noc.py
new_code/build/bin/run_mlp_4core_noc
```

Completion checks cover instruction dispatch, local execution, Router busy,
packet/data FIFOs and NoCSim pending transactions. Five quiet cycles are kept
for settling. Router's send-history list is not used as an in-flight counter.
Reported Gather/Broadcast phase times include DMA, Router, network and polling overhead;
it is not isolated NoC latency. NoC cycles and congestion reservations have been corrected; service parameters
remain unchanged and are not physically calibrated.

Integration tests (temporary model directories, including unequal partitions
and changing active-core counts):

```sh
python3 new_code/examples/mlp_4core_noc/test_gather.py
```

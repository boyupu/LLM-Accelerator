# Attention Token Sweep

Historical timing snapshot: this table and chart used the earlier fixed Array
latency. Core now uses a finite 8-lane MAC engine; rerun the token sweep to
update the whole table. The 2048-token per-model report was independently
verified with the new schedule (modeled 20.632 us).

![CPU measured versus accelerator modeled time](attention_comparison.png)

Single query, single head, dimension 32, float32, seed 42.
All cached tokens are valid. QKV projections and other Transformer operations are excluded.

| Tokens | CPU (us) | Modeled Accelerator (us) | Softmax Cycles | Output Check |
|---:|---:|---:|---:|---|
| 16 | 0.200 | 0.417 | 313 | PASS |
| 128 | 1.577 | 0.557 | 313 | PASS |
| 512 | 6.045 | 1.244 | 520 | PASS |
| 2048 | 24.653 | 3.992 | 1348 | PASS |

CPU: real single-thread C++ time, resident tensors; median of 7 batch averages.
Warmup and repetition counts adapt to MAC count and are stored in each comparison.json.
Modeled accelerator: assumed 1 GHz, includes DRAM/DMA, computation, write-back and drain.
Softmax Cycles are calculated from the existing latency formula, not measured stage occupancy.
Array latency remains fixed; capacity/tiling and real hardware costs are not fully modeled.
These values do not establish hardware speedup. CPU timing varies between runs.

## Rerun

From the repository root in WSL:

```bash
python3 new_code/examples/attention/run_token_sweep.py
```

Run one generated model:

```bash
./new_code/build/bin/run_attention model/transformer_attention_2048_32
```

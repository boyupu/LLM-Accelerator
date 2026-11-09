# Example MLPs: four cores with NoC hardware transmission

| Example | Model | Result | Modeled ns | CPU ns | Max absolute error |
|---|---|---|---:|---:|---:|
| [mlp](mlp/run.log) | 4 -> 8 -> 2 | PASS | 407 | 136.16791 | 1.1920928955078125e-07 |
| [mlp_1024_512_256_128_20](mlp_1024_512_256_128_20/run.log) | 1024 -> 512 -> 256 -> 128 -> 20 | PASS | 8466 | 71508.92857142857 | 8.940696716308594e-08 |
| [mlp_4core_noc](mlp_4core_noc/run.log) | 4 -> 8 -> 2 | PASS | 407 | 131.55875 | 1.1920928955078125e-07 |
| [multi_core](multi_core/run.log) | 4 -> 8 -> 2 | PASS | 407 | 137.62958 | 1.1920928955078125e-07 |
| [multi_core_1024](multi_core_1024/run.log) | 1024 -> 512 -> 256 -> 128 -> 20 | PASS | 8466 | 69925.57142857143 | 8.940696716308594e-08 |

Each case is regenerated from its original model.json. Gather and sequential unicast Broadcast use DMA/Router/NoCSim; no host merge or intermediate activation files. CPU times are measured host inference times; modeled times include completion polling and are not physically calibrated.

cnn and attention contain specialized generators/runners, not compatible MLP model.json inputs; they were not run.

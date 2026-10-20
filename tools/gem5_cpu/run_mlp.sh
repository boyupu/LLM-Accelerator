#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../.." && pwd)"
model_dir="${1:?Usage: run_mlp.sh MODEL_DIRECTORY [o3|minor] [steady|cold] [auto|none|2MiB|4MiB] [1|4] [desktop-haswell|legacy] [base|matched]}"
cpu="${2:-o3}"
case "$cpu" in o3|minor) ;; *) echo "CPU must be o3 or minor" >&2; exit 2 ;; esac
profile="${3:-steady}"
case "$profile" in
    steady)
        warmup=2
        iterations=3
        l2_size=2MiB
        ;;
    cold)
        warmup=0
        iterations=1
        l2_size=none
        ;;
    *) echo "Profile must be steady or cold" >&2; exit 2 ;;
esac
default_l2="$l2_size"
l2_size="${4:-auto}"
case "$l2_size" in auto|none|2MiB|4MiB) ;; *) echo "L2 must be auto, none, 2MiB, or 4MiB" >&2; exit 2 ;; esac
cores="${5:-1}"
case "$cores" in 1|4) ;; *) echo "CPU cores must be 1 or 4" >&2; exit 2 ;; esac
platform="${6:-desktop-haswell}"
clock_mode="${7:-}"
if [[ -z "$clock_mode" ]]; then
    if [[ "$platform" == legacy ]]; then clock_mode=matched; else clock_mode=base; fi
fi
case "$clock_mode" in matched|base) ;; *) echo "CPU clock mode must be matched or base" >&2; exit 2 ;; esac
case "$platform" in
    legacy)
        [[ "$clock_mode" == matched ]] || { echo "legacy requires matched clock mode" >&2; exit 2; }
        if [[ "$l2_size" == auto ]]; then l2_size="$default_l2"; fi
        platform_args=(--platform legacy --l2-size "$l2_size")
        ;;
    desktop-haswell)
        [[ "$cpu" == o3 && "$l2_size" == auto ]] || { echo "desktop-haswell requires o3 and auto L2; select legacy for overrides" >&2; exit 2; }
        platform_args=(--platform desktop-haswell --clock-mode "$clock_mode")
        ;;
    *) echo "CPU platform must be desktop-haswell or legacy" >&2; exit 2 ;;
esac
model_dir="$(realpath "$model_dir")"
test -f "$model_dir/cpu_model.txt" || { echo "Missing $model_dir/cpu_model.txt" >&2; exit 2; }
gem5="$repo_root/tools/gem5/build/X86/gem5.opt"
test -x "$gem5" || { echo "gem5 missing: $gem5; see CPU.md" >&2; exit 2; }
mkdir -p "$script_dir/bin"
target="$script_dir/bin/mlp_cpu"
source="$script_dir/cpu_mlp.cpp"
reference_header="$repo_root/new_code/utils/mlp_reference.h"
m5op="$repo_root/tools/gem5/util/m5/src/abi/x86/m5op.S"
if [[ ! -x "$target" || "$source" -nt "$target" || "$reference_header" -nt "$target" || "$m5op" -nt "$target" ]]; then
    g++ -std=c++17 -O3 -static -pthread -march=x86-64 -I"$repo_root/tools/gem5/include" \
        "$source" "$m5op" -o "$target"
fi
outdir="$script_dir/m5out-mlp-$(basename "$model_dir")-$cpu-$profile-l2-$l2_size"
if [[ "$platform" == desktop-haswell ]]; then
    outdir="$script_dir/m5out-mlp-$(basename "$model_dir")-$cpu-$profile-desktop-haswell-$clock_mode"
fi
if [[ "$cores" != 1 ]]; then outdir="$outdir-cores-$cores"; fi
mkdir -p "$outdir"
rm -f -- "$outdir/stats.txt" "$outdir/run_metadata.json"
"$gem5" --outdir="$outdir" "$script_dir/run_cpu.py" \
    --binary "$target" --cpu "$cpu" --cores "$cores" --roi \
    --benchmark-profile "$profile" --warmup-iterations "$warmup" \
    --roi-iterations "$iterations" "${platform_args[@]}" -- \
    "$model_dir" --warmup "$warmup" --iterations "$iterations" --threads "$cores"
python3 - "$outdir/run_metadata.json" "$model_dir/model.json" <<'PY'
import json
import sys
with open(sys.argv[1], encoding="utf-8") as stream:
    result = json.load(stream)
with open(sys.argv[2], encoding="utf-8") as stream:
    model = json.load(stream)
batch = model.get("batch_size", 1)
result.update(batch_size=batch,
              batch_execution="parallel_samples" if result["cores"] > 1 else "serial_samples",
              worker_sample_counts=[batch * (i + 1) // result["cores"] - batch * i // result["cores"]
                                    for i in range(result["cores"])],
              cycles_per_sample=result["cycles_per_iteration"] / batch,
              time_per_sample_us=result["time_per_iteration_us"] / batch)
with open(sys.argv[1], "w", encoding="utf-8") as stream:
    json.dump(result, stream, indent=2)
    stream.write("\n")
print(f"CPU forward ({result['cores']} cores/{result['threads']} threads, {result['benchmark_profile']}, "
      f"{result['warmup_iterations']} warmup + {result['roi_iterations']} measured): "
      f"{result['cycles_per_iteration']:,.1f} cycles / "
      f"{result['time_per_iteration_us']:.3f} us per forward at "
      f"{result['clock_hz'] / 1e9:g} GHz; batch size {batch}")
PY

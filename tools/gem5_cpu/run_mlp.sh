#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../.." && pwd)"
model_dir="${1:?Usage: run_mlp.sh MODEL_DIRECTORY [o3|minor] [steady|cold] [none|2MiB|4MiB]}"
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
l2_size="${4:-$l2_size}"
case "$l2_size" in none|2MiB|4MiB) ;; *) echo "L2 must be none, 2MiB, or 4MiB" >&2; exit 2 ;; esac
model_dir="$(realpath "$model_dir")"
test -f "$model_dir/cpu_model.txt" || { echo "Missing $model_dir/cpu_model.txt" >&2; exit 2; }
gem5="$repo_root/tools/gem5/build/X86/gem5.opt"
test -x "$gem5" || { echo "gem5 missing: $gem5; see CPU.md" >&2; exit 2; }
mkdir -p "$script_dir/bin"
target="$script_dir/bin/mlp_cpu"
source="$script_dir/cpu_mlp.cpp"
m5op="$repo_root/tools/gem5/util/m5/src/abi/x86/m5op.S"
if [[ ! -x "$target" || "$source" -nt "$target" || "$m5op" -nt "$target" ]]; then
    g++ -std=c++17 -O3 -static -march=x86-64 -I"$repo_root/tools/gem5/include" \
        "$source" "$m5op" -o "$target"
fi
outdir="$script_dir/m5out-mlp-$(basename "$model_dir")-$cpu-$profile-l2-$l2_size"
mkdir -p "$outdir"
rm -f -- "$outdir/stats.txt" "$outdir/run_metadata.json"
"$gem5" --outdir="$outdir" "$script_dir/run_cpu.py" \
    --binary "$target" --cpu "$cpu" --roi \
    --benchmark-profile "$profile" --warmup-iterations "$warmup" \
    --roi-iterations "$iterations" --l2-size "$l2_size" -- \
    "$model_dir" --warmup "$warmup" --iterations "$iterations"
python3 - "$outdir/run_metadata.json" <<'PY'
import json
import sys
with open(sys.argv[1], encoding="utf-8") as stream:
    result = json.load(stream)
print(f"CPU forward ({result['benchmark_profile']}, "
      f"{result['warmup_iterations']} warmup + {result['roi_iterations']} measured): "
      f"{result['cycles_per_iteration']:,.1f} cycles / "
      f"{result['time_per_iteration_us']:.3f} us per forward at "
      f"{result['clock_hz'] / 1e9:g} GHz")
PY

#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../.." && pwd)"
mode="${1:-fp32}"
cpu="${2:-o3}"
case "$cpu" in o3|minor) ;; *) printf 'CPU must be o3 or minor\n' >&2; exit 2 ;; esac
platform="${4:-desktop-haswell}"
clock_mode="${5:-}"
if [[ -z "$clock_mode" ]]; then
    if [[ "$platform" == legacy ]]; then clock_mode=matched; else clock_mode=base; fi
fi
case "$clock_mode" in matched|base) ;; *) echo "CPU clock mode must be matched or base" >&2; exit 2 ;; esac
if [[ "$platform" == legacy && "$clock_mode" != matched ]]; then echo "legacy requires matched clock mode" >&2; exit 2; fi
case "$platform" in legacy) ;; desktop-haswell)
    [[ "$cpu" == o3 ]] || { echo "desktop-haswell requires o3" >&2; exit 2; } ;;
    *) echo "CPU platform must be desktop-haswell or legacy" >&2; exit 2 ;;
esac
case "$mode" in
    fp32) model_dir="$repo_root/model/full_transformer_2l_4h_32d" ;;
    bf16) model_dir="$repo_root/model/full_transformer_2l_4h_32d_bf16" ;;
    *) printf 'Mode must be fp32 or bf16\n' >&2; exit 2 ;;
esac
model_dir="${3:-$model_dir}"
model_dir="$(realpath "$model_dir")"
test -f "$model_dir/graph.txt" || { printf 'Missing graph.txt in %s\n' "$model_dir" >&2; exit 2; }

bash "$script_dir/build_transformer.sh"
outdir="$script_dir/m5out-transformer-$mode"
if [[ "$platform" != legacy ]]; then outdir="$outdir-$platform-$clock_mode"; fi
mkdir -p "$outdir"
rm -f -- "$outdir/stats.txt" "$outdir/run_metadata.json"
"$repo_root/tools/gem5/build/X86/gem5.opt" --outdir="$outdir" \
    "$script_dir/run_cpu.py" --binary "$script_dir/bin/transformer_cpu" \
    --cpu "$cpu" --platform "$platform" --clock-mode "$clock_mode" --roi -- "$model_dir"
python3 - "$outdir/run_metadata.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as stream:
    result = json.load(stream)
print(f"CPU forward: {result['roi_cycles']:,} cycles, "
      f"{result['roi_time_us']:.3f} us at {result['clock_hz'] / 1e9:g} GHz")
PY

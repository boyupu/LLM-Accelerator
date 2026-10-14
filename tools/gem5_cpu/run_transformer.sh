#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../.." && pwd)"
mode="${1:-fp32}"
case "$mode" in
    fp32) model_dir="$repo_root/model/full_transformer_2l_4h_32d" ;;
    bf16) model_dir="$repo_root/model/full_transformer_2l_4h_32d_bf16" ;;
    *) printf 'Mode must be fp32 or bf16\n' >&2; exit 2 ;;
esac

bash "$script_dir/build_transformer.sh"
outdir="$script_dir/m5out-transformer-$mode"
mkdir -p "$outdir"
rm -f -- "$outdir/stats.txt" "$outdir/run_metadata.json"
"$repo_root/tools/gem5/build/X86/gem5.opt" --outdir="$outdir" \
    "$script_dir/run_cpu.py" --binary "$script_dir/bin/transformer_cpu" \
    --cpu o3 --roi -- "$model_dir"
python3 - "$outdir/run_metadata.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as stream:
    result = json.load(stream)
print(f"CPU forward: {result['roi_cycles']:,} cycles, "
      f"{result['roi_time_us']:.3f} us at {result['clock_hz'] / 1e9:g} GHz")
PY

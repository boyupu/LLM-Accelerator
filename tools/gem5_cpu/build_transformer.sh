#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../.." && pwd)"
mkdir -p "$script_dir/bin"
target="$script_dir/bin/transformer_cpu"
sources=(
    "$script_dir/cpu_transformer.cpp"
    "$repo_root/new_code/examples/transformer/cpu_model.h"
    "$repo_root/tools/gem5/util/m5/src/abi/x86/m5op.S"
)
rebuild=false
if [[ ! -x "$target" ]]; then rebuild=true; fi
for source in "${sources[@]}"; do
    if [[ "$source" -nt "$target" ]]; then rebuild=true; fi
done
if [[ "$rebuild" == true ]]; then
    g++ -std=c++17 -O3 -static -march=x86-64 \
        -I"$repo_root/new_code/examples/transformer" -I"$repo_root/tools/gem5/include" \
        "$script_dir/cpu_transformer.cpp" "$repo_root/tools/gem5/util/m5/src/abi/x86/m5op.S" \
        -o "$target"
fi

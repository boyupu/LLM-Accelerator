#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$script_dir/bin"
gcc -O2 -static -march=x86-64 -o "$script_dir/bin/smoke" "$script_dir/smoke.c"

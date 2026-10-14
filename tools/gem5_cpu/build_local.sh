#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../.." && pwd)"
build_dir="${XDG_CACHE_HOME:-$HOME/.cache}/codex-builds/llm-accelerator-gem5-v25.1"
expected_commit=7a2b0e413d06c5ce7097104abef3b1d9eaabca91

# Optional PID is accepted only for the build in this task's mounted source tree.
if [[ $# -gt 0 && -d "/proc/$1" ]]; then
    if [[ "$(readlink "/proc/$1/cwd")" == "$repo_root/tools/gem5" ]]; then
        kill -INT "$1"
    fi
fi
mkdir -p "$(dirname -- "$build_dir")"
if [[ ! -d "$build_dir/.git" ]]; then
    git clone --depth 1 --branch v25.1.0.0 https://github.com/gem5/gem5.git "$build_dir"
fi
if [[ "$(git -C "$build_dir" rev-parse HEAD)" != "$expected_commit" ]]; then
    printf 'Unexpected staged gem5 revision; refusing to replace it.\n' >&2
    exit 1
fi
cd -- "$build_dir"
scons build/X86/gem5.opt -j"${GEM5_BUILD_JOBS:-10}"
mkdir -p "$repo_root/tools/gem5/build/X86"
cp -- build/X86/gem5.opt "$repo_root/tools/gem5/build/X86/gem5.opt"
mkdir -p "$repo_root/tools/gem5/include/gem5" "$repo_root/tools/gem5/util/m5/src/abi/x86"
cp -R -- "$build_dir/include/gem5/." "$repo_root/tools/gem5/include/gem5/"
cp -- "$build_dir/util/m5/src/abi/x86/m5op.S" "$repo_root/tools/gem5/util/m5/src/abi/x86/m5op.S"
printf '%s\n' "$expected_commit" > "$repo_root/tools/gem5_cpu/installation_commit.txt"
printf 'Installed binary: %s/tools/gem5/build/X86/gem5.opt\n' "$repo_root"

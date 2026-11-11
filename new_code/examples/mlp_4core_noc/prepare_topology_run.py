#!/usr/bin/env python3
"""Copy a compiled four-core MLP plan and map its NoC IDs to a mesh topology.

The source plan always uses logical core IDs 0..3.  This tool creates a new
run directory, preserving the source plan, and rewrites only the first two
fields of every ``NOC`` instruction.  Use it before running the integrated
runner with the matching ``--topology`` option.
"""

import argparse
from pathlib import Path
import shutil


TOPOLOGIES = {
    "1x4": (0, 1, 2, 3),
    "2x2": (0, 1, 8, 9),
}


def remap_instruction(line, mapping):
    words = line.split()
    if not words or words[0] != "NOC":
        return line
    if len(words) < 3:
        raise ValueError(f"Malformed NOC instruction: {line}")
    source = int(words[1])
    destinations = [int(value) for value in words[2].split(",")]
    if source not in range(4) or any(destination not in range(4) for destination in destinations):
        raise ValueError(f"Expected logical core IDs 0..3: {line}")
    words[1] = str(mapping[source])
    words[2] = ",".join(str(mapping[destination]) for destination in destinations)
    return " ".join(words)


def remap_directory(directory, topology):
    """Rewrite generated plan programs in-place from logical to mesh node IDs."""
    mapping = TOPOLOGIES[topology]
    for program in directory.glob("plan_p*_c*.txt"):
        original = program.read_text(encoding="ascii").splitlines()
        program.write_text("\n".join(remap_instruction(line, mapping) for line in original) + "\n",
                           encoding="ascii")
    (directory / "topology_experiment.txt").write_text(
        f"topology={topology}\nlogical_to_mesh_nodes={','.join(map(str, mapping))}\n",
        encoding="ascii")


def prepare(source, output, topology):
    source = source.resolve()
    output = output.resolve()
    if not (source / "execution_plan.txt").is_file():
        raise ValueError("source must contain execution_plan.txt; run compile_plan.py first")
    if output.exists():
        raise ValueError(f"output already exists: {output}")
    shutil.copytree(source, output)
    remap_directory(output, topology)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--topology", choices=TOPOLOGIES, default="2x2",
                        help="Target physical mesh placement (default: 2x2)")
    args = parser.parse_args()
    prepare(args.source, args.output, args.topology)


if __name__ == "__main__":
    main()

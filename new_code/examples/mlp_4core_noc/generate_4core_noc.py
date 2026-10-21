"""
Generate tensors and accelerator instructions for a 4-core MLP.

Partition strategy:
    Split each layer along the OUTPUT dimension.

Example:
    4 -> 8

    Core 0: 4 -> 2
    Core 1: 4 -> 2
    Core 2: 4 -> 2
    Core 3: 4 -> 2

For the next layer, the four partial outputs are concatenated
back into the complete activation vector.

Also generate separate Gather programs and gather_plan.json. Execute these
after a layer's compute programs finish, before starting the next layer.
The runner broadcasts intermediate vectors through sequential NoC unicast
transfers; only the final vector is exported through DMA/DRAM.
"""

import json
import argparse
import math
from pathlib import Path
import random
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlp_batch import input_samples


NUM_CORES = 4


# ============================================================
# Float32 helper
# ============================================================

def f32(value):
    """Round a Python float to IEEE-754 float32."""
    return struct.unpack(
        "<f",
        struct.pack("<f", value)
    )[0]


# ============================================================
# Save tensor
# ============================================================

def save_tensor(path, values):
    """Save a list of float values as raw little-endian float32."""
    path.write_bytes(
        struct.pack(
            "<" + "f" * len(values),
            *values
        )
    )


# ============================================================
# Random MLP generator
# ============================================================

def random_model(
    dims,
    seed=42,
    activation="silu"
):
    """
    Create a random fixed MLP model.

    Example:
        dims = [4, 8, 2]

    creates:
        Layer 1: 4 -> 8, SiLU
        Layer 2: 8 -> 2, none
    """

    rng = random.Random(seed)

    layers = []


    for number, (rows, cols) in enumerate(
        zip(dims, dims[1:])
    ):

        scale = math.sqrt(3.0 / rows)


        weight = [
            [
                f32(
                    rng.uniform(
                        -scale,
                        scale
                    )
                )
                for _ in range(cols)
            ]
            for _ in range(rows)
        ]


        bias = [
            f32(
                rng.uniform(
                    -0.05,
                    0.05
                )
            )
            for _ in range(cols)
        ]


        # Final layer has no activation.
        layer_activation = (
            "none"
            if number == len(dims) - 2
            else activation
        )


        layers.append({
            "weight": weight,
            "bias": bias,
            "activation": layer_activation,
        })


    return {
        "name":
            "mlp_"
            + "_".join(
                map(str, dims)
            )
            + (
                "_linear"
                if activation == "none"
                else ""
            ),

        "dtype": "float32",

        "seed": seed,

        "input": [
            f32(
                rng.uniform(-1, 1)
            )
            for _ in range(dims[0])
        ],

        "layers": layers,
    }


# ============================================================
# Output-dimension partition
# ============================================================

def get_core_ranges(cols):
    """
    Split output neurons across four cores.

    Example:

        cols = 8

        Core 0 -> [0, 2)
        Core 1 -> [2, 4)
        Core 2 -> [4, 6)
        Core 3 -> [6, 8)

    If cols is not divisible by four, the first cores receive
    one additional output neuron.

    Example:

        cols = 6

        Core 0 -> 2
        Core 1 -> 2
        Core 2 -> 1
        Core 3 -> 1

    If cols < 4, some cores are idle.

    Example:

        cols = 2

        Core 0 -> 1
        Core 1 -> 1
        Core 2 -> 0
        Core 3 -> 0
    """

    base = cols // NUM_CORES
    remainder = cols % NUM_CORES

    ranges = []

    start = 0


    for core in range(NUM_CORES):

        size = (
            base
            +
            (1 if core < remainder else 0)
        )

        end = start + size

        ranges.append(
            (start, end)
        )

        start = end


    return ranges


# ============================================================
# Generate instructions for one core / one layer
# ============================================================

def generate_core_instructions(
    folder,
    layer_number,
    rows,
    core,
    core_cols,
    activation,
    input_file,
):
    """
    Generate the accelerator instruction file for one active
    physical core in one MLP layer.

    DRAM instruction lengths are bytes.
    DMA instruction lengths are float elements.
    """

    # No output neurons are assigned to this core.
    if core_cols == 0:
        return


    # float32 = 4 bytes
    input_bytes = rows * 4

    weight_bytes = (
        rows
        * core_cols
        * 4
    )

    bias_bytes = (
        core_cols
        * 4
    )


    lines = []


    # --------------------------------------------------------
    # Header
    # --------------------------------------------------------

    lines.append(
        f"# Layer {layer_number} - Core {core}"
    )

    lines.append(
        f"# Input: {rows}"
    )

    lines.append(
        f"# Output: {core_cols}"
    )

    lines.append("")


    # --------------------------------------------------------
    # Load input from DRAM
    # --------------------------------------------------------

    if layer_number == 1:
        lines.append(f"DRAM 1 {input_file} 0 {input_bytes}")
        lines.append(f"DMA DRAM READ 0 ARRAY IN 0 {rows} 0")
    else:
        lines.append("# Array IN is ready from the previous Broadcast phase")


    # --------------------------------------------------------
    # Matrix multiplication
    #
    # rows x core_cols
    # --------------------------------------------------------

    lines.append(
        f"ARRAY IS "
        f"{rows} "
        f"{core_cols} "
        f"weight{layer_number}_core{core}.bin "
        f"0 "
        f"{weight_bytes}"
    )


    # --------------------------------------------------------
    # Array output -> Vector input
    # --------------------------------------------------------

    lines.append(
        f"DMA ARRAY OUT 0 VECTOR IN 0 "
        f"{core_cols} 0"
    )


    # --------------------------------------------------------
    # Load bias
    # --------------------------------------------------------

    lines.append(
        f"DRAM 1 "
        f"bias{layer_number}_core{core}.bin "
        f"0 "
        f"{bias_bytes}"
    )

    lines.append(
        f"DMA DRAM READ 0 VECTOR WEIGHT 0 "
        f"{core_cols} 0"
    )


    # --------------------------------------------------------
    # Add bias
    # --------------------------------------------------------

    lines.append(
        f"VECTOR ADD {core_cols}"
    )


    # --------------------------------------------------------
    # Activation
    # --------------------------------------------------------

    if activation == "silu":

        lines.append(
            f"DMA VECTOR OUT 0 VECTOR IN 0 "
            f"{core_cols} 0"
        )

        lines.append(
            f"VECTOR SILU {core_cols}"
        )


    # --------------------------------------------------------
    # Keep the result in Vector OUT for the Gather phases.
    # No per-core output file is needed.
    # --------------------------------------------------------


    # --------------------------------------------------------
    # Write instruction file
    # --------------------------------------------------------

    instruction_path = (
        folder
        /
        f"layer{layer_number}_core{core}.txt"
    )


    instruction_path.write_text(
        "\n".join(lines) + "\n",
        encoding="ascii"
    )


# ============================================================
# Generate sequential Gather phases using existing DMA and NOC opcodes
# ============================================================

def generate_gather_instructions(folder, layer_number, ranges, final_layer=False):
    """Gather Vector OUT slices into Core 0's DMA K_BUFFER.

    Run phases in order and wait for destination DMA completion after each.
    Within a remote phase, start sender and receiver together. Only one remote
    sender is active because the receive FIFO does not carry source matching
    information to DMA. Core IDs equal mesh node IDs (0..3).

    DMA syntax ends with <length> <index>; NOC ends with <index> <length>.
    On receive, DMA index is the destination offset in the scratch buffer.
    Only output_length elements of K_BUFFER are valid for the current layer.
    """
    phases = []
    for core, (start, end) in enumerate(ranges):
        length = end - start
        if length == 0:
            continue

        if core == 0:
            filename = f"layer{layer_number}_gather_local_core0.txt"
            (folder / filename).write_text(
                f"# Gather local output into Core 0 K_BUFFER[0:{end}]\n"
                f"DMA VECTOR OUT 0 DMA K_BUFFER 0 {length} 0\n",
                encoding="ascii",
            )
            instructions = {"0": filename}
        else:
            prefix = f"layer{layer_number}_gather_from_core{core}"
            send_file = f"{prefix}_send.txt"
            recv_file = f"{prefix}_recv.txt"
            (folder / send_file).write_text(
                f"# Send Core {core} local output to Core 0\n"
                f"DMA VECTOR OUT 0 NOC WRITE 0 {length} 0\n"
                f"NOC {core} 0 VECTOR OUT 0 NOC READ 0 0 {length}\n",
                encoding="ascii",
            )
            (folder / recv_file).write_text(
                f"# Receive Core {core} into Core 0 K_BUFFER[{start}:{end}]\n"
                f"DMA NOC READ 0 DMA K_BUFFER 0 {length} {start}\n",
                encoding="ascii",
            )
            instructions = {"0": recv_file, str(core): send_file}

        phases.append({
            "source_core": core,
            "offset": start,
            "length": length,
            "instructions": instructions,
        })

    export_file = None
    output_file = None
    if final_layer:
        export_file = f"layer{layer_number}_gather_export_core0.txt"
        output_file = "output_4core.bin"
        length = ranges[-1][1]
        (folder / export_file).write_text(
            "# Export final gathered vector through Core 0 DMA/DRAM\n"
            f"DMA DMA K_BUFFER 0 DRAM WRITE 0 {length} 0\n"
            f"DRAM 0 {output_file} 0 {length * 4}\n",
            encoding="ascii",
        )

    return {
        "root_core": 0,
        "buffer": "DMA K_BUFFER 0",
        "output_length": ranges[-1][1],
        "phases": phases,
        "export_instruction": export_file,
        "output_file": output_file,
    }


def generate_broadcast_instructions(folder, layer_number, length, next_cols):
    """Replicate the complete vector using sequential existing unicast sends.

    Destination participation follows the NEXT layer, including cores that
    were idle in this layer. No new multicast opcode or routing is required.
    """
    phases = []
    for core, (start, end) in enumerate(get_core_ranges(next_cols)):
        if start == end:
            continue
        prefix = f"layer{layer_number}_broadcast"
        if core == 0:
            filename = f"{prefix}_local_core0.txt"
            (folder / filename).write_text(
                f"DMA DMA K_BUFFER 0 ARRAY IN 0 {length} 0\n", encoding="ascii"
            )
            instructions = {"0": filename}
        else:
            stem = f"{prefix}_to_core{core}"
            (folder / f"{stem}_send.txt").write_text(
                f"DMA DMA K_BUFFER 0 NOC WRITE 0 {length} 0\n"
                f"NOC 0 {core} NOC WRITE 0 ARRAY IN 0 0 {length}\n",
                encoding="ascii",
            )
            (folder / f"{stem}_recv.txt").write_text(
                f"DMA NOC READ 0 ARRAY IN 0 {length} 0\n", encoding="ascii"
            )
            instructions = {"0": f"{stem}_send.txt", str(core): f"{stem}_recv.txt"}
        phases.append({"destination_core": core, "length": length,
                       "instructions": instructions})
    return {"mode": "sequential_unicast", "phases": phases}


# ============================================================
# Generate complete 4-core model
# ============================================================

def generate(folder):

    # Explicit legacy regeneration must not accidentally run a stale plan.
    (folder / "execution_plan.txt").unlink(missing_ok=True)
    (folder / "partition_plan.json").unlink(missing_ok=True)

    # --------------------------------------------------------
    # 1. Read model.json
    # --------------------------------------------------------

    model_path = (
        folder / "model.json"
    )


    if not model_path.exists():
        raise FileNotFoundError(
            f"Cannot find {model_path}"
        )


    model = json.loads(
        model_path.read_text(
            encoding="utf-8"
        )
    )

    if len(input_samples(model)) > 1:
        # Use the same MainCtrl executor for fixed output4 and automatic plans.
        from compile_plan import compile_model
        return compile_model(model_path, folder, strategy="output4")


    if model.get("dtype") != "float32":
        raise ValueError(
            "Only float32 models are supported"
        )


    if (
        "input" not in model
        or
        "layers" not in model
    ):
        raise ValueError(
            "model.json must contain input and layers"
        )


    # --------------------------------------------------------
    # Input
    # --------------------------------------------------------

    values = [
        f32(v)
        for v in model["input"]
    ]


    if not values:
        raise ValueError(
            "Input tensor must not be empty"
        )


    save_tensor(
        folder / "input.bin",
        values
    )


    # --------------------------------------------------------
    # Metadata
    # --------------------------------------------------------

    stages = {}

    cpu_layers = []

    partition_info = {}
    gather_plan = {}
    broadcast_plan = {}


    # ========================================================
    # 2. Process every MLP layer
    # ========================================================

    for number, layer in enumerate(
        model["layers"],
        1
    ):

        # ----------------------------------------------------
        # Read weight / bias
        # ----------------------------------------------------

        weight = [
            [
                f32(w)
                for w in row
            ]
            for row in layer["weight"]
        ]


        bias = [
            f32(b)
            for b in layer["bias"]
        ]


        rows = len(values)
        cols = len(bias)


        if cols == 0:
            raise ValueError(
                f"Layer {number} has zero outputs"
            )


        # ----------------------------------------------------
        # Check weight dimensions
        # ----------------------------------------------------

        if (
            len(weight) != rows
            or
            any(
                len(row) != cols
                for row in weight
            )
        ):
            raise ValueError(
                "Weight shape must be "
                "[input_dim, output_dim]"
            )


        # ----------------------------------------------------
        # Check activation
        # ----------------------------------------------------

        if layer["activation"] not in (
            "silu",
            "none"
        ):
            raise ValueError(
                "Only silu and none are supported"
            )


        # ====================================================
        # 3. Keep complete tensors for CPU reference
        # ====================================================

        save_tensor(
            folder
            /
            f"weight{number}.bin",

            [
                w
                for row in weight
                for w in row
            ]
        )


        save_tensor(
            folder
            /
            f"bias{number}.bin",

            bias
        )


        cpu_layers.append(
            f"{rows} "
            f"{cols} "
            f"{layer['activation']} "
            f"weight{number}.bin "
            f"bias{number}.bin"
        )


        # ====================================================
        # 4. Partition this layer across four cores
        # ====================================================

        ranges = get_core_ranges(
            cols
        )


        partition_info[
            f"layer{number}"
        ] = []


        print()

        print(
            f"Layer {number}: "
            f"{rows} -> {cols}"
        )


        # ----------------------------------------------------
        # Input filename for this layer
        # ----------------------------------------------------

        if number == 1:

            input_file = (
                "input.bin"
            )

        else:

            input_file = (
                f"merged_layer"
                f"{number - 1}.bin"
            )


        # ----------------------------------------------------
        # Process each physical core
        # ----------------------------------------------------

        for core, (start, end) in enumerate(
            ranges
        ):

            core_cols = (
                end - start
            )


            # ------------------------------------------------
            # Save partition metadata even for idle cores
            # ------------------------------------------------

            partition_info[
                f"layer{number}"
            ].append({

                "core":
                    core,

                "output_start":
                    start,

                "output_end":
                    end,

                "input_dim":
                    rows,

                "output_dim":
                    core_cols,

                "active":
                    core_cols > 0,
            })


            # ------------------------------------------------
            # Idle core
            # ------------------------------------------------

            if core_cols == 0:

                print(
                    f"  Core {core}: idle"
                )

                continue


            # ------------------------------------------------
            # Extract columns belonging to this core
            #
            # Original:
            #
            #     weight = rows x cols
            #
            # Core:
            #
            #     weight = rows x core_cols
            # ------------------------------------------------

            core_weight = [
                row[start:end]
                for row in weight
            ]


            core_bias = (
                bias[start:end]
            )


            # ------------------------------------------------
            # Flatten row-major
            # ------------------------------------------------

            flat_weight = [
                w
                for row in core_weight
                for w in row
            ]


            # ------------------------------------------------
            # Save this core's tensors
            # ------------------------------------------------

            save_tensor(
                folder
                /
                f"weight{number}_core{core}.bin",

                flat_weight
            )


            save_tensor(
                folder
                /
                f"bias{number}_core{core}.bin",

                core_bias
            )


            # ------------------------------------------------
            # Generate instruction file
            # ------------------------------------------------

            generate_core_instructions(

                folder=folder,

                layer_number=number,

                rows=rows,

                core=core,

                core_cols=core_cols,

                activation=
                    layer["activation"],

                input_file=
                    input_file,
            )


            print(
                f"  Core {core}: "
                f"output[{start}:{end}] "
                f"weight="
                f"{rows}x{core_cols}"
            )


        # ====================================================
        # Gather programs remain separate from compute programs so that the
        # runner can enforce a receive-completion barrier between senders.
        gather_plan[f"layer{number}"] = generate_gather_instructions(
            folder, number, ranges, final_layer=(number == len(model["layers"]))
        )

        if number < len(model["layers"]):
            broadcast_plan[f"layer{number}"] = generate_broadcast_instructions(
                folder, number, cols, len(model["layers"][number]["bias"])
            )

        # 5. Calculate COMPLETE CPU reference result
        #
        # This intentionally does NOT use the partitioned
        # tensors.
        #
        # It provides the ground-truth output that the
        # 4-core simulator must reproduce.
        # ====================================================

        result = []


        for col in range(cols):

            acc = 0.0


            for row in range(rows):

                acc = f32(
                    acc
                    +
                    f32(
                        values[row]
                        *
                        weight[row][col]
                    )
                )


            result.append(
                f32(
                    acc
                    +
                    bias[col]
                )
            )


        # ----------------------------------------------------
        # Activation
        # ----------------------------------------------------

        if layer["activation"] == "silu":

            activated = []


            for v in result:

                # Numerically stable sigmoid.
                if v >= 0:

                    exp_value = math.exp(-v)

                    sigmoid = (
                        1.0
                        /
                        (1.0 + exp_value)
                    )

                else:

                    exp_value = math.exp(v)

                    sigmoid = (
                        exp_value
                        /
                        (1.0 + exp_value)
                    )


                activated.append(
                    f32(
                        v * sigmoid
                    )
                )


            result = activated


        # ----------------------------------------------------
        # Complete output becomes next layer's input
        # ----------------------------------------------------

        values = result


        # Save reference intermediate values.
        stages[
            f"layer{number}"
        ] = result


    # ========================================================
    # Save the ordered phase plan for inspection; runner uses the same filenames.
    (folder / "gather_plan.json").write_text(
        json.dumps(gather_plan, indent=2) + "\n", encoding="ascii"
    )

    (folder / "broadcast_plan.json").write_text(
        json.dumps(broadcast_plan, indent=2) + "\n", encoding="ascii"
    )

    # 6. Save final expected output
    # ========================================================

    save_tensor(
        folder / "expected.bin",
        values
    )


    # ========================================================
    # 7. Save CPU model description
    # ========================================================

    (
        folder
        /
        "cpu_model.txt"
    ).write_text(

        "\n".join(cpu_layers)
        +
        "\n",

        encoding="ascii"
    )


    # ========================================================
    # 8. Save reference intermediate values
    # ========================================================

    (
        folder
        /
        "reference.json"
    ).write_text(

        json.dumps(
            stages,
            indent=2
        )
        +
        "\n",

        encoding="ascii"
    )


    # ========================================================
    # 9. Save 4-core partition information
    # ========================================================

    (
        folder
        /
        "partition_4core.json"
    ).write_text(

        json.dumps(
            partition_info,
            indent=2
        )
        +
        "\n",

        encoding="ascii"
    )


    # ========================================================
    # Done
    # ========================================================

    print()

    print(
        f"Generated 4-core tensors and instructions "
        f"for {model['name']}"
    )

    print(
        f"Final output values: "
        f"{len(values)}"
    )


# ============================================================
# Command line
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=__doc__
    )


    parser.add_argument(

        "--output",

        type=Path,

        default=
            Path(__file__).resolve().parent,

        help=
            "Output directory containing model.json"
    )


    parser.add_argument(

        "--dims",

        type=int,

        nargs="+",

        help=
            "Create a fixed random MLP "
            "with these dimensions"
    )


    parser.add_argument(

        "--seed",

        type=int,

        default=42
    )


    parser.add_argument(

        "--activation",

        choices=(
            "silu",
            "none"
        ),

        default="silu"
    )


    args = parser.parse_args()


    # ========================================================
    # Optionally create random model.json
    # ========================================================

    if args.dims:

        if (
            len(args.dims) < 2
            or
            any(
                dim <= 0
                for dim in args.dims
            )
        ):
            parser.error(
                "Provide at least two "
                "positive dimensions"
            )


        args.output.mkdir(
            parents=True,
            exist_ok=True
        )


        model_path = (
            args.output
            /
            "model.json"
        )


        if model_path.exists():

            parser.error(
                "Random model output must not "
                "contain an existing model.json"
            )


        model = random_model(

            args.dims,

            args.seed,

            args.activation
        )


        model_path.write_text(

            json.dumps(
                model,
                indent=2
            )
            +
            "\n",

            encoding="ascii"
        )


    # ========================================================
    # Generate tensors + instructions
    # ========================================================

    generate(
        args.output.resolve()
    )

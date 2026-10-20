"""Shared model-level batching for the vector-at-a-time MLP engines."""

import math
import random
import struct


def input_samples(model):
    values = model.get("input")
    if not isinstance(values, list) or not values:
        raise ValueError("MLP input must be a nonempty vector or batch of vectors")
    samples = values if isinstance(values[0], list) else [values]
    batch = model.get("batch_size", len(samples))
    if type(batch) is not int or batch <= 0 or batch != len(samples):
        raise ValueError("batch_size must match the number of input samples")
    width = len(samples[0])
    if not width or any(not isinstance(row, list) or len(row) != width for row in samples):
        raise ValueError("All input samples must have the same nonzero width")
    if any(type(v) not in (int, float) or not math.isfinite(v) for row in samples for v in row):
        raise ValueError("MLP inputs must contain finite numbers")
    return samples


def with_batch_size(model, batch_size):
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    samples = [list(row) for row in input_samples(model)[:batch_size]]
    rng = random.Random(model.get("seed", 42) + 1000003)
    for index in range(1, batch_size):
        generated = [struct.unpack("<f", struct.pack("<f", rng.uniform(-1, 1)))[0]
                     for _ in samples[0]]
        if index >= len(samples):
            samples.append(generated)
    return dict(model, batch_size=batch_size,
                input=samples if batch_size > 1 else samples[0])


def sample_model(model, index=0):
    return dict(model, batch_size=1, input=input_samples(model)[index])

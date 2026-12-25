"""Measure overlapping-block evaluation of the ANC grouped tanh recurrence."""

import json
from functools import partial
from statistics import median
from time import perf_counter

import numpy as np


def scan(inputs, weight, state):
    """Evaluate [batch, time, group, width] inputs with shared grouped weights."""
    states = np.empty_like(inputs)
    for step in range(inputs.shape[1]):
        state = np.tanh(inputs[:, step] + (weight @ state[..., None])[..., 0])
        states[:, step] = state
    return states


def overlap_scan(inputs, weight, initial, block, halo, tolerance):
    """Evaluate blocks in parallel and check the global recurrence residual."""
    length = inputs.shape[1]
    starts = np.arange(0, length, block)
    if starts.size == 1:
        return scan(inputs, weight, initial), False, None

    rho = float(np.abs(weight).sum(axis=-1).max())
    if not rho < 1:
        return scan(inputs, weight, initial), False, None

    starts_tail = starts[1:]
    offsets = starts_tail[:, None] - halo + np.arange(halo + block)
    windows = inputs[:, offsets.clip(max=length - 1)]
    batch, count, steps, groups, width = windows.shape
    predicted = scan(
        windows.reshape(batch * count, steps, groups, width),
        weight,
        np.zeros((batch * count, groups, width), dtype=inputs.dtype),
    )
    tail = predicted[:, halo:].reshape(batch, count * block, groups, width)
    head = scan(inputs[:, :block], weight, initial)
    states = np.concatenate((head, tail), axis=1)[:, :length]

    # Interior transitions were computed directly. Check every block splice.
    previous = states[:, starts_tail - 1]
    continuation = np.tanh(inputs[:, starts_tail] + (weight @ previous[..., None])[..., 0])
    residual = float(np.abs(states[:, starts_tail] - continuation).max())
    bound = residual / (1 - rho)
    if not bound <= tolerance:
        return scan(inputs, weight, initial), False, bound
    return states, True, bound


def timed(operation):
    operation()
    samples = []
    for _ in range(5):
        started = perf_counter()
        result = operation()
        samples.append(perf_counter() - started)
    return median(samples), result


def benchmark():
    """Use canonical group dimensions and a synthetic near-bound stress case."""
    rows = []
    for seed in (17, 29, 43):
        generator = np.random.default_rng(seed)
        shape = (127, 16, 16)
        raw = generator.normal(0, 0.125, shape)
        weights = {
            "random": raw / np.maximum(1, np.abs(raw).sum(axis=-1, keepdims=True) / 0.9),
            "stress": np.broadcast_to(0.9 * np.eye(16), shape),
        }
        for case, weight in weights.items():
            for length in (512, 2048, 2049):
                inputs = generator.normal(0, 0.5 if case == "random" else 0.002, (1, length, 127, 16))
                initial = generator.normal(0, 0.25, (1, 127, 16))
                serial_seconds, reference = timed(partial(scan, inputs, weight, initial))
                for halo in (16, 64, 128):
                    seconds, (states, accepted, bound) = timed(
                        partial(overlap_scan, inputs, weight, initial, 256, halo, 2e-5)
                    )
                    error = float(np.abs(states - reference).max())
                    assert np.isfinite(error) and error <= 2e-5
                    if accepted:
                        assert bound is not None and error <= bound + 1e-12
                    else:
                        assert np.array_equal(states, reference)
                    rows.append({
                        "case": case,
                        "seed": seed,
                        "length": length,
                        "halo": halo,
                        "accepted": accepted,
                        "splice_residual_bound": bound,
                        "max_absolute_error": error,
                        "serial_seconds": serial_seconds,
                        "overlap_seconds": seconds,
                        "speedup": serial_seconds / seconds,
                    })
    return {"dtype": "float64", "numpy": np.__version__, "block": 256, "results": rows}


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2, allow_nan=False))

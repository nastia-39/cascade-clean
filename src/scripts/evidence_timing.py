"""How long the log-determinant of the affine rule's evidence takes in the code as it was
(``clean.evidence``): the Hessian of ``F_t`` formed over every coordinate in use, then its
Cholesky factor.  Float32, on the device at hand, on lists of the 64 heaviest paths per datum.

    python scripts/evidence_timing.py            (from cascade-clean/src)
"""

import sys
import time

sys.path[:0] = [".", "..", "scripts"]

import jax
import jax.numpy as jnp
import numpy as np
from clean import evidence, model
from clean import lists as old
from list_update_comparison import ROOM, scene

from clear.lists import PathLists, updated

CASES = [  # atoms per level, levels, dimension, data
    (4, 3, 10, 2000),
    (8, 4, 10, 2000),
    (8, 4, 10, 500),
    (8, 8, 10, 2000),
    (16, 4, 10, 2000),
    (6, 3, 20, 2000),
    (8, 4, 20, 2000),
    (8, 4, 20, 500),
    (6, 3, 50, 2000),
    (8, 4, 30, 2000),
    (8, 4, 50, 2000),
    (20, 3, 40, 2000),
]


def seconds(function, repeats=3):
    laps = []
    for _ in range(repeats):
        start = time.perf_counter()
        jax.block_until_ready(function())
        laps.append(time.perf_counter() - start)
    return sorted(laps)[len(laps) // 2]


def timed(atoms, depth, dimension, count):
    cascade, state, data = scene("affine", (atoms,) * depth, dimension, count, 1e-3, slots=atoms)
    lists = PathLists.single(cascade.levels, count, ROOM)
    for _ in range(3):
        lists = jax.jit(updated)(cascade, lists, data)
    chains = np.where(np.asarray(lists.listed)[:, :, None], np.asarray(lists.slots), -1)
    held = model.packed(old.with_chains(state, chains), room=atoms)
    temperature = jnp.asarray(1e-3, jnp.float32)
    coordinates = atoms * dimension * (1 + (depth - 1) * (dimension + 1)) + atoms * depth
    start = time.perf_counter()
    _, hessian, _ = jax.block_until_ready(
        evidence._reduced(held, data, cascade.scales, temperature)
    )
    compiling = time.perf_counter() - start
    forming = seconds(lambda: evidence._reduced(held, data, cascade.scales, temperature)[1])
    jax.block_until_ready(evidence._factor(hessian))
    factoring = seconds(lambda: evidence._factor(hessian)[0])
    valid = bool(evidence._factor(hessian)[1])
    return coordinates, hessian.nbytes / 2**30, compiling, forming, factoring, valid


if __name__ == "__main__":
    print("device:", jax.devices()[0], " float32, 64 listed paths per datum, t = 1e-3")
    print(
        f"{'atoms':>5} {'levels':>6} {'d':>3} {'N':>5} {'coordinates':>11} {'H, GB':>7}"
        f" {'first call, s':>13} {'forming H, s':>12} {'factor, s':>9} {'total, s':>8}  factor exists"
    )
    for atoms, depth, dimension, count in CASES:
        head = f"{atoms:5d} {depth:6d} {dimension:3d} {count:5d}"
        try:
            n, size, compiling, forming, factoring, valid = timed(atoms, depth, dimension, count)
            print(
                f"{head} {n:11d} {size:7.2f} {compiling:13.1f} {forming:12.3f} {factoring:9.3f}"
                f" {forming + factoring:8.3f}  {valid}",
                flush=True,
            )
        except Exception as error:
            print(f"{head}  failed: {str(error).splitlines()[0][:110]}", flush=True)

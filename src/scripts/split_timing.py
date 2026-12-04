"""The time to find the split candidates of every level of a fit where EM has stopped
(``clear.split.splits``) against the code as it was (``clean.moves.splits``), and the time to
make one proposal from a candidate (``clear.moves.split_proposed``).

Each is compiled, run once, and the median of 20 runs is shown.  Float32, on the device at
hand, 64 listed paths per datum.

    python scripts/split_timing.py            (from cascade-clean/src)
"""

import sys

sys.path[:0] = [".", "..", "scripts"]

import jax
import jax.numpy as jnp
import numpy as np
from birth_timing import as_it_was
from clean import moves as old_moves
from list_update_comparison import ROOM, scene
from step_parts import milliseconds

from clear.em import Solve, Stop, em, fitted_capacities
from clear.lists import PathLists, updated
from clear.moves import split_proposed
from clear.split import splits
from clear.sweep import PrefixGroups


def compare(truth_atoms, atoms, depth, dimension, count, variance):
    _, _, data = scene(
        "affine", (truth_atoms,) * depth, dimension, count, variance, slots=truth_atoms
    )
    start, _, _ = scene("affine", (atoms,) * depth, dimension, count, variance, slots=truth_atoms)
    lists = PathLists.single(start.levels, count, ROOM)
    for _ in range(3):
        lists = jax.jit(updated)(start, lists, data)
    fit = em(start, lists, data, Solve(), Stop(gain=1e-3, most=1000)).fit
    room = tuple(level.slots for level in fit.cascade.levels)
    capacities = fitted_capacities(fit.cascade, fit.lists)
    ours = jax.jit(
        lambda held: splits(
            held.cascade,
            held.lists,
            PrefixGroups.of(held.lists, room, capacities),
            held.found.shares,
            data,
        )
    )
    found = ours(fit)
    state = as_it_was(fit.cascade, fit.lists)
    t = jnp.asarray(variance, jnp.float32)
    theirs = old_moves.splits(state, data, fit.cascade.scales, t)
    level = next(i for i, of_level in enumerate(found) if bool(jnp.any(of_level.candidate)))
    source = int(jnp.argmax(found[level].candidate))
    proposing = jax.jit(lambda held, change: split_proposed(held, level, source, change))
    same = all(
        np.array_equal(np.asarray(a.candidate), np.asarray(b.excess > 0))
        for a, b in zip(found, theirs, strict=True)
    )
    count_of = sum(int(jnp.sum(of_level.candidate)) for of_level in found)
    print(
        f"{atoms:5d} {depth:6d} {dimension:3d} {variance:6g} {count_of:10d} {same!s:>5} |"
        f" {milliseconds(lambda: ours(fit)):8.2f}"
        f" {milliseconds(lambda: old_moves.splits(state, data, fit.cascade.scales, t)):8.2f} |"
        f" {milliseconds(lambda: proposing(fit, found[level].change[source])):8.2f}",
        flush=True,
    )


if __name__ == "__main__":
    print("device:", jax.devices()[0], " float32, N = 2000; milliseconds")
    jax.config.update("jax_default_matmul_precision", "highest")
    print("atoms levels   d      t candidates  same | new, ms  old, ms | proposal, ms")
    compare(4, 3, 3, 10, 2000, 1e-2)
    compare(4, 3, 6, 10, 2000, 1e-2)
    compare(6, 4, 3, 20, 2000, 1e-3)
    compare(8, 6, 4, 20, 2000, 1e-3)
    compare(6, 4, 3, 50, 2000, 1e-3)

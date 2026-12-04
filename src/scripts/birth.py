"""One round of births by splits (``clear.split``, ``clear.moves``): every split candidate of
a fit with fewer atoms than the data were drawn from, descended and judged.

Float32, on the device at hand, 64 listed paths per datum.

    python scripts/birth.py            (from cascade-clean/src)
"""

import sys
import time

sys.path[:0] = [".", "..", "scripts"]

import jax
import numpy as np
from list_update_comparison import ROOM, scene

from clear.em import Solve, Stop, em, fitted_capacities
from clear.lists import PathLists, updated
from clear.moves import Criteria, evaluated, split_proposed, tried
from clear.split import splits
from clear.sweep import PrefixGroups


def clock(function):
    start = time.perf_counter()
    out = function()
    jax.block_until_ready(out)
    return out, time.perf_counter() - start


def births(truth_atoms, atoms, depth, dimension, count, variance):
    _, _, data = scene(
        "affine", (truth_atoms,) * depth, dimension, count, variance, slots=truth_atoms
    )
    start, _, _ = scene("affine", (atoms,) * depth, dimension, count, variance, slots=truth_atoms)
    lists = PathLists.single(start.levels, count, ROOM)
    for _ in range(3):
        lists = jax.jit(updated)(start, lists, data)
    solve, stop = Solve(), Stop(gain=1e-3, most=1000)
    fit = em(start, lists, data, solve, stop).fit
    base, _ = clock(lambda: evaluated(fit, data))
    room = tuple(level.slots for level in fit.cascade.levels)
    capacities = fitted_capacities(fit.cascade, fit.lists)
    found = jax.jit(
        lambda held: splits(
            held.cascade,
            held.lists,
            PrefixGroups.of(held.lists, room, capacities),
            held.found.shares,
            data,
        )
    )
    _, first = clock(lambda: found(fit))
    candidates, again = clock(lambda: found(fit))
    print(
        f"\ndata from {truth_atoms} atoms x {depth} levels, fit {atoms} x {depth}, d = {dimension},"
        f" N = {count}, t = {variance:g}; evidence valid {bool(base.valid)};"
        f" split candidates: first {first:.1f} s, again {again:.4f} s"
    )
    print(
        f"  {'level':>5} {'atom':>4} {'dF split':>10} {'gain':>10} {'lost':>5} {'merged':>6} {'judged':>6} {'accepted':>8} {'seconds':>8}"
    )
    for level, of_level in enumerate(candidates):
        for source in np.flatnonzero(np.asarray(of_level.candidate)):
            proposal = split_proposed(fit, level, int(source), of_level.change[source])
            trial, took = clock(
                lambda p=proposal: tried(p, base, data, ROOM, solve, stop, Criteria())
            )
            print(
                f"  {level:5d} {int(source):4d} {float(of_level.gain[source]):10.1f} {float(trial.gain):10.2f}"
                f" {bool(trial.lost)!s:>5} {bool(trial.merged)!s:>6} {bool(trial.judged)!s:>6}"
                f" {bool(trial.accepted)!s:>8} {took:8.1f}",
                flush=True,
            )


if __name__ == "__main__":
    print("device:", jax.devices()[0], " float32")
    jax.config.update("jax_default_matmul_precision", "highest")
    births(4, 3, 3, 10, 2000, 1e-2)
    births(4, 3, 3, 10, 2000, 1e-3)
    births(6, 4, 3, 20, 2000, 1e-3)

"""One EM step taken apart, in the new code (``clear.em.stepped``) and in the code as it was
(``clean.descent``), on the lists of a split trial: of ``S`` paths a datum, and of ``2 S``
with the twins.

    new code      the groups of the lists, the M-step (weights and the sweep), the lists
                  brought up to date, the E-step; and the whole step as one compiled function
    as it was     its step and its moments; the lists are held, so nothing else

Each part is compiled alone, run once, and the median of 20 runs is shown.  Parts compiled
alone can cost more than inside the whole step, so the whole is the number to compare.

Float32, on the device at hand.

    python scripts/step_parts.py            (from cascade-clean/src)
"""

import sys
import time

sys.path[:0] = [".", "..", "scripts"]

import jax
import jax.numpy as jnp
import numpy as np
from birth_timing import as_it_was
from clean import descent
from list_update_comparison import ROOM, scene

from clear.em import Solve, Stop, begun, e_step, em, fitted_capacities, m_step, stepped
from clear.lists import PathLists, updated
from clear.moves import split_proposed
from clear.split import splits
from clear.sweep import PrefixGroups


def milliseconds(function, repeats=20):
    jax.block_until_ready(function())
    laps = []
    for _ in range(repeats):
        start = time.perf_counter()
        jax.block_until_ready(function())
        laps.append(time.perf_counter() - start)
    return 1e3 * sorted(laps)[len(laps) // 2]


def parts(label, cascade, lists, data, variance):
    solve = Solve()
    room = tuple(level.slots for level in cascade.levels)
    capacities = fitted_capacities(cascade, lists)
    fit = jax.jit(begun)(cascade, lists, data)
    grouping = jax.jit(lambda held: PrefixGroups.of(held, room, capacities))
    groups = grouping(lists)
    moving = jax.jit(
        lambda c, held, g, shares: m_step(c, held, g, shares, data, solve.tolerance, solve.most)
    )
    moved, products = moving(cascade, lists, groups, fit.found.shares)
    updating = jax.jit(lambda c, held: updated(c, held, data))
    responding = jax.jit(lambda c, held: e_step(c, held, data))
    whole = jax.jit(lambda f: stepped(f, data, capacities, solve))
    state = as_it_was(cascade, lists)
    t = jnp.asarray(variance, jnp.float32)
    moments = jax.jit(descent.moments)(state, data, cascade.scales, t)
    old = jax.jit(
        lambda s, m: descent.moments(
            descent.step(s, m, cascade.scales, t)[0], data, cascade.scales, t
        )
    )
    old_step = jax.jit(lambda s, m: descent.step(s, m, cascade.scales, t)[0])
    print(
        f"{label:>26} {lists.size:4d} {max(capacities):7d} {int(np.sum(np.asarray(products))):6d} |"
        f" {milliseconds(lambda: grouping(lists)):7.2f}"
        f" {milliseconds(lambda: moving(cascade, lists, groups, fit.found.shares)):7.2f}"
        f" {milliseconds(lambda: updating(moved, lists)):7.2f}"
        f" {milliseconds(lambda: responding(moved, lists)):7.2f}"
        f" {milliseconds(lambda: whole(fit)):7.2f} |"
        f" {milliseconds(lambda: old_step(state, moments)):7.2f}"
        f" {milliseconds(lambda: old(state, moments)):7.2f}",
        flush=True,
    )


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
    groups = PrefixGroups.of(fit.lists, room, fitted_capacities(fit.cascade, fit.lists))
    found = splits(fit.cascade, fit.lists, groups, fit.found.shares, data)
    level = next(i for i, of_level in enumerate(found) if bool(jnp.any(of_level.candidate)))
    source = int(jnp.argmax(found[level].candidate))
    proposal = split_proposed(fit, level, source, found[level].change[source])
    label = f"{atoms}x{depth} d={dimension} t={variance:g}"
    parts(label + " fit", fit.cascade, fit.lists, data, variance)
    parts(label + " split", proposal.cascade, proposal.lists, data, variance)


if __name__ == "__main__":
    print("device:", jax.devices()[0], " float32, N = 2000; milliseconds")
    jax.config.update("jax_default_matmul_precision", "highest")
    print(
        f"{'':>26} {'S':>4} {'groups':>7} {'CG':>6} |"
        f" {'groups':>7} {'M-step':>7} {'lists':>7} {'E-step':>7} {'whole':>7} |"
        f" {'old M':>7} {'old all':>7}"
    )
    compare(4, 3, 3, 10, 2000, 1e-2)
    compare(4, 3, 6, 10, 2000, 1e-2)
    compare(6, 4, 3, 20, 2000, 1e-3)

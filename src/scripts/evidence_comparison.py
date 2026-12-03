"""The evidence of ``clear.evidence`` (the Hessian in closed form, ``affine_laplace``, and by
differentiating the listed objective twice, ``laplace``) against that of the code as it was
(``clean.evidence``): the value and the time, where EM has stopped.

Float32, on the device at hand, 64 listed paths per datum.

    python scripts/evidence_comparison.py            (from cascade-clean/src)
"""

import math
import sys
import time

sys.path[:0] = [".", "..", "scripts"]

import jax
import jax.numpy as jnp
import numpy as np
from clean import evidence as old
from clean import lists as old_lists
from clean import model
from list_update_comparison import ROOM, scene

from clear.em import Solve, Stop, em, fitted_capacities
from clear.evidence import affine_laplace, laplace
from clear.hessian import fitting_batch
from clear.lists import PathLists, updated


def seconds(function, repeats=3):
    start = time.perf_counter()
    jax.block_until_ready(function())
    first = time.perf_counter() - start
    laps = []
    for _ in range(repeats):
        start = time.perf_counter()
        jax.block_until_ready(function())
        laps.append(time.perf_counter() - start)
    return first, sorted(laps)[len(laps) // 2]


def as_it_was(cascade, lists):
    count = cascade.levels[0].slots
    chains = np.where(np.asarray(lists.listed)[:, :, None], np.asarray(lists.slots), -1)
    state = model.State(
        tuple(level.atoms for level in cascade.levels),
        tuple(level.weights for level in cascade.levels),
        tuple(level.support for level in cascade.levels),
        None,
    )
    return model.packed(old_lists.with_chains(state, chains), room=count)


def compare(atoms, depth, dimension, count, variance, slow=True):
    start, _, data = scene("affine", (atoms,) * depth, dimension, count, variance, slots=atoms)
    lists = PathLists.single(start.levels, count, ROOM)
    for _ in range(3):
        lists = jax.jit(updated)(start, lists, data)
    run = em(start, lists, data, Solve(), Stop(gain=1e-3, most=1000))
    fit = run.fit
    batch = fitting_batch(fit.cascade, fit.lists)
    ours = jax.jit(lambda c, held, y: laplace(c, held, y, batch))
    held = as_it_was(fit.cascade, fit.lists)
    temperature = jnp.asarray(variance, jnp.float32)
    theirs = lambda: old.laplace(held, data, fit.cascade.scales, temperature)  # noqa: E731
    capacities = fitted_capacities(fit.cascade, fit.lists)
    closed = jax.jit(lambda c, held, y: affine_laplace(c, held, y, capacities)[0])
    quick_first, quick = seconds(lambda: closed(fit.cascade, fit.lists, data))
    quick_found = closed(fit.cascade, fit.lists, data)
    if slow:
        _, again = seconds(lambda: ours(fit.cascade, fit.lists, data))
        slow_found = ours(fit.cascade, fit.lists, data)
        slow_rest = float(
            -slow_found.objective.log_prior
            + 0.5 * slow_found.log_determinant
            - slow_found.log_normaliser
        )
    else:
        again = slow_rest = float("nan")
    old_first, old_again = seconds(theirs)
    found = quick_found
    per_datum, rest, valid = theirs()
    constant = 0.5 * dimension * math.log(2.0 * math.pi * variance)
    of_data = float(jnp.sum(-found.objective.log_likelihood - per_datum - constant))
    rest_ours = float(
        -found.objective.log_prior + 0.5 * found.log_determinant - found.log_normaliser
    )
    size = sum(level.slots * (dimension * (dimension + 1) + 1) for level in fit.cascade.levels)
    print(
        f"{atoms:5d} {depth:6d} {dimension:3d} {variance:6g} {int(run.steps):6d} {size:7d}"
        f" {bool(found.valid)!s:>6} {bool(valid)!s:>6}"
        f" {rest_ours:12.2f} {rest_ours - float(rest):9.3f} {rest_ours - slow_rest:9.3f}"
        f" {of_data:8.4f} | {quick_first:7.1f} {quick:8.4f} | {old_first:7.1f} {old_again:8.4f}"
        f" | {again:8.3f}",
        flush=True,
    )


if __name__ == "__main__":
    print("device:", jax.devices()[0], " float32")
    jax.config.update("jax_default_matmul_precision", "highest")
    print(
        "atoms levels   d      t  steps  coords  valid  (old)"
        "         rest   - clean    - slow     data"
        " | first s  again s | old first old again | slow s"
    )
    compare(2, 3, 10, 2000, 1e-2)
    compare(4, 3, 10, 2000, 1e-2)
    compare(5, 3, 10, 2000, 1e-2)
    compare(4, 3, 10, 2000, 1e-3)
    compare(6, 4, 10, 2000, 1e-3)
    compare(4, 3, 20, 2000, 1e-3)
    compare(8, 4, 10, 2000, 1e-3, slow=False)
    compare(8, 4, 20, 2000, 1e-3, slow=False)
    compare(6, 3, 30, 2000, 1e-3, slow=False)
    compare(6, 3, 50, 2000, 1e-3, slow=False)

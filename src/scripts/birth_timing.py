"""The time of one judged split (``clear.moves.tried``) against the same trial by the code as
it was: its descent on the twinned lists, the lists cut to their heaviest on the level of the
move, the descent again, and the evidence (``clean.anneal.Fit.best`` with ``keep``).

Both stop a descent when a step gains no more than 1e-3, at 1000 steps at most.  The code as
it was holds the lists through a descent; the new one brings them up to date at every step.
Each trial is run twice and the second is timed, so nothing is compiled in the time shown.

Float32, on the device at hand, 64 listed paths per datum.

    python scripts/birth_timing.py            (from cascade-clean/src)
"""

import sys
import time

sys.path[:0] = [".", "..", "scripts"]

import jax
import jax.numpy as jnp
import numpy as np
from clean import descent, model
from clean import evidence as old_evidence
from clean import lists as old_lists
from list_update_comparison import ROOM, scene

from clear.em import Solve, Stop, em, fitted_capacities
from clear.lists import PathLists, updated
from clear.moves import Criteria, evaluated, split_proposed, tried
from clear.split import splits
from clear.sweep import PrefixGroups

GAIN, MOST = 1e-3, 1000


def clock(function):
    start = time.perf_counter()
    out = function()
    jax.block_until_ready(out)
    return out, time.perf_counter() - start


def as_it_was(cascade, lists):
    chains = np.where(np.asarray(lists.listed)[:, :, None], np.asarray(lists.slots), -1)
    state = model.State(
        tuple(level.atoms for level in cascade.levels),
        tuple(level.weights for level in cascade.levels),
        tuple(level.support for level in cascade.levels),
        None,
    )
    return old_lists.with_chains(state, chains)


def old_trial(proposal, data, variance):
    """The trial by the code as it was: the steps of its two descents and ``−log Z``."""
    scales = proposal.cascade.scales
    t = jnp.asarray(variance, jnp.float32)
    tol, most = jnp.asarray(GAIN, jnp.float32), jnp.asarray(MOST)
    state = as_it_was(proposal.cascade, proposal.lists)
    state, _, first, _ = descent.descend(state, data, scales, t, tol, most)
    state = old_lists.resample(
        state, data, scales, t, jax.random.PRNGKey(0), ROOM, levels=(proposal.level,), heaviest=True
    )
    state, _, second, _ = descent.descend(state, data, scales, t, tol, most)
    slots = int(state.w[0].shape[0])
    per_datum, rest, valid = old_evidence.laplace(model.packed(state, room=slots), data, scales, t)
    return int(first) + int(second), float(jnp.sum(per_datum)) + float(rest), bool(valid)


def compare(truth_atoms, atoms, depth, dimension, count, variance, most_trials=6):
    _, _, data = scene(
        "affine", (truth_atoms,) * depth, dimension, count, variance, slots=truth_atoms
    )
    start, _, _ = scene("affine", (atoms,) * depth, dimension, count, variance, slots=truth_atoms)
    lists = PathLists.single(start.levels, count, ROOM)
    for _ in range(3):
        lists = jax.jit(updated)(start, lists, data)
    solve, stop = Solve(), Stop(gain=GAIN, most=MOST)
    fit = em(start, lists, data, solve, stop).fit
    base = evaluated(fit, data)
    held = as_it_was(fit.cascade, fit.lists)
    slots = int(held.w[0].shape[0])
    t = jnp.asarray(variance, jnp.float32)
    before, rest, _ = old_evidence.laplace(
        model.packed(held, room=slots), data, fit.cascade.scales, t
    )
    old_base = float(jnp.sum(before)) + float(rest)
    room = tuple(level.slots for level in fit.cascade.levels)
    groups = PrefixGroups.of(fit.lists, room, fitted_capacities(fit.cascade, fit.lists))
    candidates = splits(fit.cascade, fit.lists, groups, fit.found.shares, data)
    print(
        f"\ndata from {truth_atoms} x {depth}, fit {atoms} x {depth}, d = {dimension}, N = {count},"
        f" t = {variance:g}"
    )
    print(
        f"  {'level':>5} {'atom':>4} | {'gain':>9} {'steps':>6} {'seconds':>8} |"
        f" {'old gain':>9} {'steps':>6} {'seconds':>8}"
    )
    done = 0
    for level, of_level in enumerate(candidates):
        for source in np.flatnonzero(np.asarray(of_level.candidate)):
            if done == most_trials:
                return
            done += 1
            proposal = split_proposed(fit, level, int(source), of_level.change[source])
            ours = lambda p=proposal: tried(p, base, data, ROOM, solve, stop, Criteria())  # noqa: E731
            ours()
            trial, took = clock(ours)
            theirs = lambda p=proposal: old_trial(p, data, variance)  # noqa: E731
            theirs()
            (steps, value, _), old_took = clock(theirs)
            print(
                f"  {level:5d} {int(source):4d} | {float(trial.gain):9.2f} {int(trial.steps):6d} {took:8.2f} |"
                f" {old_base - value:9.2f} {steps:6d} {old_took:8.2f}",
                flush=True,
            )


if __name__ == "__main__":
    print("device:", jax.devices()[0], " float32")
    jax.config.update("jax_default_matmul_precision", "highest")
    compare(4, 3, 3, 10, 2000, 1e-2)
    compare(6, 4, 3, 20, 2000, 1e-3)

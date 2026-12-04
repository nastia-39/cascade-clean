"""A removal and a merge on every level (``clear.moves.removal_proposed``, ``merge_proposed``,
``tried``) against the same trials by the code as it was (``clean.anneal.Fit.removals`` and
``best``): the time to make the proposal, the time of the judged trial, and what it finds.

The removal takes the lightest atom of the level, the merge its closest pair, as the code as
it was chooses them.  Both stop a descent when a step gains no more than 1e-3, at 1000 steps
at most.  The code as it was holds the lists through a descent; the new one brings them up to
date at every step.  Each call is run twice and the second is timed, so nothing is compiled
in the time shown.

``at ours`` is ``log Z`` of the code as it was at the state and lists where the new trial
stopped, less the new code's own: the error of the new evidence alone.

Float32, on the device at hand, 64 listed paths per datum.

    python scripts/removal_merge.py            (from cascade-clean/src)
"""

import math
import sys

sys.path[:0] = [".", "..", "scripts"]

import jax
import jax.numpy as jnp
from birth_timing import GAIN, MOST, as_it_was, clock
from clean import descent, model
from clean import evidence as old_evidence
from clean import lists as old_lists
from clean import moves as old_moves
from list_update_comparison import ROOM, scene

from clear.em import Solve, Stop, em
from clear.lists import PathLists, updated
from clear.moves import Criteria, closest, evaluated, merge_proposed, removal_proposed, tried
from clear.support import lightest


def old_value(state, data, scales, t):
    """``log Z`` of the code as it was at a state, and whether it holds."""
    slots = int(state.w[0].shape[0])
    per_datum, rest, valid = old_evidence.laplace(model.packed(state, room=slots), data, scales, t)
    constant = 0.5 * data.size * math.log(2 * math.pi * float(t))  # left out by that code
    return -(float(jnp.sum(per_datum)) + float(rest)) - constant, bool(valid)


def old_removal(state, data, scales, t, level, slot):
    gone = old_moves.without(state, level, slot)
    return old_lists.resample(
        gone, data, scales, t, jax.random.PRNGKey(0), ROOM, levels=(level,), heaviest=True
    )


def old_merge(state, level, kept, gone):
    return old_lists.moved(old_moves.merged(state, level, kept, gone), level, gone, kept)


def old_trial(state, data, scales, t):
    """The descent and the evidence of the code as it was: steps, ``log Z``, valid, −log L."""
    tol, most = jnp.asarray(GAIN, jnp.float32), jnp.asarray(MOST)
    state, _, steps, _ = descent.descend(state, data, scales, t, tol, most)
    value, valid = old_value(state, data, scales, t)
    return int(steps), value, valid


def timed(function):
    function()
    return clock(function)


def compare(truth_atoms, atoms, depth, dimension, count, variance):
    slots = max(truth_atoms, atoms)
    _, _, data = scene("affine", (truth_atoms,) * depth, dimension, count, variance, slots=slots)
    start, _, _ = scene("affine", (atoms,) * depth, dimension, count, variance, slots=slots)
    lists = PathLists.single(start.levels, count, ROOM)
    for _ in range(3):
        lists = jax.jit(updated)(start, lists, data)
    solve, stop, criteria = Solve(), Stop(gain=GAIN, most=MOST), Criteria()
    fit = em(start, lists, data, solve, stop).fit
    base = evaluated(fit, data)
    scales, t = fit.cascade.scales, jnp.asarray(variance, jnp.float32)
    held = as_it_was(fit.cascade, fit.lists)
    old_base, old_valid = old_value(held, data, scales, t)
    print(
        f"\ndata from {truth_atoms} x {depth}, fit {atoms} x {depth}, d = {dimension}, N = {count},"
        f" t = {variance:g}; base valid: new {bool(base.valid)}, old {old_valid};"
        f" log Z new {float(base.value):.2f}, old {old_base:.2f}"
    )
    print(
        f"  {'move':>6} {'lv':>2} | {'make ms':>8} {'old':>8} | {'gain':>10} {'steps':>5} {'ok':>5}"
        f" {'acc':>5} {'s':>6} | {'old gain':>10} {'steps':>5} {'ok':>5} {'s':>6} | {'at ours':>9}"
    )
    for level in range(depth):
        measure = fit.cascade.levels[level]
        slot = int(lightest(measure))
        pair, _ = closest(fit, level)
        kept, gone = int(pair[0]), int(pair[1])
        moves = {
            "remove": (
                lambda level=level, slot=slot: removal_proposed(fit, data, level, slot),
                lambda level=level, slot=slot: old_removal(held, data, scales, t, level, slot),
            ),
            "merge": (
                lambda level=level, kept=kept, gone=gone: merge_proposed(
                    fit, data, level, kept, gone
                ),
                lambda level=level, kept=kept, gone=gone: old_merge(held, level, kept, gone),
            ),
        }
        for name, (ours, theirs) in moves.items():
            proposal, make = timed(ours)
            old_state, old_make = timed(theirs)
            trial, took = timed(
                lambda p=proposal: tried(p, base, data, ROOM, solve, stop, criteria)
            )
            (steps, value, valid), old_took = timed(
                lambda s=old_state: old_trial(s, data, scales, t)
            )
            at_ours, _ = old_value(as_it_was(trial.fit.cascade, trial.fit.lists), data, scales, t)
            print(
                f"  {name:>6} {level:2d} | {make * 1e3:8.1f} {old_make * 1e3:8.1f} |"
                f" {float(trial.gain):10.3f} {int(trial.steps):5d} {bool(trial.evidence.valid)!s:>5}"
                f" {bool(trial.accepted)!s:>5} {took:6.2f} |"
                f" {value - old_base:10.3f} {steps:5d} {valid!s:>5} {old_took:6.2f} |"
                f" {at_ours - float(trial.evidence.value):9.4f}",
                flush=True,
            )


if __name__ == "__main__":
    print("device:", jax.devices()[0], " float32")
    jax.config.update("jax_default_matmul_precision", "highest")
    compare(3, 4, 3, 10, 2000, 1e-2)
    compare(4, 4, 3, 10, 2000, 1e-2)
    compare(4, 6, 3, 20, 2000, 1e-3)
    compare(6, 6, 3, 20, 2000, 1e-3)
    compare(5, 6, 5, 10, 1000, 1e-2)

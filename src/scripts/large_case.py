"""New code against the code as it was at one larger size: the dimension and the atoms of a
level 25, six levels, 2000 data, 64 listed paths per datum, float32.

    the fit            EM from a start away from the truth, 300 steps at most (not to its end)
    one EM step        ``clear.em.stepped`` whole; ``clean.descent.descend`` per step of 20
    split candidates   ``clear.split.splits``; ``clean.moves.splits``
    one split trial    the descent on the twinned lists, 200 steps at most, in both
    the evidence       ``clear.moves.evaluated``; ``clean.evidence.laplace``

    python scripts/large_case.py            (from cascade-clean/src)
"""

import sys
import time

sys.path[:0] = [".", "..", "scripts"]

import jax
import jax.numpy as jnp
import numpy as np
from birth_timing import as_it_was, clock
from clean import descent, model
from clean import evidence as old_evidence
from clean import moves as old_moves
from list_update_comparison import ROOM, scene
from step_parts import milliseconds

from clear.em import Solve, Stop, em, fitted_capacities, stepped
from clear.lists import PathLists, updated
from clear.moves import evaluated, split_proposed
from clear.split import splits
from clear.sweep import PrefixGroups

ATOMS, DEPTH, DIMENSION, COUNT, VARIANCE = 25, 6, 25, 2000, 1e-3


def attempt(label, function):
    try:
        start = time.perf_counter()
        out = function()
        jax.block_until_ready(out)
        first = time.perf_counter() - start
        _, again = clock(function)
        print(f"{label}: first {first:.1f} s, again {again:.3f} s", flush=True)
        return out
    except Exception as error:  # noqa: BLE001
        print(f"{label}: failed: {str(error).splitlines()[0][:160]}", flush=True)
        return None


if __name__ == "__main__":
    print("device:", jax.devices()[0], f" float32; {ATOMS} atoms x {DEPTH} levels, d = {DIMENSION}")
    jax.config.update("jax_default_matmul_precision", "highest")
    sizes = (ATOMS,) * DEPTH
    truth, _, data = scene("affine", sizes, DIMENSION, COUNT, VARIANCE, slots=ATOMS + 1)
    rng = np.random.default_rng(1)
    start = truth.with_atoms(
        tuple(
            atoms
            + jnp.asarray(0.3 * rng.normal(size=atoms.shape) / np.sqrt(DIMENSION), jnp.float32)
            * level.support[:, None, None]
            for atoms, level in zip(truth.atoms, truth.levels, strict=True)
        )
    )
    lists = PathLists.single(start.levels, COUNT, ROOM)
    for _ in range(3):
        lists = jax.jit(updated)(start, lists, data)
    solve = Solve()
    run, took = clock(lambda: em(start, lists, data, solve, Stop(gain=1e-3, most=300)))
    fit = run.fit
    room = tuple(level.slots for level in fit.cascade.levels)
    capacities = fitted_capacities(fit.cascade, fit.lists)
    print(
        f"fit: {int(run.steps)} EM steps in {took:.0f} s (with compiling); groups at most {max(capacities)}"
    )
    t = jnp.asarray(VARIANCE, jnp.float32)
    scales = fit.cascade.scales
    state = as_it_was(fit.cascade, fit.lists)

    # one EM step
    whole = jax.jit(lambda f: stepped(f, data, capacities, solve))
    new_step = milliseconds(lambda: whole(fit), repeats=10)
    tol = jnp.asarray(0.0, jnp.float32)
    descent.descend(state, data, scales, t, tol, jnp.asarray(20))
    (_, _, steps, _), seconds = clock(
        lambda: descent.descend(state, data, scales, t, tol, jnp.asarray(20))
    )
    print(f"one EM step: new {new_step:.1f} ms; as it was {1e3 * seconds / max(int(steps), 1):.1f} ms"
          f" ({int(steps)} steps)", flush=True)  # fmt: skip

    # split candidates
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
    count = sum(int(jnp.sum(of_level.candidate)) for of_level in found)
    print(f"split candidates ({count} found): new {milliseconds(lambda: ours(fit), repeats=10):.1f} ms",
          flush=True)  # fmt: skip
    try:
        theirs = old_moves.splits(state, data, scales, t)
        same = all(
            np.array_equal(np.asarray(a.candidate), np.asarray(b.excess > 0))
            for a, b in zip(found, theirs, strict=True)
        )
        took = milliseconds(lambda: old_moves.splits(state, data, scales, t), repeats=10)
        print(f"    as it was {took:.1f} ms; the same candidates: {same}", flush=True)
    except Exception as error:  # noqa: BLE001
        print(f"    as it was: failed: {str(error).splitlines()[0][:160]}", flush=True)

    # one split trial: the descent on the twinned lists
    level = next(i for i, of_level in enumerate(found) if bool(jnp.any(of_level.candidate)))
    source = int(jnp.argmax(found[level].candidate))
    proposal = split_proposed(fit, level, source, found[level].change[source])
    stop = Stop(gain=1e-3, most=200)
    em(proposal.cascade, proposal.lists, data, solve, stop)
    trial, seconds = clock(lambda: em(proposal.cascade, proposal.lists, data, solve, stop))
    print(f"split of atom {source} of level {level}, descent on 2S lists: new {int(trial.steps)} steps,"
          f" {seconds:.1f} s, {1e3 * seconds / int(trial.steps):.1f} ms a step", flush=True)  # fmt: skip
    twinned = as_it_was(proposal.cascade, proposal.lists)
    tol, most = jnp.asarray(1e-3, jnp.float32), jnp.asarray(200)
    descent.descend(twinned, data, scales, t, tol, most)
    (_, _, steps, _), seconds = clock(lambda: descent.descend(twinned, data, scales, t, tol, most))
    print(f"    as it was {int(steps)} steps, {seconds:.1f} s, {1e3 * seconds / max(int(steps), 1):.1f} ms a step",
          flush=True)  # fmt: skip

    # the evidence
    attempt("evidence, new", lambda: evaluated(fit, data))
    packed = model.packed(state, room=ATOMS + 1)
    attempt("evidence, as it was", lambda: old_evidence.laplace(packed, data, scales, t))

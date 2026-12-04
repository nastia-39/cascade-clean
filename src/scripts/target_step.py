"""One EM step taken apart at the size aimed at: d = 50, 30 atoms on each of 10 levels,
N = 2000, 64 listed paths per datum, float32; in the new code (``clear.em.stepped``) and in
the code as it was (``clean.descent``).

    new code      the groups of the lists, the M-step (weights and the sweep), the lists
                  brought up to date, the E-step; and the whole step as one compiled function
    as it was     its whole step (with its moments) by Cholesky factors, which is how its
                  loop takes a step unless one fails; a step of that loop; the lists are held

The state is a start away from the truth after ``STEPS`` EM steps (not a fit to its end), and
the same state with one atom split, on lists of twice the size.  Each part is compiled alone
and the median of 10 runs is shown; the whole step is the number to compare.

    python scripts/target_step.py            (from cascade-clean/src)
"""

import sys

sys.path[:0] = [".", "..", "scripts"]

import jax
import jax.numpy as jnp
import numpy as np
from birth_timing import as_it_was, clock
from clean import descent
from list_update_comparison import ROOM, scene
from step_parts import milliseconds

from clear.em import Solve, Stop, begun, e_step, em, fitted_capacities, m_step, stepped
from clear.lists import PathLists, twinned, updated
from clear.support import free_slot, with_atom
from clear.sweep import PrefixGroups

ATOMS, DEPTH, DIMENSION, COUNT, VARIANCE, STEPS = 30, 10, 50, 2000, 1e-3, 50
SLOW = False  # also the code as it was by eigenvectors, what it falls back to: seconds a step


def shown(label, function, repeats=10):
    try:
        print(f"  {label:<58} {milliseconds(function, repeats):8.1f} ms", flush=True)
    except Exception as error:  # noqa: BLE001
        print(f"  {label:<58} failed: {str(error).splitlines()[0][:120]}", flush=True)


def parts(label, cascade, lists, data):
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
    print(
        f"\n{label}: {lists.size} paths a datum, groups at most {max(capacities)},"
        f" {int(np.sum(np.asarray(products)))} products in the solves",
        flush=True,
    )
    shown("new: the groups of the lists", lambda: grouping(lists))
    shown("new: M-step", lambda: moving(cascade, lists, groups, fit.found.shares))
    shown("new: the lists brought up to date", lambda: updating(moved, lists))
    shown("new: E-step", lambda: responding(moved, lists))
    shown("new: the whole step", lambda: whole(fit))
    state = as_it_was(cascade, lists)
    t = jnp.asarray(VARIANCE, jnp.float32)
    scales = cascade.scales
    try:
        moments = jax.jit(descent.moments)(state, data, scales, t)
        old_step = jax.jit(lambda s, m: descent.step(s, m, scales, t)[0])
        old = jax.jit(
            lambda s, m: descent.moments(descent.step(s, m, scales, t)[0], data, scales, t)
        )
        quick = jax.jit(
            lambda s, m: descent.moments(descent.step(s, m, scales, t, True)[0], data, scales, t)
        )
        shown("as it was: the whole step, by Cholesky factors", lambda: quick(state, moments))
        tol = jnp.asarray(0.0, jnp.float32)
        descent.descend(state, data, scales, t, tol, jnp.asarray(10))
        (_, _, steps, _), seconds = clock(
            lambda: descent.descend(state, data, scales, t, tol, jnp.asarray(10))
        )
        each = 1e3 * seconds / max(int(steps), 1)
        print(
            f"  {'as it was: a step of its own loop (' + str(int(steps)) + ' steps)':<58} {each:8.1f} ms"
        )
        if SLOW:
            shown("as it was: its step, by eigenvectors", lambda: old_step(state, moments), 3)
            shown("as it was: the whole step, by eigenvectors", lambda: old(state, moments), 3)
    except Exception as error:  # noqa: BLE001
        print(f"  as it was: failed: {str(error).splitlines()[0][:120]}", flush=True)


if __name__ == "__main__":
    print(
        f"device: {jax.devices()[0]}  float32; {ATOMS} atoms x {DEPTH} levels, d = {DIMENSION},"
        f" N = {COUNT}, t = {VARIANCE:g}"
    )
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
    run, took = clock(lambda: em(start, lists, data, Solve(), Stop(gain=1e-3, most=STEPS)))
    fit = run.fit
    print(f"{int(run.steps)} EM steps in {took:.0f} s (with compiling)", flush=True)
    parts("the state", fit.cascade, fit.lists, data)

    level = DEPTH // 2
    measure = fit.cascade.levels[level]
    free, half = free_slot(measure), 0.5 * measure.weights[0]
    nudged = measure.atom(0).at[0, 0].add(1e-3)
    pair = with_atom(with_atom(measure, 0, measure.atom(0), half), free, nudged, half)
    parts(
        f"an atom of level {level} as two",
        fit.cascade.with_level(level, pair),
        twinned(fit.lists, level, 0, free),
        data,
    )

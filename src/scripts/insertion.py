"""Insertion candidates (``clear.insert.ghosts``) against the code as it was
(``clean.moves.ghosts``): the time for one level, and whether the same ghosts are candidates;
then the best ghost of every level inserted, descended and judged (``clear.moves``).

Float32, on the device at hand, 64 listed paths per datum, 16 ghosts a level.

    python scripts/insertion.py            (from cascade-clean/src)
"""

import sys

sys.path[:0] = [".", "..", "scripts"]

import jax
import jax.numpy as jnp
import numpy as np
from birth_timing import as_it_was, clock
from clean import moves as old_moves
from list_update_comparison import ROOM, scene
from step_parts import milliseconds

from clear.em import Solve, Stop, em
from clear.insert import Climb, ghosts
from clear.lists import PathLists, updated
from clear.moves import Criteria, evaluated, inserted, tried

CLIMB = Climb()


def compare(truth_atoms, atoms, depth, dimension, count, variance, most=1000, trials=True):
    _, _, data = scene(
        "affine", (truth_atoms,) * depth, dimension, count, variance, slots=truth_atoms
    )
    start, _, _ = scene("affine", (atoms,) * depth, dimension, count, variance, slots=truth_atoms)
    lists = PathLists.single(start.levels, count, ROOM)
    for _ in range(3):
        lists = jax.jit(updated)(start, lists, data)
    solve, stop = Solve(), Stop(gain=1e-3, most=most)
    fit = em(start, lists, data, solve, stop).fit
    base = evaluated(fit, data) if trials else None
    state = as_it_was(fit.cascade, fit.lists)
    t = jnp.asarray(variance, jnp.float32)
    tol = jnp.asarray(CLIMB.tolerance, jnp.float32)
    criteria = Criteria()
    print(
        f"\ndata from {truth_atoms} x {depth}, fit {atoms} x {depth}, d = {dimension}, N = {count},"
        f" t = {variance:g}"
    )
    print(
        f"  {'level':>5} | {'new ms':>8} {'old ms':>8} | {'candidates':>10} {'old':>4} {'best log g':>10}"
        f" {'old':>8} | {'gain':>9} {'steps':>6} {'judged':>6} {'accepted':>8} {'seconds':>8}"
    )
    for level in range(depth):
        ours = jax.jit(
            lambda held, level=level: ghosts(
                held.cascade, held.lists, held.found, data, level, CLIMB
            )
        )
        found = ours(fit)
        new_ms = milliseconds(lambda ours=ours: ours(fit), repeats=5)

        def theirs(level=level):
            return old_moves.ghosts(
                state, data, fit.cascade.scales, t, tol,
                level=level, starts=CLIMB.starts, max_steps=int(CLIMB.most),
            )  # fmt: skip

        try:
            old = theirs()
            old_ms = milliseconds(theirs, repeats=5)
            ok = (np.asarray(old.logg) > 0) & (np.asarray(old.near) >= criteria.merged * variance)
            ok = ok & (np.asarray(old.eps) > 0)
            old_text = (
                f"{old_ms:8.1f}",
                f"{int(ok.sum()):4d}",
                f"{float(np.max(np.asarray(old.logg))):8.3f}",
            )
        except Exception:  # noqa: BLE001
            old_text = f"{'failed':>8}", f"{'':>4}", f"{'':>8}"
        chosen = np.asarray(found.candidate(criteria.merged * variance))
        line = (
            f"  {level:5d} | {new_ms:8.1f} {old_text[0]} | {int(chosen.sum()):10d} {old_text[1]}"
            f" {float(jnp.max(found.log_use)):10.3f} {old_text[2]} |"
        )
        if trials and chosen.any():
            best = int(jnp.argmax(jnp.where(chosen, found.log_use, -jnp.inf)))
            proposal = inserted(fit, level, found.atoms[best], found.mass[best])
            trial, took = clock(
                lambda p=proposal: tried(p, base, data, ROOM, solve, stop, criteria)
            )
            line += (
                f" {float(trial.gain):9.2f} {int(trial.steps):6d} {bool(trial.judged)!s:>6}"
                f" {bool(trial.accepted)!s:>8} {took:8.1f}"
            )
        print(line, flush=True)


if __name__ == "__main__":
    print("device:", jax.devices()[0], " float32")
    jax.config.update("jax_default_matmul_precision", "highest")
    compare(4, 3, 3, 10, 2000, 1e-2)
    compare(6, 4, 3, 20, 2000, 1e-3)
    compare(4, 3, 6, 10, 2000, 1e-2)
    compare(26, 25, 6, 25, 2000, 1e-3, most=200, trials=False)
